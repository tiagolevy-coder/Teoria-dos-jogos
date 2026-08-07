from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any, Iterable
import warnings

import networkx as nx
import numpy as np
import pandas as pd


def _payoff_col(player: str) -> str:
    return f"u_{player}"


def build_profiles(strategies: dict[str, list[str]]) -> pd.DataFrame:
    """Cria todos os perfis de estratégias de um jogo finito em forma normal."""
    players = list(strategies)
    rows = list(product(*(strategies[p] for p in players)))
    df = pd.DataFrame(rows, columns=players)
    for player in players:
        df[_payoff_col(player)] = 0.0
    return df


def validate_normal_form(
    payoff_df: pd.DataFrame,
    strategies: dict[str, list[str]],
) -> pd.DataFrame:
    players = list(strategies)
    expected_cols = players + [_payoff_col(p) for p in players]
    missing = [c for c in expected_cols if c not in payoff_df.columns]
    if missing:
        raise ValueError(f"Colunas ausentes: {', '.join(missing)}")

    df = payoff_df[expected_cols].copy()
    for player in players:
        df[player] = df[player].astype(str)
        invalid = sorted(set(df[player]) - set(strategies[player]))
        if invalid:
            raise ValueError(
                f"Estratégias inválidas para {player}: {', '.join(invalid)}"
            )
        df[_payoff_col(player)] = pd.to_numeric(
            df[_payoff_col(player)], errors="coerce"
        )

    if df[[_payoff_col(p) for p in players]].isna().any().any():
        raise ValueError("Todos os payoffs devem ser numéricos.")

    expected_profiles = set(product(*(strategies[p] for p in players)))
    observed_profiles = list(df[players].itertuples(index=False, name=None))

    if len(observed_profiles) != len(set(observed_profiles)):
        raise ValueError("Há perfis de estratégias duplicados.")

    missing_profiles = expected_profiles - set(observed_profiles)
    extra_profiles = set(observed_profiles) - expected_profiles
    if missing_profiles or extra_profiles:
        raise ValueError(
            "A tabela deve conter exatamente uma linha para cada perfil possível."
        )

    order = {p: {a: i for i, a in enumerate(strategies[p])} for p in players}
    df["_ordem"] = [
        tuple(order[p][row[p]] for p in players)
        for _, row in df.iterrows()
    ]
    df = df.sort_values("_ordem").drop(columns="_ordem").reset_index(drop=True)
    return df


def analyze_pure_nash(
    payoff_df: pd.DataFrame,
    strategies: dict[str, list[str]],
    tol: float = 1e-9,
) -> dict[str, Any]:
    """Melhores respostas e equilíbrios de Nash puros para N jogadores."""
    players = list(strategies)
    df = validate_normal_form(payoff_df, strategies)

    br_columns: list[str] = []
    br_tables: dict[str, pd.DataFrame] = {}

    for player in players:
        opponents = [p for p in players if p != player]
        payoff = _payoff_col(player)
        br_col = f"BR_{player}"
        br_columns.append(br_col)

        maxima = df.groupby(opponents, dropna=False)[payoff].transform("max")
        df[br_col] = np.isclose(
            df[payoff].to_numpy(dtype=float),
            maxima.to_numpy(dtype=float),
            atol=tol,
            rtol=tol,
        )

        rows = []
        grouped = df.groupby(opponents, dropna=False, sort=False)
        for opponent_profile, group in grouped:
            if len(opponents) == 1:
                opponent_profile = (opponent_profile,)
            max_payoff = float(group[payoff].max())
            mask = np.isclose(
                group[payoff].to_numpy(dtype=float),
                max_payoff,
                atol=tol,
                rtol=tol,
            )
            best = group.loc[mask, player].astype(str).tolist()
            row = dict(zip(opponents, opponent_profile))
            row["Melhores respostas"] = ", ".join(best)
            row["Payoff máximo"] = max_payoff
            rows.append(row)
        br_tables[player] = pd.DataFrame(rows)

    df["Equilibrio_Nash"] = df[br_columns].all(axis=1)
    equilibria = df.loc[
        df["Equilibrio_Nash"],
        players + [_payoff_col(p) for p in players],
    ].reset_index(drop=True)

    dominance_rows = []
    for player in players:
        opponents = [p for p in players if p != player]
        payoff = _payoff_col(player)
        lookup = {
            tuple(row[p] for p in players): float(row[payoff])
            for _, row in df.iterrows()
        }
        opponent_profiles = list(product(*(strategies[p] for p in opponents)))

        for action in strategies[player]:
            strict_all = True
            weak_all = True
            at_least_one_strict = False

            for opp_profile in opponent_profiles:
                profile_dict = dict(zip(opponents, opp_profile))
                current_key = tuple(
                    action if p == player else profile_dict[p] for p in players
                )
                current = lookup[current_key]

                for alternative in strategies[player]:
                    if alternative == action:
                        continue
                    alt_key = tuple(
                        alternative if p == player else profile_dict[p]
                        for p in players
                    )
                    alternative_payoff = lookup[alt_key]
                    if not current > alternative_payoff + tol:
                        strict_all = False
                    if current < alternative_payoff - tol:
                        weak_all = False
                    if current > alternative_payoff + tol:
                        at_least_one_strict = True

            dominance_rows.append(
                {
                    "Jogador": player,
                    "Estratégia": action,
                    "Estritamente dominante": strict_all,
                    "Fracamente dominante": weak_all and at_least_one_strict,
                }
            )

    return {
        "profiles": df,
        "best_responses": br_tables,
        "equilibria": equilibria,
        "dominance": pd.DataFrame(dominance_rows),
    }


def mixed_equilibria_two_player(
    payoff_df: pd.DataFrame,
    strategies: dict[str, list[str]],
    tol: float = 1e-8,
) -> dict[str, Any]:
    """Equilíbrios mistos para jogos de dois jogadores via Nashpy."""
    import nashpy as nash

    players = list(strategies)
    if len(players) != 2:
        raise ValueError("O cálculo misto está disponível apenas para 2 jogadores.")

    p1, p2 = players
    df = validate_normal_form(payoff_df, strategies)
    a1, a2 = strategies[p1], strategies[p2]
    row_index = {a: i for i, a in enumerate(a1)}
    col_index = {a: j for j, a in enumerate(a2)}

    A = np.zeros((len(a1), len(a2)), dtype=float)
    B = np.zeros((len(a1), len(a2)), dtype=float)

    for _, row in df.iterrows():
        i = row_index[row[p1]]
        j = col_index[row[p2]]
        A[i, j] = float(row[_payoff_col(p1)])
        B[i, j] = float(row[_payoff_col(p2)])

    game = nash.Game(A, B)
    caught: list[str] = []
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        raw = list(game.support_enumeration())
        caught = [str(w.message) for w in records]

    unique: list[tuple[np.ndarray, np.ndarray]] = []
    for sigma1, sigma2 in raw:
        sigma1 = np.asarray(sigma1, dtype=float)
        sigma2 = np.asarray(sigma2, dtype=float)
        if not any(
            np.allclose(sigma1, old1, atol=tol, rtol=tol)
            and np.allclose(sigma2, old2, atol=tol, rtol=tol)
            for old1, old2 in unique
        ):
            unique.append((sigma1, sigma2))

    rows = []
    for k, (sigma1, sigma2) in enumerate(unique, start=1):
        u1 = float(sigma1 @ A @ sigma2)
        u2 = float(sigma1 @ B @ sigma2)
        row: dict[str, Any] = {
            "Equilíbrio": k,
            f"Payoff {p1}": u1,
            f"Payoff {p2}": u2,
        }
        for action, prob in zip(a1, sigma1):
            row[f"{p1}: P({action})"] = float(prob)
        for action, prob in zip(a2, sigma2):
            row[f"{p2}: P({action})"] = float(prob)
        rows.append(row)

    return {
        "matrix_A": A,
        "matrix_B": B,
        "equilibria": pd.DataFrame(rows),
        "warnings": caught,
    }


def validate_tree(
    nodes_df: pd.DataFrame,
    players: list[str],
) -> tuple[pd.DataFrame, nx.DiGraph, str]:
    payoff_cols = [_payoff_col(p) for p in players]
    required = ["node_id", "parent_id", "action", "player", "terminal"] + payoff_cols
    missing = [c for c in required if c not in nodes_df.columns]
    if missing:
        raise ValueError(f"Colunas ausentes: {', '.join(missing)}")

    df = nodes_df[required].copy()
    for col in ["node_id", "parent_id", "action", "player"]:
        df[col] = df[col].fillna("").astype(str).str.strip()
    df["terminal"] = df["terminal"].fillna(False).astype(bool)

    if (df["node_id"] == "").any():
        raise ValueError("Todo nó deve ter um node_id.")
    if df["node_id"].duplicated().any():
        duplicated = df.loc[df["node_id"].duplicated(), "node_id"].tolist()
        raise ValueError(f"node_id duplicado: {', '.join(duplicated)}")

    roots = df.loc[df["parent_id"] == "", "node_id"].tolist()
    if len(roots) != 1:
        raise ValueError("A árvore deve possuir exatamente um nó raiz.")
    root = roots[0]

    ids = set(df["node_id"])
    invalid_parents = sorted(set(df["parent_id"]) - ids - {""})
    if invalid_parents:
        raise ValueError(f"Pais inexistentes: {', '.join(invalid_parents)}")

    non_root = df["node_id"] != root
    if (df.loc[non_root, "action"] == "").any():
        raise ValueError("Todo nó não raiz deve informar a ação que leva até ele.")

    invalid_players = sorted(
        set(df.loc[~df["terminal"], "player"]) - set(players)
    )
    if invalid_players:
        raise ValueError(
            f"Jogadores inválidos em nós de decisão: {', '.join(invalid_players)}"
        )
    if (df.loc[~df["terminal"], "player"] == "").any():
        raise ValueError("Todo nó não terminal deve indicar quem joga.")

    for col in payoff_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if df.loc[df["terminal"], payoff_cols].isna().any().any():
        raise ValueError("Nós terminais devem possuir payoffs numéricos.")

    graph = nx.DiGraph()
    graph.add_nodes_from(df["node_id"])
    for _, row in df.loc[df["parent_id"] != ""].iterrows():
        graph.add_edge(row["parent_id"], row["node_id"], action=row["action"])

    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError("A estrutura contém ciclo; uma árvore de jogo deve ser acíclica.")
    if set(nx.descendants(graph, root)) | {root} != ids:
        raise ValueError("Todos os nós devem estar conectados à raiz.")

    children_count = dict(graph.out_degree())
    for _, row in df.iterrows():
        n_children = children_count[row["node_id"]]
        if row["terminal"] and n_children:
            raise ValueError(
                f"O nó terminal {row['node_id']} não pode possuir filhos."
            )
        if not row["terminal"] and n_children == 0:
            raise ValueError(
                f"O nó {row['node_id']} não é terminal, mas não possui ações."
            )

    return df, graph, root


def backward_induction(
    nodes_df: pd.DataFrame,
    players: list[str],
    tol: float = 1e-9,
    max_outcomes: int = 5000,
) -> dict[str, Any]:
    """
    Indução retroativa para árvore finita de informação perfeita.

    Em caso de empates, mantém múltiplas ações ótimas e múltiplos resultados
    possíveis, até max_outcomes.
    """
    df, graph, root = validate_tree(nodes_df, players)
    node_rows = {row["node_id"]: row for _, row in df.iterrows()}
    payoff_cols = [_payoff_col(p) for p in players]

    outcomes: dict[str, list[dict[str, Any]]] = {}
    policy_rows: list[dict[str, Any]] = []
    truncated = False

    for node in reversed(list(nx.topological_sort(graph))):
        row = node_rows[node]
        if bool(row["terminal"]):
            outcomes[node] = [
                {
                    "payoffs": tuple(float(row[c]) for c in payoff_cols),
                    "path": [node],
                    "actions": {},
                }
            ]
            continue

        player = row["player"]
        mover_index = players.index(player)
        candidates: list[dict[str, Any]] = []

        for child in graph.successors(node):
            action = graph.edges[node, child]["action"]
            for child_outcome in outcomes[child]:
                actions = dict(child_outcome["actions"])
                actions[node] = action
                candidates.append(
                    {
                        "payoffs": child_outcome["payoffs"],
                        "path": [node] + child_outcome["path"],
                        "actions": actions,
                        "first_action": action,
                    }
                )

        best_value = max(c["payoffs"][mover_index] for c in candidates)
        selected = [
            c for c in candidates
            if np.isclose(
                c["payoffs"][mover_index],
                best_value,
                atol=tol,
                rtol=tol,
            )
        ]
        best_actions = sorted({c["first_action"] for c in selected})

        policy_rows.append(
            {
                "Nó": node,
                "Jogador": player,
                "Ações ótimas": ", ".join(best_actions),
                "Payoff do jogador": best_value,
            }
        )

        clean_selected = []
        seen = set()
        for c in selected:
            key = (tuple(c["payoffs"]), tuple(c["path"]), tuple(sorted(c["actions"].items())))
            if key not in seen:
                seen.add(key)
                c = dict(c)
                c.pop("first_action", None)
                clean_selected.append(c)

        if len(clean_selected) > max_outcomes:
            clean_selected = clean_selected[:max_outcomes]
            truncated = True
        outcomes[node] = clean_selected

    root_rows = []
    for k, outcome in enumerate(outcomes[root], start=1):
        display = {
            "Resultado": k,
            "Caminho": " → ".join(outcome["path"]),
            "Ações no caminho": " | ".join(
                f"{node}: {outcome['actions'][node]}"
                for node in outcome["path"]
                if node in outcome["actions"]
            ),
        }
        for player, payoff in zip(players, outcome["payoffs"]):
            display[_payoff_col(player)] = payoff
        root_rows.append(display)

    policy = pd.DataFrame(policy_rows)
    if not policy.empty:
        depth = nx.single_source_shortest_path_length(graph, root)
        policy["_depth"] = policy["Nó"].map(depth)
        policy = (
            policy.sort_values(["_depth", "Nó"])
            .drop(columns="_depth")
            .reset_index(drop=True)
        )

    return {
        "nodes": df,
        "graph": graph,
        "root": root,
        "policy": policy,
        "outcomes": pd.DataFrame(root_rows),
        "raw_outcomes": outcomes[root],
        "truncated": truncated,
    }


def grim_trigger_analysis(
    A: np.ndarray,
    B: np.ndarray,
    actions1: list[str],
    actions2: list[str],
    cooperative_profile: tuple[str, str],
    punishment_profile: tuple[str, str],
    delta: float,
    tol: float = 1e-9,
) -> pd.DataFrame:
    """Testa incentivo a desviar sob punição gatilho em horizonte infinito."""
    i_c = actions1.index(cooperative_profile[0])
    j_c = actions2.index(cooperative_profile[1])
    i_p = actions1.index(punishment_profile[0])
    j_p = actions2.index(punishment_profile[1])

    R = [float(A[i_c, j_c]), float(B[i_c, j_c])]
    T = [float(np.max(A[:, j_c])), float(np.max(B[i_c, :]))]
    P = [float(A[i_p, j_p]), float(B[i_p, j_p])]

    rows = []
    for idx, label in enumerate(["Jogador 1", "Jogador 2"]):
        r, t, p = R[idx], T[idx], P[idx]
        if delta >= 1:
            coop_value = np.inf if r > 0 else (-np.inf if r < 0 else 0.0)
            deviation_value = np.inf if p > 0 else (-np.inf if p < 0 else t)
            sustainable = r >= p - tol and r >= t - tol
        else:
            coop_value = r / (1 - delta)
            deviation_value = t + delta * p / (1 - delta)
            sustainable = coop_value + tol >= deviation_value

        a = t - p
        b = t - r
        if abs(a) <= tol:
            threshold_text = "todos δ" if r + tol >= t else "nenhum δ"
        elif a > 0:
            threshold = b / a
            if threshold <= 0:
                threshold_text = "δ ≥ 0"
            elif threshold < 1:
                threshold_text = f"δ ≥ {threshold:.4f}"
            else:
                threshold_text = "nenhum δ < 1"
        else:
            bound = b / a
            if bound < 0:
                threshold_text = "nenhum δ ≥ 0"
            elif bound >= 1:
                threshold_text = "todos δ < 1"
            else:
                threshold_text = f"δ ≤ {bound:.4f}"

        rows.append(
            {
                "Jogador": label,
                "R: cooperação": r,
                "T: melhor desvio": t,
                "P: punição": p,
                "Valor cooperando": coop_value,
                "Valor desviando": deviation_value,
                "Restrição": threshold_text,
                "Sustentável no δ escolhido": sustainable,
            }
        )
    return pd.DataFrame(rows)


def finite_repeated_payoffs(
    path_df: pd.DataFrame,
    A: np.ndarray,
    B: np.ndarray,
    actions1: list[str],
    actions2: list[str],
    delta: float,
) -> dict[str, Any]:
    rows = path_df.copy()
    rows["Período"] = pd.to_numeric(rows["Período"], errors="raise").astype(int)
    rows = rows.sort_values("Período").reset_index(drop=True)

    map1 = {a: i for i, a in enumerate(actions1)}
    map2 = {a: j for j, a in enumerate(actions2)}
    if not set(rows["Ação J1"]).issubset(map1):
        raise ValueError("Há ação inválida do Jogador 1.")
    if not set(rows["Ação J2"]).issubset(map2):
        raise ValueError("Há ação inválida do Jogador 2.")

    u1, u2, weights = [], [], []
    for _, row in rows.iterrows():
        i, j = map1[row["Ação J1"]], map2[row["Ação J2"]]
        u1.append(float(A[i, j]))
        u2.append(float(B[i, j]))
        weights.append(delta ** (int(row["Período"]) - 1))

    rows["u_J1"] = u1
    rows["u_J2"] = u2
    rows["Peso"] = weights
    rows["u_J1 descontado"] = rows["u_J1"] * rows["Peso"]
    rows["u_J2 descontado"] = rows["u_J2"] * rows["Peso"]

    total1 = float(rows["u_J1 descontado"].sum())
    total2 = float(rows["u_J2 descontado"].sum())
    weight_sum = float(rows["Peso"].sum())

    return {
        "path": rows,
        "discounted_total": (total1, total2),
        "discounted_average": (
            total1 / weight_sum if weight_sum else np.nan,
            total2 / weight_sum if weight_sum else np.nan,
        ),
        "simple_average": (
            float(rows["u_J1"].mean()),
            float(rows["u_J2"].mean()),
        ),
    }


def enumerate_type_strategies(
    types: list[str],
    actions: list[str],
) -> list[tuple[str, ...]]:
    return list(product(actions, repeat=len(types)))


def format_type_strategy(
    types: list[str],
    strategy: tuple[str, ...],
) -> str:
    return "; ".join(f"{t}→{a}" for t, a in zip(types, strategy))


def analyze_bayesian_pure(
    prior_df: pd.DataFrame,
    payoff_df: pd.DataFrame,
    player_names: tuple[str, str],
    types: tuple[list[str], list[str]],
    actions: tuple[list[str], list[str]],
    tol: float = 1e-9,
    max_strategy_pairs: int = 200_000,
) -> dict[str, Any]:
    """Equilíbrios Bayes-Nash puros em um jogo bayesiano de dois jogadores."""
    p1, p2 = player_names
    t1s, t2s = types
    a1s, a2s = actions

    prior_required = [f"tipo_{p1}", f"tipo_{p2}", "probabilidade"]
    payoff_required = [
        f"tipo_{p1}", f"tipo_{p2}", f"acao_{p1}", f"acao_{p2}",
        _payoff_col(p1), _payoff_col(p2)
    ]

    if any(c not in prior_df.columns for c in prior_required):
        raise ValueError("A tabela de probabilidades está incompleta.")
    if any(c not in payoff_df.columns for c in payoff_required):
        raise ValueError("A tabela de payoffs está incompleta.")

    prior = prior_df[prior_required].copy()
    payoff = payoff_df[payoff_required].copy()

    prior["probabilidade"] = pd.to_numeric(
        prior["probabilidade"], errors="coerce"
    )
    if prior["probabilidade"].isna().any() or (prior["probabilidade"] < 0).any():
        raise ValueError("As probabilidades devem ser números não negativos.")
    if not np.isclose(prior["probabilidade"].sum(), 1.0, atol=tol, rtol=tol):
        raise ValueError("As probabilidades conjuntas devem somar 1.")

    expected_type_profiles = set(product(t1s, t2s))
    observed_type_profiles = set(
        prior[[f"tipo_{p1}", f"tipo_{p2}"]]
        .itertuples(index=False, name=None)
    )
    if observed_type_profiles != expected_type_profiles or len(prior) != len(expected_type_profiles):
        raise ValueError("Informe exatamente uma probabilidade para cada perfil de tipos.")

    for col in [_payoff_col(p1), _payoff_col(p2)]:
        payoff[col] = pd.to_numeric(payoff[col], errors="coerce")
    if payoff[[_payoff_col(p1), _payoff_col(p2)]].isna().any().any():
        raise ValueError("Todos os payoffs devem ser numéricos.")

    expected_payoff_keys = set(product(t1s, t2s, a1s, a2s))
    observed_payoff_keys = list(
        payoff[
            [f"tipo_{p1}", f"tipo_{p2}", f"acao_{p1}", f"acao_{p2}"]
        ].itertuples(index=False, name=None)
    )
    if set(observed_payoff_keys) != expected_payoff_keys or len(observed_payoff_keys) != len(expected_payoff_keys):
        raise ValueError(
            "Informe exatamente um par de payoffs para cada combinação de tipos e ações."
        )

    s1s = enumerate_type_strategies(t1s, a1s)
    s2s = enumerate_type_strategies(t2s, a2s)
    if len(s1s) * len(s2s) > max_strategy_pairs:
        raise ValueError(
            f"O jogo gera {len(s1s) * len(s2s):,} pares de estratégias contingentes, "
            f"acima do limite de {max_strategy_pairs:,}."
        )

    prior_lookup = {
        (row[f"tipo_{p1}"], row[f"tipo_{p2}"]): float(row["probabilidade"])
        for _, row in prior.iterrows()
    }
    payoff_lookup = {
        (
            row[f"tipo_{p1}"], row[f"tipo_{p2}"],
            row[f"acao_{p1}"], row[f"acao_{p2}"]
        ): (
            float(row[_payoff_col(p1)]),
            float(row[_payoff_col(p2)]),
        )
        for _, row in payoff.iterrows()
    }

    U1 = np.zeros((len(s1s), len(s2s)))
    U2 = np.zeros((len(s1s), len(s2s)))

    type_index1 = {t: i for i, t in enumerate(t1s)}
    type_index2 = {t: i for i, t in enumerate(t2s)}

    for i, s1 in enumerate(s1s):
        for j, s2 in enumerate(s2s):
            eu1 = eu2 = 0.0
            for t1, t2 in product(t1s, t2s):
                prob = prior_lookup[(t1, t2)]
                a1 = s1[type_index1[t1]]
                a2 = s2[type_index2[t2]]
                u1, u2 = payoff_lookup[(t1, t2, a1, a2)]
                eu1 += prob * u1
                eu2 += prob * u2
            U1[i, j] = eu1
            U2[i, j] = eu2

    best1 = np.max(U1, axis=0)
    best2 = np.max(U2, axis=1)

    rows = []
    for i, s1 in enumerate(s1s):
        for j, s2 in enumerate(s2s):
            if (
                np.isclose(U1[i, j], best1[j], atol=tol, rtol=tol)
                and np.isclose(U2[i, j], best2[i], atol=tol, rtol=tol)
            ):
                rows.append(
                    {
                        f"Estratégia {p1}": format_type_strategy(t1s, s1),
                        f"Estratégia {p2}": format_type_strategy(t2s, s2),
                        f"EU {p1}": float(U1[i, j]),
                        f"EU {p2}": float(U2[i, j]),
                    }
                )

    return {
        "equilibria": pd.DataFrame(rows),
        "strategy_count": (len(s1s), len(s2s)),
        "utility_matrices": (U1, U2),
    }
