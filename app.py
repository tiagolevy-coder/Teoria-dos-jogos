from __future__ import annotations

import hashlib
import json
from itertools import product
from typing import Any

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import streamlit as st

from game_core import (
    _payoff_col,
    analyze_bayesian_pure,
    analyze_pure_nash,
    backward_induction,
    build_profiles,
    finite_repeated_payoffs,
    grim_trigger_analysis,
    mixed_equilibria_two_player,
)


st.set_page_config(
    page_title="Laboratório de Teoria dos Jogos",
    page_icon="♟️",
    layout="wide",
)

st.title("Laboratório Interativo de Teoria dos Jogos")
st.caption(
    "Modele jogos em forma normal, árvores sequenciais, jogos repetidos "
    "e jogos bayesianos. Os cálculos são feitos localmente na sessão."
)


def clean_items(text: str, fallback_prefix: str, minimum: int = 2) -> list[str]:
    items = [item.strip() for item in text.split(",") if item.strip()]
    items = list(dict.fromkeys(items))
    if len(items) < minimum:
        items = [f"{fallback_prefix}{i + 1}" for i in range(minimum)]
    return items


def unique_names(text: str, n: int) -> list[str]:
    raw = [x.strip() for x in text.split(",") if x.strip()]
    names = []
    for i in range(n):
        base = raw[i] if i < len(raw) else f"Jogador {i + 1}"
        candidate = base
        suffix = 2
        while candidate in names:
            candidate = f"{base} {suffix}"
            suffix += 1
        names.append(candidate)
    return names


def signature(data: Any) -> str:
    raw = json.dumps(data, ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def normal_form_preset(name: str) -> tuple[dict[str, list[str]], pd.DataFrame]:
    if name == "Dilema dos Prisioneiros":
        strategies = {
            "Jogador 1": ["Cooperar", "Desviar"],
            "Jogador 2": ["Cooperar", "Desviar"],
        }
        df = build_profiles(strategies)
        payoffs = {
            ("Cooperar", "Cooperar"): (3, 3),
            ("Cooperar", "Desviar"): (0, 5),
            ("Desviar", "Cooperar"): (5, 0),
            ("Desviar", "Desviar"): (1, 1),
        }
    elif name == "Hawk–Dove":
        strategies = {
            "Jogador 1": ["Hawk", "Dove"],
            "Jogador 2": ["Hawk", "Dove"],
        }
        df = build_profiles(strategies)
        payoffs = {
            ("Hawk", "Hawk"): (-2, -2),
            ("Hawk", "Dove"): (4, 0),
            ("Dove", "Hawk"): (0, 4),
            ("Dove", "Dove"): (2, 2),
        }
    elif name == "Batalha dos Sexos":
        strategies = {
            "Jogador 1": ["Ópera", "Futebol"],
            "Jogador 2": ["Ópera", "Futebol"],
        }
        df = build_profiles(strategies)
        payoffs = {
            ("Ópera", "Ópera"): (2, 1),
            ("Ópera", "Futebol"): (0, 0),
            ("Futebol", "Ópera"): (0, 0),
            ("Futebol", "Futebol"): (1, 2),
        }
    elif name == "Matching Pennies":
        strategies = {
            "Jogador 1": ["Cara", "Coroa"],
            "Jogador 2": ["Cara", "Coroa"],
        }
        df = build_profiles(strategies)
        payoffs = {
            ("Cara", "Cara"): (1, -1),
            ("Cara", "Coroa"): (-1, 1),
            ("Coroa", "Cara"): (-1, 1),
            ("Coroa", "Coroa"): (1, -1),
        }
    elif name == "Jogo da maioria — 3 jogadores":
        strategies = {
            "Jogador 1": ["P", "I"],
            "Jogador 2": ["P", "I"],
            "Jogador 3": ["P", "I"],
        }
        df = build_profiles(strategies)
        for idx, row in df.iterrows():
            choices = [row[p] for p in strategies]
            counts = pd.Series(choices).value_counts()
            majority = counts.index[0]
            size = int(counts.iloc[0])
            for p in strategies:
                df.loc[idx, _payoff_col(p)] = 30 / size if row[p] == majority else 0
        return strategies, df
    else:
        raise ValueError("Preset inexistente.")

    p1, p2 = list(strategies)
    for idx, row in df.iterrows():
        u1, u2 = payoffs[(row[p1], row[p2])]
        df.loc[idx, _payoff_col(p1)] = u1
        df.loc[idx, _payoff_col(p2)] = u2
    return strategies, df


def matrix_from_normal_form(
    df: pd.DataFrame,
    strategies: dict[str, list[str]],
) -> tuple[np.ndarray, np.ndarray]:
    p1, p2 = list(strategies)
    A = np.zeros((len(strategies[p1]), len(strategies[p2])))
    B = np.zeros_like(A)
    rmap = {a: i for i, a in enumerate(strategies[p1])}
    cmap = {a: j for j, a in enumerate(strategies[p2])}
    for _, row in df.iterrows():
        i, j = rmap[row[p1]], cmap[row[p2]]
        A[i, j] = float(row[_payoff_col(p1)])
        B[i, j] = float(row[_payoff_col(p2)])
    return A, B


def export_normal_form(strategies: dict[str, list[str]], df: pd.DataFrame) -> str:
    payload = {
        "kind": "normal_form",
        "strategies": strategies,
        "payoffs": df.to_dict(orient="records"),
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def render_static_game() -> None:
    st.header("Jogo estático — forma normal")
    st.write(
        "Encontra melhores respostas, estratégias dominantes e equilíbrios de "
        "Nash em estratégias puras para qualquer número finito de jogadores. "
        "Para dois jogadores, também calcula equilíbrios mistos."
    )

    preset = st.selectbox(
        "Modelo inicial",
        [
            "Personalizado",
            "Dilema dos Prisioneiros",
            "Hawk–Dove",
            "Batalha dos Sexos",
            "Matching Pennies",
            "Jogo da maioria — 3 jogadores",
        ],
        key="static_preset",
    )

    uploaded = st.file_uploader(
        "Importar jogo em JSON",
        type=["json"],
        key="static_upload",
        help="Use um arquivo exportado por esta própria página.",
    )

    imported = None
    if uploaded is not None:
        try:
            imported = json.load(uploaded)
            if imported.get("kind") != "normal_form":
                raise ValueError("O JSON não representa um jogo em forma normal.")
        except Exception as exc:
            st.error(f"Falha ao importar: {exc}")
            imported = None

    if imported:
        strategies = {
            str(p): [str(a) for a in acts]
            for p, acts in imported["strategies"].items()
        }
        initial_df = pd.DataFrame(imported["payoffs"])
        source_key = ("uploaded", strategies)
    elif preset != "Personalizado":
        strategies, initial_df = normal_form_preset(preset)
        source_key = ("preset", preset)
    else:
        c1, c2 = st.columns([1, 2])
        with c1:
            n_players = st.number_input(
                "Quantidade de jogadores",
                min_value=2,
                max_value=6,
                value=2,
                step=1,
                key="static_n_players",
            )
        with c2:
            player_text = st.text_input(
                "Nomes dos jogadores, separados por vírgula",
                value=", ".join(f"Jogador {i + 1}" for i in range(int(n_players))),
                key="static_player_names",
            )
        players = unique_names(player_text, int(n_players))
        strategies = {}
        cols = st.columns(2)
        for i, player in enumerate(players):
            with cols[i % 2]:
                text = st.text_input(
                    f"Estratégias de {player}",
                    value="A, B",
                    key=f"static_actions_{i}",
                )
                strategies[player] = clean_items(text, "A", minimum=2)
        initial_df = build_profiles(strategies)
        source_key = ("custom", strategies)

    total_profiles = int(np.prod([len(v) for v in strategies.values()]))
    st.caption(
        f"{len(strategies)} jogadores; {total_profiles:,} perfis de estratégias."
    )
    if total_profiles > 20_000:
        st.error("O jogo excede o limite prático de 20.000 perfis.")
        return

    sig = signature(source_key)
    state_key = f"static_df_{sig}"
    if state_key not in st.session_state:
        st.session_state[state_key] = initial_df

    players = list(strategies)
    payoff_cols = [_payoff_col(p) for p in players]
    column_config = {
        p: st.column_config.SelectboxColumn(p, options=strategies[p], required=True)
        for p in players
    }
    for p in players:
        column_config[_payoff_col(p)] = st.column_config.NumberColumn(
            f"Payoff — {p}", format="%.4f"
        )

    edited = st.data_editor(
        st.session_state[state_key],
        use_container_width=True,
        hide_index=True,
        num_rows="fixed",
        disabled=players,
        column_config=column_config,
        key=f"static_editor_{sig}",
    )
    st.session_state[state_key] = edited

    b1, b2 = st.columns([1, 1])
    with b1:
        analyze = st.button(
            "Calcular equilíbrios",
            type="primary",
            key=f"static_analyze_{sig}",
        )
    with b2:
        st.download_button(
            "Exportar jogo em JSON",
            data=export_normal_form(strategies, edited),
            file_name="jogo_forma_normal.json",
            mime="application/json",
            key=f"static_download_{sig}",
        )

    payoff_sig = signature(edited.to_dict(orient="records"))
    result_key = f"static_result_{sig}_{payoff_sig}"
    mixed_key = f"mixed_result_{sig}_{payoff_sig}"

    if analyze:
        try:
            result = analyze_pure_nash(edited, strategies)
            st.session_state[result_key] = result
            if len(players) == 2:
                st.session_state[mixed_key] = (
                    mixed_equilibria_two_player(edited, strategies)
                )
        except Exception as exc:
            st.error(str(exc))

    result = st.session_state.get(result_key)
    if result is None:
        return

    eq_tab, br_tab, dom_tab, mixed_tab, audit_tab = st.tabs(
        [
            "Equilíbrios puros",
            "Melhores respostas",
            "Dominância",
            "Equilíbrios mistos",
            "Auditoria dos perfis",
        ]
    )

    with eq_tab:
        equilibria = result["equilibria"]
        if equilibria.empty:
            st.warning("Não há equilíbrio de Nash em estratégias puras.")
        else:
            st.success(f"{len(equilibria)} equilíbrio(s) puro(s) encontrado(s).")
            st.dataframe(equilibria, use_container_width=True, hide_index=True)

    with br_tab:
        selected_player = st.selectbox(
            "Jogador",
            players,
            key=f"br_player_{sig}",
        )
        st.dataframe(
            result["best_responses"][selected_player],
            use_container_width=True,
            hide_index=True,
        )

    with dom_tab:
        dominance = result["dominance"]
        st.dataframe(dominance, use_container_width=True, hide_index=True)
        found = dominance[
            dominance["Estritamente dominante"]
            | dominance["Fracamente dominante"]
        ]
        if found.empty:
            st.info("Nenhuma estratégia dominante foi encontrada.")

    with mixed_tab:
        if len(players) != 2:
            st.info("Equilíbrios mistos são calculados apenas para dois jogadores.")
        else:
            mixed = st.session_state.get(mixed_key)
            if mixed is None or mixed["equilibria"].empty:
                st.warning(
                    "O enumerador não retornou equilíbrios. Jogos degenerados "
                    "podem exigir outro algoritmo ou inspeção adicional."
                )
            else:
                st.dataframe(
                    mixed["equilibria"],
                    use_container_width=True,
                    hide_index=True,
                )
            if mixed and mixed["warnings"]:
                with st.expander("Avisos numéricos"):
                    for warning in mixed["warnings"]:
                        st.write(f"• {warning}")

    with audit_tab:
        st.dataframe(
            result["profiles"],
            use_container_width=True,
            hide_index=True,
        )


def sequential_preset() -> tuple[list[str], pd.DataFrame]:
    players = ["Entrante", "Incumbente"]
    rows = [
        {
            "node_id": "raiz",
            "parent_id": "",
            "action": "",
            "player": "Entrante",
            "terminal": False,
            "u_Entrante": 0.0,
            "u_Incumbente": 0.0,
        },
        {
            "node_id": "fora",
            "parent_id": "raiz",
            "action": "Ficar fora",
            "player": "",
            "terminal": True,
            "u_Entrante": 0.0,
            "u_Incumbente": 5.0,
        },
        {
            "node_id": "resposta",
            "parent_id": "raiz",
            "action": "Entrar",
            "player": "Incumbente",
            "terminal": False,
            "u_Entrante": 0.0,
            "u_Incumbente": 0.0,
        },
        {
            "node_id": "acomodar",
            "parent_id": "resposta",
            "action": "Acomodar",
            "player": "",
            "terminal": True,
            "u_Entrante": 2.0,
            "u_Incumbente": 2.0,
        },
        {
            "node_id": "lutar",
            "parent_id": "resposta",
            "action": "Lutar",
            "player": "",
            "terminal": True,
            "u_Entrante": -1.0,
            "u_Incumbente": -1.0,
        },
    ]
    return players, pd.DataFrame(rows)


def blank_tree(players: list[str]) -> pd.DataFrame:
    rows = [
        {
            "node_id": "raiz",
            "parent_id": "",
            "action": "",
            "player": players[0],
            "terminal": False,
            **{_payoff_col(p): 0.0 for p in players},
        },
        {
            "node_id": "terminal_1",
            "parent_id": "raiz",
            "action": "A",
            "player": "",
            "terminal": True,
            **{_payoff_col(p): 0.0 for p in players},
        },
        {
            "node_id": "terminal_2",
            "parent_id": "raiz",
            "action": "B",
            "player": "",
            "terminal": True,
            **{_payoff_col(p): 0.0 for p in players},
        },
    ]
    return pd.DataFrame(rows)


def tree_positions(graph: nx.DiGraph, root: str) -> dict[str, tuple[float, float]]:
    depths = nx.single_source_shortest_path_length(graph, root)
    by_depth: dict[int, list[str]] = {}
    for node, depth in depths.items():
        by_depth.setdefault(depth, []).append(node)

    pos = {}
    max_depth = max(by_depth) if by_depth else 0
    for depth, nodes in by_depth.items():
        nodes = sorted(nodes)
        for i, node in enumerate(nodes):
            x = (i + 1) / (len(nodes) + 1)
            y = 1 - (depth / max(1, max_depth))
            pos[node] = (x, y)
    return pos


def draw_tree(result: dict[str, Any], players: list[str]) -> None:
    graph = result["graph"]
    nodes_df = result["nodes"].set_index("node_id")
    root = result["root"]
    pos = tree_positions(graph, root)

    labels = {}
    for node in graph.nodes:
        row = nodes_df.loc[node]
        if bool(row["terminal"]):
            payoffs = ", ".join(
                f"{float(row[_payoff_col(p)]):g}" for p in players
            )
            labels[node] = f"{node}\n({payoffs})"
        else:
            labels[node] = f"{node}\n{row['player']}"

    fig, ax = plt.subplots(figsize=(10, max(4, 1.6 * (1 + max(
        nx.single_source_shortest_path_length(graph, root).values()
    )))))
    nx.draw_networkx(
        graph,
        pos=pos,
        labels=labels,
        arrows=True,
        node_size=2600,
        font_size=8,
        ax=ax,
    )
    edge_labels = {
        (u, v): graph.edges[u, v]["action"] for u, v in graph.edges
    }
    nx.draw_networkx_edge_labels(
        graph,
        pos=pos,
        edge_labels=edge_labels,
        font_size=8,
        ax=ax,
    )
    ax.axis("off")
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def render_sequential_game() -> None:
    st.header("Jogo sequencial — árvore finita")
    st.write(
        "Modela jogos de informação perfeita e resolve por indução retroativa. "
        "Empates são mantidos como múltiplas ações ótimas."
    )

    preset = st.selectbox(
        "Modelo inicial",
        ["Entrada e dissuasão", "Personalizado"],
        key="seq_preset",
    )

    if preset == "Entrada e dissuasão":
        players, initial_df = sequential_preset()
        source = ("entry",)
    else:
        n_players = int(
            st.number_input(
                "Quantidade de jogadores",
                2,
                5,
                2,
                key="seq_nplayers",
            )
        )
        names = st.text_input(
            "Nomes dos jogadores",
            value=", ".join(f"Jogador {i + 1}" for i in range(n_players)),
            key="seq_names",
        )
        players = unique_names(names, n_players)
        initial_df = blank_tree(players)
        source = ("custom", players)

    sig = signature(source)
    key = f"tree_df_{sig}"
    if key not in st.session_state:
        st.session_state[key] = initial_df

    payoff_cols = [_payoff_col(p) for p in players]
    column_config = {
        "terminal": st.column_config.CheckboxColumn("Terminal"),
        "player": st.column_config.SelectboxColumn(
            "Jogador no nó",
            options=[""] + players,
        ),
    }
    for p in players:
        column_config[_payoff_col(p)] = st.column_config.NumberColumn(
            f"Payoff — {p}", format="%.4f"
        )

    st.info(
        "Cada linha é um nó. O nó raiz tem parent_id vazio. Nos demais, "
        "action é a ação tomada no pai. Use payoffs apenas em nós terminais."
    )
    edited = st.data_editor(
        st.session_state[key],
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        column_config=column_config,
        key=f"tree_editor_{sig}",
    )
    st.session_state[key] = edited

    tree_sig = signature(edited.fillna("").to_dict(orient="records"))
    seq_result_key = f"seq_result_{sig}_{tree_sig}"

    if st.button(
        "Resolver por indução retroativa",
        type="primary",
        key=f"seq_analyze_{sig}",
    ):
        try:
            st.session_state[seq_result_key] = backward_induction(
                edited,
                players,
            )
        except Exception as exc:
            st.error(str(exc))

    result = st.session_state.get(seq_result_key)
    if result is None:
        return

    if result["truncated"]:
        st.warning("A lista de resultados foi truncada por haver muitos empates.")

    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("Árvore")
        draw_tree(result, players)
    with right:
        st.subheader("Ações ótimas em cada sub-jogo")
        st.dataframe(
            result["policy"],
            use_container_width=True,
            hide_index=True,
        )
        st.subheader("Resultados possíveis por indução retroativa")
        st.dataframe(
            result["outcomes"],
            use_container_width=True,
            hide_index=True,
        )


def repeated_stage_game() -> tuple[dict[str, list[str]], pd.DataFrame]:
    return normal_form_preset("Dilema dos Prisioneiros")


def render_repeated_game() -> None:
    st.header("Jogo repetido")
    st.write(
        "Use um jogo de estágio 2×2 para testar uma estratégia gatilho em "
        "horizonte infinito e para simular trajetórias finitas."
    )

    strategies, initial = repeated_stage_game()
    a1_text = st.text_input(
        "Ações do Jogador 1",
        "Cooperar, Desviar",
        key="rep_a1",
    )
    a2_text = st.text_input(
        "Ações do Jogador 2",
        "Cooperar, Desviar",
        key="rep_a2",
    )
    actions1 = clean_items(a1_text, "A", 2)[:2]
    actions2 = clean_items(a2_text, "B", 2)[:2]
    strategies = {"Jogador 1": actions1, "Jogador 2": actions2}
    sig = signature(strategies)
    key = f"rep_df_{sig}"

    if key not in st.session_state:
        df = build_profiles(strategies)
        # Carrega os payoffs clássicos se os nomes ainda forem os padrões.
        if actions1 == ["Cooperar", "Desviar"] and actions2 == ["Cooperar", "Desviar"]:
            _, df = repeated_stage_game()
        st.session_state[key] = df

    edited = st.data_editor(
        st.session_state[key],
        use_container_width=True,
        hide_index=True,
        disabled=["Jogador 1", "Jogador 2"],
        column_config={
            _payoff_col("Jogador 1"): st.column_config.NumberColumn(
                "Payoff — Jogador 1", format="%.4f"
            ),
            _payoff_col("Jogador 2"): st.column_config.NumberColumn(
                "Payoff — Jogador 2", format="%.4f"
            ),
        },
        key=f"rep_editor_{sig}",
    )
    st.session_state[key] = edited

    try:
        A, B = matrix_from_normal_form(edited, strategies)
    except Exception as exc:
        st.error(str(exc))
        return

    trigger_tab, path_tab = st.tabs(
        ["Horizonte infinito — gatilho", "Trajetória finita"]
    )

    with trigger_tab:
        c1, c2, c3 = st.columns(3)
        with c1:
            coop1 = st.selectbox(
                "Ação cooperativa — J1",
                actions1,
                key=f"coop1_{sig}",
            )
            punish1 = st.selectbox(
                "Ação de punição — J1",
                actions1,
                index=1,
                key=f"punish1_{sig}",
            )
        with c2:
            coop2 = st.selectbox(
                "Ação cooperativa — J2",
                actions2,
                key=f"coop2_{sig}",
            )
            punish2 = st.selectbox(
                "Ação de punição — J2",
                actions2,
                index=1,
                key=f"punish2_{sig}",
            )
        with c3:
            delta = st.slider(
                "Fator de desconto δ",
                min_value=0.0,
                max_value=0.99,
                value=0.75,
                step=0.01,
                key=f"delta_{sig}",
            )

        analysis = grim_trigger_analysis(
            A,
            B,
            actions1,
            actions2,
            (coop1, coop2),
            (punish1, punish2),
            delta,
        )
        st.dataframe(analysis, use_container_width=True, hide_index=True)

        if analysis["Sustentável no δ escolhido"].all():
            st.success("Nenhum jogador deseja realizar o melhor desvio unilateral.")
        else:
            st.warning("A cooperação não é sustentável para todos no δ escolhido.")

    with path_tab:
        periods = int(
            st.number_input(
                "Número de períodos",
                1,
                100,
                5,
                key=f"periods_{sig}",
            )
        )
        path_key = f"rep_path_{sig}_{periods}"
        if path_key not in st.session_state:
            st.session_state[path_key] = pd.DataFrame(
                {
                    "Período": range(1, periods + 1),
                    "Ação J1": [actions1[0]] * periods,
                    "Ação J2": [actions2[0]] * periods,
                }
            )

        path = st.data_editor(
            st.session_state[path_key],
            use_container_width=True,
            hide_index=True,
            num_rows="fixed",
            disabled=["Período"],
            column_config={
                "Ação J1": st.column_config.SelectboxColumn(
                    "Ação J1", options=actions1, required=True
                ),
                "Ação J2": st.column_config.SelectboxColumn(
                    "Ação J2", options=actions2, required=True
                ),
            },
            key=f"rep_path_editor_{sig}_{periods}",
        )
        st.session_state[path_key] = path
        delta_path = st.slider(
            "δ da trajetória",
            0.0,
            1.0,
            1.0,
            0.01,
            key=f"delta_path_{sig}",
        )
        try:
            result = finite_repeated_payoffs(
                path,
                A,
                B,
                actions1,
                actions2,
                delta_path,
            )
            m1, m2, m3 = st.columns(3)
            m1.metric(
                "Total descontado — J1",
                f"{result['discounted_total'][0]:.4f}",
            )
            m2.metric(
                "Total descontado — J2",
                f"{result['discounted_total'][1]:.4f}",
            )
            m3.metric(
                "Média simples",
                f"({result['simple_average'][0]:.4f}, "
                f"{result['simple_average'][1]:.4f})",
            )
            st.dataframe(
                result["path"],
                use_container_width=True,
                hide_index=True,
            )
        except Exception as exc:
            st.error(str(exc))


def build_bayesian_tables(
    p1: str,
    p2: str,
    types1: list[str],
    types2: list[str],
    actions1: list[str],
    actions2: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    type_profiles = list(product(types1, types2))
    prior = pd.DataFrame(
        [
            {
                f"tipo_{p1}": t1,
                f"tipo_{p2}": t2,
                "probabilidade": 1 / len(type_profiles),
            }
            for t1, t2 in type_profiles
        ]
    )
    payoff = pd.DataFrame(
        [
            {
                f"tipo_{p1}": t1,
                f"tipo_{p2}": t2,
                f"acao_{p1}": a1,
                f"acao_{p2}": a2,
                _payoff_col(p1): 0.0,
                _payoff_col(p2): 0.0,
            }
            for t1, t2, a1, a2 in product(
                types1, types2, actions1, actions2
            )
        ]
    )
    return prior, payoff


def render_bayesian_game() -> None:
    st.header("Jogo bayesiano — dois jogadores")
    st.write(
        "Cada estratégia pura é um plano contingente: uma ação para cada tipo. "
        "O algoritmo enumera equilíbrios Bayes–Nash puros."
    )

    names = st.text_input(
        "Nomes dos jogadores",
        "Jogador 1, Jogador 2",
        key="bayes_names",
    )
    p1, p2 = unique_names(names, 2)

    c1, c2 = st.columns(2)
    with c1:
        types1 = clean_items(
            st.text_input(
                f"Tipos de {p1}",
                "alto, baixo",
                key="bayes_t1",
            ),
            "t",
            1,
        )
        actions1 = clean_items(
            st.text_input(
                f"Ações de {p1}",
                "A, B",
                key="bayes_a1",
            ),
            "A",
            2,
        )
    with c2:
        types2 = clean_items(
            st.text_input(
                f"Tipos de {p2}",
                "alto, baixo",
                key="bayes_t2",
            ),
            "t",
            1,
        )
        actions2 = clean_items(
            st.text_input(
                f"Ações de {p2}",
                "A, B",
                key="bayes_a2",
            ),
            "A",
            2,
        )

    config = {
        "players": [p1, p2],
        "types": [types1, types2],
        "actions": [actions1, actions2],
    }
    sig = signature(config)
    prior_key = f"bayes_prior_{sig}"
    payoff_key = f"bayes_payoff_{sig}"
    if prior_key not in st.session_state:
        prior, payoff = build_bayesian_tables(
            p1, p2, types1, types2, actions1, actions2
        )
        st.session_state[prior_key] = prior
        st.session_state[payoff_key] = payoff

    strategy_count1 = len(actions1) ** len(types1)
    strategy_count2 = len(actions2) ** len(types2)
    st.caption(
        f"Estratégias contingentes: {strategy_count1:,} para {p1} e "
        f"{strategy_count2:,} para {p2}; "
        f"{strategy_count1 * strategy_count2:,} pares a verificar."
    )

    with st.expander("1. Probabilidade conjunta dos tipos", expanded=True):
        prior = st.data_editor(
            st.session_state[prior_key],
            use_container_width=True,
            hide_index=True,
            disabled=[f"tipo_{p1}", f"tipo_{p2}"],
            column_config={
                "probabilidade": st.column_config.NumberColumn(
                    "Probabilidade",
                    min_value=0.0,
                    max_value=1.0,
                    format="%.6f",
                )
            },
            key=f"bayes_prior_editor_{sig}",
        )
        st.session_state[prior_key] = prior
        st.caption(f"Soma atual: {prior['probabilidade'].sum():.6f}")

    with st.expander("2. Payoffs por tipos e ações", expanded=True):
        payoff = st.data_editor(
            st.session_state[payoff_key],
            use_container_width=True,
            hide_index=True,
            disabled=[
                f"tipo_{p1}", f"tipo_{p2}",
                f"acao_{p1}", f"acao_{p2}",
            ],
            column_config={
                _payoff_col(p1): st.column_config.NumberColumn(
                    f"Payoff — {p1}", format="%.4f"
                ),
                _payoff_col(p2): st.column_config.NumberColumn(
                    f"Payoff — {p2}", format="%.4f"
                ),
            },
            key=f"bayes_payoff_editor_{sig}",
        )
        st.session_state[payoff_key] = payoff

    bayes_data_sig = signature(
        {
            "prior": prior.fillna("").to_dict(orient="records"),
            "payoffs": payoff.fillna("").to_dict(orient="records"),
        }
    )
    bayes_result_key = f"bayes_result_{sig}_{bayes_data_sig}"

    if st.button(
        "Calcular equilíbrios Bayes–Nash puros",
        type="primary",
        key=f"bayes_analyze_{sig}",
    ):
        try:
            result = analyze_bayesian_pure(
                prior,
                payoff,
                (p1, p2),
                (types1, types2),
                (actions1, actions2),
            )
            st.session_state[bayes_result_key] = result
        except Exception as exc:
            st.error(str(exc))

    result = st.session_state.get(bayes_result_key)
    if result is not None:
        eq = result["equilibria"]
        if eq.empty:
            st.warning("Nenhum equilíbrio Bayes–Nash puro foi encontrado.")
        else:
            st.success(f"{len(eq)} equilíbrio(s) Bayes–Nash puro(s).")
            st.dataframe(eq, use_container_width=True, hide_index=True)


game_type = st.sidebar.radio(
    "Tipo de jogo",
    [
        "Estático",
        "Sequencial",
        "Repetido",
        "Bayesiano",
    ],
)
st.sidebar.markdown("---")
st.sidebar.caption(
    "Escopo: jogos finitos; árvores sequenciais com informação perfeita; "
    "equilíbrios mistos apenas para dois jogadores."
)

if game_type == "Estático":
    render_static_game()
elif game_type == "Sequencial":
    render_sequential_game()
elif game_type == "Repetido":
    render_repeated_game()
else:
    render_bayesian_game()
