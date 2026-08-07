# Laboratório Interativo de Teoria dos Jogos

Aplicação em Python/Streamlit para modelar e resolver jogos finitos.

## Módulos

1. **Jogos estáticos em forma normal**
   - 2 a 6 jogadores;
   - quantidade variável de estratégias;
   - melhores respostas;
   - estratégias estritamente e fracamente dominantes;
   - equilíbrios de Nash em estratégias puras;
   - equilíbrios mistos para dois jogadores via Nashpy;
   - presets: Dilema dos Prisioneiros, Hawk–Dove, Batalha dos Sexos,
     Matching Pennies e jogo da maioria com três jogadores;
   - importação e exportação em JSON.

2. **Jogos sequenciais**
   - árvore finita de informação perfeita;
   - quantidade variável de jogadores e nós;
   - resolução por indução retroativa;
   - manutenção de múltiplas ações ótimas em caso de empate;
   - visualização da árvore e dos resultados possíveis.

3. **Jogos repetidos**
   - jogo de estágio 2×2;
   - teste de sustentabilidade de cooperação com estratégia gatilho;
   - cálculo da restrição sobre o fator de desconto;
   - simulação de trajetória finita com payoffs descontados.

4. **Jogos bayesianos**
   - dois jogadores;
   - tipos e ações configuráveis;
   - distribuição conjunta dos tipos;
   - estratégias puras contingentes ao tipo;
   - enumeração de equilíbrios Bayes–Nash puros.

## Instalação no Windows

Abra o PowerShell ou o terminal na pasta do projeto:

```powershell
py -m venv .venv
.venv\Scripts\activate
py -m pip install --upgrade pip
py -m pip install -r requirements.txt
py -m streamlit run app.py
```

O navegador deverá abrir automaticamente. Caso isso não ocorra, acesse o endereço
local mostrado no terminal, normalmente `http://localhost:8501`.

## Instalação no macOS ou Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Estrutura

- `app.py`: interface Streamlit.
- `game_core.py`: algoritmos de teoria dos jogos.
- `requirements.txt`: dependências.

## Limitações metodológicas

- O módulo estático enumera todos os perfis, portanto jogos muito grandes sofrem
  explosão combinatória.
- Nashpy resolve equilíbrios mistos de jogos com dois jogadores; o app usa
  enumeração de suportes.
- O módulo sequencial pressupõe informação perfeita e árvore acíclica.
- O módulo repetido implementa um teste de desvio unilateral sob punição gatilho,
  não uma solução geral para todos os equilíbrios perfeitos em subjogos.
- O módulo bayesiano enumera estratégias puras contingentes; o número de
  estratégias cresce exponencialmente com tipos e ações.
