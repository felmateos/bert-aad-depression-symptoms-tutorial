"""Etapa 02_alvo: k posts por usuário do SetembroBR, por seleção.

A partir da raiz do repositório (não precisa de GPU; precisa dos corpora
`SetembroBR` e `SetembroBR - Relevancia` em `data/corpora/`):

    python "src/alvo.py"

Grava `02_alvo/<train|test>_<gpt|recentes|aleatorios>.csv` e `resumo.json`.
Parâmetros em `experimento.yaml` › `alvo`.
"""

import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]  # raiz do repositório
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import dados  # noqa: E402
from estudo import Estudo  # noqa: E402

if __name__ == "__main__":
    dados.gerar_alvo(Estudo.carregar("EX01"))
