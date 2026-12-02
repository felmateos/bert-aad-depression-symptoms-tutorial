"""Encoder + cabeça multi-label e a perda mascarada.

Pooling no [CLS] e uma cabeça linear com uma saída sigmoide por sintoma. A
perda é BCE só nas posições em que a máscara é 1. Com `rotulos_ausentes:
mascara` (até 2026-11-12), sintoma não anotado fica fora da perda e das
métricas; com `negativo` (desde 2026-11-12), a máscara é de uns e ele conta
como negativo, como no artigo do BDI-Sen.

Encoder e cabeça ficam separados (`representar` e `classificar`) porque o AAD
treina um encoder novo e reaproveita a cabeça congelada.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer


class ClassificadorSintomas(nn.Module):
    def __init__(self, hf_id: str, n_sintomas: int, dropout: float = 0.1):
        super().__init__()
        self.hf_id = hf_id
        self.encoder = AutoModel.from_pretrained(hf_id)
        self.dropout = nn.Dropout(dropout)
        self.cabeca = nn.Linear(self.encoder.config.hidden_size, n_sintomas)

    def representar(self, input_ids, attention_mask):
        """Vetor do [CLS]: é o que o discriminador do AAD vê."""
        saida = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return saida.last_hidden_state[:, 0]

    def classificar(self, h):
        return self.cabeca(self.dropout(h))

    def forward(self, input_ids, attention_mask):
        return self.classificar(self.representar(input_ids, attention_mask))


def perda_mascarada(logits, y, m, pos_weight=None):
    """BCE média só sobre as posições anotadas (m = 1). `pos_weight` por sintoma, opcional."""
    perda = nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none", pos_weight=pos_weight)
    return (perda * m).sum() / m.sum().clamp(min=1)


ROTULOS_AUSENTES = ("mascara", "negativo")


def tensores(df: pd.DataFrame, sintomas: list[str], rotulos_ausentes: str = "mascara"):
    """Rótulos e máscara. Com `negativo`, máscara de uns: o `y` de sintoma não anotado já é 0."""
    if rotulos_ausentes not in ROTULOS_AUSENTES:
        raise ValueError(f"rotulos_ausentes deve ser um de {ROTULOS_AUSENTES}, não {rotulos_ausentes!r}")
    y = torch.tensor(df[[f"y_{s}" for s in sintomas]].values, dtype=torch.float32)
    m = torch.tensor(df[[f"m_{s}" for s in sintomas]].values, dtype=torch.float32)
    return y, m if rotulos_ausentes == "mascara" else torch.ones_like(m)


def tokenizar(tokenizer, textos: list[str], max_tokens: int):
    return tokenizer(textos, padding=True, truncation=True, max_length=max_tokens, return_tensors="pt")


@torch.no_grad()
def inferir(modelo: ClassificadorSintomas, tokenizer, textos: list[str], max_tokens: int,
            limiares: dict | None = None, cls: bool = False, batch: int = 128,
            dispositivo: str = "cuda") -> dict[str, np.ndarray]:
    """Saídas por texto, numa passada só.

    - `logits`: ativação da cabeça antes da sigmoide, (n_textos, n_sintomas).
    - `probs`: sigmoide dos logits.
    - `rotulos`: `probs >= limiar` por sintoma, se `limiares` ({sintoma: limiar},
      na ordem das colunas, como no `metricas.json`) for dado.
    - `cls`: vetor [CLS] do encoder, (n_textos, hidden), se `cls=True`; é o que
      o discriminador do AAD vê.
    """
    modelo.eval()
    logits, vetores = [], []
    for i in range(0, len(textos), batch):
        lote = tokenizar(tokenizer, textos[i:i + batch], max_tokens).to(dispositivo)
        with torch.autocast(dispositivo, dtype=torch.bfloat16, enabled=dispositivo == "cuda"):
            h = modelo.representar(lote["input_ids"], lote["attention_mask"])
            z = modelo.classificar(h)
        logits.append(z.float().cpu().numpy())
        if cls:
            vetores.append(h.float().cpu().numpy())
    saida = {"logits": np.concatenate(logits)}
    saida["probs"] = 1 / (1 + np.exp(-saida["logits"]))
    if limiares is not None:
        saida["rotulos"] = (saida["probs"] >= np.array(list(limiares.values()))).astype(int)
    if cls:
        saida["cls"] = np.concatenate(vetores)
    return saida


def prever(modelo: ClassificadorSintomas, tokenizer, textos: list[str], max_tokens: int,
           batch: int = 128, dispositivo: str = "cuda") -> np.ndarray:
    """Probabilidade por texto e sintoma, shape (n_textos, n_sintomas)."""
    return inferir(modelo, tokenizer, textos, max_tokens, batch=batch, dispositivo=dispositivo)["probs"]


def carregar_tokenizer(hf_id: str):
    return AutoTokenizer.from_pretrained(hf_id)


def carregar_classificador(pasta, dispositivo: str = "cpu") -> tuple[ClassificadorSintomas, object, dict]:
    """Classificador treinado de uma pasta de execução (`03_treino_origem/<encoder>_s<semente>/`).

    A arquitetura e o tokenizer vêm do id do Hugging Face gravado no
    `metricas.json` (do cache em `HF_HOME` depois da primeira vez); todos os
    pesos, encoder e cabeça, vêm do `modelo.pt` da pasta. Devolve o modelo em
    modo de avaliação, o tokenizer e o `metricas.json` (limiares, épocas, config).
    """
    import json
    from pathlib import Path

    pasta = Path(pasta)
    info = json.loads((pasta / "metricas.json").read_text())
    pesos = torch.load(pasta / "modelo.pt", map_location="cpu")
    modelo = ClassificadorSintomas(info["hf_id"], pesos["cabeca.weight"].shape[0], info["config"]["dropout"])
    modelo.load_state_dict(pesos)  # estrito: falha se faltar ou sobrar algum peso
    return modelo.to(dispositivo).eval(), carregar_tokenizer(info["hf_id"]), info
