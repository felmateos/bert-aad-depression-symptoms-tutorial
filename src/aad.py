"""Etapa 04_adaptacao: condição C2 (Ryu e Lee), fiel ao artigo; e o teste de sanidade (90_sanity).

E_s e C congelados; E_t inicializado com E_s. D vê E_s(x_s) contra E_t(x_t)
no [CLS]. E_t minimiza L_gen(X_t) + L_KD(X_s): a KD compara C(E_t(x_s)) com
C(E_s(x_s)) na temperatura T, com fator T². A acurácia de D é `logit > 0`
(= `pred > 0.5`), logada por época.

O mesmo `adaptar` roda as duas tarefas, só muda a KD:
- sintomas (C2): sigmoide por sintoma, KL sobre [p, 1 - p] (máscara em aad.yaml › destilacao.mascara);
- reviews (sanidade): softmax binária, como no artigo.

A partir da raiz do repositório:

    S=src/aad.py
    python "$S" sanity                          # 3 pares do sanity.yaml x 3 sementes
    python "$S" sanity --par kitchen-airline --semente 0
    python "$S" c2                              # AAD a partir da C1 de cada semente
    python "$S" c2 --semente 0 --sem-kd         # ablação: ADDA puro
    python "$S" c2 --simetrico                  # plano B: D vê E_t nos dois domínios
    python "$S" c2 --rel                        # C2-rel: pool estratificado pela relevância (corte do yaml)
    python "$S" c2 --rel 8                      # sensibilidade: outro corte
    python "$S" grade                           # C2-aj: busca sem rótulos (aad.yaml › ajuste), só métricas
    python "$S" escolher-grade                  # aplica a regra e grava estado/aad_ajustada.yaml
    python "$S" c2 --ajustada                   # C2-aj com a configuração escolhida -> <encoder>-ajustada_s*

Saídas:
- `90_sanity/<origem>-<alvo>[-<versao>][-simetrico]_s<semente>/resultado.json` (sem pesos).
- `04_adaptacao/<encoder>[-sem_mascara][-<versao>][-sem_kd][-simetrico][-rel<nota>]_s<semente>/` (`-sem_mascara`
  quando a C1 é a de `rotulos_ausentes: negativo`; `versao` do aad.yaml): `modelo.pt` e
  `metricas.json` no formato da C1 (limiares da C1), lidos por
  `modelo.carregar_classificador` e `anotacao.py --condicao c2`.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

RAIZ = Path(__file__).resolve().parents[1]  # raiz do repositório
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Antes de importar transformers: o HF_HOME é lido na importação.
import os  # noqa: E402

from dotenv import load_dotenv  # noqa: E402

load_dotenv(RAIZ / ".env")
os.environ.setdefault("HF_HOME", str(RAIZ / "models"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

import treino_origem  # noqa: E402
from modelo import (ClassificadorSintomas, carregar_classificador, carregar_tokenizer, inferir,  # noqa: E402
                    tensores, tokenizar)
from estudo import Estudo, compartilhado  # noqa: E402
from treino_origem import commit_atual, fixar_semente  # noqa: E402


# --- método -------------------------------------------------------------------

class Discriminador(nn.Module):
    """MLP sobre o [CLS] (aad.yaml › discriminador.camadas). Devolve o logit, sem a sigmoide
    final: ela entra na perda (BCEWithLogits, que funciona sob autocast)."""

    def __init__(self, camadas: list[int]):
        super().__init__()
        blocos = []
        for entrada, saida in zip(camadas[:-2], camadas[1:-1]):
            blocos += [nn.Linear(entrada, saida), nn.LeakyReLU()]
        self.rede = nn.Sequential(*blocos, nn.Linear(camadas[-2], camadas[-1]))

    def forward(self, h):
        return self.rede(h)


def kd_sigmoide(z_alun, z_prof, T: float, m) -> torch.Tensor:
    """KL(professor ‖ aluno) por sintoma sobre [p, 1 - p], média nas posições anotadas, x T².

    BCE com alvo suave menos a entropia do professor (constante, sem gradiente):
    zero quando aluno = professor, como o KLDivLoss do artigo.
    """
    q = torch.sigmoid(z_prof / T)
    kl = (F.binary_cross_entropy_with_logits(z_alun / T, q, reduction="none")
          - F.binary_cross_entropy_with_logits(z_prof / T, q, reduction="none"))
    return (kl * m).sum() / m.sum().clamp(min=1) * T**2


def kd_softmax(z_alun, z_prof, T: float, m=None) -> torch.Tensor:
    """KL(professor ‖ aluno) sobre a softmax das classes, média no lote, x T² (artigo)."""
    return F.kl_div(F.log_softmax(z_alun / T, dim=-1), F.softmax(z_prof / T, dim=-1),
                    reduction="batchmean") * T**2


def adaptar(origem: ClassificadorSintomas, tokenizer, textos_src: list[str],
            amostrar_alvo: Callable[[np.random.Generator], list[str]], cfg: dict, semente: int,
            dispositivo: str, max_tokens: int, kd: Callable = kd_sigmoide, M_src: torch.Tensor | None = None,
            com_kd: bool = True, simetrico: bool = False, avaliar: Callable | None = None,
            rotulo: str = "") -> tuple[ClassificadorSintomas, list[dict]]:
    """AAD a partir de um classificador de origem já treinado. Devolve (alvo em eval, histórico).

    - origem: E_s + C, congelado e em eval.
    - alvo: cópia da origem; só alvo.encoder (E_t) treina, alvo.cabeca segue congelada (= C).
      Dropout só dentro do encoder; o dropout antes da cabeça fica em eval.
    - amostrar_alvo(rng): um texto do alvo por texto de origem, alinhado por índice; é
      sorteado de novo a cada época e embaralhado com a mesma permutação da origem.
    - simetrico: plano B do teste de sanidade (código público), D vê E_t(x_s) contra E_t(x_t).
    - avaliar(alvo) -> dict: métricas logadas na época 0 (= origem) e ao fim de cada época.
    """
    fixar_semente(semente)
    rng = np.random.default_rng(semente)
    t, T = cfg["treino"], cfg["destilacao"]["temperatura"]
    meio = t["batch"] // 2                                   # metade origem, metade alvo
    bf16 = dict(device_type=dispositivo, dtype=torch.bfloat16, enabled=dispositivo == "cuda")
    M_src = M_src if M_src is not None else torch.ones(len(textos_src), 1)

    origem.eval()
    for p in origem.parameters():
        p.requires_grad_(False)
    alvo = copy.deepcopy(origem)
    for p in alvo.encoder.parameters():
        p.requires_grad_(True)

    camadas = [origem.encoder.config.hidden_size, *cfg["discriminador"]["camadas"][1:]]   # 768 no BERT-base
    D = Discriminador(camadas).to(dispositivo).train()
    opt_D = torch.optim.Adam(D.parameters(), lr=cfg["discriminador"]["lr"])
    opt_G = torch.optim.Adam(alvo.encoder.parameters(), lr=cfg["encoder_alvo"]["lr"])

    historico = [{"epoca": 0, **(avaliar(alvo) if avaliar else {})}]
    print(f"  {rotulo} época 0: " + ", ".join(f"{k} {v:.3f}" for k, v in historico[0].items() if k != "epoca"))
    for epoca in range(1, t["epocas"] + 1):
        inicio = time.perf_counter()
        alvo.encoder.train()                                 # avaliar/inferir põem tudo em eval
        textos_tgt = amostrar_alvo(rng)
        ordem = rng.permutation(len(textos_src))
        log = []
        for i in range(0, len(ordem), meio):
            idx = ordem[i:i + meio]
            lote_s = tokenizar(tokenizer, [textos_src[j] for j in idx], max_tokens).to(dispositivo)
            lote_t = tokenizar(tokenizer, [textos_tgt[j] for j in idx], max_tokens).to(dispositivo)
            m = M_src[idx].to(dispositivo)

            # 1) discriminador sobre features destacadas: origem = 1, alvo = 0
            with torch.autocast(**bf16):
                with torch.no_grad():
                    h_s = origem.representar(lote_s["input_ids"], lote_s["attention_mask"])
                    z_prof = origem.classificar(h_s)
                h_t = alvo.representar(lote_t["input_ids"], lote_t["attention_mask"])
                h_ts = (alvo.representar(lote_s["input_ids"], lote_s["attention_mask"])
                        if com_kd or simetrico else None)    # E_t(x_s): KD e/ou lado de origem do plano B
                logit_D = D(torch.cat([h_ts.detach() if simetrico else h_s, h_t.detach()]))
            rot = torch.cat([torch.ones(len(idx), 1), torch.zeros(len(idx), 1)]).to(dispositivo)
            perda_D = F.binary_cross_entropy_with_logits(logit_D.float(), rot)
            opt_D.zero_grad()
            perda_D.backward()
            if cfg["discriminador"].get("clip_grad_valor"):       # artigo, 4.3.1
                torch.nn.utils.clip_grad_value_(D.parameters(), cfg["discriminador"]["clip_grad_valor"])
            opt_D.step()
            if t.get("weight_clipping"):
                for p in D.parameters():
                    p.data.clamp_(-t["weight_clipping"], t["weight_clipping"])

            # 2) encoder do alvo: enganar D com E_t(x_t) (rotulado como origem) + KD em E_t(x_s)
            with torch.autocast(**bf16):
                gen = F.binary_cross_entropy_with_logits(D(h_t).float(), torch.ones(len(idx), 1, device=dispositivo))
                z_alun = alvo.classificar(h_ts).float() if com_kd else None
            perda_kd = kd(z_alun, z_prof.float(), T, m) if com_kd else torch.zeros((), device=dispositivo)
            opt_G.zero_grad()
            (gen + perda_kd).backward()
            torch.nn.utils.clip_grad_norm_(alvo.encoder.parameters(), t["max_grad_norm"])
            opt_G.step()

            log.append({"perda_D": perda_D.item(), "gen": gen.item(), "kd": perda_kd.item(),
                        "acc_D": ((logit_D > 0).float() == rot).float().mean().item()})

        historico.append({"epoca": epoca, **pd.DataFrame(log).mean().to_dict(),
                          "segundos": round(time.perf_counter() - inicio, 1),
                          **(avaliar(alvo) if avaliar else {})})
        print(f"  {rotulo} época {epoca}: "
              + ", ".join(f"{k} {v:.3f}" for k, v in historico[-1].items() if k != "epoca"))
    return alvo.eval(), historico


# --- C2: sintomas -------------------------------------------------------------

def ler_origem(estudo, sintomas: list[str]) -> pd.DataFrame:
    """Exatamente o treino da C1: 01_traducao; com `rotulos_ausentes: mascara`, só sentenças com
    algum sintoma anotado.

    Lido direto, sem `treino_origem.ler_split`: a C1 treinou na 01_traducao anterior à
    D7 (1.857 sentenças, desvio de 2026-11-08), e a trava do `ler_split` recusa essa
    tradução onde a 00_origem já é a pós-D7.
    """
    df = pd.read_csv(estudo.dados(estudo.config("encoders")["treino"]["entrada"]) / "train.csv")
    if treino_origem.rotulos_ausentes(estudo) != "mascara":
        return df
    return df[df[[f"m_{s}" for s in sintomas]].sum(axis=1) > 0].reset_index(drop=True)


def n_palavras(textos) -> np.ndarray:
    return np.array([len(str(x).split()) for x in textos])


def amostrador_pareado(palavras_src: np.ndarray, pool: list[str] | dict[str, list[str]], teto: int = 40,
                       grupos: np.ndarray | None = None):
    """amostrar_alvo para o `adaptar`: um post do pool por sentença de origem, com o mesmo
    nº de palavras (cortado em `teto`); faixa sem posts usa a faixa mais próxima que tenha.

    Com `pool` = {grupo: posts} e `grupos` (o grupo de cada sentença de origem), cada
    sentença sorteia só do pool do seu grupo (C2-rel: `bdi` e `control`)."""
    if isinstance(pool, dict):
        faltam = set(np.unique(grupos)) - set(pool)
        if faltam:
            raise ValueError(f"Grupos da origem sem pool: {sorted(faltam)}")
        partes = [(np.flatnonzero(grupos == g), amostrador_pareado(palavras_src[grupos == g], p, teto))
                  for g, p in pool.items() if (grupos == g).any()]

        def amostrar_grupos(rng: np.random.Generator) -> list[str]:
            textos = [""] * len(palavras_src)
            for quem, amostrar_g in partes:
                for i, texto in zip(quem, amostrar_g(rng)):
                    textos[i] = texto
            return textos

        return amostrar_grupos

    fs, fp = np.minimum(palavras_src, teto), np.minimum(n_palavras(pool), teto)
    por_faixa = {f: np.flatnonzero(fp == f) for f in np.unique(fp)}
    faixas_pool = np.array(sorted(por_faixa))
    candidatos = {f: por_faixa[faixas_pool[np.abs(faixas_pool - f).argmin()]] for f in np.unique(fs)}

    def amostrar(rng: np.random.Generator) -> list[str]:
        pares = np.empty(len(fs), dtype=int)
        for f, cand in candidatos.items():
            quem = np.flatnonzero(fs == f)
            pares[quem] = rng.choice(cand, size=len(quem), replace=len(cand) < len(quem))
        return [pool[j] for j in pares]

    return amostrar


def sufixo(com_kd: bool, simetrico: bool, rel_min: int | None = None, versao: str | None = None) -> str:
    return ((f"-{versao}" if versao else "") + ("" if com_kd else "-sem_kd") + ("-simetrico" if simetrico else "")
            + (f"-rel{rel_min}" if rel_min is not None else ""))


def ler_pool(estudo, rel_min: int | None = None) -> list[str] | dict[str, list[str]]:
    """Pool não rotulado do AAD: seleção `pool_aad` dos usuários de treino (`02_alvo`).

    Com `rel_min` (C2-rel), separa o pool pela nota de relevância: `bdi` = nota >=
    rel_min, `control` = nota < rel_min. Nenhuma região do alvo fica de fora; muda
    só a proporção sorteada, que passa a ser a da origem (69% bdi, 31% controle).
    """
    cfg_alvo = estudo.config("experimento")["alvo"]
    df = (pd.read_csv(estudo.dados("02_alvo") / f"train_{cfg_alvo['pool_aad']}.csv", usecols=["Text", "relevancia"])
          .dropna(subset=["Text"]))
    if rel_min is None:
        return df["Text"].astype(str).tolist()
    relevante = df["relevancia"] >= rel_min
    return {"bdi": df.loc[relevante, "Text"].astype(str).tolist(),
            "control": df.loc[~relevante, "Text"].astype(str).tolist()}


def rodar_c2(estudo, semente: int, pool: list[str] | dict[str, list[str]], dispositivo: str, com_kd: bool = True,
             simetrico: bool = False, rel_min: int | None = None, cfg: dict | None = None,
             subpasta: str = "", salvar_modelo: bool = True) -> dict:
    """AAD a partir da C1 da semente. `cfg` substitui o aad.yaml (grade e C2-aj); `subpasta`
    agrupa execuções dentro de 04_adaptacao; sem `salvar_modelo`, grava só o metricas.json."""
    sintomas = estudo.config("experimento")["sintomas"]
    cfg = cfg or estudo.config("aad")
    max_tokens = estudo.config("encoders")["treino"]["max_tokens"]
    encoder = estudo.ler_estado("selecao_encoder")["encoder"]
    variante = estudo.ler_estado("selecao_variante").get("variante", "base")
    pasta_c1 = treino_origem.pasta_execucao(estudo, encoder, semente, variante)
    origem, tokenizer, info = carregar_classificador(pasta_c1, dispositivo)

    src = ler_origem(estudo, sintomas)
    _, M = tensores(src, sintomas)
    if cfg["destilacao"].get("mascara", "origem") == "nenhuma":
        M = torch.ones_like(M)                               # artigo: KD sobre todas as saídas do professor
    validacao = pd.read_csv(estudo.dados("01_traducao") / "val.csv")
    Yv, Mv = (a.numpy() for a in tensores(validacao, sintomas, treino_origem.rotulos_ausentes(estudo)))

    def avaliar(modelo) -> dict:
        """E + C na validação da origem, limiares da C1: detector de colapso (sem KD, cai)."""
        probs = inferir(modelo, tokenizer, validacao["sentence"].tolist(), max_tokens, dispositivo=dispositivo)["probs"]
        m = treino_origem.metricas(probs, Yv, Mv, sintomas, info["limiares"], treino_origem.mascara_bdi(validacao))
        return {f"val_{k}": m[k] for k in ["f1_macro", "auc_macro", "auprc_macro", "auc_bdi_macro"]}

    inicio = time.perf_counter()
    nome = f"{encoder}{treino_origem.sufixo_c1(estudo)}{sufixo(com_kd, simetrico, rel_min, cfg.get('versao'))}_s{semente}"
    amostrar = amostrador_pareado(n_palavras(src["sentence"]), pool, grupos=src["tipo"].to_numpy())
    alvo, historico = adaptar(origem, tokenizer, src["sentence"].tolist(), amostrar, cfg, semente, dispositivo,
                              max_tokens, kd=kd_sigmoide, M_src=M, com_kd=com_kd, simetrico=simetrico,
                              avaliar=avaliar, rotulo=nome)

    pasta = estudo.dados("04_adaptacao") / subpasta / nome
    pasta.mkdir(parents=True, exist_ok=True)
    if salvar_modelo:
        torch.save(alvo.state_dict(), pasta / "modelo.pt")
    resultado = {
        "encoder": encoder, "variante_c1": variante, "hf_id": info["hf_id"], "semente": semente,
        "c1": str(estudo.relativo(pasta_c1)), "limiares": info["limiares"],   # limiares da C1, sem reajuste
        "rotulos_ausentes": treino_origem.rotulos_ausentes(estudo), "versao": cfg.get("versao"), "com_kd": com_kd, "simetrico": simetrico, "pool_relevancia_min": rel_min, "origem_n": len(src),
        "origem_tipos": src["tipo"].value_counts().to_dict(),
        "pool_n": {g: len(p) for g, p in pool.items()} if isinstance(pool, dict) else len(pool),
        "segundos": round(time.perf_counter() - inicio, 1), "historico": historico,
        "config": {"dropout": info["config"]["dropout"], "max_tokens": max_tokens, "aad": cfg},
        "commit": commit_atual(), "gravado_em": datetime.now().isoformat(timespec="seconds"),
    }
    (pasta / "metricas.json").write_text(json.dumps(resultado, indent=2, ensure_ascii=False))
    print(f"  {nome}: {resultado['segundos']:.0f} s -> {estudo.relativo(pasta)}")
    return resultado


# --- C2-aj: busca sem rótulos do alvo ---------------------------------------------

def cfg_grade(cfg: dict, clip: float, lr_d: float, epocas: int, versao: str) -> dict:
    c = copy.deepcopy(cfg)
    c["treino"]["weight_clipping"], c["discriminador"]["lr"] = clip, lr_d
    c["treino"]["epocas"], c["versao"] = epocas, versao
    return c


def nome_grade(clip: float, lr_d: float) -> str:
    return f"rp{clip:g}-lrd{lr_d:g}"


def pasta_grade(estudo) -> str:
    """Uma grade por C1: `grade` (C1 mascarada) ou `grade-sem_mascara`."""
    return f"grade{treino_origem.sufixo_c1(estudo)}"


def estado_ajustada(estudo) -> str:
    return f"aad_ajustada{treino_origem.sufixo_c1(estudo)}"


def rodar_grade(estudo, sementes: list[int], pool, dispositivo: str) -> None:
    """Cada (recorte, lr de D, semente) roda até a maior época da grade; só o metricas.json."""
    cfg = estudo.config("aad")
    g = cfg["ajuste"]["grade"]
    for clip in g["weight_clipping"]:
        for lr_d in g["lr_discriminador"]:
            c = cfg_grade(cfg, clip, lr_d, max(g["epocas"]), nome_grade(clip, lr_d))
            for semente in sementes:
                rodar_c2(estudo, semente, pool, dispositivo, cfg=c, subpasta=pasta_grade(estudo),
                         salvar_modelo=False)


def tabela_grade(estudo) -> pd.DataFrame:
    """Por (recorte, lr de D, época): médias das sementes e se passa na regra do aad.yaml."""
    cfg = estudo.config("aad")["ajuste"]
    linhas = []
    for f in sorted((estudo.dados("04_adaptacao") / pasta_grade(estudo)).glob("*/metricas.json")):
        m = json.loads(f.read_text())
        h, a = m["historico"], m["config"]["aad"]
        for e in cfg["grade"]["epocas"]:
            if e < len(h):
                linhas.append({"weight_clipping": a["treino"]["weight_clipping"], "lr_discriminador": a["discriminador"]["lr"],
                               "epocas": e, "semente": m["semente"], "acc_D": h[e]["acc_D"],
                               "queda_auprc": h[0]["val_auprc_macro"] - h[e]["val_auprc_macro"],
                               "auprc": h[e]["val_auprc_macro"], "auc": h[e]["val_auc_macro"]})
    if not linhas:
        raise SystemExit(f"Nada em 04_adaptacao/{pasta_grade(estudo)}/: rode `aad.py grade` antes.")
    df = pd.DataFrame(linhas)
    t = (df.groupby(["weight_clipping", "lr_discriminador", "epocas"])
         .agg(sementes=("semente", "count"), acc_D=("acc_D", "mean"), acc_D_dp=("acc_D", "std"),
              queda_auprc=("queda_auprc", "mean"), auprc=("auprc", "mean"), auprc_dp=("auprc", "std"),
              auc=("auc", "mean"))
         .reset_index())
    r = cfg["regra"]
    t["passa"] = (t["queda_auprc"] <= r["queda_auprc_max"]) & (t["acc_D"] >= r["acc_D_min"])
    return t


def mostrar_grade(t: pd.DataFrame) -> str:
    return t.round(4).assign(lr_discriminador=t["lr_discriminador"].map("{:g}".format)).to_string(index=False)


def escolher_grade(estudo) -> dict:
    """Aplica a regra fixada no aad.yaml e grava estado/aad_ajustada[-sem_mascara].yaml (não sobrescreve)."""
    from avaliacao import registrar
    t = tabela_grade(estudo)
    print(mostrar_grade(t))
    candidatas = t[t["passa"]]
    if candidatas.empty:
        raise SystemExit("Nenhuma combinação passa na regra; nada gravado (registre no Registro de Decisões).")
    r = estudo.config("aad")["ajuste"]["regra"]
    perto = candidatas[candidatas["acc_D"] <= candidatas["acc_D"].min() + r["empate"]]
    escolhida = perto.sort_values(["auprc_dp", "acc_D"]).iloc[0]
    dados = {"weight_clipping": float(escolhida["weight_clipping"]),
             "lr_discriminador": float(escolhida["lr_discriminador"]), "epocas": int(escolhida["epocas"]),
             "medias": {k: round(float(escolhida[k]), 4) for k in ["acc_D", "queda_auprc", "auprc", "auprc_dp", "auc"]},
             "candidatas": int(len(candidatas)), "combinacoes": int(len(t))}
    registrar(estudo, estado_ajustada(estudo), dados)
    print(f"Escolhida: {dados}")
    return dados


# --- teste de sanidade: reviews -------------------------------------------------

REVIEW_TEXT = re.compile(r"<review_text>(.*?)</review_text>", re.S)


def ler_reviews(dominio: str) -> tuple[list[str], np.ndarray]:
    """Textos e rótulos (0 = negativo, 1 = positivo) de um domínio do corpus do Ryu e Lee.

    Amazon (books, dvd, electronics, kitchen): `negative.review`/`positive.review`, pseudo-XML,
    só o `<review_text>`. airline, blog, imdb: CSV em latin-1 com `reviews` e `labels`.
    """
    pasta = compartilhado("corpora", "bert-AAD", dominio)
    if (pasta / f"{dominio}.csv").exists():
        df = pd.read_csv(pasta / f"{dominio}.csv", encoding="latin-1")
        return df["reviews"].astype(str).tolist(), df["labels"].to_numpy()
    textos, rotulos = [], []
    for rotulo, arquivo in enumerate(["negative.review", "positive.review"]):
        achados = REVIEW_TEXT.findall((pasta / arquivo).read_text(encoding="utf-8", errors="replace"))
        textos += [" ".join(t.split()) for t in achados]
        rotulos += [rotulo] * len(achados)
    return textos, np.array(rotulos)


def acuracia(modelo, tokenizer, textos, y, max_tokens, dispositivo) -> float:
    logits = inferir(modelo, tokenizer, textos, max_tokens, dispositivo=dispositivo)["logits"]
    return float((logits.argmax(1) == y).mean())


def pretreinar(hf_id: str, textos: list[str], y: np.ndarray, p: dict, semente: int,
               dispositivo: str) -> tuple[ClassificadorSintomas, object]:
    """Classificador de origem das reviews: encoder + cabeça de 2 classes, entropia cruzada, Adam sem agenda."""
    fixar_semente(semente)
    tokenizer = carregar_tokenizer(hf_id)
    modelo = ClassificadorSintomas(hf_id, 2, p["dropout"]).to(dispositivo)
    otimizador = torch.optim.Adam(modelo.parameters(), lr=p["lr"])
    gerador = torch.Generator().manual_seed(semente)
    y = torch.tensor(y)
    for epoca in range(p["epocas"]):
        modelo.train()
        ordem = torch.randperm(len(textos), generator=gerador).tolist()
        perdas = []
        for i in range(0, len(ordem), p["batch"]):
            idx = ordem[i:i + p["batch"]]
            lote = tokenizar(tokenizer, [textos[j] for j in idx], p["max_tokens"]).to(dispositivo)
            with torch.autocast(dispositivo, dtype=torch.bfloat16, enabled=dispositivo == "cuda"):
                logits = modelo(lote["input_ids"], lote["attention_mask"])
            perda = F.cross_entropy(logits.float(), y[idx].to(dispositivo))
            otimizador.zero_grad()
            perda.backward()
            otimizador.step()
            perdas.append(perda.item())
        print(f"    pré-treino época {epoca + 1}: perda {np.mean(perdas):.4f}")
    return modelo.eval(), tokenizer


def rodar_sanity(estudo, par: dict, semente: int, dispositivo: str, simetrico: bool = False) -> dict:
    """Um par origem → alvo, como no código público: 80/20 estratificado com semente fixa nos
    dois domínios; adaptação nos 80% do alvo (sem rótulos); acurácia no alvo inteiro."""
    from sklearn.model_selection import train_test_split

    cfg_s, cfg = estudo.config("sanity"), estudo.config("aad")
    p, divisao = cfg_s["pretreino"], cfg_s["divisao"]
    nome = f"{par['origem']}-{par['alvo']}{sufixo(True, simetrico, versao=cfg.get('versao'))}_s{semente}"
    print(f"== {nome}")
    inicio = time.perf_counter()

    xs, ys = ler_reviews(par["origem"])
    xt, yt = ler_reviews(par["alvo"])
    xs_tr, xs_te, ys_tr, ys_te = train_test_split(xs, ys, test_size=divisao["teste"], stratify=ys,
                                                  random_state=divisao["semente"])
    xt_tr, _, _, _ = train_test_split(xt, yt, test_size=divisao["teste"], stratify=yt,
                                      random_state=divisao["semente"])

    origem, tokenizer = pretreinar(cfg_s["encoder"], xs_tr, ys_tr, p, semente, dispositivo)

    def avaliar(modelo) -> dict:
        return {"acc_origem_teste": acuracia(modelo, tokenizer, xs_te, ys_te, p["max_tokens"], dispositivo),
                "acc_alvo": acuracia(modelo, tokenizer, xt, yt, p["max_tokens"], dispositivo)}

    def amostrar_alvo(rng: np.random.Generator) -> list[str]:
        idx = rng.choice(len(xt_tr), size=len(xs_tr), replace=len(xt_tr) < len(xs_tr))
        return [xt_tr[j] for j in idx]

    _, historico = adaptar(origem, tokenizer, xs_tr, amostrar_alvo, cfg, semente, dispositivo, p["max_tokens"],
                           kd=kd_softmax, simetrico=simetrico, avaliar=avaliar, rotulo=nome)

    so_origem, aad = historico[0]["acc_alvo"] * 100, historico[-1]["acc_alvo"] * 100
    resultado = {
        **par, "semente": semente, "simetrico": simetrico, "versao": cfg.get("versao"), "hf_id": cfg_s["encoder"],
        "acc_so_origem": round(so_origem, 2), "acc_aad": round(aad, 2), "ganho": round(aad - so_origem, 2),
        "artigo_so_origem": par["so_origem"], "artigo_aad": par["aad"],
        "n": {"origem_treino": len(xs_tr), "origem_teste": len(xs_te), "alvo_adaptacao": len(xt_tr), "alvo": len(xt)},
        "segundos": round(time.perf_counter() - inicio, 1), "historico": historico,
        "config": {"pretreino": p, "divisao": divisao, "aad": cfg},
        "commit": commit_atual(), "gravado_em": datetime.now().isoformat(timespec="seconds"),
    }
    pasta = estudo.dados("90_sanity") / nome
    pasta.mkdir(parents=True, exist_ok=True)
    (pasta / "resultado.json").write_text(json.dumps(resultado, indent=2, ensure_ascii=False))
    print(f"  {nome}: só origem {so_origem:.1f} (artigo {par['so_origem']}), AAD {aad:.1f} (artigo {par['aad']})")
    return resultado


def resumo_sanity(estudo) -> pd.DataFrame:
    """Média das sementes por par, contra o artigo e os critérios do sanity.yaml."""
    cfg_s = estudo.config("sanity")
    linhas = [json.loads(p.read_text()) for p in sorted(estudo.dados("90_sanity").glob("*/resultado.json"))]
    if not linhas:
        raise SystemExit("Nada em 90_sanity/: rode `aad.py sanity` antes.")
    df = pd.DataFrame(linhas)
    df["versao"] = df.get("versao", pd.Series(index=df.index, dtype=object)).fillna("anterior")   # sem chave = antes de 2026-11-11
    g = (df.groupby(["versao", "origem", "alvo", "simetrico"], sort=False)
         .agg(sementes=("semente", "count"), so_origem=("acc_so_origem", "mean"), aad=("acc_aad", "mean"),
              aad_dp=("acc_aad", "std"), ganho=("ganho", "mean"),
              artigo_so_origem=("artigo_so_origem", "first"), artigo_aad=("artigo_aad", "first"))
         .reset_index())
    g["so_origem_ok"] = (g["so_origem"] - g["artigo_so_origem"]).abs() <= cfg_s["criterios"]["so_origem_tolerancia"]
    return g.round(2)


# --- CLI ----------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="comando", required=True)
    p_s = sub.add_parser("sanity", help="reprodução do Ryu e Lee nos reviews (90_sanity)")
    p_s.add_argument("--par", default="all", help="origem-alvo (ex. kitchen-airline) ou all")
    p_s.add_argument("--semente", default="all")
    p_s.add_argument("--simetrico", action="store_true", help="plano B: D vê E_t nos dois domínios")
    sub.add_parser("resumo-sanity", help="tabela do 90_sanity contra o artigo")
    p_c = sub.add_parser("c2", help="AAD a partir da C1 (04_adaptacao)")
    p_c.add_argument("--semente", default="all")
    p_c.add_argument("--sem-kd", action="store_true", help="ablação: ADDA puro")
    p_c.add_argument("--simetrico", action="store_true", help="plano B: D vê E_t nos dois domínios")
    p_c.add_argument("--rel", nargs="?", type=int, const=-1, metavar="NOTA",
                     help="C2-rel: pool estratificado pela nota de relevância (sem valor: a do experimento.yaml)")
    p_c.add_argument("--ajustada", action="store_true",
                     help="C2-aj: configuração escolhida pela grade (estado/aad_ajustada.yaml)")
    p_g = sub.add_parser("grade", help="C2-aj: busca sem rótulos (04_adaptacao/grade, sem pesos)")
    p_g.add_argument("--semente", default="all")
    sub.add_parser("escolher-grade", help="C2-aj: aplica a regra do aad.yaml e grava estado/aad_ajustada.yaml")
    args = parser.parse_args()

    estudo = Estudo.carregar("EX01")
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    pd.set_option("display.width", 200)

    if args.comando == "resumo-sanity":
        print(resumo_sanity(estudo).to_string(index=False))
        return

    if args.comando == "sanity":
        cfg_s = estudo.config("sanity")
        pares = [p for p in cfg_s["pares"] if args.par in ("all", f"{p['origem']}-{p['alvo']}")]
        if not pares:
            raise SystemExit(f"Par {args.par!r} não está no sanity.yaml")
        sementes = cfg_s["sementes"] if args.semente == "all" else [int(args.semente)]
        for par in pares:
            for semente in sementes:
                rodar_sanity(estudo, par, semente, dispositivo, args.simetrico)
        print(resumo_sanity(estudo).to_string(index=False))
        return

    if args.comando == "escolher-grade":
        escolher_grade(estudo)
        return

    if args.comando == "grade":
        sementes = estudo.config("experimento")["sementes"] if args.semente == "all" else [int(args.semente)]
        rodar_grade(estudo, sementes, ler_pool(estudo), dispositivo)
        print(mostrar_grade(tabela_grade(estudo)))
        return

    cfg = None
    if args.ajustada:
        aj = estudo.ler_estado(estado_ajustada(estudo))
        if not aj:
            raise SystemExit(f"estado/{estado_ajustada(estudo)}.yaml não existe: rode `aad.py grade` e "
                             "`aad.py escolher-grade`.")
        cfg = cfg_grade(estudo.config("aad"), aj["weight_clipping"], aj["lr_discriminador"], aj["epocas"], "ajustada")
    rel_min = args.rel
    if rel_min == -1:
        rel_min = estudo.config("experimento")["alvo"]["pool_aad_relevancia_min"]
    pool = ler_pool(estudo, rel_min)
    sementes = estudo.config("experimento")["sementes"] if args.semente == "all" else [int(args.semente)]
    for semente in sementes:
        rodar_c2(estudo, semente, pool, dispositivo, com_kd=not args.sem_kd, simetrico=args.simetrico, rel_min=rel_min,
                 cfg=cfg)


if __name__ == "__main__":
    main()
