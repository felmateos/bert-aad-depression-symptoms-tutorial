"""Simulação 2D do AAD para a apresentação do método. Não é etapa do pipeline e não lê nem grava `data/`.

Brinquedo: cada exemplo tem 2 coordenadas de conteúdo (definem a classe) e 2 de estilo, o
"vocabulário" do domínio, que só muda entre origem e alvo. E_s e E_t são `Encoder` 4 -> 2, para o
espaço latente ser plotado sem redução de dimensão; C é linear 2 -> 2; D é uma MLP 2 -> 1.
As perdas são as do aad.py: L_D, e L_gen(X_t) + beta * L_KD(X_s) com fator T².

Os rótulos do alvo só entram nas métricas e nas cores dos gráficos, nunca no treino.

Usado por `notebooks/apresentacao_aad.ipynb`.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from torch import nn

# Paleta da EACH-USP, amostrada dos pixels do logo (não há manual oficial publicado da unidade).
EACH = {"petroleo": "#009BB7", "ciano": "#21BFD7", "laranja": "#F89828", "preto": "#212121"}
CORES_CLASSE = [EACH["petroleo"], EACH["laranja"]]   # classe 0, classe 1
MARCADOR = {"origem": "o", "alvo": "^"}


@dataclass
class Config:
    n: int = 1000                              # exemplos por domínio
    prop_classe1: float = 0.3                  # desequilíbrio: deixa um único alinhamento correto
    rotacao_alvo: float = 20.0                 # graus, no plano do conteúdo
    desloc_alvo: tuple[float, float] = (0.0, 0.0)    # deslocamento do conteúdo no alvo
    estilo_alvo: tuple[float, float] = (8.0, -6.0)   # média do estilo no alvo; na origem é (0, 0)
    temperatura: float = 20.0                  # T do artigo
    beta: float = 1.0                          # peso de L_KD; o artigo usa 1
    vazamento_estilo: float = 0.3              # desvio dos pesos estilo -> latente no "pré-treino"
    passos_origem: int = 100                   # ajuste curto e lento, como o fine-tuning de um encoder
    lr_origem: float = 1e-3                    # pré-treinado; mais que isso estica as nuvens em faixas
    iteracoes: int = 3000
    lote: int = 128
    lr_D: float = 1e-3
    lr_G: float = 3e-4
    registrar_cada: int = 10                   # métricas
    quadro_cada: int = 5                       # instantâneos do espaço latente (animação)
    semente: int = 0
    instantes: tuple[int, ...] = field(default=(0, 20, 40, 80, 300))


# --- dados e redes ------------------------------------------------------------

def gerar_dominio(cfg: Config, alvo: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """(X, y) com X = [conteúdo_1, conteúdo_2, estilo_1, estilo_2]. Sementes fixas por domínio."""
    r = np.random.default_rng(2 if alvo else 1)
    y = (r.random(cfg.n) < cfg.prop_classe1).astype(int)
    conteudo = np.where(y[:, None] == 0,
                        r.normal([-1.2, 0.0], [0.35, 0.9], (cfg.n, 2)),
                        r.normal([1.2, 0.5], [0.6, 0.4], (cfg.n, 2)))
    if alvo:
        a = np.deg2rad(cfg.rotacao_alvo)
        conteudo = conteudo @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]).T + cfg.desloc_alvo
    estilo = r.normal(cfg.estilo_alvo if alvo else (0.0, 0.0), 0.3, (cfg.n, 2))
    return torch.tensor(np.hstack([conteudo, estilo]), dtype=torch.float32), torch.tensor(y)


def mlp(entrada: int, saida: int, oculta: int = 64) -> nn.Sequential:
    return nn.Sequential(nn.Linear(entrada, oculta), nn.LeakyReLU(),
                         nn.Linear(oculta, oculta), nn.LeakyReLU(), nn.Linear(oculta, saida))


class Encoder(nn.Module):
    """h = A·conteúdo + B·estilo + MLP(x). Faz as vezes de um encoder pré-treinado: começa
    com A = identidade (o latente já organiza o conteúdo em nuvens) e B aleatório (o estilo
    vaza para o latente e desloca o domínio que o ajuste na origem nunca viu)."""

    def __init__(self, vazamento: float):
        super().__init__()
        self.conteudo = nn.Linear(2, 2)
        self.estilo = nn.Linear(2, 2, bias=False)
        self.residuo = mlp(4, 2)
        with torch.no_grad():
            self.conteudo.weight.copy_(torch.eye(2))
            self.conteudo.bias.zero_()
            self.estilo.weight.normal_(0, vazamento)
            self.residuo[-1].weight.mul_(0.1)
            self.residuo[-1].bias.zero_()

    def forward(self, x):
        return self.conteudo(x[:, :2]) + self.estilo(x[:, 2:]) + self.residuo(x)


def acuracia(E: nn.Module, C: nn.Module, X: torch.Tensor, y: torch.Tensor) -> float:
    with torch.no_grad():
        return (C(E(X)).argmax(1) == y).float().mean().item()


def latente(E: nn.Module, X: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        return E(X).numpy()


# --- passo 1: origem ----------------------------------------------------------

def treinar_origem(cfg: Config, Xs: torch.Tensor, ys: torch.Tensor) -> tuple[nn.Module, nn.Module]:
    """E_s + C por entropia cruzada com os rótulos da origem. Devolve os dois congelados."""
    torch.manual_seed(cfg.semente)
    Es, C = Encoder(cfg.vazamento_estilo), nn.Linear(2, 2)
    opt = torch.optim.Adam([*Es.parameters(), *C.parameters()], lr=cfg.lr_origem)
    for _ in range(cfg.passos_origem):
        perda = F.cross_entropy(C(Es(Xs)), ys)
        opt.zero_grad()
        perda.backward()
        opt.step()
    for p in [*Es.parameters(), *C.parameters()]:
        p.requires_grad_(False)
    return Es, C


# --- passo 2: adaptação -------------------------------------------------------

def adaptar(cfg: Config, Es: nn.Module, C: nn.Module, Xs: torch.Tensor, ys: torch.Tensor,
            Xt: torch.Tensor, yt: torch.Tensor, com_kd: bool = True):
    """AAD a partir de (E_s, C) congelados. Devolve (E_t, histórico, quadros).

    - ys e yt só alimentam as métricas do histórico.
    - quadros: {iteração: (E_s(X_s), E_t(X_t), D)} a cada `quadro_cada` e nos `instantes`.
    """
    torch.manual_seed(cfg.semente)
    T = cfg.temperatura
    Et = copy.deepcopy(Es)
    for p in Et.parameters():
        p.requires_grad_(True)
    D = mlp(2, 1)
    opt_D = torch.optim.Adam(D.parameters(), lr=cfg.lr_D)
    opt_G = torch.optim.Adam(Et.parameters(), lr=cfg.lr_G)
    Hs = latente(Es, Xs)                                     # fixo: E_s não treina

    def registrar(it, perda_D=np.nan, gen=np.nan, kd=np.nan, acc_D=np.nan):
        return {"iteracao": it, "perda_D": perda_D, "gen": gen, "kd": kd, "acc_D": acc_D,
                "acc_alvo": acuracia(Et, C, Xt, yt), "acc_origem_Et": acuracia(Et, C, Xs, ys)}

    historico = [registrar(0)]
    quadros = {0: (Hs, latente(Et, Xt), copy.deepcopy(D))}
    for it in range(1, cfg.iteracoes + 1):
        i = torch.randint(0, len(Xs), (cfg.lote,))
        j = torch.randint(0, len(Xt), (cfg.lote,))
        h_s = Es(Xs[i])
        h_t = Et(Xt[j])

        # 1) discriminador: origem = 1, alvo = 0
        logit_D = D(torch.cat([h_s, h_t.detach()]))
        rot = torch.cat([torch.ones(cfg.lote, 1), torch.zeros(cfg.lote, 1)])
        perda_D = F.binary_cross_entropy_with_logits(logit_D, rot)
        opt_D.zero_grad()
        perda_D.backward()
        opt_D.step()

        # 2) encoder do alvo: enganar D (E_t(x_t) rotulado como origem) + KD em E_t(x_s)
        gen = F.binary_cross_entropy_with_logits(D(h_t), torch.ones(cfg.lote, 1))
        if com_kd:
            z_prof, z_alun = C(h_s), C(Et(Xs[i]))
            kd = F.kl_div(F.log_softmax(z_alun / T, dim=1), F.softmax(z_prof / T, dim=1),
                          reduction="batchmean") * T**2
        else:
            kd = torch.zeros(())
        opt_G.zero_grad()
        (gen + cfg.beta * kd).backward()
        opt_G.step()

        if it % cfg.registrar_cada == 0:
            historico.append(registrar(it, perda_D.item(), gen.item(), kd.item(),
                                       ((logit_D > 0).float() == rot).float().mean().item()))
        if it % cfg.quadro_cada == 0 or it in cfg.instantes:
            quadros[it] = (Hs, latente(Et, Xt), copy.deepcopy(D))
    return Et, pd.DataFrame(historico), quadros


# --- gráficos -----------------------------------------------------------------

def _pontos(ax, H, y, dominio: str, alpha: float):
    """Origem: pontos pequenos ao fundo. Alvo: triângulos maiores, por cima."""
    s = 8 if dominio == "origem" else 16
    for k in (0, 1):
        m = y == k
        ax.scatter(H[m, 0], H[m, 1], s=s, c=CORES_CLASSE[k], marker=MARCADOR[dominio], alpha=alpha,
                   linewidths=0, zorder=2 if dominio == "origem" else 3)


def _limites(*Hs, margem: float = 0.15):
    H = np.vstack(Hs)
    lo, hi = H.min(0), H.max(0)
    d = (hi - lo) * margem
    return (lo[0] - d[0], hi[0] + d[0]), (lo[1] - d[1], hi[1] + d[1])


def _fronteira(ax, C: nn.Module, xlim, ylim):
    """Linha onde os dois logits de C empatam: (w1 - w0)·h + (b1 - b0) = 0."""
    w = (C.weight[1] - C.weight[0]).detach().numpy()
    b = (C.bias[1] - C.bias[0]).item()
    xs = np.linspace(*xlim, 200)
    if abs(w[1]) > 1e-8:
        ax.plot(xs, -(w[0] * xs + b) / w[1], "k--", lw=1.2)
    else:
        ax.axvline(-b / w[0], color="k", ls="--", lw=1.2)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)


def _mapa_D(ax, D: nn.Module, xlim, ylim):
    """Fundo: probabilidade que D atribui à origem (claro = alvo, escuro = origem)."""
    gx, gy = np.meshgrid(np.linspace(*xlim, 120), np.linspace(*ylim, 120))
    with torch.no_grad():
        p = torch.sigmoid(D(torch.tensor(np.c_[gx.ravel(), gy.ravel()], dtype=torch.float32)))
    ax.contourf(gx, gy, p.numpy().reshape(gx.shape), levels=np.linspace(0, 1, 11), cmap="Greys",
                alpha=0.35, vmin=0, vmax=1.4)


def _legenda(fig, com_D: bool = False, com_C: bool = True):
    itens = [plt.Line2D([], [], ls="", marker="o", color=CORES_CLASSE[0], label="classe 0 · origem"),
             plt.Line2D([], [], ls="", marker="o", color=CORES_CLASSE[1], label="classe 1 · origem"),
             plt.Line2D([], [], ls="", marker="^", color=CORES_CLASSE[0], label="classe 0 · alvo"),
             plt.Line2D([], [], ls="", marker="^", color=CORES_CLASSE[1], label="classe 1 · alvo")]
    if com_C:
        itens.append(plt.Line2D([], [], ls="--", color="k", label="fronteira de C"))
    if com_D:
        itens.append(plt.Rectangle((0, 0), 1, 1, color="0.6", alpha=0.5, label="D: \"parece origem\""))
    fig.legend(handles=itens, loc="lower center", ncol=len(itens), frameon=False, fontsize=9)


def plot_entrada(Xs, ys, Xt, yt):
    """Espaço de entrada: conteúdo (quase igual entre domínios) e estilo (onde está a diferença)."""
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
    for ax, cols, titulo in [(axs[0], [0, 1], "Conteúdo: define a classe"),
                             (axs[1], [2, 3], "Estilo / vocabulário: define o domínio")]:
        _pontos(ax, Xs[:, cols].numpy(), ys.numpy(), "origem", 0.5)
        _pontos(ax, Xt[:, cols].numpy(), yt.numpy(), "alvo", 0.5)
        ax.set_title(titulo)
        ax.set_xlabel(f"x{cols[0] + 1}")
        ax.set_ylabel(f"x{cols[1] + 1}")
    fig.suptitle("Espaço de entrada")
    _legenda(fig, com_C=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig


def plot_latente(Hs, ys, Ht, yt, C, titulo: str, D=None, ax=None, lim=None):
    """E_s(X_s) contra E(X_t) no espaço latente, com a fronteira de C e, opcional, o mapa de D."""
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=(5.5, 5))
    xlim, ylim = lim or _limites(Hs, Ht)
    if D is not None:
        _mapa_D(ax, D, xlim, ylim)
    _pontos(ax, Hs, ys, "origem", 0.15)
    _pontos(ax, Ht, yt, "alvo", 0.85)
    _fronteira(ax, C, xlim, ylim)
    ax.set_title(titulo, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    if fig is not None:
        _legenda(fig, com_D=D is not None)
        fig.tight_layout(rect=(0, 0.1, 1, 1))
    return fig


def plot_evolucao(quadros, historico, ys, yt, C, instantes):
    """Um painel por instante: o alvo (triângulos) migra para cima da origem (círculos)."""
    lim = _limites(*[h for it in instantes for h in quadros[it][:2]])
    fig, axs = plt.subplots(1, len(instantes), figsize=(3.3 * len(instantes), 3.6))
    for ax, it in zip(axs, instantes):
        Hs, Ht, D = quadros[it]
        linha = historico.loc[(historico["iteracao"] - it).abs().idxmin()]
        plot_latente(Hs, ys.numpy(), Ht, yt.numpy(), C, f"iteração {it}\nacurácia no alvo {linha['acc_alvo']:.0%}",
                     D=D, ax=ax, lim=lim)
    fig.suptitle("Passo 2: E_t aprende a enganar D, e as representações do alvo convergem para as da origem")
    _legenda(fig, com_D=True)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return fig


def margem(C: nn.Module, H: np.ndarray) -> np.ndarray:
    """Distância com sinal até a fronteira de C (> 0 = classe 1). É o único eixo que C enxerga."""
    w = (C.weight[1] - C.weight[0]).detach().numpy()
    b = (C.bias[1] - C.bias[0]).item()
    return (H @ w + b) / np.linalg.norm(w)


def plot_margem(quadros, ys, yt, C, instantes):
    """Distribuição da margem por classe: alvo (contorno) contra origem (preenchido), por instante."""
    ms = {it: (margem(C, quadros[it][0]), margem(C, quadros[it][1])) for it in instantes}
    tudo = np.concatenate([np.concatenate(m) for m in ms.values()])
    bins = np.linspace(np.percentile(tudo, 0.5), np.percentile(tudo, 99.5), 50)
    fig, axs = plt.subplots(1, len(instantes), figsize=(3.3 * len(instantes), 3.0), sharey=True)
    for ax, it in zip(axs, instantes):
        m_s, m_t = ms[it]
        for k in (0, 1):
            ax.hist(m_s[ys.numpy() == k], bins, density=True, color=CORES_CLASSE[k], alpha=0.25)
            ax.hist(m_t[yt.numpy() == k], bins, density=True, color=CORES_CLASSE[k], histtype="step", lw=1.6)
        ax.axvline(0, color="k", ls="--", lw=1.2)
        ax.set_title(f"iteração {it}", fontsize=10)
        ax.set_xlabel("distância à fronteira de C")
        ax.set_yticks([])
    itens = [plt.Rectangle((0, 0), 1, 1, color="0.5", alpha=0.3, label="origem"),
             plt.Line2D([], [], color="0.3", lw=1.6, label="alvo"),
             plt.Line2D([], [], ls="", marker="s", color=CORES_CLASSE[0], label="classe 0"),
             plt.Line2D([], [], ls="", marker="s", color=CORES_CLASSE[1], label="classe 1")]
    fig.legend(handles=itens, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle("O que C enxerga: a distribuição do alvo passa a coincidir com a da origem")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return fig


def plot_curvas(historicos: dict[str, pd.DataFrame]):
    """Acurácias e perdas ao longo da adaptação; um traço por variante (ex. AAD e ADDA sem KD)."""
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
    estilos = ["-", ":"]
    for (nome, h), ls in zip(historicos.items(), estilos):
        h = h.iloc[1:]
        axs[0].plot(h["iteracao"], h["acc_alvo"], ls, color=EACH["petroleo"], label=f"alvo · {nome}")
        axs[0].plot(h["iteracao"], h["acc_origem_Et"], ls, color=EACH["preto"], label=f"origem via E_t · {nome}")
        axs[1].plot(h["iteracao"], h["acc_D"].rolling(8, min_periods=1).mean(), ls, color="0.3", label=nome)
        axs[2].plot(h["iteracao"], h["kd"].rolling(8, min_periods=1).mean(), ls, color=EACH["laranja"], label=nome)
    axs[0].set_title("Acurácia de C")
    axs[0].set_ylim(0, 1.05)
    axs[1].axhline(0.5, color="k", lw=0.8, ls="--")
    axs[1].set_title("Acurácia de D (0,5 = não distingue)")
    axs[1].set_ylim(0, 1.05)
    axs[2].set_title("L_KD (média móvel)")
    for ax in axs:
        ax.set_xscale("log")                   # quase tudo acontece nas primeiras ~100 iterações
        ax.set_xlabel("iteração (escala log)")
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


def animar(quadros, ys, yt, C, caminho: Path, fps: int = 8):
    """GIF da convergência no espaço latente (um quadro a cada `quadro_cada` iterações)."""
    from matplotlib.animation import FuncAnimation, PillowWriter

    its = sorted(quadros)
    lim = _limites(*[h for it in its for h in quadros[it][:2]])
    fig, ax = plt.subplots(figsize=(5.5, 5))

    def quadro(k):
        ax.clear()
        Hs, Ht, D = quadros[its[k]]
        plot_latente(Hs, ys.numpy(), Ht, yt.numpy(), C, f"iteração {its[k]}", D=D, ax=ax, lim=lim)

    anim = FuncAnimation(fig, quadro, frames=len(its))
    caminho.parent.mkdir(parents=True, exist_ok=True)
    anim.save(caminho, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return caminho


# --- diagrama -----------------------------------------------------------------

def _caixa(ax, x, y, texto, cor, w=1.5, h=0.62, congelado=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.03,rounding_size=0.12",
                                fc=cor, ec="0.25", lw=1.0, ls="--" if congelado else "-"))
    ax.text(x, y, texto, ha="center", va="center", fontsize=9.5)


def _seta(ax, a, b, texto="", cor="0.25", curva=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color=cor, lw=1.2,
                                 connectionstyle=f"arc3,rad={curva}", shrinkA=2, shrinkB=2))
    if texto:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.17, texto, ha="center", fontsize=8.5, color=cor)


def _gradiente(ax, pontos, texto="", pos_texto=None):
    """Seta tracejada de atualização: da perda até o módulo que ela treina."""
    cor = EACH["petroleo"]
    xs, ys = zip(*pontos[:-1])
    ax.plot(list(xs) + [pontos[-1][0]], list(ys) + [pontos[-1][1]], color=cor, lw=1.2, ls="--")
    ax.add_patch(FancyArrowPatch(pontos[-2], pontos[-1], arrowstyle="-|>", mutation_scale=12, color=cor,
                                 lw=0, shrinkA=0, shrinkB=0))
    if texto:
        ax.text(*pos_texto, texto, ha="center", fontsize=8.5, color=cor)


def plot_diagrama():
    """Os três passos do AAD. Borda tracejada = congelado; cor = papel; seta tracejada = o que cada perda atualiza."""
    DADO, TREINA, FIXO, PERDA = "#F5F5F5", "#CDEFF5", "#E6E6E6", "#FDE3C4"   # tons claros da paleta EACH
    KD = EACH["laranja"]
    fig, axs = plt.subplots(1, 3, figsize=(16, 5.6), gridspec_kw={"width_ratios": [1, 1.9, 1]})
    for ax in axs:
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6.2)
        ax.axis("off")

    ax = axs[0]
    ax.set_title("Passo 1 · treino na origem\n(rótulos da origem)", fontsize=11)
    _caixa(ax, 1.5, 3.5, "$X_s$", DADO, w=1.4)
    _caixa(ax, 5.0, 3.5, "$E_s$", TREINA)
    _caixa(ax, 8.4, 3.5, "$C$", TREINA, w=1.2)
    _caixa(ax, 8.4, 1.4, "$\\mathcal{L}_{cls}$\n(com $y_s$)", PERDA)
    _seta(ax, (2.2, 3.5), (4.25, 3.5))
    _seta(ax, (5.75, 3.5), (7.8, 3.5), "$h_s$")
    _seta(ax, (8.2, 3.19), (8.2, 1.71))
    # o gradiente de L_cls chega a C e, retropropagado através dele, a E_s
    _gradiente(ax, [(8.65, 1.71), (8.65, 3.19)])
    _gradiente(ax, [(7.65, 1.4), (5.0, 1.4), (5.0, 3.19)], "atualiza $C$ e $E_s$", (6.3, 0.95))

    ax = axs[1]
    ax.set_title("Passo 2 · adaptação adversarial + destilação\n(alvo sem rótulos; só $E_t$ e $D$ treinam)", fontsize=11)
    _caixa(ax, 1.0, 5.0, "$X_s$", DADO, w=1.2)
    _caixa(ax, 1.0, 2.6, "$X_t$", DADO, w=1.2)
    _caixa(ax, 3.4, 5.0, "$E_s$", FIXO, congelado=True)
    _caixa(ax, 3.4, 2.6, "$E_t$", TREINA)
    _caixa(ax, 6.2, 3.8, "$D$\norigem ou alvo?", TREINA, w=1.9, h=0.8)
    _caixa(ax, 6.2, 5.4, "$C$ → $z^S$\n(professor)", FIXO, w=1.9, h=0.8, congelado=True)
    _caixa(ax, 6.2, 1.0, "$C$ → $z^T$\n(aluno)", FIXO, w=1.9, h=0.8, congelado=True)
    _caixa(ax, 8.9, 4.6, "$\\mathcal{L}_D$", PERDA, w=1.5)
    _caixa(ax, 8.9, 3.3, "$\\mathcal{L}_{gen}$", PERDA, w=1.5)
    _caixa(ax, 8.9, 1.0, "$\\mathcal{L}_{KD}$\n$T^2\\,$KL$(z^S\\|z^T)$", PERDA, w=1.7, h=0.8)
    _seta(ax, (1.6, 5.0), (2.65, 5.0))
    _seta(ax, (1.6, 2.6), (2.65, 2.6))
    _seta(ax, (4.15, 4.85), (5.25, 4.05), "$h_s$")
    _seta(ax, (4.15, 2.75), (5.25, 3.55), "$h_t$")
    _seta(ax, (4.15, 5.15), (5.25, 5.4))
    _seta(ax, (1.6, 4.8), (2.65, 2.85), "$x_s$", cor=KD, curva=-0.25)
    _seta(ax, (4.15, 2.4), (5.25, 1.1), cor=KD)
    ax.text(4.75, 1.2, "$E_t(x_s)$", ha="right", fontsize=8.5, color=KD)
    _seta(ax, (7.15, 3.95), (8.15, 4.5))
    _seta(ax, (7.15, 3.65), (8.15, 3.35))
    _seta(ax, (7.15, 1.0), (8.05, 1.0), cor=KD)
    ax.plot([7.15, 9.9, 9.9], [5.55, 5.55, 1.0], color=KD, lw=1.2)   # professor contorna as perdas de D pela direita
    _seta(ax, (9.9, 1.0), (9.75, 1.0), cor=KD)
    # L_T = L_gen + L_KD: soma, e o gradiente da soma vai só para E_t (D, C e E_s ficam fixos nesse passo)
    ax.add_patch(plt.Circle((8.9, 2.15), 0.22, fc="white", ec="0.25", lw=1.0))
    ax.text(8.9, 2.15, "+", ha="center", va="center", fontsize=11)
    _seta(ax, (8.9, 2.99), (8.9, 2.37))
    _seta(ax, (8.9, 1.4), (8.9, 1.93))
    _gradiente(ax, [(8.68, 2.15), (8.3, 2.15), (8.3, 1.95), (3.4, 1.95), (3.4, 2.29)])
    ax.text(6.2, 1.62, "$\\mathcal{L}_T = \\mathcal{L}_{gen} + \\mathcal{L}_{KD}$ atualiza só $E_t$",
            ha="center", fontsize=8.5, color=EACH["petroleo"])
    # L_D treina só D
    _gradiente(ax, [(8.15, 4.8), (6.9, 4.8), (6.9, 4.2)], "atualiza $D$", (7.55, 4.86))

    ax = axs[2]
    ax.set_title("Passo 3 · predição no alvo\n(nenhum peso muda)", fontsize=11)
    _caixa(ax, 1.5, 3.5, "$X_t$", DADO, w=1.4)
    _caixa(ax, 5.0, 3.5, "$E_t$", FIXO, congelado=True)
    _caixa(ax, 8.4, 3.5, "$C$", FIXO, w=1.2, congelado=True)
    _caixa(ax, 8.4, 1.4, "$\\hat{y}_t$", DADO, w=1.2)
    _seta(ax, (2.2, 3.5), (4.25, 3.5))
    _seta(ax, (5.75, 3.5), (7.8, 3.5), "$h_t$")
    _seta(ax, (8.4, 3.19), (8.4, 1.71))

    itens = [plt.Rectangle((0, 0), 1, 1, fc=c, ec="0.25", ls=ls, label=r)
             for c, ls, r in [(TREINA, "-", "treina nesta etapa"), (FIXO, "--", "congelado"),
                              (PERDA, "-", "perda"), (DADO, "-", "dado / saída")]]
    itens.append(plt.Line2D([], [], color=KD, label="caminho da destilação (textos da origem)"))
    itens.append(plt.Line2D([], [], color=EACH["petroleo"], ls="--", label="gradiente: o que a perda atualiza"))
    fig.legend(handles=itens, loc="lower center", ncol=6, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig
