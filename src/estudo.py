"""Localização dos arquivos do experimento.

Versão autocontida do carregador usado durante a condução. Scripts e
notebooks não montam caminhos à mão: carregam o estudo e pedem o caminho a ele.

    from estudo import Estudo, compartilhado

    estudo = Estudo.carregar("EX01")
    estudo.dados("04_adaptacao")        # <repo>/data/04_adaptacao
    estudo.config("aad")                # conteúdo de config/aad.yaml
    compartilhado("corpora", "BDI-Sen") # <repo>/data/corpora/BDI-Sen

Os corpora brutos (BDI-Sen, SetembroBR, reviews do bert-AAD) não são
distribuídos: ver o README para obtê-los e onde colocá-los.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

# src/estudo.py -> raiz do repositório
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"


def compartilhado(*partes: str) -> Path:
    """Caminho dentro de `data/` (corpora brutos ficam em `data/corpora/`)."""
    return DATA_DIR.joinpath(*partes)


@dataclass(frozen=True)
class Estudo:
    id: str
    raiz: Path
    manifesto: dict = field(repr=False)

    @classmethod
    def carregar(cls, id_estudo: str = "EX01") -> "Estudo":
        manifesto = yaml.safe_load((REPO_ROOT / "estudo.yaml").read_text())
        if manifesto.get("id") != id_estudo:
            raise ValueError(f"estudo.yaml declara id={manifesto.get('id')!r}, esperado {id_estudo!r}.")
        return cls(id=id_estudo, raiz=REPO_ROOT, manifesto=manifesto)

    # --- dados -------------------------------------------------------------

    @property
    def etapas(self) -> list[str]:
        return list(self.manifesto.get("etapas", []))

    def dados(self, etapa: str | None = None) -> Path:
        """Pasta `data/`, ou a de uma etapa declarada no manifesto.

        Recusa etapa fora do manifesto, para um erro de digitação não criar
        uma pasta nova em silêncio.
        """
        if etapa is None:
            return DATA_DIR
        if etapa not in self.etapas:
            raise ValueError(f"Etapa {etapa!r} não está declarada em estudo.yaml. Etapas: {self.etapas}")
        return DATA_DIR / etapa

    def manual(self, *partes: str) -> Path:
        return self.raiz.joinpath("manual", *partes)

    # --- config e estado ------------------------------------------------------

    def config_path(self, nome: str) -> Path:
        return self.raiz / "config" / f"{nome}.yaml"

    def config(self, nome: str) -> dict:
        return yaml.safe_load(self.config_path(nome).read_text())

    def estado_path(self, nome: str) -> Path:
        return self.raiz / "estado" / f"{nome}.yaml"

    def ler_estado(self, nome: str) -> dict:
        path = self.estado_path(nome)
        return (yaml.safe_load(path.read_text()) or {}) if path.exists() else {}

    def gravar_estado(self, dados: dict, nome: str) -> None:
        path = self.estado_path(nome)
        path.parent.mkdir(parents=True, exist_ok=True)
        cabecalho = "# Gravado pelos scripts. Não editar à mão.\n"
        path.write_text(cabecalho + yaml.safe_dump(dados, sort_keys=False, allow_unicode=True))

    # --- código ---------------------------------------------------------------

    def importar_src(self) -> Path:
        """Põe `src/` no `sys.path`, para `import aad`, `import dados`... nos notebooks."""
        src = self.raiz / "src"
        if str(src) not in sys.path:
            sys.path.insert(0, str(src))
        return src

    def relativo(self, path: Path) -> Path:
        """Caminho relativo à raiz do repositório, para mensagens."""
        try:
            return Path(path).resolve().relative_to(REPO_ROOT)
        except ValueError:
            return Path(path)
