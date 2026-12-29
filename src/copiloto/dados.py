"""Obtenção da base TalkEx e preparação das partições de triagem."""

import hashlib
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import URLError
from urllib.request import urlopen

import pandas as pd
from sklearn.model_selection import train_test_split

SEMENTE = 42
REVISAO = "e5744b16cfbd90ec4bdccb61a03f8750fef39728"
URL_BASE = (
    "https://huggingface.co/datasets/paulohenriquevn/talkex-augmented-pt-br/"
    f"resolve/{REVISAO}/data/train-00000-of-00001.parquet"
)
SHA256_BASE = "e73c3242f3ba04c7eca3edca7f2294b593ea8dafa80a3b8835f91587cb979ebe"
CAMINHO_BASE = Path("dados/talkex.parquet")
INICIO_CLIENTE = re.compile(r"\s*\[customer\]([^\[\r\n]*)", flags=re.IGNORECASE)


@dataclass(frozen=True)
class Particoes:
    treino: pd.DataFrame
    teste: pd.DataFrame
    referencia: pd.DataFrame
    controle: pd.DataFrame


def obter_base(caminho: Path = CAMINHO_BASE) -> Path:
    """Valida também o cache. Só instala o arquivo após verificar seu conteúdo."""
    if caminho.is_file() and hashlib.sha256(caminho.read_bytes()).hexdigest() == SHA256_BASE:
        return caminho

    caminho.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urlopen(URL_BASE, timeout=60) as resposta:
            conteudo = resposta.read()
    except (URLError, TimeoutError):
        raise RuntimeError("Falha ao baixar o TalkEx. Confira a rede e o cache local.") from None
    if hashlib.sha256(conteudo).hexdigest() != SHA256_BASE:
        raise ValueError("O SHA-256 da base TalkEx diverge da revisão esperada.")

    with NamedTemporaryFile(dir=caminho.parent, delete=False) as arquivo:
        temporario = Path(arquivo.name)
        arquivo.write(conteudo)
    try:
        temporario.replace(caminho)
    finally:
        temporario.unlink(missing_ok=True)
    return caminho


def primeira_fala(conversa: str) -> str:
    """Ignora diálogos fora do formato e para no próximo interlocutor."""
    if not isinstance(conversa, str):
        return ""
    inicio = INICIO_CLIENTE.match(conversa)
    return inicio[1].strip() if inicio else ""


def normalizar(texto: str) -> str:
    """Unifica grafias para deduplicação e vetorização."""
    texto = unicodedata.normalize("NFKD", texto.casefold()).encode("ascii", "ignore").decode()
    texto = re.sub(r"\bwi[\s-]*fi\b", "wifi", texto)
    return re.sub(r"[^a-z0-9]+", " ", texto).strip()


def preparar_dados(df: pd.DataFrame) -> pd.DataFrame:
    """Conta cada linha descartada uma vez em attrs["limpeza"], antes do sorteio."""
    formato_valido = df["text"].map(
        lambda texto: isinstance(texto, str) and INICIO_CLIENTE.match(texto) is not None
    )
    dados = pd.DataFrame(
        {
            "texto": df["text"].map(primeira_fala),
            "categoria": df["intent"].str.strip(),
            "sintetico": df["_synthetic"],
        }
    )[formato_valido]
    limpeza = {"n_bruto": len(df), "formato_invalido": len(df) - len(dados)}
    dados["chave"] = dados["texto"].map(normalizar)
    limpeza["fala_vazia"] = int((dados["chave"] == "").sum())
    dados = dados[dados["chave"] != ""]
    validos = dados["categoria"].fillna("").ne("") & dados["sintetico"].notna()
    limpeza["metadados_invalidos"] = int((~validos).sum())
    dados = dados[validos]
    rotulos = dados.groupby("chave")["categoria"].transform("nunique")
    limpeza["rotulos_conflitantes"] = int((rotulos > 1).sum())
    dados = dados[rotulos == 1]
    limpeza["duplicatas"] = int(dados["chave"].duplicated().sum())
    dados = dados.drop_duplicates("chave").drop(columns="chave").reset_index(drop=True)
    dados.attrs["limpeza"] = {**limpeza, "n_final": len(dados)}
    return dados


def carregar_dados(caminho: Path = CAMINHO_BASE) -> pd.DataFrame:
    colunas = ["text", "intent", "_synthetic"]
    return preparar_dados(pd.read_parquet(obter_base(caminho), columns=colunas))


def dividir_dados(dados: pd.DataFrame, semente: int = SEMENTE) -> Particoes:
    """Reserva 60% para treino, 20% para teste e 10% para cada lote de drift."""

    def dividir(lote: pd.DataFrame, proporcao: float) -> tuple[pd.DataFrame, pd.DataFrame]:
        return train_test_split(
            lote, test_size=proporcao, stratify=lote["categoria"], random_state=semente
        )

    treino, reserva = dividir(dados, 0.4)
    teste, drift = dividir(reserva, 0.5)
    referencia, controle = dividir(drift, 0.5)
    return Particoes(treino, teste, referencia, controle)
