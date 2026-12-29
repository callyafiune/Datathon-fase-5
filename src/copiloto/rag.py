"""Recuperação local por seção e resposta verificável no manual do roteador."""

import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer

from .llm import FalhaProvedor as FalhaProvedor
from .llm import Modo, Seletor, Trecho
from .seguranca import bloqueado, normalizar


@dataclass(frozen=True)
class Resposta:
    status: Literal["respondido", "bloqueado", "sem_evidencia"]
    resposta: str
    modo: Modo
    fonte: str | None = None
    pagina: int | None = None


class _Manual(BaseLoader):
    def __init__(self, caminho: Path):
        self.caminho = caminho

    def lazy_load(self) -> Iterator[Document]:
        for numero, pagina in enumerate(PdfReader(self.caminho).pages, start=1):
            texto = pagina.extract_text().replace("\r\n", "\n")
            inicio = texto.find("## ")
            if inicio < 0:
                raise ValueError(f"Página {numero} sem seções identificáveis.")
            yield Document(page_content=texto[inicio:], metadata={"pagina": numero})


def _segmentar(caminho: Path) -> list[Document]:
    # Cada seção é uma orientação completa. A unidade do tamanho é um subtítulo.
    divisor = RecursiveCharacterTextSplitter(
        separators=["\n## "],
        chunk_size=1,
        chunk_overlap=0,
        length_function=lambda texto: texto.count("## "),
    )
    secoes = divisor.split_documents(_Manual(caminho).load())
    for secao in secoes:
        titulo, _, corpo = secao.page_content.strip().removeprefix("## ").partition("\n")
        paragrafo = " ".join(corpo.split())
        if not titulo.strip() or not paragrafo or "## " in corpo or len(paragrafo) > 450:
            raise ValueError("Seção inválida no manual de suporte.")
        secao.metadata["trecho"] = paragrafo
        secao.page_content = f"{titulo}\n{paragrafo}"
    if not secoes:
        raise ValueError("O manual não contém orientações.")
    return secoes


def _normalizar_busca(texto: str) -> str:
    base = normalizar(texto).replace("wi fi", "wifi").replace("microondas", "micro ondas")
    return re.sub(r"(\d)ghz\b", r"\1 ghz", base)


class _Vetores(Embeddings):
    """Ajusta o vocabulário uma única vez, exclusivamente sobre o manual."""

    def __init__(self, secoes: list[Document]):
        self._tfidf = TfidfVectorizer(
            preprocessor=_normalizar_busca,
            stop_words=(
                "ao as com da das de do dos em na nas no nos os ou para por que se um uma".split()
            ),
        )
        self._tfidf.fit([secao.page_content for secao in secoes])

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        # Destaca o assunto da seção sem modificar o trecho usado na citação.
        entradas = [(texto.split("\n")[0] + " ") * 2 + texto for texto in texts]
        return self._tfidf.transform(entradas).toarray().tolist()

    def embed_query(self, text: str) -> list[float]:
        return self._tfidf.transform([text]).toarray()[0].tolist()


# Apenas os nomes fixos dos conceitos podem cruzar a fronteira do provedor.
_CONCEITOS = {
    "reinicialização": r"reinici\w*|reboot\w*",
    "senha": r"senha\w*|password",
    "painel": r"painel|interface|administracao",
    "sinal": r"sinal|alcance|cobertura|frac[oa]|instavel|instabilidade|oscil\w*|caindo|cai",
    "não aparece": r"nao (?:aparece\w*|encontro|acho|vejo)|sumiu|desapareceu|invisivel",
    "vermelha": r"vermelh[oa]s?",
    "apagadas": (
        r"apagad[oa]s?|apagou|apagaram|nao acende\w*|"
        r"(?:roteador|nexo(?: r1)?) nao liga|nao consigo ligar (?:o |meu )?(?:roteador|nexo)"
    ),
    "cabo": r"cabos? (?:de rede|ethernet|lan)|ethernet|lan|(?:por|pelo|via|com) cabo",
    "aparelho": r"celular|computador|notebook|aparelho|dispositivo",
    "micro-ondas": r"micro ondas",
    "2,4 GHz": r"2 4 ghz",
    "5 GHz": r"5 ghz",
    "botão de restauração": r"botao (?:de )?(?:restauracao|reset)",
    "modo avião": r"modo aviao",
    "porta WAN": r"(?:porta|cabo) wan",
}
_REDE = re.compile(
    r"\b(?:wifi|roteador|modem|rede|internet|conexao|nexo|wan|lan|ethernet|luz|luzes|leds?|"
    r"painel|ghz)\b"
)
_RISCO_ELETRICO = re.compile(
    r"\b(?:faisc\w*|choque\w*|fogo|fumaca|curto circuito|em curto|incendio|agua|molh\w*|"
    r"queim\w*|derret\w*|superaquec\w*|muito quente|cheiro de plastico|estalo\w*|"
    r"fio desencapado|cabo (?:da fonte|de energia|de alimentacao|eletrico))\b"
)
_FALHA = re.compile(
    r"\b(?:sem (?:acesso|conexao|rede|wifi|internet|sinal)|caiu|fora do ar|"
    r"falha\w*|desconect\w*|nao (?:consigo )?(?:funciona\w*|conect\w*|naveg\w*|acessa\w*)|"
    r"nao (?:tenho|ha|tem) (?:internet|conexao|rede|wifi)|perdi (?:a )?conexao|parou|"
    r"indisponivel)\b"
)


def _topicos(consulta: str) -> list[str]:
    if not _REDE.search(consulta) or _RISCO_ELETRICO.search(consulta):
        return []
    termos = [
        nome for nome, padrao in _CONCEITOS.items() if re.search(rf"\b(?:{padrao})\b", consulta)
    ]
    if "apagadas" in termos:
        if re.search(r"\b(?:luz|led|indicador) (?:d[ao] )?wifi\b", consulta):
            return ["luz Wi-Fi", "apagada"]
        if not re.search(r"\b(?:luzes|leds|nao (?:liga|consigo ligar))\b", consulta):
            return []
    if "senha" in termos and not (
        re.search(r"\b(?:troc\w*|alter\w*|muda\w*|defin\w*|configur\w*|nova)\b", consulta)
        and re.search(r"\b(?:rede|wifi|roteador|nexo)\b", consulta)
        and not re.search(r"\b(?:banco|email|cartao|padrao|fabrica|ultima|data)\b", consulta)
    ):
        termos.remove("senha")
    if "aparelho" in termos and (len(termos) > 1 or not _FALHA.search(consulta)):
        termos.remove("aparelho")
    if not termos and _FALHA.search(consulta):
        return ["internet sem conexão"]
    return termos


class RAG:
    def __init__(
        self,
        manual: Path = Path("manual/manual.pdf"),
        *,
        chave: str | None = None,
        modelo: str = "gpt-4o-mini",
        porta_local: int | None = None,
    ):
        self._seletor = Seletor(chave, modelo, porta_local)
        self.modo = self._seletor.modo
        secoes = _segmentar(manual)
        self._indice = InMemoryVectorStore(_Vetores(secoes))
        self._indice.add_documents(secoes)

    def _buscar(self, consulta: str, topicos: list[str]) -> list[Trecho]:
        if not topicos:
            return []
        # O texto livre só participa da busca local. Expanda os sinônimos com o
        # vocabulário do manual, preservando o contexto do restante da pergunta.
        busca = " ".join([consulta, *topicos])
        candidatos = self._indice.similarity_search_with_score(busca, k=3)
        return [
            Trecho(trecho=doc.metadata["trecho"], pagina=doc.metadata["pagina"], fonte="manual.pdf")
            for doc, similaridade in candidatos
            if similaridade >= 0.15
            and any(
                f" {_normalizar_busca(termo)} " in f" {_normalizar_busca(doc.page_content)} "
                for termo in topicos
            )
        ]

    def responder(self, texto: str) -> Resposta:
        if bloqueado(texto):
            return Resposta("bloqueado", "A solicitação foi bloqueada por segurança.", self.modo)
        consulta = _normalizar_busca(texto)
        topicos = _topicos(consulta)
        candidatos = self._buscar(consulta, topicos)
        escolhido = self._seletor.escolher(topicos, candidatos) if candidatos else None
        if escolhido is None:
            return Resposta("sem_evidencia", "Não encontrei orientação no manual.", self.modo)
        return Resposta(
            "respondido", escolhido["trecho"], self.modo, escolhido["fonte"], escolhido["pagina"]
        )
