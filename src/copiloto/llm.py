"""Cliente de seleção extrativa para a API Chat Completions."""

import json
from typing import Literal, TypedDict

import httpx

Modo = Literal["extrativo_local", "openai", "llm_local"]


class Trecho(TypedDict):
    trecho: str
    pagina: int
    fonte: str


class FalhaProvedor(Exception):
    """Falha de comunicação ou resposta sem correspondência exata no manual."""


_SISTEMA = (
    "Leia a lista trechos e escolha a melhor orientação para o problema informado em topicos. "
    "Responda em JSON exatamente como o objeto selecionado, com as chaves trecho, pagina e fonte. "
    "Copie literalmente o texto e os demais campos. Não acrescente nenhuma informação."
)


def _formato_local(trechos: list[Trecho]) -> dict:
    """Restringe a geração local aos valores do PDF, mesmo com modelos pequenos."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "orientacao",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    campo: {"enum": list(dict.fromkeys(item[campo] for item in trechos))}
                    for campo in ("trecho", "pagina", "fonte")
                },
                "required": ["trecho", "pagina", "fonte"],
                "additionalProperties": False,
            },
        },
    }


class Seletor:
    def __init__(self, chave: str | None, modelo: str, porta_local: int | None):
        self._modelo = modelo
        self._chave = chave
        self.modo: Modo = "openai" if chave else "extrativo_local"
        self._url = "https://api.openai.com/v1/chat/completions"
        if porta_local is not None:
            if chave or type(porta_local) is not int or not 1 <= porta_local <= 65535:
                raise ValueError("O provedor local exige porta válida e ausência de chave.")
            self.modo = "llm_local"
            self._url = f"http://127.0.0.1:{porta_local}/v1/chat/completions"

    def escolher(self, topicos: list[str], trechos: list[Trecho]) -> Trecho | None:
        if self.modo == "extrativo_local":
            return trechos[0]
        dados = json.dumps({"topicos": topicos, "trechos": trechos}, ensure_ascii=False)
        corpo = {
            "model": self._modelo,
            "store": False,
            "temperature": 0,
            "response_format": (
                _formato_local(trechos) if self.modo == "llm_local" else {"type": "json_object"}
            ),
            "messages": [
                {"role": "system", "content": _SISTEMA},
                {"role": "user", "content": dados},
            ],
        }
        cabecalhos = {"Authorization": f"Bearer {self._chave}"} if self._chave else {}
        try:
            with httpx.Client(timeout=60, trust_env=False, follow_redirects=False) as cliente:
                resposta = cliente.post(self._url, json=corpo, headers=cabecalhos)
                resposta.raise_for_status()
                escolha = resposta.json()["choices"][0]
                if escolha["finish_reason"] == "stop":
                    objeto = json.loads(escolha["message"]["content"])
                    if objeto == {}:
                        return None
                    if isinstance(objeto, dict) and isinstance(objeto.get("trecho"), str):
                        objeto["trecho"] = " ".join(objeto["trecho"].split())
                    for trecho in trechos:
                        if objeto == trecho and type(objeto["pagina"]) is int:
                            # A saída final sempre vem da cópia local do PDF.
                            return trecho
        except (httpx.HTTPError, ValueError, TypeError, KeyError, IndexError, RecursionError):
            pass
        # O corpo e a cadeia de exceções do provedor podem conter dados confidenciais.
        raise FalhaProvedor("Não foi possível obter uma resposta válida do provedor.")
