"""Serviço HTTP de triagem e consulta ao manual do Nexo R1."""

import os
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sklearn.pipeline import Pipeline

from .llm import FalhaProvedor, Modo
from .modelo import carregar_modelo
from .rag import RAG
from .seguranca import bloqueado, normalizar

CONFIANCA_MINIMA = 0.20


class Chamado(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    texto: str = Field(
        min_length=1,
        max_length=1000,
        description="Descreva o problema sem informar dados pessoais ou credenciais.",
        examples=["Meu Wi-Fi não conecta. Como reiniciar o roteador?"],
    )

    @field_validator("texto")
    @classmethod
    def validar_texto(cls, valor: str) -> str:
        # O limite é aplicado ao valor original, inclusive aos espaços nas extremidades.
        if not normalizar(valor):
            raise ValueError("O texto precisa incluir letras ou números.")
        return valor.strip()


class Triagem(BaseModel):
    categoria: str
    confianca: float = Field(ge=0, le=1, description="Maior probabilidade do classificador.")


class Atendimento(BaseModel):
    status: Literal["bloqueado", "revisao", "encaminhado", "respondido", "sem_evidencia"]
    modo: Modo
    resposta: str
    categoria: str | None = None
    confianca: float | None = None
    fonte: str | None = None
    pagina: int | None = None


class Saude(BaseModel):
    status: Literal["ok"]
    modo: Modo


class Erro(BaseModel):
    detail: str


def configurar_rag() -> RAG:
    porta = os.getenv("LLM_PORTA_LOCAL")
    return RAG(
        chave=os.getenv("OPENAI_API_KEY") or None,
        modelo=os.getenv("LLM_MODELO") or "gpt-4o-mini",
        porta_local=int(porta) if porta else None,
    )


def classificar(modelo: Pipeline, texto: str) -> Triagem:
    probabilidades = modelo.predict_proba([texto])[0]
    indice = probabilidades.argmax()
    return Triagem(categoria=modelo.classes_[indice], confianca=probabilidades[indice])


def criar_app(modelo: Pipeline | None = None, rag: RAG | None = None) -> FastAPI:
    @asynccontextmanager
    async def carregar(app: FastAPI):
        app.state.modelo = modelo if modelo is not None else carregar_modelo()
        if "suporte_tecnico" not in app.state.modelo.classes_:
            raise RuntimeError("O modelo de triagem não contém a categoria técnica.")
        app.state.rag = rag if rag is not None else configurar_rag()
        yield

    app = FastAPI(
        title="Copiloto de suporte",
        description="Triagem em português e consulta ao manual do roteador Nexo R1.",
        lifespan=carregar,
    )
    validacao = {
        422: {"model": Erro, "description": "Chamado inválido"},
        500: {"model": Erro, "description": "Falha interna"},
    }

    @app.exception_handler(RequestValidationError)
    async def entrada_invalida(_: Request, __: RequestValidationError):
        # O erro padrão do Pydantic pode incluir conteúdo e nomes de campos enviados.
        return JSONResponse(
            status_code=422,
            content={"detail": "Envie apenas texto com letras ou números e até 1.000 caracteres."},
        )

    @app.get("/saude", summary="Verificar se o modelo e o manual foram carregados")
    def saude() -> Saude:
        return Saude(status="ok", modo=app.state.rag.modo)

    @app.post("/triagem", summary="Identificar a categoria do chamado", responses=validacao)
    def triagem(chamado: Chamado) -> Triagem:
        try:
            return classificar(app.state.modelo, chamado.texto)
        except Exception:
            # Uma exceção da biblioteca pode conter a mensagem original.
            raise HTTPException(500, "Falha ao classificar o chamado.") from None

    @app.post(
        "/chat",
        summary="Classificar e consultar o manual em casos técnicos",
        responses={**validacao, 503: {"model": Erro, "description": "Falha no provedor"}},
    )
    def chat(chamado: Chamado) -> Atendimento:
        consulta = app.state.rag
        if bloqueado(chamado.texto):
            return Atendimento(
                status="bloqueado",
                modo=consulta.modo,
                resposta="A solicitação foi bloqueada por segurança.",
            )
        resultado = triagem(chamado)
        if resultado.confianca < CONFIANCA_MINIMA:
            return Atendimento(
                **resultado.model_dump(),
                status="revisao",
                modo=consulta.modo,
                resposta="A classificação é incerta. Solicite revisão humana.",
            )
        if resultado.categoria != "suporte_tecnico":
            return Atendimento(
                **resultado.model_dump(),
                status="encaminhado",
                modo=consulta.modo,
                resposta="Encaminhe o chamado à equipe da categoria indicada.",
            )
        try:
            orientacao = consulta.responder(chamado.texto)
            return Atendimento(**resultado.model_dump(), **asdict(orientacao))
        except FalhaProvedor:
            raise HTTPException(503, "O provedor não retornou uma orientação válida.") from None
        except Exception:
            raise HTTPException(500, "Falha ao consultar o manual.") from None

    return app


app = criar_app()
