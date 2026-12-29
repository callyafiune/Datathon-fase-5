"""Treina a triagem, avalia em dados reservados e registra a execução no MLflow."""

import hashlib
import json
import os
import platform
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from copiloto.dados import (
    REVISAO,
    SEMENTE,
    SHA256_BASE,
    Particoes,
    carregar_dados,
    dividir_dados,
    normalizar,
)
from copiloto.modelo import CAMINHO_MODELO, criar_modelo

EXPERIMENTO = "triagem-talkex"
RELATORIO = Path("relatorios/treino.json")
LIMIAR_SIMILARIDADE = 0.8
DOBRAS = 5


def versoes() -> dict:
    """Identifica o código mesmo que o checkout contenha alterações sem commit."""
    pacote = Path(__file__).resolve().parent
    arquivos = [pacote / nome for nome in ("dados.py", "modelo.py", "treino.py")]
    lock = pacote.parents[1] / "uv.lock"
    return {
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "sha256_codigo": hashlib.sha256(b"".join(p.read_bytes() for p in arquivos)).hexdigest(),
        "sha256_uv_lock": hashlib.sha256(lock.read_bytes()).hexdigest() if lock.is_file() else None,
    }


def validar_no_treino(modelo: Pipeline, treino: pd.DataFrame) -> dict:
    """Ajusta uma cópia integral do pipeline a cada dobra, inclusive o TF-IDF."""
    f1 = make_scorer(
        f1_score, labels=sorted(treino["categoria"].unique()), average="macro", zero_division=0
    )
    escores = cross_validate(
        modelo,
        treino["texto"],
        treino["categoria"],
        cv=StratifiedKFold(n_splits=DOBRAS),
        scoring={"acuracia": "accuracy", "f1_macro": f1},
        error_score="raise",
    )
    return {
        nome: {
            "media": float(escores[f"test_{nome}"].mean()),
            "desvio_padrao": float(escores[f"test_{nome}"].std()),
        }
        for nome in ("acuracia", "f1_macro")
    }


def avaliar_lote(modelo: Pipeline, lote: pd.DataFrame) -> dict:
    """Mantém o mesmo denominador do F1 macro mesmo em recortes sem uma classe."""
    if lote.empty:
        return {"n": 0, "acuracia": None, "f1_macro": None}
    previsto = modelo.predict(lote["texto"])
    return {
        "n": len(lote),
        "acuracia": accuracy_score(lote["categoria"], previsto),
        "f1_macro": f1_score(
            lote["categoria"], previsto, labels=modelo.classes_, average="macro", zero_division=0
        ),
    }


def auditar_similaridade(modelo: Pipeline, particoes: Particoes) -> dict:
    """Mede semelhança lexical com o treino sem expor pares de mensagens."""
    vetorizador = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), preprocessor=normalizar)
    treino = vetorizador.fit_transform(particoes.treino["texto"])
    teste = vetorizador.transform(particoes.teste["texto"])
    maximos = cosine_similarity(teste, treino).max(axis=1)
    abaixo = maximos < LIMIAR_SIMILARIDADE
    return {
        "limiar": LIMIAR_SIMILARIDADE,
        "mediana_maximos": float(np.median(maximos)),
        "maior_cosseno": float(maximos.max()),
        "abaixo": avaliar_lote(modelo, particoes.teste[abaixo]),
        "iguais_ou_acima": avaliar_lote(modelo, particoes.teste[~abaixo]),
    }


def avaliar(modelo: Pipeline, particoes: Particoes) -> dict:
    """Compara com a classe majoritária do treino no mesmo conjunto de teste."""
    treino, teste = particoes.treino, particoes.teste
    classes = modelo.classes_.tolist()
    esperado = teste["categoria"]
    previsto = modelo.predict(teste["texto"])
    referencia = DummyClassifier(strategy="most_frequent")
    referencia.fit(treino["texto"], treino["categoria"])
    trivial = referencia.predict(teste["texto"])
    resumo = classification_report(
        esperado, previsto, labels=classes, output_dict=True, zero_division=0
    )
    return {
        "acuracia": accuracy_score(esperado, previsto),
        "f1_macro": resumo["macro avg"]["f1-score"],
        "baseline": {
            "classe_majoritaria": str(trivial[0]),
            "acuracia": accuracy_score(esperado, trivial),
            "f1_macro": f1_score(
                esperado, trivial, labels=classes, average="macro", zero_division=0
            ),
        },
        "classes": classes,
        "por_classe": {
            classe: {
                "precisao": resumo[classe]["precision"],
                "revocacao": resumo[classe]["recall"],
                "f1": resumo[classe]["f1-score"],
                "suporte": int(resumo[classe]["support"]),
            }
            for classe in classes
        },
        "matriz_confusao": confusion_matrix(esperado, previsto, labels=classes).tolist(),
    }


def treinar() -> dict:
    import mlflow

    dados = carregar_dados()
    particoes = dividir_dados(dados)
    modelo = criar_modelo()
    vetorizador = modelo.named_steps["tfidf"]
    classificador = modelo.named_steps["classificador"]
    parametros = {
        "revisao_talkex": REVISAO,
        "sha256_talkex": SHA256_BASE,
        "semente": SEMENTE,
        **versoes(),
        "mlflow": mlflow.__version__,
        "dobras": DOBRAS,
        "limiar_similaridade": LIMIAR_SIMILARIDADE,
        "classificador": type(classificador).__name__,
        "C": classificador.C,
        "max_iter": classificador.max_iter,
        "ngram_range": vetorizador.ngram_range,
        "min_df": vetorizador.min_df,
        "sublinear_tf": vetorizador.sublinear_tf,
        "termos_ignorados": " ".join(vetorizador.stop_words),
    }
    tamanhos = {nome: len(lote) for nome, lote in vars(particoes).items()}
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI") or "sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENTO)
    with mlflow.start_run(
        run_name="tfidf-regressao-logistica",
        tags={
            "mlflow.user": "copiloto",
            "mlflow.source.name": "copiloto.treino",
            "mlflow.source.git.repoURL": "local",
            "mlflow.source.git.branch": "local",
        },
    ) as execucao:
        mlflow.log_params(parametros)
        mlflow.log_params({f"n_{nome}": valor for nome, valor in tamanhos.items()})
        treino = particoes.treino
        validacao = validar_no_treino(modelo, treino)
        modelo.fit(treino["texto"], treino["categoria"])
        resultado = avaliar(modelo, particoes)
        similaridade = auditar_similaridade(modelo, particoes)
        por_origem = {
            "sintetica" if sintetico else "original": avaliar_lote(modelo, lote)
            for sintetico, lote in particoes.teste.groupby("sintetico")
        }
        if similaridade["abaixo"]["n"]:
            mlflow.log_metric("f1_macro_abaixo_limiar", similaridade["abaixo"]["f1_macro"])
        mlflow.log_metrics(
            {
                "acuracia": resultado["acuracia"],
                "f1_macro": resultado["f1_macro"],
                "baseline_acuracia": resultado["baseline"]["acuracia"],
                "baseline_f1_macro": resultado["baseline"]["f1_macro"],
                "n_similares": similaridade["iguais_ou_acima"]["n"],
                **{
                    f"cv_{nome}_{resumo}": valor
                    for nome, estatisticas in validacao.items()
                    for resumo, valor in estatisticas.items()
                },
                **{f"f1_macro_{origem}": m["f1_macro"] for origem, m in por_origem.items()},
                **{f"f1_{nome}": m["f1"] for nome, m in resultado["por_classe"].items()},
            }
        )

        # O vocabulário fica no disco local mesmo com um servidor HTTP de rastreamento.
        arquivo = CAMINHO_MODELO.parent / "execucoes" / execucao.info.run_id / CAMINHO_MODELO.name
        arquivo.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(modelo, arquivo, compress=3)
        hash_modelo = hashlib.sha256(arquivo.read_bytes()).hexdigest()
        mlflow.log_param("sha256_modelo", hash_modelo)
        relatorio = {
            "experimento": EXPERIMENTO,
            "run_id": execucao.info.run_id,
            "sha256_modelo": hash_modelo,
            "parametros": parametros,
            "limpeza": dados.attrs["limpeza"],
            "particoes": tamanhos,
            "validacao_cruzada": validacao,
            "similaridade": similaridade,
            "por_origem": por_origem,
            **resultado,
        }
        copia = arquivo.with_name(RELATORIO.name)
        copia.write_text(
            json.dumps(relatorio, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        mlflow.log_artifact(str(copia))
    RELATORIO.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(arquivo, CAMINHO_MODELO)
    shutil.copyfile(copia, RELATORIO)
    return relatorio


if __name__ == "__main__":
    resultado = treinar()
    print(
        f"Execução {resultado['run_id']} | Acurácia {resultado['acuracia']:.4f} "
        f"| F1 macro {resultado['f1_macro']:.4f}"
    )
