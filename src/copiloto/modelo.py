"""Pipeline único para treino e inferência local."""

from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from copiloto.dados import SEMENTE, normalizar

CAMINHO_MODELO = Path("artefatos/modelo.joblib")


def criar_modelo() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=normalizar,
                    stop_words="como da de do das dos ao aos".split(),
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            ("classificador", LogisticRegression(C=5, max_iter=500, random_state=SEMENTE)),
        ]
    )


def carregar_modelo(caminho: Path = CAMINHO_MODELO) -> Pipeline:
    """Carregue somente o artefato confiável produzido pelo treinamento local."""
    if not caminho.is_file():
        raise FileNotFoundError("Treine a triagem com python -m copiloto.treino.")
    return joblib.load(caminho)
