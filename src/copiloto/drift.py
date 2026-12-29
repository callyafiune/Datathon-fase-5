"""Compara lotes de entrada e mede a perda de desempenho por truncamento."""

import hashlib
import json
import os
import re
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.utils.multiclass import unique_labels

from copiloto.dados import REVISAO, SEMENTE, SHA256_BASE, carregar_dados, dividir_dados, normalizar
from copiloto.modelo import CAMINHO_MODELO
from copiloto.treino import EXPERIMENTO, RELATORIO, versoes

LIMITE = 20
COLUNAS = ["caracteres", "palavras"]
ALFA = 0.05 / (2 * len(COLUNAS))  # Bonferroni para dois cenários e dois atributos.
FRACAO_ALERTA = 0.5
REAMOSTRAGENS = 10_000


def carregar_treino(caminho_modelo: Path, relatorio: Path) -> tuple[Pipeline, dict]:
    """Valida os artefatos locais confiáveis antes de desserializar os mesmos bytes."""
    try:
        dados = json.loads(relatorio.read_text(encoding="utf-8"))
        conteudo = caminho_modelo.read_bytes()
    except (OSError, ValueError):
        raise ValueError("Treino ausente ou ilegível. Execute python -m copiloto.treino.") from None

    versao = versoes()
    esperados = {
        "revisao_talkex": REVISAO,
        "sha256_talkex": SHA256_BASE,
        "semente": SEMENTE,
        "sha256_codigo": versao["sha256_codigo"],
        "sklearn": versao["sklearn"],
    }
    assinatura = hashlib.sha256(conteudo).hexdigest()
    if (
        not isinstance(dados, dict)
        or dados.get("experimento") != EXPERIMENTO
        or not isinstance(dados.get("run_id"), str)
        or not re.fullmatch("[0-9a-f]{32}", dados["run_id"])
        or dados.get("sha256_modelo") != assinatura
        or not isinstance(dados.get("parametros"), dict)
        or any(dados["parametros"].get(k) != v for k, v in esperados.items())
    ):
        raise ValueError("Treino incompatível com o monitor. Execute python -m copiloto.treino.")
    origem = {
        "run_id": dados["run_id"],
        "sha256_modelo": assinatura,
        "sha256_codigo": esperados["sha256_codigo"],
        "sha256_talkex": SHA256_BASE,
        "revisao_talkex": REVISAO,
        "semente_particoes": SEMENTE,
    }
    return joblib.load(BytesIO(conteudo)), origem


def degradar(textos: pd.Series) -> pd.Series:
    """Simula um canal que repassa só a prévia da mensagem."""
    return textos.str[:LIMITE].str.rstrip()


def atributos(textos: pd.Series) -> pd.DataFrame:
    """Somente contagens numéricas seguem para o Evidently."""
    return pd.DataFrame({"caracteres": textos.str.len(), "palavras": textos.str.split().str.len()})


def _comparar(referencia: pd.DataFrame, atual: pd.DataFrame, arquivo: Path, cenario: str) -> dict:
    os.environ["DO_NOT_TRACK"] = "1"
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    esquema = DataDefinition(numerical_columns=COLUNAS)
    preset = DataDriftPreset(
        columns=COLUNAS, method="ks", threshold=ALFA, drift_share=FRACAO_ALERTA
    )
    relatorio = Report([preset]).run(
        current_data=Dataset.from_pandas(atual.reset_index(drop=True), data_definition=esquema),
        reference_data=Dataset.from_pandas(
            referencia.reset_index(drop=True), data_definition=esquema
        ),
    )
    contagem, *metricas = relatorio.dict()["metrics"]
    resumo = {}
    for metrica in metricas:
        coluna = metrica["config"]["column"]
        p = float(metrica["value"])
        resumo[coluna] = {
            "media_referencia": float(referencia[coluna].mean()),
            "media_atual": float(atual[coluna].mean()),
            "d_ks": float(ks_2samp(referencia[coluna], atual[coluna]).statistic),
            "p_valor": p,
            "drift": p <= ALFA,
        }
    fracao = contagem["value"]["share"]
    # O painel nativo arredonda p muito pequeno para zero. Preserve o valor no JSON.
    titulo = f"Triagem de chamados · {cenario}"
    limiar = str(ALFA).replace(".", ",")
    cabecalho = (
        '<header lang="pt-BR" style="font:16px/1.5 system-ui;padding:20px 24px;'
        'background:#142c41;color:white">'
        f'<strong style="font-size:22px">{titulo}</strong><br>'
        f"Referência de {len(referencia)} chamados e lote atual de {len(atual)}. "
        f"Teste KS bilateral com p ≤ {limiar} por atributo. "
        f"Alerta a partir de {FRACAO_ALERTA:.0%} dos atributos. "
        '<a style="color:#ace3f6" href="drift.json">Resultados completos</a></header>'
    )
    html = relatorio.get_html_str(as_iframe=False)
    if "<head>" not in html or "<body>" not in html:
        raise ValueError("Estrutura HTML inesperada no painel do Evidently.")
    html = html.replace("<head>", f"<head><title>{titulo}</title>", 1)
    html = html.replace("<body>", "<body>" + cabecalho, 1)
    arquivo.write_text(html, encoding="utf-8")
    return {
        "n": len(atual),
        "drift": fracao >= FRACAO_ALERTA,
        "fracao_com_drift": fracao,
        "atributos": resumo,
    }


def _desempenho(modelo: Pipeline, controle: pd.DataFrame, degradado: pd.Series) -> dict:
    esperado = controle["categoria"].to_numpy()
    antes = np.asarray(modelo.predict(controle["texto"]))
    depois = np.asarray(modelo.predict(degradado))
    classes = unique_labels(esperado, antes, depois)

    def avaliar(previsto: np.ndarray) -> dict:
        return {
            "acuracia": accuracy_score(esperado, previsto),
            "f1_macro": f1_score(
                esperado, previsto, labels=classes, average="macro", zero_division=0
            ),
        }

    original = avaliar(antes)
    simulado = avaliar(depois)
    # Reamostrar as diferenças preserva o par de previsões de cada chamado.
    delta = (depois == esperado).astype(int) - (antes == esperado).astype(int)
    sorteio = np.random.default_rng(SEMENTE)
    medias = sorteio.choice(delta, size=(REAMOSTRAGENS, len(delta))).mean(axis=1)
    return {
        "controle": original,
        "degradado": simulado,
        "diferenca": {k: simulado[k] - original[k] for k in original},
        "acertos_perdidos": int((delta == -1).sum()),
        "acertos_ganhos": int((delta == 1).sum()),
        "ic95_diferenca_acuracia": np.quantile(medias, [0.025, 0.975]).tolist(),
        "reamostragens": REAMOSTRAGENS,
        "semente": SEMENTE,
    }


def gerar_relatorios(
    referencia: pd.DataFrame,
    controle: pd.DataFrame,
    modelo: Pipeline,
    destino: Path,
    *,
    origem: dict | None = None,
) -> dict:
    """Contrasta o mesmo lote antes e depois da falha com uma referência disjunta."""
    if referencia.empty or controle.empty:
        raise ValueError("Os lotes de referência e controle precisam de exemplos.")
    if set(referencia["texto"].map(normalizar)).intersection(controle["texto"].map(normalizar)):
        raise ValueError("Há sobreposição de textos entre referência e controle.")

    destino.mkdir(parents=True, exist_ok=True)
    base = atributos(referencia["texto"])
    truncado = degradar(controle["texto"])
    with TemporaryDirectory(dir=destino) as pasta:
        temporario = Path(pasta)
        resultado = {
            "origem": origem,
            "n_referencia": len(base),
            "limite_caracteres": LIMITE,
            "textos_alterados": int((truncado != controle["texto"]).sum()),
            "metodo": "KS bilateral de duas amostras",
            "limiar_p": ALFA,
            "limiar_fracao": FRACAO_ALERTA,
            "controle": _comparar(
                base,
                atributos(controle["texto"]),
                temporario / "controle.html",
                "Controle sem corte",
            ),
            "degradado": _comparar(
                base,
                atributos(truncado),
                temporario / "drift.html",
                f"Prévia de até {LIMITE} caracteres",
            ),
            "desempenho": _desempenho(modelo, controle, truncado),
        }
        (temporario / "drift.json").write_text(
            json.dumps(resultado, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        # A publicação só começa após o cálculo e a serialização de todos os resultados.
        for nome in ("controle.html", "drift.html", "drift.json"):
            (temporario / nome).replace(destino / nome)
    return resultado


if __name__ == "__main__":
    modelo, origem = carregar_treino(CAMINHO_MODELO, RELATORIO)
    lotes = dividir_dados(carregar_dados())
    resumo = gerar_relatorios(
        lotes.referencia,
        lotes.controle,
        modelo,
        Path("relatorios"),
        origem=origem,
    )
    for cenario in ("controle", "degradado"):
        fracao = resumo[cenario]["fracao_com_drift"]
        print(f"{cenario.capitalize()} | Atributos com drift {fracao:.0%}")
