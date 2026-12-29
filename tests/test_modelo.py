import hashlib
import json
import multiprocessing
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from copiloto.dados import Particoes, preparar_dados
from copiloto.drift import carregar_treino
from copiloto.modelo import carregar_modelo, criar_modelo
from copiloto.treino import auditar_similaridade, avaliar, avaliar_lote


def test_modelo_recarregado_preserva_predicoes_e_probabilidades(tmp_path):
    textos = ["wifi sem sinal", "sem sinal no wifi", "pagar boleto", "pagar outro boleto"]
    modelo = criar_modelo().fit(textos, ["suporte_tecnico"] * 2 + ["financeiro"] * 2)
    consultas = ["Wi-Fi sem sinal", "pagar boleto"]
    probabilidades = modelo.predict_proba(consultas)
    arquivo = tmp_path / "modelo.joblib"
    joblib.dump(modelo, arquivo)
    recarregado = carregar_modelo(arquivo)
    assert recarregado.predict(consultas).tolist() == ["suporte_tecnico", "financeiro"]
    np.testing.assert_allclose(recarregado.predict_proba(consultas), probabilidades)


def test_avaliacao_usa_teste_reservado_e_baseline_da_maioria_do_treino():
    treino = pd.DataFrame(
        {
            "texto": ["boleto pago", "boleto pago hoje", "boleto pago ontem", "sem wifi", "wifi"],
            "categoria": ["financeiro"] * 3 + ["suporte_tecnico"] * 2,
        }
    )
    teste = pd.DataFrame(
        {
            "texto": ["boleto", "wifi caiu", "boleto duplicado"],
            "categoria": ["financeiro", "suporte_tecnico", "suporte_tecnico"],
        }
    )
    modelo = criar_modelo().fit(treino["texto"], treino["categoria"])
    lotes = Particoes(treino, teste, pd.DataFrame(), pd.DataFrame())
    resultado = avaliar(modelo, lotes)
    assert resultado["classes"] == ["financeiro", "suporte_tecnico"]
    assert resultado["matriz_confusao"] == [[1, 0], [1, 1]]
    assert resultado["acuracia"] == pytest.approx(2 / 3)
    assert resultado["f1_macro"] == pytest.approx(2 / 3)
    assert resultado["baseline"]["classe_majoritaria"] == "financeiro"
    assert resultado["baseline"]["acuracia"] == pytest.approx(1 / 3)


def test_f1_macro_mantem_classes_ausentes_e_separa_recortes_de_similaridade():
    treino = pd.DataFrame(
        {
            "texto": ["boleto pago hoje", "boleto pago ontem", "wifi caiu", "wifi lento"],
            "categoria": ["financeiro"] * 2 + ["suporte_tecnico"] * 2,
        }
    )
    teste = pd.DataFrame(
        {
            "texto": ["boleto pago hoje novamente", "boleto wifi", "wifi lento novamente"],
            "categoria": ["financeiro", "financeiro", "suporte_tecnico"],
        }
    )
    modelo = criar_modelo().fit(treino["texto"], treino["categoria"])
    assert avaliar_lote(modelo, teste.iloc[:1]) == {"n": 1, "acuracia": 1, "f1_macro": 0.5}
    assert avaliar_lote(modelo, teste.iloc[:0]) == {"n": 0, "acuracia": None, "f1_macro": None}
    auditoria = auditar_similaridade(
        modelo, Particoes(treino, teste, pd.DataFrame(), pd.DataFrame())
    )
    assert auditoria["abaixo"]["n"] == 1
    assert auditoria["iguais_ou_acima"] == {"n": 2, "acuracia": 1, "f1_macro": 1}


def _treinar_em_processo_isolado():
    """Evita compartilhar com a sessão do usuário o experimento e o cache SQLite do MLflow."""
    import mlflow

    from copiloto import treino

    bruto = pd.DataFrame(
        [
            (f"[customer] marcadorprivado {texto} {i}", categoria, True)
            for texto, categoria in [
                ("pagar boleto", "financeiro"),
                ("wifi caiu", "suporte_tecnico"),
            ]
            for i in range(20)
        ],
        columns=["text", "intent", "_synthetic"],
    )
    treino.carregar_dados = lambda: preparar_dados(bruto)
    resumo = treino.treinar()
    execucao = mlflow.get_run(resumo["run_id"])
    assert execucao.info.status == "FINISHED"
    assert execucao.data.metrics["acuracia"] == resumo["acuracia"] == 1
    assert execucao.data.metrics["f1_macro"] == resumo["f1_macro"] == 1
    assert execucao.data.metrics["cv_f1_macro_media"] == 1
    assert execucao.data.params["n_treino"] == "24"
    assert execucao.data.params["sha256_modelo"] == resumo["sha256_modelo"]
    artefatos = mlflow.MlflowClient().list_artifacts(resumo["run_id"])
    assert [item.path for item in artefatos] == ["treino.json"]
    assert "marcadorprivado" not in str(execucao.data)


@pytest.mark.integracao
def test_treino_registra_metricas_e_preserva_modelo_apenas_localmente(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    monkeypatch.setenv("MLFLOW_ENABLE_TELEMETRY", "false")
    monkeypatch.setenv("DO_NOT_TRACK", "1")
    for nome in ("MLFLOW_RUN_ID", "MLFLOW_EXPERIMENT_ID", "MLFLOW_EXPERIMENT_NAME"):
        monkeypatch.delenv(nome, raising=False)
    processo = multiprocessing.get_context("spawn").Process(target=_treinar_em_processo_isolado)
    processo.start()
    processo.join(timeout=120)
    if processo.is_alive():
        processo.terminate()
        processo.join()
        pytest.fail("Treino sintético excedeu o tempo limite")
    assert processo.exitcode == 0
    relatorio = Path("relatorios/treino.json").read_text(encoding="utf-8")
    assert "marcadorprivado" not in relatorio
    resumo = json.loads(relatorio)
    arquivo = Path("artefatos/modelo.joblib")
    assert resumo["sha256_modelo"] == hashlib.sha256(arquivo.read_bytes()).hexdigest()
    assert resumo["limpeza"]["n_final"] == 40
    modelo, origem = carregar_treino(arquivo, Path("relatorios/treino.json"))
    assert origem["run_id"] == resumo["run_id"]
    assert modelo.predict(["wifi caiu"]).tolist() == ["suporte_tecnico"]
