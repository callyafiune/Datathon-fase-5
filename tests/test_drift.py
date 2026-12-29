import hashlib
import json

import joblib
import pandas as pd
import pytest

from copiloto import drift
from copiloto.dados import REVISAO, SEMENTE, SHA256_BASE
from copiloto.drift import atributos, degradar, gerar_relatorios
from copiloto.modelo import criar_modelo
from copiloto.treino import EXPERIMENTO, versoes


def test_truncamento_preserva_indices_e_remove_espaco_da_borda():
    original = pd.Series(["Olá!", "0123456789012345678 texto", "á" * 21], index=[9, 4, 7])
    esperado = pd.Series(["Olá!", "0123456789012345678", "á" * 20], index=[9, 4, 7])
    pd.testing.assert_series_equal(degradar(original), esperado)
    assert original[4] == "0123456789012345678 texto"


def test_atributos_contam_caracteres_e_palavras_sem_incluir_o_texto():
    lote = atributos(pd.Series(["á  b\tc\nd", "  ", "Wi-Fi!"]))
    assert lote.to_dict("list") == {"caracteres": [8, 2, 6], "palavras": [4, 0, 1]}
    assert all(pd.api.types.is_numeric_dtype(tipo) for tipo in lote.dtypes)


@pytest.fixture
def modelo():
    return criar_modelo().fit(
        ["pagar boleto", "pagar boleto hoje", "reiniciar roteador", "reiniciar meu roteador"],
        ["financeiro", "financeiro", "suporte_tecnico", "suporte_tecnico"],
    )


def lote_sintetico(prefixo):
    linhas = []
    for i in range(120):
        # O corte produz prévias de dois ou três termos, sem colunas constantes.
        codigo = f"{prefixo} X {i:03d}" if i % 3 else f"{prefixo}{i:03d}"
        texto = f"marcadorprivado {codigo} " + "teste " * (i % 12)
        if i % 2:
            linhas.append((texto + "reiniciar roteador", "suporte_tecnico"))
        else:
            linhas.append((texto + "pagar boleto", "financeiro"))
    return pd.DataFrame(linhas, columns=["texto", "categoria"])


def test_impede_sobreposicao_apos_normalizar(modelo, tmp_path):
    referencia = lote_sintetico("A")
    controle = lote_sintetico("B")
    referencia.loc[0, "texto"] = "O Wi-Fi não conecta!"
    controle.loc[1, "texto"] = "o wifi nao conecta"
    with pytest.raises(ValueError):
        gerar_relatorios(referencia, controle, modelo, tmp_path)
    assert not list(tmp_path.iterdir())


def test_evidently_detecta_truncamento_em_lotes_com_mesma_distribuicao(modelo, tmp_path):
    referencia = lote_sintetico("A")
    controle = lote_sintetico("B")
    resumo = gerar_relatorios(referencia, controle, modelo, tmp_path)
    assert resumo["controle"]["drift"] is False
    assert resumo["degradado"]["drift"] is True
    for cenario, esperado in [("controle", False), ("degradado", True)]:
        medidas = resumo[cenario]["atributos"]
        assert set(medidas) == {"caracteres", "palavras"}
        for medida in medidas.values():
            assert medida["drift"] is esperado
            assert medida["d_ks"] == (1 if esperado else 0)
            assert (medida["p_valor"] <= 0.0125) is esperado
    desempenho = resumo["desempenho"]
    assert desempenho["controle"]["acuracia"] == 1
    assert desempenho["controle"]["f1_macro"] == 1
    assert desempenho["degradado"]["acuracia"] == 0.5
    assert desempenho["degradado"]["f1_macro"] == pytest.approx(1 / 3)
    assert desempenho["diferenca"]["acuracia"] == -0.5
    assert desempenho["diferenca"]["f1_macro"] == pytest.approx(-2 / 3)
    assert desempenho["acertos_perdidos"] == 60
    assert desempenho["acertos_ganhos"] == 0
    inferior, superior = desempenho["ic95_diferenca_acuracia"]
    assert -1 <= inferior < -0.5 < superior < 0
    arquivo = (tmp_path / "drift.json").read_text(encoding="utf-8")
    assert json.loads(arquivo) == resumo
    assert "marcadorprivado" not in arquivo
    for nome, titulo in [
        ("controle.html", "Controle sem corte"),
        ("drift.html", "Prévia de até 20"),
    ]:
        html = (tmp_path / nome).read_text(encoding="utf-8")
        assert f"<title>Triagem de chamados · {titulo}" in html
        assert 'href="drift.json"' in html
        assert "marcadorprivado" not in html


def test_correcao_de_bonferroni_evita_alarme_com_p_entre_00125_e_005(modelo, tmp_path):
    def lote(prefixo, indices):
        # O tamanho cresce com o índice e o prefixo alterna para que o corte varie.
        textos = [prefixo + "xx" * (i % 2) + " " + "abc " * (i + 15) for i in indices]
        return pd.DataFrame({"texto": textos, "categoria": "financeiro"})

    base, atual = lote("R", range(100)), lote("C", range(3, 123))
    controle = gerar_relatorios(base, atual, modelo, tmp_path)["controle"]
    assert controle["n"] == 120
    assert controle["drift"] is False
    assert controle["fracao_com_drift"] == 0
    assert controle["atributos"]["palavras"]["media_atual"] == 78.5
    for medida in controle["atributos"].values():
        assert 0.0125 < medida["p_valor"] < 0.05
        assert medida["drift"] is False


def test_falha_de_avaliacao_preserva_os_relatorios_anteriores(modelo, tmp_path, monkeypatch):
    def falhar(*args):
        raise RuntimeError("falha simulada")

    monkeypatch.setattr(drift, "_desempenho", falhar)
    arquivos = ["controle.html", "drift.html", "drift.json"]
    for nome in arquivos:
        (tmp_path / nome).write_bytes(b"anterior")
    with pytest.raises(RuntimeError, match="falha simulada"):
        gerar_relatorios(lote_sintetico("A"), lote_sintetico("B"), modelo, tmp_path)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == dict.fromkeys(
        arquivos, b"anterior"
    )


@pytest.mark.parametrize(
    "campo",
    [
        "sha256_modelo",
        "experimento",
        "semente",
        "revisao_talkex",
        "sha256_talkex",
        "sha256_codigo",
        "sklearn",
    ],
)
def test_rejeita_origem_divergente_antes_de_carregar_modelo(campo, modelo, tmp_path, monkeypatch):
    arquivo = tmp_path / "modelo.joblib"
    joblib.dump(modelo, arquivo)
    relatorio = tmp_path / "treino.json"
    origem = {
        "experimento": EXPERIMENTO,
        "run_id": "a" * 32,
        "sha256_modelo": hashlib.sha256(arquivo.read_bytes()).hexdigest(),
        "parametros": {
            **versoes(),
            "revisao_talkex": REVISAO,
            "sha256_talkex": SHA256_BASE,
            "semente": SEMENTE,
        },
    }
    grupo = origem if campo in origem else origem["parametros"]
    grupo[campo] = 99 if campo == "semente" else "divergente"
    relatorio.write_text(json.dumps(origem), encoding="utf-8")
    monkeypatch.setattr(joblib, "load", lambda *args: pytest.fail("Origem sem validação"))
    with pytest.raises(ValueError):
        drift.carregar_treino(arquivo, relatorio)
