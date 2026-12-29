from io import BytesIO

import pandas as pd
import pytest

from copiloto.dados import dividir_dados, obter_base, preparar_dados, primeira_fala


@pytest.mark.parametrize("separador", [" ", "\r\n"])
def test_extrai_somente_a_primeira_fala_do_cliente(separador):
    conversa = separador.join(["[customer] Sem sinal.", "[agent] Reinicie.", "[customer] Voltou."])
    assert primeira_fala(conversa) == "Sem sinal."


def test_remove_duplicatas_normalizadas_e_todas_as_falas_com_rotulos_conflitantes():
    bruto = pd.DataFrame(
        [
            ("[customer] Sem Wi-Fi! [agent] Reinicie.", "suporte_tecnico", False),
            ("[customer] sem wifi", "suporte_tecnico", True),
            ("[customer] Fatura?", "financeiro", False),
            ("[customer] FATURA", "vendas", True),
            ("[agent] Olá!", "vendas", False),
            ("[customer]   [agent] Olá!", "vendas", False),
            (None, "financeiro", True),
            ("[customer] Sinal fraco", "  ", True),
            ("[customer] Falha na rede", "suporte_tecnico", None),
        ],
        columns=["text", "intent", "_synthetic"],
    )
    dados = preparar_dados(bruto)
    assert dados.to_dict("records") == [
        {"texto": "Sem Wi-Fi!", "categoria": "suporte_tecnico", "sintetico": False}
    ]
    assert dados.attrs["limpeza"] == {
        "n_bruto": 9,
        "formato_invalido": 2,
        "fala_vazia": 1,
        "metadados_invalidos": 2,
        "rotulos_conflitantes": 2,
        "duplicatas": 1,
        "n_final": 1,
    }


def test_particoes_reproduziveis_estratificadas_e_sem_sobreposicao():
    dados = pd.DataFrame(
        [
            {"texto": f"{categoria} {i}", "categoria": categoria, "sintetico": True}
            for categoria in ("suporte_tecnico", "financeiro")
            for i in range(20)
        ]
    )
    primeira, segunda = dividir_dados(dados), dividir_dados(dados)
    textos = []
    for nome, n in [("treino", 12), ("teste", 4), ("referencia", 2), ("controle", 2)]:
        lote = getattr(primeira, nome)
        pd.testing.assert_frame_equal(lote, getattr(segunda, nome))
        assert lote["categoria"].value_counts().to_dict() == {"suporte_tecnico": n, "financeiro": n}
        textos.extend(lote["texto"])
    assert sorted(textos) == sorted(dados["texto"])


def test_download_invalido_nao_substitui_cache(tmp_path, monkeypatch):
    arquivo = tmp_path / "base.parquet"
    arquivo.write_bytes(b"cache antigo")
    monkeypatch.setattr("copiloto.dados.urlopen", lambda url, timeout: BytesIO(b"incompleto"))
    with pytest.raises(ValueError, match="SHA-256"):
        obter_base(arquivo)
    assert arquivo.read_bytes() == b"cache antigo"
