import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from food_intelligence.api import create_app


@pytest.fixture
def client(tmp_path):
    ids = ["BASE", "A", "B", "C"]
    values = [[1, 0.8, 0.5, 0], [0.8, 1, 0, 0], [0.5, 0, 1, 0], [0, 0, 0, 1]]
    joblib.dump(pd.DataFrame(values, index=ids, columns=ids), tmp_path / "recommender.joblib")
    with TestClient(create_app(tmp_path)) as http:
        yield http


def test_exclui_antes_do_limite_e_nao_muda_requisicoes_sem_filtro(client):
    payload = {"purchased_product_ids": ["BASE"], "top_n": 1}
    normal = client.post("/recommendations", json=payload)
    assert normal.status_code == 200
    assert normal.json() == {"recommendations": [{"product_id": "A", "score": 0.8}]}

    filtrado = client.post("/recommendations", json={
        **payload, "excluded_product_ids": [" A ", "A", "FORA-DO-CATALOGO"],
    })
    assert filtrado.status_code == 200
    assert filtrado.json() == {"recommendations": [{"product_id": "B", "score": 0.5}]}
    assert client.post("/recommendations", json=payload).json() == normal.json()


def test_exclusoes_podem_remover_todos_os_candidatos_sem_mudar_validacao_de_compras(client):
    dados = {"purchased_product_ids": ["BASE"], "excluded_product_ids": ["A", "B", "BASE"]}
    resposta = client.post("/recommendations", json=dados)
    assert resposta.status_code == 200
    assert resposta.json() == {"recommendations": []}
    dados["purchased_product_ids"] = ["FORA-DO-CATALOGO"]
    resposta = client.post("/recommendations", json=dados)
    assert resposta.status_code == 404


@pytest.mark.parametrize("ids", [["  "], ["a" * 101], ["A"] * 501])
def test_valida_ids_excluidos(client, ids):
    resposta = client.post("/recommendations", json={
        "purchased_product_ids": ["BASE"], "excluded_product_ids": ids,
    })
    assert resposta.status_code == 422
