"""Testes da API usando o TestClient (sem precisar subir o servidor)."""

import os

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from food_intelligence.api import ModelStore, create_app

CHURN_PAYLOAD = {
    "recency_days": 10,
    "frequency_90d": 4,
    "monetary_90d": 1500.0,
    "avg_order_value": 375.0,
    "n_categories": 3,
    "tenure_days": 400,
}


@pytest.fixture(scope="module")
def client(artifacts_dir):
    return TestClient(create_app(artifacts_dir))


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ready_requires_all_model_artifacts_to_load(client):
    response = client.get("/ready")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "models": {"churn_model": True, "recommender": True, "elasticity": True},
        "training_hint": None,
    }


def test_ready_reports_missing_or_invalid_artifacts(tmp_path):
    (tmp_path / "churn_model.joblib").write_bytes(b"")
    response = TestClient(create_app(tmp_path)).get("/ready")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "degraded"
    assert body["models"] == {
        "churn_model": False,
        "recommender": False,
        "elasticity": False,
    }
    assert "food_intelligence.train" in body["training_hint"]


def test_churn_retorna_probabilidade_e_risco(client):
    response = client.post("/churn/predict", json=CHURN_PAYLOAD)
    body = response.json()

    assert response.status_code == 200
    assert 0 <= body["churn_probability"] <= 1
    assert body["risk_level"] in {"baixo", "médio", "alto"}
    assert body["will_churn"] == (body["churn_probability"] >= 0.5)


def test_churn_rejeita_valores_invalidos(client):
    response = client.post("/churn/predict", json={**CHURN_PAYLOAD, "recency_days": -1})
    assert response.status_code == 422  # erro de validação do Pydantic


def test_recomendacoes_retornam_top_n(client):
    response = client.post(
        "/recommendations", json={"purchased_product_ids": ["P000"], "top_n": 3}
    )
    body = response.json()

    assert response.status_code == 200
    assert len(body["recommendations"]) == 3
    assert "P000" not in [item["product_id"] for item in body["recommendations"]]


def test_recomendacao_com_produto_desconhecido_retorna_404(client):
    response = client.post("/recommendations", json={"purchased_product_ids": ["XXX"]})
    assert response.status_code == 404


def test_elasticidade_aumento_de_preco_reduz_quantidade(client):
    response = client.post(
        "/elasticity/simulate",
        json={"product_id": "P000", "current_price": 10.0, "new_price": 11.0, "current_quantity": 100.0},
    )
    body = response.json()

    assert response.status_code == 200
    assert body["elasticity"] < 0
    assert body["predicted_quantity"] < 100



def test_recomendacoes_normalizam_espacos_em_ids(client):
    response = client.post(
        "/recommendations", json={"purchased_product_ids": [" P000 "], "top_n": 3}
    )
    assert response.status_code == 200
    assert len(response.json()["recommendations"]) == 3
    assert "P000" not in [item["product_id"] for item in response.json()["recommendations"]]


def test_recomendacoes_rejeitam_id_vazio_ou_so_com_espacos(client):
    response = client.post(
        "/recommendations", json={"purchased_product_ids": ["   "]}
    )
    assert response.status_code == 422


def test_elasticidade_normaliza_id_do_produto(client):
    response = client.post(
        "/elasticity/simulate",
        json={
            "product_id": " P000 ",
            "current_price": 10.0,
            "new_price": 11.0,
            "current_quantity": 100.0,
        },
    )
    assert response.status_code == 200
    assert response.json()["product_id"] == "P000"


def test_elasticidade_rejeita_id_vazio_ou_so_com_espacos(client):
    response = client.post(
        "/elasticity/simulate",
        json={
            "product_id": "   ",
            "current_price": 10.0,
            "new_price": 11.0,
            "current_quantity": 100.0,
        },
    )
    assert response.status_code == 422


def test_sem_modelos_treinados_a_api_responde_503(tmp_path):
    empty_client = TestClient(create_app(tmp_path))
    response = empty_client.post("/churn/predict", json=CHURN_PAYLOAD)
    assert response.status_code == 503
    assert "food_intelligence.train" in response.json()["detail"]



def test_elasticidade_responde_503_e_recupera_apos_falha_de_leitura(tmp_path, monkeypatch):
    artifact = tmp_path / "elasticity.joblib"
    joblib.dump(pd.DataFrame({"elasticity": [-1.5]}, index=["P000"]), artifact)
    client = TestClient(create_app(tmp_path))
    payload = {"product_id": "P000", "current_price": 10, "new_price": 11, "current_quantity": 100}

    def unreadable(path):
        raise PermissionError("erro de leitura: " + str(path))

    with monkeypatch.context() as patch:
        patch.setattr(joblib, "load", unreadable)
        response = client.post("/elasticity/simulate", json=payload)
    assert response.status_code == 503
    assert response.json() == {"detail": "Modelo temporariamente indisponível para leitura."}
    assert client.post("/elasticity/simulate", json=payload).status_code == 200


def test_model_store_reloads_artifact_when_file_changes(tmp_path):
    artifact = tmp_path / "sample.joblib"
    joblib.dump({"version": 1}, artifact)
    store = ModelStore(tmp_path)

    assert store.get("sample") == {"version": 1}
    previous_stat = artifact.stat()

    joblib.dump({"version": 2}, artifact)
    os.utime(
        artifact,
        ns=(previous_stat.st_atime_ns, previous_stat.st_mtime_ns + 1_000_000_000),
    )

    assert store.get("sample") == {"version": 2}


@pytest.mark.parametrize("ligacao, esperado", [
    (0.0, []),
    (0.5, [{"product_id": "A", "score": 0.5}, {"product_id": "B", "score": 0.5}]),
])
def test_recomendacoes_nao_completam_lista_sem_evidencia_e_desempatam_por_id(tmp_path, ligacao, esperado):
    ids = ["BASE", "B", "A", "SEM_RELACAO"]
    matriz = pd.DataFrame(
        [[1, ligacao, ligacao, 0], [ligacao, 1, 0, 0], [ligacao, 0, 1, 0], [0, 0, 0, 1]],
        index=ids, columns=ids,
    )
    joblib.dump(matriz, tmp_path / "recommender.joblib")
    with TestClient(create_app(tmp_path)) as test_client:
        resposta = test_client.post(
            "/recommendations", json={"purchased_product_ids": ["BASE", "BASE"], "top_n": 3},
        )
    assert resposta.status_code == 200
    assert resposta.json() == {"recommendations": esperado}


def test_recommendations_reload_when_artifact_is_replaced_with_same_mtime_and_size(tmp_path):
    ids = ["A", "B"]
    artifact = tmp_path / "recommender.joblib"
    candidate = tmp_path / "candidate.joblib"
    for path, score in ((artifact, 0.25), (candidate, 0.75)):
        joblib.dump(pd.DataFrame([[1, score], [score, 1]], index=ids, columns=ids), path)
    request = {"purchased_product_ids": ["A"]}
    with TestClient(create_app(tmp_path)) as client:
        response = client.post("/recommendations", json=request)
        assert response.status_code == 200
        assert response.json()["recommendations"] == [{"product_id": "B", "score": 0.25}]
        previous = artifact.stat()
        os.utime(candidate, ns=(previous.st_atime_ns, previous.st_mtime_ns))
        candidate.replace(artifact)
        current = artifact.stat()
        assert (current.st_mtime_ns, current.st_size) == (previous.st_mtime_ns, previous.st_size)
        response = client.post("/recommendations", json=request)
        assert response.status_code == 200
        assert response.json()["recommendations"] == [{"product_id": "B", "score": 0.75}]
