import json
import math
import sys

import pandas as pd
import pytest

from food_intelligence import train


ARTIFACT_NAMES = ("churn_model.joblib", "recommender.joblib", "elasticity.joblib", "metrics.json")


def fixture_tables(vary_prices):
    ref = train.reference_date()
    customers = [f"FICTICIO-{i}" for i in range(16)]
    rows = []
    for i, customer in enumerate(customers):
        price = 10 + i % 4 if vary_prices else 10
        rows.append((f"PASSADO-{i}", customer, "AMOSTRA", ref - pd.Timedelta(days=2),
                     100 // price, price))
        if i % 2 == 0:
            rows.append((f"FUTURO-{i}", customer, "AMOSTRA", ref,
                         100 // price, price))
    return {
        "products": pd.DataFrame({"product_id": ["AMOSTRA"], "category": ["Teste"]}),
        "customers": pd.DataFrame({"customer_id": customers, "signup_date": ref}),
        "orders": pd.DataFrame(rows, columns=[
            "order_id", "customer_id", "product_id", "order_date", "quantity", "unit_price",
        ]),
    }


def load_strict_json(value):
    def reject(constant):
        raise ValueError(f"Constante não é JSON: {constant}")

    return json.loads(value, parse_constant=reject)


@pytest.mark.parametrize("vary_prices", [False, True])
def test_training_entrypoint_publishes_strict_metrics(tmp_path, monkeypatch, capsys, vary_prices):
    data_dir = tmp_path / "data"
    artifacts_dir = tmp_path / "artifacts"
    pipeline = train.run_pipeline

    # Point the real command at fixture-only directories and the fixed synthetic generator.
    monkeypatch.setattr(train, "generate_dataset", lambda **_: fixture_tables(vary_prices))
    monkeypatch.setattr(train, "run_pipeline", lambda **kwargs: pipeline(
        data_dir=data_dir, artifacts_dir=artifacts_dir, **kwargs,
    ))
    monkeypatch.setattr(sys, "argv", ["food_intelligence.train", "--customers", "16", "--seed", "7"])

    train.main()

    file_metrics = load_strict_json((artifacts_dir / "metrics.json").read_text(encoding="utf-8"))
    cli_metrics = load_strict_json(capsys.readouterr().out.rsplit("Métricas:\n", 1)[1])
    assert cli_metrics == file_metrics
    if vary_prices:
        assert math.isfinite(file_metrics["elasticity_mean"])
    else:
        assert file_metrics["elasticity_mean"] is None
    assert math.isfinite(file_metrics["churn"]["roc_auc"])
    assert set(path.name for path in artifacts_dir.iterdir()) == set(ARTIFACT_NAMES)


def test_invalid_churn_metrics_preserve_previous_artifacts(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir()
    for name in ARTIFACT_NAMES:
        (artifacts_dir / name).write_bytes(b"amostra anterior")

    monkeypatch.setattr(train, "generate_dataset", lambda **_: fixture_tables(True))
    monkeypatch.setattr(train, "train_churn_model", lambda *_: (None, {"roc_auc": float("nan")}))
    with pytest.raises(ValueError):
        train.run_pipeline(n_customers=16, seed=7, data_dir=data_dir, artifacts_dir=artifacts_dir)
    assert {p.name: p.read_bytes() for p in artifacts_dir.iterdir()} == {
        name: b"amostra anterior" for name in ARTIFACT_NAMES
    }


@pytest.mark.parametrize("failed_name", ARTIFACT_NAMES)
@pytest.mark.parametrize("existing", [True, False])
def test_failed_final_replacement_restores_previous_generation(tmp_path, monkeypatch, failed_name, existing):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    previous = {name: ("versão anterior " + name).encode() for name in ARTIFACT_NAMES} if existing else {}
    for name, value in previous.items():
        (artifacts / name).write_bytes(value)
    replace = train.os.replace

    def fail_publication(source, target):
        if target == artifacts / failed_name:
            raise OSError("falha de publicação fictícia")
        return replace(source, target)

    monkeypatch.setattr(train, "generate_dataset", lambda **_: fixture_tables(False))
    monkeypatch.setattr(train.os, "replace", fail_publication)
    with pytest.raises(OSError, match="falha de publicação fictícia"):
        train.run_pipeline(n_customers=16, seed=7, data_dir=tmp_path / "data",
                           artifacts_dir=artifacts)
    assert {p.name: p.read_bytes() for p in artifacts.iterdir()} == previous


@pytest.mark.parametrize("failure_at", [1, 2, 3])
def test_serialization_failure_preserves_previous_artifacts(tmp_path, monkeypatch, failure_at):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    previous = {name: ("versão anterior " + name).encode() for name in ARTIFACT_NAMES}
    for name, content in previous.items():
        (artifacts / name).write_bytes(content)
    monkeypatch.setattr(train, "generate_dataset", lambda **_: fixture_tables(True))
    original_dump = train.joblib.dump
    calls = 0

    def fail_dump(value, path):
        nonlocal calls
        calls += 1
        if calls == failure_at:
            path.write_bytes(b"serializacao parcial")
            raise OSError("falha ficticia no modelo")
        return original_dump(value, path)

    monkeypatch.setattr(train.joblib, "dump", fail_dump)
    with pytest.raises(OSError, match="falha ficticia"):
        train.run_pipeline(n_customers=16, seed=7, data_dir=tmp_path / "data",
                           artifacts_dir=artifacts)
    assert calls == failure_at
    assert {p.name: p.read_bytes() for p in artifacts.iterdir()} == previous

def test_metrics_write_failure_keeps_all_previous_artifacts(tmp_path, monkeypatch):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    previous = {name: ("versão anterior " + name).encode() for name in ARTIFACT_NAMES}
    for name, content in previous.items():
        (artifacts / name).write_bytes(content)
    monkeypatch.setattr(train, "generate_dataset", lambda **_: fixture_tables(True))
    write_text = train.Path.write_text

    def fail_metrics(path, data, **kwargs):
        if path.suffix == ".json":
            path.write_bytes(b"relatorio parcial")
            raise OSError("falha ficticia no relatorio")
        return write_text(path, data, **kwargs)

    monkeypatch.setattr(train.Path, "write_text", fail_metrics)
    with pytest.raises(OSError, match="falha ficticia no relatorio"):
        train.run_pipeline(n_customers=16, seed=7, data_dir=tmp_path / "data",
                           artifacts_dir=artifacts)
    assert {p.name: p.read_bytes() for p in artifacts.iterdir()} == previous

def test_failed_rollback_keeps_recovery_copy(tmp_path, monkeypatch):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    previous = {name: ("anterior " + name).encode() for name in ARTIFACT_NAMES}
    for name, value in previous.items():
        (artifacts / name).write_bytes(value)
    replace = train.os.replace

    def fail_publication_and_restore(source, target):
        if target == artifacts / "metrics.json" or (
            target == artifacts / "churn_model.joblib" and source.parent.name.startswith(".recovery-")
        ):
            raise OSError("falha fictícia")
        return replace(source, target)

    monkeypatch.setattr(train, "generate_dataset", lambda **_: fixture_tables(False))
    monkeypatch.setattr(train.os, "replace", fail_publication_and_restore)
    with pytest.raises(RuntimeError, match="recuperação"):
        train.run_pipeline(n_customers=16, seed=7, data_dir=tmp_path / "data", artifacts_dir=artifacts)
    recovery, = artifacts.glob(".recovery-*")
    assert (recovery / "churn_model.joblib").read_bytes() == previous["churn_model.joblib"]
    for name in ARTIFACT_NAMES[1:]:
        assert (artifacts / name).read_bytes() == previous[name]

def test_nonregular_destination_rejected_before_publication(tmp_path, monkeypatch):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    original = artifacts / "churn_model.joblib"
    original.write_bytes(b"modelo anterior")
    (artifacts / "metrics.json").mkdir()
    monkeypatch.setattr(train, "generate_dataset", lambda **_: fixture_tables(False))
    with pytest.raises(ValueError, match="arquivo regular"):
        train.run_pipeline(n_customers=16, seed=7, data_dir=tmp_path / "data", artifacts_dir=artifacts)
    assert original.read_bytes() == b"modelo anterior"
    assert set(p.name for p in artifacts.iterdir()) == {"churn_model.joblib", "metrics.json"}
