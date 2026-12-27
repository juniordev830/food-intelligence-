"""Testes do gerador de dados sintéticos."""

import pandas as pd
import pytest

from food_intelligence.data_generator import generate_dataset


def _small(seed: int = 1) -> dict:
    return generate_dataset(n_customers=30, n_products=10, seed=seed)


def test_tabelas_tem_as_colunas_esperadas():
    tables = _small()
    assert set(tables["orders"].columns) == {
        "order_id", "customer_id", "product_id", "order_date", "quantity", "unit_price",
    }
    assert set(tables["customers"].columns) == {"customer_id", "segment", "region", "signup_date"}
    assert len(tables["products"]) == 10
    assert len(tables["customers"]) == 30


def test_dados_sem_nulos_e_com_valores_validos():
    orders = _small()["orders"]
    assert orders.isna().sum().sum() == 0
    assert (orders["quantity"] >= 1).all()
    assert (orders["unit_price"] > 0).all()


def test_mesma_seed_gera_exatamente_os_mesmos_dados():
    a = _small(seed=3)["orders"]
    b = _small(seed=3)["orders"]
    pd.testing.assert_frame_equal(a, b)


def test_seeds_diferentes_geram_dados_diferentes():
    a = _small(seed=3)["orders"]
    c = _small(seed=4)["orders"]
    assert not a.equals(c)


def test_cliente_so_compra_depois_do_cadastro():
    tables = _small(seed=2)
    merged = tables["orders"].merge(tables["customers"], on="customer_id")
    assert (merged["order_date"] >= merged["signup_date"]).all()

@pytest.mark.parametrize("n_products", [1, 2, 3])
def test_catalogo_pequeno_gera_pedidos_reproduziveis(n_products):
    args = {"n_customers": 4, "n_products": n_products, "seed": 42}
    tables = generate_dataset(**args)
    assert len(tables["products"]) == n_products
    assert not tables["orders"].empty
    assert set(tables["orders"]["product_id"]) <= set(tables["products"]["product_id"])
    pd.testing.assert_frame_equal(tables["orders"], generate_dataset(**args)["orders"])


@pytest.mark.parametrize("name", ["n_customers", "n_products"])
@pytest.mark.parametrize("invalid_count", [0, -1, True, 1.5])
def test_quantidade_invalida_tem_mensagem_clara(name, invalid_count):
    with pytest.raises(ValueError, match=name):
        generate_dataset(**{name: invalid_count})

def test_csv_serialization_failure_preserves_previous_generation(tmp_path, monkeypatch):
    from food_intelligence.data_generator import save_tables

    old = _small(seed=1)
    save_tables(old, tmp_path)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    original = pd.DataFrame.to_csv

    def fail_orders(frame, path, **kwargs):
        if path.name == "orders.csv":
            path.write_bytes(b"partial fixture")
            raise OSError("synthetic write failure")
        return original(frame, path, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_csv", fail_orders)
    with pytest.raises(OSError, match="synthetic write failure"):
        save_tables(_small(seed=2), tmp_path)
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


def test_csv_publish_failure_restores_previous_generation(tmp_path, monkeypatch):
    import os
    from food_intelligence.data_generator import save_tables

    save_tables(_small(seed=1), tmp_path)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    original = os.replace

    def fail_orders(source, target):
        if target == tmp_path / "orders.csv":
            raise OSError("synthetic publication failure")
        return original(source, target)

    monkeypatch.setattr(os, "replace", fail_orders)
    with pytest.raises(OSError, match="synthetic publication failure"):
        save_tables(_small(seed=2), tmp_path)
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


def test_csv_symlink_destination_refused_before_publication(tmp_path):
    from food_intelligence.data_generator import save_tables

    target = tmp_path / "outside.csv"
    target.write_bytes(b"preserve fixture")
    data = tmp_path / "data"
    data.mkdir()
    (data / "orders.csv").symlink_to(target)
    with pytest.raises(ValueError, match="arquivo regular"):
        save_tables(_small(seed=2), data)
    assert target.read_bytes() == b"preserve fixture"
    assert (data / "orders.csv").is_symlink()
    assert list(data.iterdir()) == [data / "orders.csv"]


def test_csv_generation_rejects_unknown_names_before_writing(tmp_path):
    from food_intelligence.data_generator import save_tables

    target = tmp_path / "data"
    tables = _small(seed=1)
    tables["../outside"] = tables["products"]
    with pytest.raises(ValueError, match="três tabelas"):
        save_tables(tables, target)
    assert not target.exists()
    assert not (tmp_path / "outside.csv").exists()


def test_csv_concurrent_edit_during_backup_is_not_overwritten(tmp_path, monkeypatch):
    import shutil
    from food_intelligence.data_generator import save_tables

    save_tables(_small(seed=1), tmp_path)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    original = shutil.copy2

    def concurrent_edit(source, target):
        result = original(source, target)
        if source.name == "products.csv":
            source.write_bytes(b"concurrent fixture")
        return result

    monkeypatch.setattr(shutil, "copy2", concurrent_edit)
    with pytest.raises(RuntimeError, match="alterado"):
        save_tables(_small(seed=2), tmp_path)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {
        **before, "products.csv": b"concurrent fixture"
    }


def test_csv_rollback_preserves_external_edit_and_keeps_backup(tmp_path, monkeypatch):
    import os
    from food_intelligence.data_generator import save_tables

    save_tables(_small(seed=1), tmp_path)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    original = os.replace

    def concurrent_edit(source, target):
        if target == tmp_path / "orders.csv":
            (tmp_path / "products.csv").write_bytes(b"concurrent fixture")
            raise OSError("synthetic publication failure")
        return original(source, target)

    monkeypatch.setattr(os, "replace", concurrent_edit)
    with pytest.raises(RuntimeError, match="recuperação"):
        save_tables(_small(seed=2), tmp_path)
    assert (tmp_path / "products.csv").read_bytes() == b"concurrent fixture"
    assert (tmp_path / "customers.csv").read_bytes() == before["customers.csv"]
    assert (tmp_path / "orders.csv").read_bytes() == before["orders.csv"]
    recovery, = tmp_path.glob(".recovery-*")
    assert (recovery / "products.csv").read_bytes() == before["products.csv"]


def test_csv_external_edit_during_successful_replacement_is_reported(tmp_path, monkeypatch):
    import os
    from food_intelligence.data_generator import save_tables

    save_tables(_small(seed=1), tmp_path)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    original = os.replace

    def concurrent_edit(source, target):
        original(source, target)
        if target == tmp_path / "orders.csv" and source.parent.name.startswith(".dataset-"):
            (tmp_path / "products.csv").write_bytes(b"concurrent fixture")

    monkeypatch.setattr(os, "replace", concurrent_edit)
    with pytest.raises(RuntimeError, match="recuperação"):
        save_tables(_small(seed=2), tmp_path)
    assert (tmp_path / "products.csv").read_bytes() == b"concurrent fixture"
    assert (tmp_path / "customers.csv").read_bytes() == before["customers.csv"]
    assert (tmp_path / "orders.csv").read_bytes() == before["orders.csv"]
    recovery, = tmp_path.glob(".recovery-*")
    assert (recovery / "products.csv").read_bytes() == before["products.csv"]
