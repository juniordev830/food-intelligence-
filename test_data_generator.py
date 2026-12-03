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
