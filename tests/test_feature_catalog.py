import pandas as pd
import pytest

from food_intelligence.features import build_customer_features


REFERENCE = pd.Timestamp("2026-02-01")


def fake_orders():
    return pd.DataFrame({
        "customer_id": ["ficticio"] * 3,
        "order_id": ["pedido-a", "pedido-a", "pedido-b"],
        "order_date": pd.to_datetime(["2026-01-05", "2026-01-05", "2026-01-20"]),
        "product_id": ["produto-a", "sem-registro", "sem-categoria"],
        "quantity": [2, 1, 1],
        "unit_price": [10, 5, 3],
    })


@pytest.mark.parametrize("second_category", ["grupo-a", "grupo-b"])
def test_duplicate_product_is_rejected_before_aggregation(second_category):
    catalog = pd.DataFrame({
        "product_id": ["produto-a", "produto-a"],
        "category": ["grupo-a", second_category],
    })

    with pytest.raises(ValueError, match="products must have unique product_id values"):
        build_customer_features(fake_orders(), catalog, REFERENCE)


def test_unique_catalog_keeps_uncategorized_order_lines():
    catalog = pd.DataFrame({
        "product_id": ["produto-a", "sem-categoria"],
        "category": ["grupo-a", None],
    })

    row = build_customer_features(fake_orders(), catalog, REFERENCE).loc["ficticio"]
    assert row["frequency_90d"] == 2
    assert row["monetary_90d"] == 28
    assert row["avg_order_value"] == 14
    assert row["n_categories"] == 1
