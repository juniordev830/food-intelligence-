"""Pipeline de treinamento: dados -> features -> modelos -> artefatos.

Uso:
    python -m food_intelligence.train
    python -m food_intelligence.train --customers 1200 --seed 7

Ao final, a pasta `artifacts/` terá:
- churn_model.joblib   (modelo de churn)
- recommender.joblib   (matriz de similaridade entre produtos)
- elasticity.joblib    (elasticidade estimada por produto)
- metrics.json         (métricas para registrar o resultado do treino)
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
import os
import shutil
import stat
import tempfile
from pathlib import Path

import joblib
import pandas as pd

from food_intelligence import config
from food_intelligence.churn import train_churn_model
from food_intelligence.data_generator import generate_dataset, load_tables, save_tables
from food_intelligence.elasticity import estimate_elasticities
from food_intelligence.features import build_churn_labels, build_customer_features
from food_intelligence.recommender import build_similarity


def _atomic_publish(path: Path, write: Callable[[Path], object]) -> None:
    fd, filename = tempfile.mkstemp(dir=path.parent, suffix=path.suffix)
    os.close(fd)
    temporary = Path(filename)
    try:
        write(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_dump(value, path: Path) -> None:
    """Publish a complete artifact: readers see the old or new file, never a partial write."""
    _atomic_publish(path, lambda temporary: joblib.dump(value, temporary))


def _publish_generation(staging: Path, artifacts_dir: Path, names: tuple[str, ...]) -> None:
    """Restore replaced files on publication failure; assumes a single writer."""
    recovery = Path(tempfile.mkdtemp(dir=artifacts_dir, prefix=".recovery-"))
    backups = set()
    replaced = []
    retain_recovery = False
    try:
        # Take copies before replacing any destination. Never follow a
        # symbolic link or try to copy a special file as an artifact.
        for name in names:
            target = artifacts_dir / name
            try:
                info = target.lstat()
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("destino do artefato deve ser arquivo regular")
            shutil.copy2(target, recovery / name)
            backups.add(name)
        try:
            for name in names:
                os.replace(staging / name, artifacts_dir / name)
                replaced.append(name)
        except BaseException as failure:
            # Best effort: even one failed restore must not prevent the
            # remaining files from being restored.
            for name in reversed(replaced):
                try:
                    if name in backups:
                        os.replace(recovery / name, artifacts_dir / name)
                    else:
                        (artifacts_dir / name).unlink(missing_ok=True)
                except OSError:
                    retain_recovery = True
            if retain_recovery:
                raise RuntimeError(
                    "Falha na recuperação dos artefatos; mantenha a API parada. "
                    f"Cópias restantes em {recovery.name}."
                ) from failure
            raise
    finally:
        if not retain_recovery:
            shutil.rmtree(recovery)


def _metrics_json(metrics: dict) -> str:
    return json.dumps(metrics, indent=2, ensure_ascii=False, allow_nan=False)


def reference_date() -> pd.Timestamp:
    """Data de corte entre passado (features) e futuro (rótulo de churn).

    Escolhemos a data de forma que a janela futura caiba inteira dentro da simulação.
    """
    start = pd.Timestamp(config.SIMULATION_START)
    return start + pd.Timedelta(days=config.SIMULATION_DAYS - config.CHURN_WINDOW_DAYS)


def run_pipeline(
    n_customers: int = 800,
    seed: int = config.RANDOM_SEED,
    data_dir: Path = config.DATA_DIR,
    artifacts_dir: Path = config.ARTIFACTS_DIR,
) -> dict:
    """Executa o treino completo e devolve as métricas."""

    # 1) Dados: gera, salva em CSV e relê (simula a ingestão de dados reais)
    print("[1/5] Gerando dados sintéticos...")
    tables = generate_dataset(n_customers=n_customers, seed=seed)
    save_tables(tables, data_dir)
    data = load_tables(data_dir)
    orders, products = data["orders"], data["products"]

    # 2) Churn: features do passado + rótulo do futuro
    print("[2/5] Criando features e rótulo de churn...")
    ref = reference_date()
    X = build_customer_features(orders, products, ref)
    y = build_churn_labels(orders, X.index, ref)

    print("[3/5] Treinando modelo de churn...")
    churn_model, churn_metrics = train_churn_model(X, y, seed)

    # 3) Recomendação: matriz de similaridade entre produtos
    print("[4/5] Calculando similaridade entre produtos...")
    similarity = build_similarity(orders)

    # 4) Elasticidade: uma regressão por produto
    print("[5/5] Estimando elasticidade-preço...")
    elasticities = estimate_elasticities(orders)

    metrics = {
        "churn": churn_metrics,
        "reference_date": str(ref.date()),
        "n_orders": int(len(orders)),
        "n_products": int(len(products)),
        "elasticity_mean": None if elasticities.empty else round(float(elasticities["elasticity"].mean()), 4),
    }
    # Validate all metrics before replacing any artifacts from a previous run.
    encoded_metrics = _metrics_json(metrics)

    # Serialize the entire generation before touching any previously published
    # file. This protects the old generation from a failed dump or disk write.
    # Publication below is atomic per file, with best-effort rollback.
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=artifacts_dir, prefix=".training-") as directory:
        staging = Path(directory)
        models = {
            "churn_model.joblib": churn_model,
            "recommender.joblib": similarity,
            "elasticity.joblib": elasticities,
        }
        for name, value in models.items():
            atomic_dump(value, staging / name)
        _atomic_publish(
            staging / "metrics.json",
            lambda temporary: temporary.write_text(encoded_metrics, encoding="utf-8"),
        )
        _publish_generation(staging, artifacts_dir, (*models, "metrics.json"))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Treina os modelos do Food Intelligence.")
    parser.add_argument("--customers", type=int, default=800, help="número de clientes sintéticos")
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED, help="semente aleatória")
    args = parser.parse_args()

    metrics = run_pipeline(n_customers=args.customers, seed=args.seed)
    print("\nTreino concluído! Métricas:")
    print(_metrics_json(metrics))


if __name__ == "__main__":
    main()
