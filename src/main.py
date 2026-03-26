"""
End-to-end training pipeline for customer churn classification.

Usage
-----
    # From the project root:
    conda activate churn
    python src/main.py                              # defaults
    python src/main.py --data data/raw/churn.csv    # custom path
    python src/main.py --n-iter 10                  # fewer tuning iterations
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ingestion import load_data
from validation import validate_data
from preprocessing import build_preprocessor, get_feature_lists
from features import split_data
from train import train_baseline, train_weighted_logreg, train_model_zoo, tune_xgboost
from evaluate import evaluate_model, compare_models
from inference import save_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a churn classification model end-to-end.")
    parser.add_argument(
        "--data", type=str,
        default=str(PROJECT_ROOT / "data" / "raw" / "churn.csv"),
        help="Path to the raw CSV file.",
    )
    parser.add_argument(
        "--model-dir", type=str,
        default=str(PROJECT_ROOT / "models"),
        help="Directory to save the final model.",
    )
    parser.add_argument(
        "--n-iter", type=int, default=20,
        help="Number of RandomizedSearchCV iterations for tuning.",
    )
    parser.add_argument(
        "--skip-tuning", action="store_true",
        help="Skip hyperparameter tuning (use default XGBoost from model zoo).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()

    # ── 1. Ingest ─────────────────────────────────────────────────────
    print("\n" + "=" * 52)
    print("  STEP 1 - Data Ingestion")
    print("=" * 52)
    df = load_data(args.data)
    print(f"  Loaded {len(df):,} rows x {df.shape[1]} columns from {args.data}")

    # ── 2. Validate ───────────────────────────────────────────────────
    print("\n" + "=" * 52)
    print("  STEP 2 - Data Validation")
    print("=" * 52)
    issues = validate_data(df)
    critical = [i for i in issues if i.startswith("CRITICAL")]
    if critical:
        print("  [FAIL] Critical validation failures -- aborting.")
        sys.exit(1)

    # ── 3. Feature discovery & split ──────────────────────────────────
    print("\n" + "=" * 52)
    print("  STEP 3 - Feature Split")
    print("=" * 52)
    num_features, cat_features = get_feature_lists(df)
    print(f"  Numeric  ({len(num_features)}): {num_features}")
    print(f"  Category ({len(cat_features)}): {cat_features}")

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    for name, y in [("Train", y_train), ("Val", y_val), ("Test", y_test)]:
        print(f"  {name:5s}  n={len(y):>7,}  churn={y.mean()*100:.2f}%")

    # ── 4. Baseline ───────────────────────────────────────────────────
    print("\n" + "=" * 52)
    print("  STEP 4 - Baseline (Logistic Regression)")
    print("=" * 52)
    baseline = train_baseline(X_train, y_train, num_features, cat_features)
    bl_metrics = evaluate_model(baseline, X_val, y_val, "Baseline - Val", plot=False)

    # ── 5. Weighted baseline ──────────────────────────────────────────
    print("\n" + "=" * 52)
    print("  STEP 5 - Weighted LogReg")
    print("=" * 52)
    weighted = train_weighted_logreg(X_train, y_train, num_features, cat_features)
    wt_metrics = evaluate_model(weighted, X_val, y_val, "Weighted LogReg - Val", plot=False)

    # ── 6. Model zoo ──────────────────────────────────────────────────
    print("\n" + "=" * 52)
    print("  STEP 6 - Model Zoo (RF / GBM / XGB)")
    print("=" * 52)
    zoo_pipes = train_model_zoo(X_train, y_train, num_features, cat_features)
    zoo_metrics = {}
    for name, pipe in zoo_pipes.items():
        zoo_metrics[name] = evaluate_model(pipe, X_val, y_val, f"{name} - Val", plot=False)

    # ── 7. Hyperparameter tuning ──────────────────────────────────────
    if args.skip_tuning:
        print("\n  >> Skipping tuning (--skip-tuning flag). Using default XGBoost.")
        best_model = zoo_pipes["XGBoost"]
        tuned_metrics = zoo_metrics["XGBoost"]
    else:
        print("\n" + "=" * 52)
        print("  STEP 7 - Hyperparameter Tuning")
        print("=" * 52)
        best_model, search = tune_xgboost(
            X_train, y_train, num_features, cat_features, n_iter=args.n_iter,
        )
        tuned_metrics = evaluate_model(best_model, X_val, y_val, "Tuned XGBoost - Val", plot=False)

    # ── 8. Comparison table ───────────────────────────────────────────
    print("\n" + "=" * 52)
    print("  STEP 8 - Validation Comparison")
    print("=" * 52)
    all_results = {
        "Baseline LogReg": bl_metrics,
        "Weighted LogReg": wt_metrics,
        **zoo_metrics,
        "Tuned XGBoost": tuned_metrics,
    }
    comp = compare_models(all_results)
    print(comp.round(4).to_string())

    # ── 9. Final test-set evaluation ──────────────────────────────────
    print("\n" + "=" * 52)
    print("  STEP 9 - Final Test-Set Evaluation")
    print("=" * 52)
    evaluate_model(best_model, X_test, y_test, "FINAL - Test Set", plot=False)

    # ── 10. Save ──────────────────────────────────────────────────────
    print("\n" + "=" * 52)
    print("  STEP 10 - Save Model")
    print("=" * 52)
    model_path = Path(args.model_dir) / "best_model.joblib"
    save_model(best_model, model_path)

    elapsed = time.time() - t0
    print(f"\n{'='*52}")
    print(f"  Pipeline complete in {elapsed:.1f}s")
    print(f"  Model saved -> {model_path}")
    print(f"{'='*52}")


if __name__ == "__main__":
    main()
