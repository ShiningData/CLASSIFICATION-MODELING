"""
Inference module — load a saved model and predict on a single record or a CSV dataset.

Usage (single record):
    python src/inference.py single \
        --model models/best_model.joblib \
        --creditscore 650 --geography France --gender Female \
        --age 45 --tenure 3 --balance 125000 --numofproducts 1 \
        --hascrcard 1 --isactivemember 0 --estimatedsalary 80000

Usage (batch dataset):
    python src/inference.py batch \
        --model models/best_model.joblib \
        --input data/raw/churn.csv \
        --output data/processed/predictions.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ingestion import load_data


# ── Core helpers ──────────────────────────────────────────────────────


def save_model(model, path: str | Path) -> Path:
    """Persist the full pipeline (preprocessor + model) to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    print(f"Model saved -> {path}")
    return path


def load_model(path: str | Path):
    """Load a previously saved pipeline."""
    model = joblib.load(path)
    print(f"Model loaded <- {path}")
    return model


def predict_one(record: dict, model=None, model_path: str | Path | None = None) -> dict:
    """Predict churn for a single customer record.

    Parameters
    ----------
    record : dict
        Feature values in their raw (pre-transform) form.
    model : fitted sklearn Pipeline, optional
        If None, the model is loaded from *model_path*.
    model_path : str or Path, optional
        Fallback path to a joblib file when *model* is not provided.

    Returns
    -------
    dict with ``churn_probability`` (float) and ``prediction`` (0 or 1).
    """
    if model is None:
        if model_path is None:
            raise ValueError("Provide either model or model_path.")
        model = joblib.load(model_path)

    df_input = pd.DataFrame([record])
    proba = model.predict_proba(df_input)[0, 1]
    label = int(proba >= 0.5)
    return {"churn_probability": round(float(proba), 4), "prediction": label}


def predict_dataset(
    input_path: str | Path,
    model=None,
    model_path: str | Path | None = None,
    output_path: str | Path | None = None,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Score every row in a CSV and optionally write results to disk.

    The output dataframe contains the original columns plus:
      - ``churn_probability``  (float, model's predicted P(Exited=1))
      - ``churn_prediction``   (int, 1 if probability >= threshold)

    Parameters
    ----------
    input_path : path to a CSV with the same feature columns used in training.
    model : fitted sklearn Pipeline (optional).
    model_path : fallback path to a joblib file.
    output_path : if provided, saves the scored dataframe to this CSV.
    threshold : decision threshold (default 0.5).

    Returns
    -------
    pd.DataFrame with predictions appended.
    """
    if model is None:
        if model_path is None:
            raise ValueError("Provide either model or model_path.")
        model = joblib.load(model_path)

    df = load_data(input_path)

    target_col = "exited"
    has_target = target_col in df.columns
    if has_target:
        X = df.drop(columns=[target_col])
    else:
        X = df

    probas = model.predict_proba(X)[:, 1]
    df["churn_probability"] = probas.round(4)
    df["churn_prediction"] = (probas >= threshold).astype(int)

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"Predictions saved -> {output_path}  ({len(df):,} rows)")

    pos = (df["churn_prediction"] == 1).sum()
    print(f"  Predicted churners: {pos:,} / {len(df):,} ({pos / len(df) * 100:.1f}%)")

    return df


# ── CLI ───────────────────────────────────────────────────────────────


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Churn model inference — single record or full dataset.",
    )
    parser.add_argument(
        "--model", type=str,
        default=str(PROJECT_ROOT / "models" / "best_model.joblib"),
        help="Path to the saved model joblib file.",
    )
    sub = parser.add_subparsers(dest="mode", help="Inference mode")

    # ── single ────────────────────────────────────────────────────────
    sp = sub.add_parser("single", help="Predict for one customer record.")
    sp.add_argument("--creditscore", type=float, required=True)
    sp.add_argument("--geography", type=str, required=True)
    sp.add_argument("--gender", type=str, required=True)
    sp.add_argument("--age", type=float, required=True)
    sp.add_argument("--tenure", type=int, required=True)
    sp.add_argument("--balance", type=float, required=True)
    sp.add_argument("--numofproducts", type=int, required=True)
    sp.add_argument("--hascrcard", type=float, required=True)
    sp.add_argument("--isactivemember", type=float, required=True)
    sp.add_argument("--estimatedsalary", type=float, required=True)

    # ── batch ─────────────────────────────────────────────────────────
    bp = sub.add_parser("batch", help="Score an entire CSV dataset.")
    bp.add_argument("--input", type=str, required=True, help="Input CSV path.")
    bp.add_argument("--output", type=str, default=None, help="Output CSV path (optional).")
    bp.add_argument("--threshold", type=float, default=0.5, help="Decision threshold.")

    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.mode is None:
        parser.print_help()
        sys.exit(1)

    if args.mode == "single":
        record = {
            "creditscore": args.creditscore,
            "geography": args.geography,
            "gender": args.gender,
            "age": args.age,
            "tenure": args.tenure,
            "balance": args.balance,
            "numofproducts": args.numofproducts,
            "hascrcard": args.hascrcard,
            "isactivemember": args.isactivemember,
            "estimatedsalary": args.estimatedsalary,
        }
        result = predict_one(record, model_path=args.model)
        print(f"\n  Churn probability : {result['churn_probability']}")
        print(f"  Prediction        : {'CHURN' if result['prediction'] == 1 else 'STAY'}")

    elif args.mode == "batch":
        output = args.output
        if output is None:
            output = str(PROJECT_ROOT / "data" / "processed" / "predictions.csv")
        predict_dataset(
            input_path=args.input,
            model_path=args.model,
            output_path=output,
            threshold=args.threshold,
        )


if __name__ == "__main__":
    main()
