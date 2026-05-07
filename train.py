from __future__ import annotations

import argparse
import json
from pathlib import Path
from difflib import get_close_matches

from ml_pipeline import save_model_bundle, train_from_csvs
from sample_data import generate_sample_datasets


DEFAULT_OIL_CSV = "data/oil_prices.csv"
DEFAULT_CONFLICT_CSV = "data/conflicts.csv"
DEFAULT_OPEC_CSV = "data/opec.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a LightGBM model to predict next-day crude oil prices."
    )

    parser.add_argument(
        "--oil-csv",
        default=DEFAULT_OIL_CSV,
        help="CSV with daily Brent/WTI prices.",
    )
    parser.add_argument(
        "--conflict-csv",
        default=DEFAULT_CONFLICT_CSV,
        help="CSV with geopolitical conflict events.",
    )
    parser.add_argument(
        "--opec-csv",
        default=DEFAULT_OPEC_CSV,
        help="CSV with OPEC production levels or policy decisions.",
    )
    parser.add_argument(
        "--usd-csv",
        default=None,
        help="Optional CSV with USD index or exchange-rate data.",
    )
    parser.add_argument(
        "--shock-csv",
        default=None,
        help="Optional CSV with dated geopolitical/supply shock events.",
    )
    parser.add_argument(
        "--news-csv",
        default=None,
        help="Optional CSV with dated oil news headlines or sentiment scores.",
    )

    parser.add_argument("--oil-date-column", default=None)
    parser.add_argument("--oil-price-column", default=None)
    parser.add_argument("--conflict-date-column", default=None)
    parser.add_argument("--conflict-intensity-column", default=None)
    parser.add_argument("--opec-date-column", default=None)
    parser.add_argument("--opec-production-column", default=None)
    parser.add_argument("--opec-policy-column", default=None)
    parser.add_argument("--usd-date-column", default=None)
    parser.add_argument("--usd-value-column", default=None)
    parser.add_argument("--shock-date-column", default=None)
    parser.add_argument("--shock-severity-column", default=None)
    parser.add_argument("--news-date-column", default=None)
    parser.add_argument("--news-sentiment-column", default=None)
    parser.add_argument("--news-text-column", default=None)

    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Chronological holdout share used for evaluation.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="LightGBM random seed.",
    )
    parser.add_argument(
        "--model-out",
        default="models/oil_price_model.joblib",
        help="Path where the trained joblib bundle will be saved.",
    )
    parser.add_argument(
        "--predictions-out",
        default="outputs/predictions.csv",
        help="Path for holdout predictions.",
    )
    parser.add_argument(
        "--importance-out",
        default="outputs/feature_importance.csv",
        help="Path for LightGBM feature importances.",
    )
    parser.add_argument(
        "--metrics-out",
        default="outputs/metrics.json",
        help="Path for evaluation metrics and resolved columns.",
    )
    parser.add_argument(
        "--recent-prices-out",
        default="outputs/recent_prices.csv",
        help="Path for recent merged oil prices used by the dashboard chart.",
    )
    parser.add_argument(
        "--performance-out",
        default="outputs/performance_by_year.csv",
        help="Path for yearly model performance tracking.",
    )
    return parser.parse_args()


def resolve_dataset_paths(args: argparse.Namespace) -> None:
    """Resolve common placeholder paths to files in the local data folder."""

    role_keywords = {
        "oil_csv": ("brent", "wti", "crude", "oilprice", "prices", "price"),
        "conflict_csv": ("gpr", "geopolitical", "conflict", "gdelt", "risk"),
        "opec_csv": ("opec", "production"),
        "usd_csv": ("usd", "dxy", "dollar", "exchange"),
        "shock_csv": ("shock", "event", "sanction", "war", "crisis"),
        "news_csv": ("news", "headline", "sentiment"),
    }
    available_csvs = list(Path("data").glob("*.csv")) if Path("data").exists() else []

    for attr in ("oil_csv", "conflict_csv", "opec_csv", "usd_csv", "shock_csv", "news_csv"):
        value = getattr(args, attr)
        if value is None:
            continue
        original = Path(value)
        if original.exists():
            continue

        original_name = original.name.lower()
        candidates = [
            Path("data") / original.name,
            Path(original.name),
        ]
        resolved = next((candidate for candidate in candidates if candidate.exists()), None)
        if not resolved:
            keywords = role_keywords[attr]
            role_matches = [
                path
                for path in available_csvs
                if any(keyword in path.name.lower() for keyword in keywords)
            ]
            if len(role_matches) == 1:
                resolved = role_matches[0]
            elif role_matches:
                close_match_names = get_close_matches(
                    original_name,
                    [path.name.lower() for path in role_matches],
                    n=1,
                    cutoff=0.35,
                )
                if close_match_names:
                    resolved = next(
                        path
                        for path in role_matches
                        if path.name.lower() == close_match_names[0]
                    )

        if resolved:
            setattr(args, attr, str(resolved))
            print(f"Resolved {original} -> {resolved}")


def ensure_default_datasets(args: argparse.Namespace) -> None:
    """Generate sample CSVs only when the user is using all default paths."""

    default_paths = {
        "oil": Path(DEFAULT_OIL_CSV),
        "conflict": Path(DEFAULT_CONFLICT_CSV),
        "opec": Path(DEFAULT_OPEC_CSV),
    }
    requested_paths = {
        "oil": Path(args.oil_csv),
        "conflict": Path(args.conflict_csv),
        "opec": Path(args.opec_csv),
    }

    missing_paths = [path for path in requested_paths.values() if not path.exists()]
    using_default_paths = requested_paths == default_paths
    all_default_paths_missing = all(not path.exists() for path in default_paths.values())

    if missing_paths and using_default_paths and all_default_paths_missing:
        print("Default CSV files were missing, so sample datasets are being created.")
        created = generate_sample_datasets(data_dir="data", seed=args.random_state)
        for dataset_name, path in created.items():
            print(f"Created {dataset_name} dataset: {path}")
        print("Replace files in data/ with real datasets when you are ready.")
        return

    if missing_paths:
        missing = ", ".join(str(path) for path in missing_paths)
        available = sorted(str(path) for path in Path("data").glob("*.csv"))
        available_message = (
            f" Available CSVs in data/: {', '.join(available)}."
            if available
            else " No CSV files were found in data/."
        )
        raise FileNotFoundError(
            "Dataset file not found: "
            f"{missing}. Check the path or pass --oil-csv, --conflict-csv, "
            "and --opec-csv with your actual CSV files."
            f"{available_message}"
        )


def main() -> None:
    args = parse_args()
    resolve_dataset_paths(args)
    ensure_default_datasets(args)

    # Run the complete pipeline: load, aggregate, merge, engineer, split, train.
    bundle, predictions_df, importance_df, merged_df = train_from_csvs(
        oil_path=args.oil_csv,
        conflict_path=args.conflict_csv,
        opec_path=args.opec_csv,
        usd_path=args.usd_csv,
        shock_path=args.shock_csv,
        news_path=args.news_csv,
        oil_date_col=args.oil_date_column,
        oil_price_col=args.oil_price_column,
        conflict_date_col=args.conflict_date_column,
        conflict_intensity_col=args.conflict_intensity_column,
        opec_date_col=args.opec_date_column,
        opec_production_col=args.opec_production_column,
        opec_policy_col=args.opec_policy_column,
        usd_date_col=args.usd_date_column,
        usd_value_col=args.usd_value_column,
        shock_date_col=args.shock_date_column,
        shock_severity_col=args.shock_severity_column,
        news_date_col=args.news_date_column,
        news_sentiment_col=args.news_sentiment_column,
        news_text_col=args.news_text_column,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    model_path = Path(args.model_out)
    predictions_path = Path(args.predictions_out)
    importance_path = Path(args.importance_out)
    metrics_path = Path(args.metrics_out)
    recent_prices_path = Path(args.recent_prices_out)
    performance_path = Path(args.performance_out)

    for output_path in (
        predictions_path,
        importance_path,
        metrics_path,
        recent_prices_path,
        performance_path,
    ):
        output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save model and analysis artifacts for reproducible dashboard inference.
    save_model_bundle(bundle, model_path)
    predictions_df.to_csv(predictions_path, index=False)
    importance_df.to_csv(importance_path, index=False)
    merged_df[["date", "price"]].tail(120).to_csv(recent_prices_path, index=False)
    performance_df = bundle.get("performance_by_year")
    if performance_df is not None:
        performance_df.to_csv(performance_path, index=False)

    metrics_payload = {
        **bundle["metrics"],
        "resolved_columns": bundle["resolved_columns"],
        "model_path": str(model_path),
        "predictions_path": str(predictions_path),
        "feature_importance_path": str(importance_path),
        "performance_by_year_path": str(performance_path),
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print("Training complete")
    print(f"RMSE: {bundle['metrics']['rmse']:.4f}")
    print(f"Train rows: {bundle['metrics']['train_rows']}")
    print(f"Test rows: {bundle['metrics']['test_rows']}")
    if bundle["metrics"].get("direction_accuracy") is not None:
        print(f"Direction accuracy: {bundle['metrics']['direction_accuracy']:.4f}")
    print(f"Model saved to: {model_path}")
    print(f"Predictions saved to: {predictions_path}")


if __name__ == "__main__":
    main()
