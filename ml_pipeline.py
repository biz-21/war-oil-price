from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.metrics import mean_squared_error


DATE_CANDIDATES = (
    "date",
    "Date",
    "DATE",
    "observation_date",
    "day",
    "timestamp",
    "year",
    "Year",
    "YEAR",
)

PRICE_CANDIDATES = (
    "price",
    "Price",
    "close",
    "Close",
    "value",
    "Value",
    "brent",
    "Brent",
    "wti",
    "WTI",
    "oil_price",
    "OilPrice",
)

CONFLICT_INTENSITY_CANDIDATES = (
    "GPRD",
    "gprd",
    "GPRD_MA7",
    "GPRD_MA30",
    "GPRD_ACT",
    "GPRD_THREAT",
    "geopolitical_risk",
    "geopolitical_risk_index",
    "event_intensity",
    "intensity",
    "severity",
    "fatalities",
    "casualties",
    "deaths",
    "GoldsteinScale",
    "goldstein_scale",
    "NormalizedEvents1000",
    "event_count",
    "SumEvents",
    "TotalEvents",
    "SumNumMentions",
)

PRODUCTION_CANDIDATES = (
    "OPEC Oil Production (Mb/d)",
    "opec_oil_production",
    "production_level",
    "production",
    "opec_production",
    "output",
    "supply",
    "barrels_per_day",
    "mbpd",
    "value",
    "Value",
)

POLICY_CANDIDATES = (
    "policy_indicator",
    "policy",
    "decision",
    "opec_policy",
    "action",
)

USD_INDEX_CANDIDATES = (
    "usd_index",
    "dxy",
    "DXY",
    "usdx",
    "USDX",
    "dollar_index",
    "close",
    "Close",
    "price",
    "Price",
    "value",
    "Value",
)

SHOCK_SEVERITY_CANDIDATES = (
    "shock_intensity",
    "shock_severity",
    "severity",
    "impact",
    "importance",
    "fatalities",
    "casualties",
    "value",
    "Value",
)

NEWS_TEXT_CANDIDATES = (
    "headline",
    "title",
    "text",
    "summary",
    "description",
    "news",
)

NEWS_SENTIMENT_CANDIDATES = (
    "sentiment",
    "sentiment_score",
    "polarity",
    "compound",
    "score",
)

FEATURE_COLUMNS = [
    "price",
    "event_intensity",
    "event_count",
    "production_level",
    "policy_indicator",
    "usd_index",
    "usd_change",
    "lag_1",
    "lag_3",
    "lag_7",
    "rolling_mean_7",
    "rolling_std_7",
    "event_lag_1",
    "event_7d_rolling_sum",
    "event_intensity_normalized",
    "production_lag_1",
    "production_change",
    "usd_lag_1",
    "usd_change_lag_1",
    "shock_flag",
    "shock_intensity",
    "shock_lag_1",
    "news_sentiment",
    "news_sentiment_lag_1",
    "news_volume",
    "production_price_interaction",
    "event_price_interaction",
    "event_production_interaction",
    "usd_price_interaction",
    "sentiment_price_interaction",
]

FEATURE_COLUMNS_BEFORE_NORMALIZATION = [
    column for column in FEATURE_COLUMNS if column != "event_intensity_normalized"
]


@dataclass(frozen=True)
class DatasetColumns:
    """Resolved source columns used to build the normalized training table."""

    oil_date: str
    oil_price: str
    conflict_date: str
    conflict_intensity: str | None
    opec_date: str
    opec_production: str
    opec_policy: str | None
    usd_date: str | None = None
    usd_value: str | None = None
    shock_date: str | None = None
    shock_severity: str | None = None
    news_date: str | None = None
    news_sentiment: str | None = None
    news_text: str | None = None


def read_csv(path: str | Path) -> pd.DataFrame:
    """Load a CSV file with pandas and fail early if it is missing."""

    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    last_error: UnicodeDecodeError | None = None
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return pd.read_csv(csv_path, encoding=encoding)
        except UnicodeDecodeError as exc:
            last_error = exc

    if last_error:
        raise last_error
    return pd.read_csv(csv_path)


def _resolve_column(
    df: pd.DataFrame,
    explicit_column: str | None,
    candidates: Iterable[str],
    dataset_name: str,
    role: str,
    require_numeric: bool = False,
    required: bool = True,
) -> str | None:
    """Find a column by explicit name, common aliases, or numeric fallback."""

    if explicit_column:
        if explicit_column not in df.columns:
            raise ValueError(
                f"{dataset_name} {role} column '{explicit_column}' was not found. "
                f"Available columns: {list(df.columns)}"
            )
        return explicit_column

    lowered = {str(column).lower(): column for column in df.columns}
    for candidate in candidates:
        matched = lowered.get(candidate.lower())
        if matched is not None:
            return matched

    if require_numeric:
        numeric_columns = [
            column for column in df.columns if pd.api.types.is_numeric_dtype(df[column])
        ]
        if numeric_columns:
            return numeric_columns[0]

    if required:
        raise ValueError(
            f"Could not infer {dataset_name} {role} column. "
            f"Pass it explicitly. Available columns: {list(df.columns)}"
        )
    return None


def _to_daily_date(series: pd.Series, dataset_name: str) -> pd.Series:
    """Parse dates and normalize timestamps to daily granularity."""

    if _is_year_like_series(series):
        numeric = pd.to_numeric(series, errors="coerce")
        year_strings = numeric.round().astype("Int64").astype(str)
        parsed = pd.to_datetime(year_strings, format="%Y", errors="coerce")
    else:
        try:
            parsed = pd.to_datetime(
                series, errors="coerce", utc=False, format="mixed"
            )
        except TypeError:
            parsed = pd.to_datetime(series, errors="coerce", utc=False)

    if parsed.isna().all():
        raise ValueError(f"Could not parse any dates in {dataset_name}.")
    return parsed.dt.tz_localize(None).dt.normalize()


def _is_year_like_series(series: pd.Series) -> bool:
    """Identify annual datasets that store only a year instead of full dates."""

    numeric = pd.to_numeric(series, errors="coerce")
    non_null_numeric = numeric.dropna()
    year_like_name = str(series.name).lower() in {"year", "yr"}
    year_like_values = (
        not non_null_numeric.empty
        and non_null_numeric.between(1800, 2200).mean() >= 0.8
    )
    return bool(year_like_name or year_like_values)


def _get_case_insensitive_column(df: pd.DataFrame, column_name: str) -> str | None:
    lowered = {str(column).lower(): column for column in df.columns}
    return lowered.get(column_name.lower())


def _spread_annual_conflicts_to_days(conflict_by_year: pd.DataFrame) -> pd.DataFrame:
    """Convert annual conflict totals into average daily pressure features."""

    expanded_years = []
    for row in conflict_by_year.itertuples(index=False):
        start = pd.Timestamp(row.date).normalize()
        end = pd.Timestamp(year=start.year, month=12, day=31)
        year_dates = pd.date_range(start, end, freq="D")
        days_in_year = len(year_dates)
        expanded_years.append(
            pd.DataFrame(
                {
                    "date": year_dates,
                    "event_intensity": float(row.event_intensity) / days_in_year,
                    "event_count": float(row.event_count) / days_in_year,
                }
            )
        )

    if not expanded_years:
        return conflict_by_year
    return pd.concat(expanded_years, ignore_index=True)


def _numeric(series: pd.Series) -> pd.Series:
    """Convert mixed numeric columns, including comma-formatted values."""

    return pd.to_numeric(
        series.astype(str).str.replace(",", "", regex=False).str.strip(),
        errors="coerce",
    )


def _policy_to_indicator(series: pd.Series) -> pd.Series:
    """Convert text or numeric OPEC policy decisions to -1, 0, or 1."""

    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().sum() >= max(1, int(0.8 * len(series))):
        return np.sign(numeric.fillna(0)).astype(float)

    values = series.astype(str).str.lower().str.strip()
    increase_terms = ("increase", "raise", "hike", "expand", "boost")
    cut_terms = ("cut", "decrease", "reduce", "lower", "curtail")

    indicator = pd.Series(0.0, index=series.index)
    indicator[values.apply(lambda value: any(term in value for term in increase_terms))] = 1.0
    indicator[values.apply(lambda value: any(term in value for term in cut_terms))] = -1.0
    return indicator


def _simple_oil_news_sentiment(text: str) -> float:
    """Score oil headlines with a small domain lexicon when no score is supplied."""

    value = str(text).lower()
    bullish_terms = (
        "rally",
        "surge",
        "spike",
        "supply cut",
        "drawdown",
        "shortage",
        "sanction",
        "disruption",
        "attack",
        "war",
        "tension",
        "higher demand",
        "bullish",
        "inventory draw",
    )
    bearish_terms = (
        "fall",
        "drop",
        "decline",
        "slump",
        "oversupply",
        "surplus",
        "demand weakness",
        "recession",
        "bearish",
        "production increase",
        "inventory build",
        "ceasefire",
        "peace",
    )
    bullish_score = sum(term in value for term in bullish_terms)
    bearish_score = sum(term in value for term in bearish_terms)
    if bullish_score == bearish_score == 0:
        return 0.0
    return float((bullish_score - bearish_score) / max(bullish_score + bearish_score, 1))


def _neutral_daily_optional_features(oil_dates: pd.Series) -> pd.DataFrame:
    """Create a daily frame for optional features when no external CSV is supplied."""

    full_index = pd.date_range(oil_dates.min(), oil_dates.max(), freq="D")
    return pd.DataFrame(
        {
            "date": full_index,
            "usd_index": 100.0,
            "usd_change": 0.0,
            "external_shock_count": 0.0,
            "external_shock_intensity": 0.0,
            "news_sentiment": 0.0,
            "news_volume": 0.0,
        }
    )


def aggregate_usd_index(
    usd_df: pd.DataFrame,
    date_col: str | None = None,
    value_col: str | None = None,
) -> tuple[pd.DataFrame, str, str]:
    """Normalize a USD index or exchange-rate CSV to daily dollar-pressure features."""

    resolved_date = _resolve_column(usd_df, date_col, DATE_CANDIDATES, "USD", "date")
    resolved_value = _resolve_column(
        usd_df,
        value_col,
        USD_INDEX_CANDIDATES,
        "USD",
        "index/value",
        require_numeric=True,
    )
    normalized = pd.DataFrame(
        {
            "date": _to_daily_date(usd_df[resolved_date], "USD dataset"),
            "usd_index": _numeric(usd_df[resolved_value]),
        }
    ).dropna(subset=["date", "usd_index"])
    daily = (
        normalized.groupby("date", as_index=False)["usd_index"]
        .mean()
        .sort_values("date")
    )
    daily["usd_change"] = daily["usd_index"].pct_change().replace([np.inf, -np.inf], 0)
    daily["usd_change"] = daily["usd_change"].fillna(0.0) * 100.0
    return daily, resolved_date, resolved_value


def align_usd_to_oil_dates(usd_df: pd.DataFrame, oil_dates: pd.Series) -> pd.DataFrame:
    """Forward-fill USD values over the oil-price calendar."""

    full_index = pd.date_range(oil_dates.min(), oil_dates.max(), freq="D")
    if usd_df.empty:
        return pd.DataFrame(
            {"date": full_index, "usd_index": 100.0, "usd_change": 0.0}
        )

    indexed = usd_df.set_index("date").sort_index()
    daily = pd.DataFrame(index=full_index)
    daily["usd_index"] = indexed["usd_index"].reindex(full_index).ffill().bfill()
    daily["usd_change"] = daily["usd_index"].pct_change().replace([np.inf, -np.inf], 0)
    daily["usd_change"] = daily["usd_change"].fillna(0.0) * 100.0
    return daily.reset_index(names="date")


def aggregate_shocks(
    shock_df: pd.DataFrame,
    date_col: str | None = None,
    severity_col: str | None = None,
) -> tuple[pd.DataFrame, str, str | None]:
    """Aggregate manually supplied geopolitical, sanction, war, or supply shock events."""

    resolved_date = _resolve_column(shock_df, date_col, DATE_CANDIDATES, "shock", "date")
    resolved_severity = _resolve_column(
        shock_df,
        severity_col,
        SHOCK_SEVERITY_CANDIDATES,
        "shock",
        "severity",
        require_numeric=True,
        required=False,
    )
    normalized = pd.DataFrame(
        {"date": _to_daily_date(shock_df[resolved_date], "shock dataset")}
    )
    if resolved_severity:
        normalized["external_shock_intensity"] = _numeric(
            shock_df[resolved_severity]
        ).fillna(1.0)
    else:
        normalized["external_shock_intensity"] = 1.0
    normalized = normalized.dropna(subset=["date"])
    daily = (
        normalized.groupby("date")
        .agg(
            external_shock_count=("date", "size"),
            external_shock_intensity=("external_shock_intensity", "sum"),
        )
        .reset_index()
        .sort_values("date")
    )
    return daily, resolved_date, resolved_severity


def aggregate_news_sentiment(
    news_df: pd.DataFrame,
    date_col: str | None = None,
    sentiment_col: str | None = None,
    text_col: str | None = None,
) -> tuple[pd.DataFrame, str, str | None, str | None]:
    """Aggregate daily oil-news sentiment from either a score column or headline text."""

    resolved_date = _resolve_column(news_df, date_col, DATE_CANDIDATES, "news", "date")
    resolved_sentiment = _resolve_column(
        news_df,
        sentiment_col,
        NEWS_SENTIMENT_CANDIDATES,
        "news",
        "sentiment",
        require_numeric=True,
        required=False,
    )
    resolved_text = _resolve_column(
        news_df,
        text_col,
        NEWS_TEXT_CANDIDATES,
        "news",
        "text",
        required=False,
    )

    normalized = pd.DataFrame(
        {"date": _to_daily_date(news_df[resolved_date], "news dataset")}
    )
    if resolved_sentiment:
        normalized["news_sentiment"] = _numeric(news_df[resolved_sentiment]).fillna(0.0)
    elif resolved_text:
        normalized["news_sentiment"] = news_df[resolved_text].apply(
            _simple_oil_news_sentiment
        )
    else:
        normalized["news_sentiment"] = 0.0

    normalized = normalized.dropna(subset=["date"])
    daily = (
        normalized.groupby("date")
        .agg(news_sentiment=("news_sentiment", "mean"), news_volume=("date", "size"))
        .reset_index()
        .sort_values("date")
    )
    return daily, resolved_date, resolved_sentiment, resolved_text


def prepare_oil_prices(
    oil_df: pd.DataFrame,
    date_col: str | None = None,
    price_col: str | None = None,
) -> tuple[pd.DataFrame, str, str]:
    """Normalize oil prices to one daily price row per date."""

    resolved_date = _resolve_column(
        oil_df, date_col, DATE_CANDIDATES, "oil", "date"
    )
    resolved_price = _resolve_column(
        oil_df,
        price_col,
        PRICE_CANDIDATES,
        "oil",
        "price",
        require_numeric=True,
    )

    normalized = pd.DataFrame(
        {
            "date": _to_daily_date(oil_df[resolved_date], "oil dataset"),
            "price": _numeric(oil_df[resolved_price]),
        }
    )
    normalized = normalized.dropna(subset=["date", "price"])
    normalized = (
        normalized.groupby("date", as_index=False)["price"].mean().sort_values("date")
    )
    return normalized, resolved_date, resolved_price


def aggregate_conflicts(
    conflict_df: pd.DataFrame,
    date_col: str | None = None,
    intensity_col: str | None = None,
) -> tuple[pd.DataFrame, str, str | None]:
    """Aggregate conflict events into daily intensity and event counts."""

    resolved_date = _resolve_column(
        conflict_df, date_col, DATE_CANDIDATES, "conflict", "date"
    )
    source_is_annual = _is_year_like_series(conflict_df[resolved_date])
    sum_events_col = _get_case_insensitive_column(conflict_df, "SumEvents")
    goldstein_col = _get_case_insensitive_column(conflict_df, "GoldsteinScale")
    total_events_col = _get_case_insensitive_column(conflict_df, "TotalEvents")

    if intensity_col:
        resolved_intensity = _resolve_column(
            conflict_df,
            intensity_col,
            CONFLICT_INTENSITY_CANDIDATES,
            "conflict",
            "intensity",
            require_numeric=True,
            required=False,
        )
    elif sum_events_col and goldstein_col:
        resolved_intensity = f"abs({goldstein_col})*{sum_events_col}"
    else:
        resolved_intensity = _resolve_column(
            conflict_df,
            None,
            CONFLICT_INTENSITY_CANDIDATES,
            "conflict",
            "intensity",
            require_numeric=True,
            required=False,
        )

    normalized = pd.DataFrame(
        {"date": _to_daily_date(conflict_df[resolved_date], "conflict dataset")}
    )
    if intensity_col and resolved_intensity:
        normalized["event_intensity"] = _numeric(conflict_df[resolved_intensity]).fillna(0)
    elif sum_events_col and goldstein_col:
        normalized["event_intensity"] = (
            _numeric(conflict_df[goldstein_col]).abs().fillna(0)
            * _numeric(conflict_df[sum_events_col]).fillna(0)
        )
    elif resolved_intensity:
        normalized["event_intensity"] = _numeric(conflict_df[resolved_intensity]).fillna(0)
    else:
        normalized["event_intensity"] = 1.0

    if sum_events_col:
        normalized["event_count_value"] = _numeric(conflict_df[sum_events_col]).fillna(0)
    elif total_events_col:
        normalized["event_count_value"] = _numeric(conflict_df[total_events_col]).fillna(0)
    else:
        normalized["event_count_value"] = 1.0

    normalized = normalized.dropna(subset=["date"])
    daily = (
        normalized.groupby("date")
        .agg(
            event_intensity=("event_intensity", "sum"),
            event_count=("event_count_value", "sum"),
        )
        .reset_index()
        .sort_values("date")
    )
    if source_is_annual:
        daily = _spread_annual_conflicts_to_days(daily)
    return daily, resolved_date, resolved_intensity


def aggregate_opec(
    opec_df: pd.DataFrame,
    date_col: str | None = None,
    production_col: str | None = None,
    policy_col: str | None = None,
) -> tuple[pd.DataFrame, str, str, str | None]:
    """Aggregate OPEC production or decision rows to daily/monthly features."""

    working_df = opec_df.copy()

    product_col = _get_case_insensitive_column(working_df, "product")
    if product_col:
        crude_mask = working_df[product_col].astype(str).str.contains(
            "crude oil", case=False, na=False
        )
        if crude_mask.any():
            working_df = working_df.loc[crude_mask].copy()

    flow_col = _get_case_insensitive_column(working_df, "flow")
    if flow_col:
        production_mask = working_df[flow_col].astype(str).str.contains(
            "production", case=False, na=False
        )
        if production_mask.any():
            working_df = working_df.loc[production_mask].copy()

    resolved_date = _resolve_column(
        working_df, date_col, DATE_CANDIDATES, "OPEC", "date"
    )
    resolved_production = _resolve_column(
        working_df,
        production_col,
        PRODUCTION_CANDIDATES,
        "OPEC",
        "production",
        require_numeric=True,
    )
    resolved_policy = _resolve_column(
        working_df,
        policy_col,
        POLICY_CANDIDATES,
        "OPEC",
        "policy",
        required=False,
    )

    normalized = pd.DataFrame(
        {
            "date": _to_daily_date(working_df[resolved_date], "OPEC dataset"),
            "production_level": _numeric(working_df[resolved_production]),
        }
    )
    if resolved_policy:
        normalized["policy_indicator"] = _policy_to_indicator(working_df[resolved_policy])
    else:
        normalized["policy_indicator"] = np.nan

    normalized = normalized.dropna(subset=["date", "production_level"])
    daily_or_monthly = (
        normalized.groupby("date")
        .agg(
            production_level=("production_level", "sum"),
            policy_indicator=("policy_indicator", "last"),
        )
        .reset_index()
        .sort_values("date")
    )
    return daily_or_monthly, resolved_date, resolved_production, resolved_policy


def align_opec_to_oil_dates(opec_df: pd.DataFrame, oil_dates: pd.Series) -> pd.DataFrame:
    """Forward-fill OPEC levels over the oil price calendar."""

    if opec_df.empty:
        raise ValueError("OPEC dataset is empty after cleaning.")

    full_index = pd.date_range(oil_dates.min(), oil_dates.max(), freq="D")
    opec_indexed = opec_df.set_index("date").sort_index()

    daily = pd.DataFrame(index=full_index)
    daily["production_level"] = opec_indexed["production_level"].reindex(full_index)
    daily["production_level"] = daily["production_level"].ffill()
    daily["production_change"] = daily["production_level"].diff().fillna(0)

    supplied_policy = opec_indexed["policy_indicator"].dropna()
    if supplied_policy.empty:
        daily["policy_indicator"] = np.sign(daily["production_change"]).astype(float)
    else:
        daily["policy_indicator"] = supplied_policy.reindex(full_index).ffill().fillna(0)

    return daily.reset_index(names="date")


def merge_datasets(
    oil_prices: pd.DataFrame,
    conflict_daily: pd.DataFrame,
    opec_features: pd.DataFrame,
    usd_features: pd.DataFrame | None = None,
    shock_daily: pd.DataFrame | None = None,
    news_daily: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Left join conflict and OPEC features to oil prices as the base table."""

    merged = oil_prices.merge(conflict_daily, on="date", how="left")
    merged = merged.merge(opec_features, on="date", how="left")
    if usd_features is not None:
        merged = merged.merge(usd_features, on="date", how="left")
    if shock_daily is not None:
        merged = merged.merge(shock_daily, on="date", how="left")
    if news_daily is not None:
        merged = merged.merge(news_daily, on="date", how="left")

    conflict_dates = conflict_daily["date"].sort_values().drop_duplicates()
    conflict_date_gaps = conflict_dates.diff().dropna().dt.days
    conflict_is_dense_calendar = (
        not conflict_date_gaps.empty and int(conflict_date_gaps.max()) <= 1
    )
    if conflict_is_dense_calendar:
        # Low-frequency datasets expanded to a daily calendar represent a state,
        # so carry the latest known value forward until new data is available.
        merged[["event_intensity", "event_count"]] = merged[
            ["event_intensity", "event_count"]
        ].ffill()

    # Sparse event datasets still use zero for days with no reported events.
    merged["event_intensity"] = merged["event_intensity"].fillna(0)
    merged["event_count"] = merged["event_count"].fillna(0)

    # Production is a level, so carry the most recent observation forward.
    merged["production_level"] = merged["production_level"].ffill()
    merged["production_change"] = merged["production_change"].fillna(0)
    merged["policy_indicator"] = merged["policy_indicator"].fillna(0)

    # Optional macro/news/shock features are neutral when no source is supplied.
    merged["usd_index"] = merged.get("usd_index", pd.Series(index=merged.index)).ffill().bfill()
    merged["usd_index"] = merged["usd_index"].fillna(100.0)
    merged["usd_change"] = merged.get("usd_change", pd.Series(index=merged.index)).fillna(0.0)
    merged["external_shock_count"] = merged.get(
        "external_shock_count", pd.Series(index=merged.index)
    ).fillna(0.0)
    merged["external_shock_intensity"] = merged.get(
        "external_shock_intensity", pd.Series(index=merged.index)
    ).fillna(0.0)
    merged["news_sentiment"] = merged.get(
        "news_sentiment", pd.Series(index=merged.index)
    ).fillna(0.0)
    merged["news_volume"] = merged.get("news_volume", pd.Series(index=merged.index)).fillna(0.0)

    return merged.sort_values("date").reset_index(drop=True)


def create_features(merged: pd.DataFrame) -> pd.DataFrame:
    """Create oil, conflict, OPEC, interaction, and next-day target features."""

    df = merged.sort_values("date").reset_index(drop=True).copy()

    optional_defaults = {
        "usd_index": 100.0,
        "usd_change": 0.0,
        "external_shock_count": 0.0,
        "external_shock_intensity": 0.0,
        "news_sentiment": 0.0,
        "news_volume": 0.0,
    }
    for column, default in optional_defaults.items():
        if column not in df.columns:
            df[column] = default
        df[column] = df[column].fillna(default)

    # Oil price memory and volatility features.
    df["lag_1"] = df["price"].shift(1)
    df["lag_3"] = df["price"].shift(3)
    df["lag_7"] = df["price"].shift(7)
    df["rolling_mean_7"] = df["price"].rolling(window=7).mean()
    df["rolling_std_7"] = df["price"].rolling(window=7).std()

    # Conflict pressure features.
    df["event_lag_1"] = df["event_intensity"].shift(1)
    df["event_7d_rolling_sum"] = df["event_intensity"].rolling(window=7).sum()

    # OPEC supply features.
    df["production_lag_1"] = df["production_level"].shift(1)
    if "production_change" not in df.columns:
        df["production_change"] = df["production_level"].diff()

    # Dollar, shock, and news-sentiment features.
    df["usd_lag_1"] = df["usd_index"].shift(1)
    df["usd_change_lag_1"] = df["usd_change"].shift(1)

    event_threshold = df["event_intensity"].rolling(window=252, min_periods=30).quantile(0.95)
    event_threshold = event_threshold.fillna(df["event_intensity"].quantile(0.95))
    production_threshold = (
        df["production_change"].abs().rolling(window=252, min_periods=30).quantile(0.95)
    )
    production_threshold = production_threshold.fillna(
        df["production_change"].abs().quantile(0.95)
    )
    production_threshold = production_threshold.replace(0, np.nan).fillna(
        df["production_change"].abs().median()
    )

    event_shock = df["event_intensity"] > event_threshold
    production_shock = df["production_change"].abs() > production_threshold
    external_shock = df["external_shock_count"] > 0
    df["shock_flag"] = (event_shock | production_shock | external_shock).astype(float)
    df["shock_intensity"] = (
        np.maximum(df["event_intensity"] - event_threshold, 0)
        + df["external_shock_intensity"]
        + np.maximum(df["production_change"].abs() - production_threshold, 0)
    )
    df["shock_intensity"] = df["shock_intensity"].replace([np.inf, -np.inf], 0).fillna(0)
    df["shock_lag_1"] = df["shock_intensity"].shift(1)
    df["news_sentiment_lag_1"] = df["news_sentiment"].shift(1)

    # Interactions let the model learn when tension or supply matters more.
    df["production_price_interaction"] = df["production_level"] * df["price"]
    df["event_price_interaction"] = df["event_intensity"] * df["price"]
    df["event_production_interaction"] = (
        df["event_intensity"] * df["production_level"]
    )
    df["usd_price_interaction"] = df["usd_index"] * df["price"]
    df["sentiment_price_interaction"] = df["news_sentiment"] * df["price"]

    # The target is the next trading day's price.
    df["target"] = df["price"].shift(-1)
    df["target_direction"] = (df["target"] >= df["price"]).astype(float)

    return df.dropna(
        subset=[*FEATURE_COLUMNS_BEFORE_NORMALIZATION, "target", "target_direction"]
    ).reset_index(drop=True)


def add_event_normalization(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Normalize conflict intensity using training statistics only."""

    train = train_df.copy()
    test = test_df.copy()
    mean = float(train["event_intensity"].mean())
    std = float(train["event_intensity"].std(ddof=0))
    if not np.isfinite(std) or std == 0:
        std = 1.0

    train["event_intensity_normalized"] = (
        train["event_intensity"] - mean
    ) / std
    test["event_intensity_normalized"] = (test["event_intensity"] - mean) / std
    return train, test, {"event_intensity_mean": mean, "event_intensity_std": std}


def time_based_split(
    model_df: pd.DataFrame, test_size: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split data chronologically so later rows are held out for testing."""

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")
    sorted_df = model_df.sort_values("date").reset_index(drop=True)
    split_index = int(len(sorted_df) * (1 - test_size))
    split_index = min(max(split_index, 1), len(sorted_df) - 1)
    return sorted_df.iloc[:split_index].copy(), sorted_df.iloc[split_index:].copy()


def train_lightgbm(
    train_df: pd.DataFrame,
    feature_columns: list[str] | None = None,
    random_state: int = 42,
) -> LGBMRegressor:
    """Fit a LightGBM regression model on the training window."""

    features = feature_columns or FEATURE_COLUMNS
    model = LGBMRegressor(
        objective="regression",
        n_estimators=500,
        learning_rate=0.03,
        num_leaves=31,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(train_df[features], train_df["target"])
    return model


def train_direction_classifier(
    train_df: pd.DataFrame,
    feature_columns: list[str] | None = None,
    random_state: int = 42,
) -> LGBMClassifier | None:
    """Train a separate UP/DOWN classifier when both classes exist."""

    features = feature_columns or FEATURE_COLUMNS
    y = train_df["target_direction"].astype(int)
    if y.nunique() < 2:
        return None

    model = LGBMClassifier(
        objective="binary",
        n_estimators=350,
        learning_rate=0.03,
        num_leaves=31,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(train_df[features], y)
    return model


def evaluate_model(
    model: LGBMRegressor,
    test_df: pd.DataFrame,
    feature_columns: list[str] | None = None,
) -> tuple[float, np.ndarray]:
    """Predict the holdout period and calculate RMSE."""

    features = feature_columns or FEATURE_COLUMNS
    predictions = model.predict(test_df[features])
    rmse = float(np.sqrt(mean_squared_error(test_df["target"], predictions)))
    return rmse, predictions


def evaluate_direction_model(
    model: LGBMClassifier | None,
    test_df: pd.DataFrame,
    feature_columns: list[str] | None = None,
) -> tuple[float | None, np.ndarray | None, np.ndarray | None]:
    """Evaluate direction classifier accuracy and UP probabilities."""

    if model is None:
        return None, None, None

    features = feature_columns or FEATURE_COLUMNS
    probabilities = model.predict_proba(test_df[features])[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    actual = test_df["target_direction"].astype(int).to_numpy()
    accuracy = float((predictions == actual).mean())
    return accuracy, predictions, probabilities


def interval_summary(test_df: pd.DataFrame, predictions: np.ndarray) -> dict[str, float]:
    """Summarize holdout residuals for approximate prediction intervals."""

    residuals = test_df["target"].to_numpy(dtype=float) - np.asarray(predictions, dtype=float)
    residual_std = float(np.std(residuals, ddof=1)) if len(residuals) > 1 else 0.0
    lower = float(np.quantile(residuals, 0.05))
    upper = float(np.quantile(residuals, 0.95))
    inside = (residuals >= lower) & (residuals <= upper)
    return {
        "residual_std": residual_std,
        "residual_q05": lower,
        "residual_q95": upper,
        "interval_90_empirical_coverage": float(inside.mean()),
    }


def performance_by_year(
    predictions_df: pd.DataFrame,
    direction_probabilities: np.ndarray | None = None,
) -> pd.DataFrame:
    """Track model error and direction accuracy by calendar year."""

    df = predictions_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year
    df["error"] = df["predicted_price"] - df["actual_next_day_price"]
    df["abs_error"] = df["error"].abs()
    df["squared_error"] = df["error"] ** 2
    actual_direction = df["actual_next_day_price"] >= df["current_price"]
    predicted_direction = df["predicted_price"] >= df["current_price"]
    df["direction_correct"] = actual_direction == predicted_direction
    if direction_probabilities is not None:
        df["direction_up_probability"] = direction_probabilities

    grouped = (
        df.groupby("year")
        .agg(
            rows=("date", "size"),
            rmse=("squared_error", lambda values: float(np.sqrt(np.mean(values)))),
            mae=("abs_error", "mean"),
            direction_accuracy=("direction_correct", "mean"),
            avg_actual_price=("actual_next_day_price", "mean"),
            avg_predicted_price=("predicted_price", "mean"),
        )
        .reset_index()
    )
    return grouped


def build_explanation(percentage_change: float, horizon_days: int = 1) -> str:
    """Create the requested natural-language explanation from the forecast."""

    horizon_text = (
        "over the next 1 day"
        if horizon_days == 1
        else f"over the next {horizon_days} days"
    )
    if percentage_change >= 0:
        return (
            f"Oil price is expected to increase by {abs(percentage_change):.2f}% "
            f"{horizon_text} due to rising geopolitical tension and supply conditions"
        )
    return (
        f"Oil price is expected to decrease by {abs(percentage_change):.2f}% "
        f"{horizon_text} due to stabilizing conditions"
    )


def prediction_output(
    current_price: float,
    predicted_price: float,
    horizon_days: int = 1,
) -> dict[str, float | str]:
    """Convert a predicted price into percent change, direction, and explanation."""

    percentage_change = ((predicted_price - current_price) / current_price) * 100
    direction = "UP" if predicted_price >= current_price else "DOWN"
    return {
        "predicted_price": float(predicted_price),
        "percentage_change": float(percentage_change),
        "direction": direction,
        "horizon_days": int(horizon_days),
        "explanation": build_explanation(float(percentage_change), int(horizon_days)),
    }


def build_prediction_frame(test_df: pd.DataFrame, predictions: np.ndarray) -> pd.DataFrame:
    """Build a user-friendly predictions table for the holdout period."""

    output = test_df[["date", "price", "target"]].copy()
    output["predicted_price"] = predictions
    output["percentage_change"] = (
        (output["predicted_price"] - output["price"]) / output["price"] * 100
    )
    output["direction"] = np.where(
        output["predicted_price"] >= output["price"], "UP", "DOWN"
    )
    output["explanation"] = output["percentage_change"].apply(build_explanation)
    output = output.rename(
        columns={"price": "current_price", "target": "actual_next_day_price"}
    )
    return output


def feature_importance_frame(
    model: LGBMRegressor, feature_columns: list[str] | None = None
) -> pd.DataFrame:
    """Return sorted LightGBM feature importances."""

    features = feature_columns or FEATURE_COLUMNS
    importance = pd.DataFrame(
        {"feature": features, "importance": model.feature_importances_}
    )
    return importance.sort_values("importance", ascending=False).reset_index(drop=True)


def build_dashboard_features(
    model_bundle: dict,
    current_price: float,
    tension_level: float,
    production_level: float,
    usd_index: float | None = None,
    news_sentiment: float | None = None,
    shock_intensity: float | None = None,
) -> pd.DataFrame:
    """Generate the full model feature row from Streamlit user inputs."""

    feature_columns = list(model_bundle["feature_columns"])
    defaults = pd.Series(model_bundle.get("feature_defaults", {}), dtype="float64")
    latest = pd.Series(model_bundle.get("latest_feature_values", {}), dtype="float64")

    # Start with the latest observed market context, then override scenario inputs.
    row = defaults.reindex(feature_columns).fillna(0.0)
    row.update(latest.reindex(feature_columns).dropna())

    current_price = float(current_price)
    tension_level = float(tension_level)
    production_level = float(production_level)
    usd_index = float(usd_index) if usd_index is not None else float(row.get("usd_index", 100.0))
    news_sentiment = (
        float(news_sentiment)
        if news_sentiment is not None
        else float(row.get("news_sentiment", 0.0))
    )
    shock_intensity = (
        float(shock_intensity)
        if shock_intensity is not None
        else float(row.get("shock_intensity", 0.0))
    )

    previous_production = float(row.get("production_level", production_level))
    production_change = production_level - previous_production
    previous_usd = float(row.get("usd_index", usd_index)) or usd_index
    previous_usd_change = float(row.get("usd_change", 0.0))

    row["price"] = current_price
    row["event_intensity"] = tension_level
    row["event_count"] = max(0.0, round(tension_level))
    row["production_level"] = production_level
    row["production_change"] = production_change
    row["policy_indicator"] = float(np.sign(production_change))
    row["usd_index"] = usd_index
    row["usd_change"] = ((usd_index - previous_usd) / previous_usd * 100.0) if previous_usd else 0.0
    row["news_sentiment"] = news_sentiment
    row["shock_intensity"] = max(shock_intensity, 0.0)
    row["shock_flag"] = 1.0 if shock_intensity > 0 else float(row.get("shock_flag", 0.0))

    # Rebuild price lags from the saved price history plus the dashboard input.
    saved_prices = model_bundle.get("price_history", model_bundle.get("recent_prices"))
    if isinstance(saved_prices, pd.DataFrame) and not saved_prices.empty:
        price_history = pd.to_numeric(saved_prices["price"], errors="coerce").dropna()
        prices = price_history.astype(float).tolist()
    else:
        prices = []

    # If the dashboard current price is already the latest historical price,
    # exclude it from lag history to avoid duplicating it.
    if prices and np.isclose(prices[-1], current_price):
        context_prices = prices[:-1]
    else:
        context_prices = prices

    row["lag_1"] = context_prices[-1] if len(context_prices) >= 1 else current_price
    row["lag_3"] = context_prices[-3] if len(context_prices) >= 3 else row["lag_1"]
    row["lag_7"] = context_prices[-7] if len(context_prices) >= 7 else row["lag_1"]

    rolling_window = [*context_prices[-6:], current_price]
    row["rolling_mean_7"] = float(np.mean(rolling_window))
    row["rolling_std_7"] = (
        float(np.std(rolling_window, ddof=1)) if len(rolling_window) > 1 else 0.0
    )

    previous_event = float(latest.get("event_intensity", tension_level))
    previous_7d_event_sum = float(
        latest.get("event_7d_rolling_sum", previous_event * 7.0)
    )
    row["event_lag_1"] = previous_event
    row["event_7d_rolling_sum"] = max(
        0.0, previous_7d_event_sum - previous_event + tension_level
    )

    normalization = model_bundle.get("normalization", {})
    mean = float(normalization.get("event_intensity_mean", 0.0))
    std = float(normalization.get("event_intensity_std", 1.0)) or 1.0
    row["event_intensity_normalized"] = (tension_level - mean) / std

    row["production_lag_1"] = previous_production
    row["usd_lag_1"] = previous_usd
    row["usd_change_lag_1"] = previous_usd_change
    row["shock_lag_1"] = float(latest.get("shock_intensity", row.get("shock_intensity", 0.0)))
    row["news_sentiment_lag_1"] = float(
        latest.get("news_sentiment", row.get("news_sentiment", 0.0))
    )
    row["production_price_interaction"] = production_level * current_price
    row["event_price_interaction"] = tension_level * current_price
    row["event_production_interaction"] = tension_level * production_level
    row["usd_price_interaction"] = usd_index * current_price
    row["sentiment_price_interaction"] = news_sentiment * current_price

    return pd.DataFrame([row.reindex(feature_columns).fillna(0.0)])


def train_from_csvs(
    oil_path: str | Path,
    conflict_path: str | Path,
    opec_path: str | Path,
    usd_path: str | Path | None = None,
    shock_path: str | Path | None = None,
    news_path: str | Path | None = None,
    oil_date_col: str | None = None,
    oil_price_col: str | None = None,
    conflict_date_col: str | None = None,
    conflict_intensity_col: str | None = None,
    opec_date_col: str | None = None,
    opec_production_col: str | None = None,
    opec_policy_col: str | None = None,
    usd_date_col: str | None = None,
    usd_value_col: str | None = None,
    shock_date_col: str | None = None,
    shock_severity_col: str | None = None,
    news_date_col: str | None = None,
    news_sentiment_col: str | None = None,
    news_text_col: str | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run the full data pipeline and return a trained model bundle."""

    oil_raw = read_csv(oil_path)
    conflict_raw = read_csv(conflict_path)
    opec_raw = read_csv(opec_path)
    usd_raw = read_csv(usd_path) if usd_path else None
    shock_raw = read_csv(shock_path) if shock_path else None
    news_raw = read_csv(news_path) if news_path else None

    oil_prices, oil_date, oil_price = prepare_oil_prices(
        oil_raw, oil_date_col, oil_price_col
    )
    conflict_daily, conflict_date, conflict_intensity = aggregate_conflicts(
        conflict_raw, conflict_date_col, conflict_intensity_col
    )
    opec_aggregated, opec_date, opec_production, opec_policy = aggregate_opec(
        opec_raw, opec_date_col, opec_production_col, opec_policy_col
    )
    opec_daily = align_opec_to_oil_dates(opec_aggregated, oil_prices["date"])

    usd_date = usd_value = None
    if usd_raw is not None:
        usd_aggregated, usd_date, usd_value = aggregate_usd_index(
            usd_raw, usd_date_col, usd_value_col
        )
        usd_daily = align_usd_to_oil_dates(usd_aggregated, oil_prices["date"])
    else:
        usd_daily = _neutral_daily_optional_features(oil_prices["date"])[
            ["date", "usd_index", "usd_change"]
        ]

    shock_date = shock_severity = None
    if shock_raw is not None:
        shock_daily, shock_date, shock_severity = aggregate_shocks(
            shock_raw, shock_date_col, shock_severity_col
        )
    else:
        shock_daily = _neutral_daily_optional_features(oil_prices["date"])[
            ["date", "external_shock_count", "external_shock_intensity"]
        ]

    news_date = news_sentiment = news_text = None
    if news_raw is not None:
        news_daily, news_date, news_sentiment, news_text = aggregate_news_sentiment(
            news_raw, news_date_col, news_sentiment_col, news_text_col
        )
    else:
        news_daily = _neutral_daily_optional_features(oil_prices["date"])[
            ["date", "news_sentiment", "news_volume"]
        ]

    merged = merge_datasets(
        oil_prices,
        conflict_daily,
        opec_daily,
        usd_features=usd_daily,
        shock_daily=shock_daily,
        news_daily=news_daily,
    )
    model_df = create_features(merged)
    if len(model_df) < 10:
        raise ValueError(
            "Not enough rows remain after feature engineering. "
            "Use a longer price history with overlapping OPEC data."
        )

    train_df, test_df = time_based_split(model_df, test_size=test_size)
    train_df, test_df, normalization = add_event_normalization(train_df, test_df)

    model = train_lightgbm(
        train_df, FEATURE_COLUMNS, random_state=random_state
    )
    direction_model = train_direction_classifier(
        train_df, FEATURE_COLUMNS, random_state=random_state
    )
    rmse, predictions = evaluate_model(model, test_df, FEATURE_COLUMNS)
    direction_accuracy, direction_predictions, direction_probabilities = (
        evaluate_direction_model(direction_model, test_df, FEATURE_COLUMNS)
    )
    predictions_df = build_prediction_frame(test_df, predictions)
    if direction_probabilities is not None:
        predictions_df["direction_up_probability"] = direction_probabilities
        predictions_df["direction_classifier_prediction"] = np.where(
            direction_predictions == 1, "UP", "DOWN"
        )
    intervals = interval_summary(test_df, predictions)
    yearly_performance = performance_by_year(predictions_df, direction_probabilities)
    importance_df = feature_importance_frame(model, FEATURE_COLUMNS)

    normalized_model_df = pd.concat([train_df, test_df], ignore_index=True).sort_values(
        "date"
    )
    latest_row = normalized_model_df.iloc[-1]
    feature_defaults = train_df[FEATURE_COLUMNS].median(numeric_only=True).to_dict()
    latest_features = latest_row[FEATURE_COLUMNS].astype(float).to_dict()
    input_ranges = {
        "event_intensity_min": float(normalized_model_df["event_intensity"].min()),
        "event_intensity_median": float(normalized_model_df["event_intensity"].median()),
        "event_intensity_p95": float(
            normalized_model_df["event_intensity"].quantile(0.95)
        ),
        "event_intensity_max": float(normalized_model_df["event_intensity"].max()),
        "production_level_min": float(normalized_model_df["production_level"].min()),
        "production_level_median": float(
            normalized_model_df["production_level"].median()
        ),
        "production_level_max": float(normalized_model_df["production_level"].max()),
        "usd_index_min": float(normalized_model_df["usd_index"].min()),
        "usd_index_median": float(normalized_model_df["usd_index"].median()),
        "usd_index_max": float(normalized_model_df["usd_index"].max()),
        "news_sentiment_min": float(normalized_model_df["news_sentiment"].min()),
        "news_sentiment_median": float(normalized_model_df["news_sentiment"].median()),
        "news_sentiment_max": float(normalized_model_df["news_sentiment"].max()),
    }

    columns = DatasetColumns(
        oil_date=oil_date,
        oil_price=oil_price,
        conflict_date=conflict_date,
        conflict_intensity=conflict_intensity,
        opec_date=opec_date,
        opec_production=opec_production,
        opec_policy=opec_policy,
        usd_date=usd_date,
        usd_value=usd_value,
        shock_date=shock_date,
        shock_severity=shock_severity,
        news_date=news_date,
        news_sentiment=news_sentiment,
        news_text=news_text,
    )

    bundle = {
        "model": model,
        "direction_model": direction_model,
        "feature_columns": FEATURE_COLUMNS,
        "feature_defaults": feature_defaults,
        "latest_feature_values": latest_features,
        "input_ranges": input_ranges,
        "normalization": normalization,
        "intervals": intervals,
        "performance_by_year": yearly_performance,
        "metrics": {
            "rmse": rmse,
            "direction_accuracy": direction_accuracy,
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "start_date": str(model_df["date"].min().date()),
            "end_date": str(model_df["date"].max().date()),
        },
        "resolved_columns": columns.__dict__,
        "price_history": merged[["date", "price"]].copy(),
        "recent_prices": merged[["date", "price"]].tail(120).copy(),
    }
    return bundle, predictions_df, importance_df, merged


def save_model_bundle(bundle: dict, path: str | Path) -> None:
    """Persist the trained model bundle with joblib."""

    model_path = Path(path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)


def load_model_bundle(path: str | Path) -> dict:
    """Load a trained joblib model bundle."""

    return joblib.load(path)
