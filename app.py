from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from ml_pipeline import (
    build_dashboard_features,
    feature_importance_frame,
    load_model_bundle,
    prediction_output,
)


MODEL_PATH = Path("models/oil_price_model.joblib")


def apply_theme() -> None:
    st.markdown(
        """
        <style>
        :root {
            --oil-bg: #0c111b;
            --oil-panel: #151b2b;
            --oil-panel-2: #20283b;
            --oil-text: #f8fafc;
            --oil-muted: #a8b3c7;
            --oil-blue: #55b8ff;
            --oil-teal: #23d0a7;
            --oil-amber: #f4b942;
            --oil-red: #ff5c70;
            --oil-green: #44d07b;
        }

        .stApp {
            background:
                radial-gradient(circle at 12% 0%, rgba(85, 184, 255, 0.16), transparent 30%),
                radial-gradient(circle at 95% 8%, rgba(244, 185, 66, 0.12), transparent 28%),
                linear-gradient(135deg, #0c111b 0%, #111827 48%, #0d1320 100%);
            color: var(--oil-text);
        }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #202437 0%, #181d2c 100%);
            border-right: 1px solid rgba(255, 255, 255, 0.08);
        }

        h1, h2, h3 {
            letter-spacing: 0;
        }

        div[data-testid="stMetric"] {
            background: linear-gradient(135deg, rgba(32, 40, 59, 0.98), rgba(21, 27, 43, 0.96));
            border: 1px solid rgba(255, 255, 255, 0.09);
            border-radius: 8px;
            padding: 18px 18px 14px 18px;
            box-shadow: 0 14px 36px rgba(0, 0, 0, 0.22);
        }

        .hero-panel {
            padding: 26px 28px;
            border-radius: 8px;
            background: linear-gradient(135deg, rgba(35, 208, 167, 0.14), rgba(85, 184, 255, 0.10));
            border: 1px solid rgba(255, 255, 255, 0.10);
            margin-bottom: 18px;
        }

        .hero-panel h1 {
            margin: 0 0 8px 0;
            font-size: 44px;
            line-height: 1.08;
        }

        .hero-panel p {
            margin: 0;
            color: var(--oil-muted);
            font-size: 16px;
        }

        .scenario-strip {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 12px;
            margin: 8px 0 20px 0;
        }

        .scenario-chip {
            padding: 13px 15px;
            border-radius: 8px;
            background: rgba(255, 255, 255, 0.06);
            border: 1px solid rgba(255, 255, 255, 0.08);
        }

        .scenario-chip .label {
            color: var(--oil-muted);
            font-size: 12px;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }

        .scenario-chip .value {
            color: var(--oil-text);
            font-size: 18px;
            font-weight: 700;
            margin-top: 4px;
        }

        .forecast-note {
            border-radius: 8px;
            padding: 16px 18px;
            font-weight: 600;
            margin: 10px 0 20px 0;
            border: 1px solid rgba(255, 255, 255, 0.10);
        }

        .forecast-up {
            background: rgba(68, 208, 123, 0.13);
            color: #75f0a6;
        }

        .forecast-down {
            background: rgba(255, 92, 112, 0.13);
            color: #ff8795;
        }

        .chart-panel {
            border-radius: 8px;
            padding: 14px;
            background: rgba(17, 24, 39, 0.62);
            border: 1px solid rgba(255, 255, 255, 0.08);
        }

        .small-muted {
            color: var(--oil-muted);
            font-size: 13px;
            margin-top: -6px;
            margin-bottom: 10px;
        }

        @media (max-width: 900px) {
            .hero-panel h1 { font-size: 34px; }
            .scenario-strip { grid-template-columns: 1fr; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def cached_model_bundle(path: str, modified_time: float) -> dict:
    return load_model_bundle(path)


def latest_value(bundle: dict, feature: str, default: float) -> float:
    latest = bundle.get("latest_feature_values", {})
    defaults = bundle.get("feature_defaults", {})
    value = latest.get(feature, defaults.get(feature, default))
    return float(value)


def dashboard_tension_scale(bundle: dict, latest_tension: float) -> float:
    ranges = bundle.get("input_ranges", {})
    trained_scale = ranges.get(
        "event_intensity_p95", ranges.get("event_intensity_max", latest_tension)
    )
    return max(float(trained_scale or 0.0), float(latest_tension), 1.0)


def training_range_text(bundle: dict, prefix: str, unit: str = "") -> str:
    ranges = bundle.get("input_ranges", {})
    low = ranges.get(f"{prefix}_min")
    median = ranges.get(f"{prefix}_median")
    high = ranges.get(f"{prefix}_max")
    if low is None or median is None or high is None:
        return "Training range is available after retraining the model."
    suffix = f" {unit}" if unit else ""
    return (
        f"Training range: {float(low):.2f}-{float(high):.2f}{suffix}; "
        f"median {float(median):.2f}{suffix}."
    )


def append_scenario_price(price_history: pd.DataFrame, price: float) -> pd.DataFrame:
    history = (
        price_history.copy()
        if isinstance(price_history, pd.DataFrame)
        else pd.DataFrame()
    )
    if history.empty:
        return pd.DataFrame({"date": [pd.Timestamp.today().normalize()], "price": [price]})

    history["date"] = pd.to_datetime(history["date"])
    last_price = float(pd.to_numeric(history["price"], errors="coerce").dropna().iloc[-1])
    if abs(last_price - float(price)) < 1e-9:
        return history

    next_date = history["date"].max() + pd.Timedelta(days=1)
    next_row = pd.DataFrame({"date": [next_date], "price": [float(price)]})
    return pd.concat([history, next_row], ignore_index=True)


def forecast_path(
    bundle: dict,
    current_price: float,
    raw_tension_level: float,
    production_level: float,
    usd_index: float,
    news_sentiment: float,
    shock_intensity: float,
    horizon_days: int,
) -> list[float]:
    """Recursively extend the next-day model across the selected horizon."""

    working_bundle = dict(bundle)
    price_history = bundle.get(
        "price_history", bundle.get("recent_prices", pd.DataFrame())
    )
    running_price = float(current_price)
    path = [running_price]

    for _ in range(int(horizon_days)):
        working_bundle["price_history"] = price_history
        feature_row = build_dashboard_features(
            working_bundle,
            current_price=running_price,
            tension_level=raw_tension_level,
            production_level=production_level,
            usd_index=usd_index,
            news_sentiment=news_sentiment,
            shock_intensity=shock_intensity,
        )
        next_price = float(bundle["model"].predict(feature_row)[0])
        price_history = append_scenario_price(price_history, running_price)
        running_price = next_price
        path.append(running_price)

    return path


def forecast_over_horizon(
    bundle: dict,
    current_price: float,
    raw_tension_level: float,
    production_level: float,
    usd_index: float,
    news_sentiment: float,
    shock_intensity: float,
    horizon_days: int,
) -> float:
    return forecast_path(
        bundle,
        current_price,
        raw_tension_level,
        production_level,
        usd_index,
        news_sentiment,
        shock_intensity,
        horizon_days,
    )[-1]


def tension_band(score: int) -> str:
    if score >= 75:
        return "High"
    if score >= 40:
        return "Moderate"
    return "Low"


def render_scenario_strip(
    tension_score: int,
    raw_tension_level: float,
    production_level: float,
    usd_index: float,
    news_sentiment: float,
    shock_intensity: float,
    horizon_days: int,
) -> None:
    horizon_label = "1 day" if horizon_days == 1 else f"{horizon_days} days"
    st.markdown(
        f"""
        <div class="scenario-strip">
            <div class="scenario-chip">
                <div class="label">Tension band</div>
                <div class="value">{tension_band(tension_score)} ({tension_score}/100)</div>
            </div>
            <div class="scenario-chip">
                <div class="label">Raw GPRD input</div>
                <div class="value">{raw_tension_level:,.2f}</div>
            </div>
            <div class="scenario-chip">
                <div class="label">OPEC production</div>
                <div class="value">{production_level:.2f} Mb/d</div>
            </div>
            <div class="scenario-chip">
                <div class="label">USD index</div>
                <div class="value">{usd_index:.2f}</div>
            </div>
            <div class="scenario-chip">
                <div class="label">News sentiment</div>
                <div class="value">{news_sentiment:+.2f}</div>
            </div>
            <div class="scenario-chip">
                <div class="label">Shock intensity</div>
                <div class="value">{shock_intensity:.1f}</div>
            </div>
            <div class="scenario-chip">
                <div class="label">Horizon</div>
                <div class="value">{horizon_label}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_forecast_note(explanation: str, direction: str) -> None:
    css_class = "forecast-up" if direction == "UP" else "forecast-down"
    st.markdown(
        f'<div class="forecast-note {css_class}">{explanation}</div>',
        unsafe_allow_html=True,
    )


def prediction_interval(
    bundle: dict,
    predicted_price: float,
    horizon_days: int,
) -> tuple[float, float]:
    intervals = bundle.get("intervals", {})
    q05 = float(intervals.get("residual_q05", -bundle.get("metrics", {}).get("rmse", 0.0)))
    q95 = float(intervals.get("residual_q95", bundle.get("metrics", {}).get("rmse", 0.0)))
    scale = float(np.sqrt(max(int(horizon_days), 1)))
    lower = float(predicted_price + q05 * scale)
    upper = float(predicted_price + q95 * scale)
    return min(lower, upper), max(lower, upper)


def direction_probability(bundle: dict, feature_row: pd.DataFrame) -> float | None:
    direction_model = bundle.get("direction_model")
    if direction_model is None:
        return None
    try:
        return float(direction_model.predict_proba(feature_row)[0, 1])
    except Exception:
        return None


def confidence_score(
    forecast: dict,
    current_price: float,
    lower_bound: float,
    upper_bound: float,
    up_probability: float | None,
) -> int:
    """Blend classifier certainty, interval tightness, and movement strength."""

    pct_change = abs(float(forecast["percentage_change"]))
    if up_probability is None:
        direction_certainty = min(1.0, 0.55 + pct_change / 12.0)
    else:
        direction_certainty = max(up_probability, 1.0 - up_probability)

    interval_width_pct = (upper_bound - lower_bound) / max(float(current_price), 0.01) * 100
    interval_certainty = 1.0 - min(interval_width_pct / 18.0, 1.0)
    move_strength = min(pct_change / 5.0, 1.0)
    score = 100.0 * (
        0.50 * direction_certainty + 0.35 * interval_certainty + 0.15 * move_strength
    )
    return int(np.clip(round(score), 1, 100))


def market_regime(
    feature_row: pd.DataFrame,
    tension_score: int,
    current_price: float,
) -> tuple[str, str]:
    row = feature_row.iloc[0]
    volatility_pct = float(row.get("rolling_std_7", 0.0)) / max(float(current_price), 0.01) * 100
    production_change = abs(float(row.get("production_change", 0.0)))
    shock_flag = float(row.get("shock_flag", 0.0)) > 0

    if shock_flag or (tension_score >= 75 and volatility_pct >= 2.5):
        return "Geopolitical Stress", "High tension or shock conditions are active."
    if volatility_pct >= 3.0:
        return "Volatile Market", "Recent oil prices are moving sharply."
    if production_change >= 0.3:
        return "Supply Shift", "OPEC production has moved meaningfully."
    return "Stable Momentum", "Recent market conditions are comparatively orderly."


def alert_messages(
    forecast: dict,
    confidence: int,
    lower_bound: float,
    upper_bound: float,
    current_price: float,
    tension_score: int,
    regime_name: str,
    threshold_pct: float,
) -> list[tuple[str, str]]:
    alerts: list[tuple[str, str]] = []
    pct_change = abs(float(forecast["percentage_change"]))
    interval_width_pct = (upper_bound - lower_bound) / max(float(current_price), 0.01) * 100

    if pct_change >= threshold_pct:
        alerts.append(
            (
                "Move threshold crossed",
                f"Forecast move is {pct_change:.2f}%, above your {threshold_pct:.2f}% alert level.",
            )
        )
    if confidence < 45:
        alerts.append(
            (
                "Low confidence",
                "Prediction uncertainty is elevated, so treat the signal cautiously.",
            )
        )
    if interval_width_pct >= 8:
        alerts.append(
            (
                "Wide interval",
                f"The 90% interval spans about {interval_width_pct:.2f}% of current price.",
            )
        )
    if tension_score >= 75:
        alerts.append(
            (
                "High geopolitical tension",
                "The scenario is in the top tension band and may be sensitive to news shocks.",
            )
        )
    if regime_name != "Stable Momentum":
        alerts.append(("Regime watch", regime_name))
    if not alerts:
        alerts.append(("No major alert", "Current scenario is below the configured alert thresholds."))
    return alerts


def render_alerts(alerts: list[tuple[str, str]]) -> None:
    for title, body in alerts:
        st.markdown(
            f"""
            <div class="scenario-chip" style="margin-bottom: 10px;">
                <div class="label">{title}</div>
                <div class="value" style="font-size: 15px; line-height: 1.35;">{body}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def contribution_frame(bundle: dict, feature_row: pd.DataFrame) -> pd.DataFrame:
    """Use LightGBM pred_contrib SHAP values when available, else fall back to importances."""

    feature_columns = list(bundle.get("feature_columns", feature_row.columns))
    try:
        contributions = bundle["model"].predict(feature_row, pred_contrib=True)[0]
        feature_contribs = contributions[: len(feature_columns)]
        frame = pd.DataFrame(
            {"feature": feature_columns, "contribution": feature_contribs}
        )
        frame["abs_contribution"] = frame["contribution"].abs()
        return frame.sort_values("abs_contribution", ascending=False).head(12)
    except Exception:
        frame = feature_importance_frame(bundle["model"], feature_columns).head(12)
        frame = frame.rename(columns={"importance": "abs_contribution"})
        frame["contribution"] = frame["abs_contribution"]
        return frame


def render_contributions(contributions: pd.DataFrame) -> None:
    colors = np.where(contributions["contribution"] >= 0, "#44d07b", "#ff5c70")
    fig, ax = plt.subplots(figsize=(8, 4.4), facecolor="#0c111b")
    ax.set_facecolor("#0c111b")
    ax.barh(contributions["feature"], contributions["contribution"], color=colors)
    ax.axvline(0, color="#94a3b8", linewidth=1)
    ax.invert_yaxis()
    ax.set_xlabel("Contribution to forecast", color="#a8b3c7")
    ax.grid(axis="x", color="#334155", alpha=0.35)
    ax.tick_params(colors="#cbd5e1")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    fig.tight_layout()
    st.pyplot(fig)


def render_performance_by_year(bundle: dict) -> None:
    performance = bundle.get("performance_by_year")
    if not isinstance(performance, pd.DataFrame) or performance.empty:
        st.info("Yearly performance will appear after retraining with the latest pipeline.")
        return

    fig, ax = plt.subplots(figsize=(8, 3.2), facecolor="#0c111b")
    ax.set_facecolor("#0c111b")
    ax.plot(performance["year"], performance["rmse"], color="#f4b942", linewidth=2.5)
    ax.scatter(performance["year"], performance["rmse"], color="#f4b942", s=45)
    ax.set_ylabel("RMSE", color="#a8b3c7")
    ax.set_xlabel("Year", color="#a8b3c7")
    ax.grid(color="#334155", alpha=0.35)
    ax.tick_params(colors="#cbd5e1")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    fig.tight_layout()
    st.pyplot(fig)
    st.dataframe(
        performance[["year", "rows", "rmse", "mae", "direction_accuracy"]],
        use_container_width=True,
        hide_index=True,
    )


def render_projection_chart(
    prices: list[float],
    lower_bound: float | None = None,
    upper_bound: float | None = None,
) -> None:
    days = np.arange(len(prices))
    color = "#44d07b" if prices[-1] >= prices[0] else "#ff5c70"

    fig, ax = plt.subplots(figsize=(8, 2.8), facecolor="#0c111b")
    ax.set_facecolor("#0c111b")
    ax.plot(days, prices, color=color, linewidth=2.8)
    ax.fill_between(days, prices, prices[0], color=color, alpha=0.13)
    ax.scatter([0], [prices[0]], color="#55b8ff", s=58, zorder=3, label="Current")
    ax.scatter([days[-1]], [prices[-1]], color=color, s=72, zorder=3, label="Forecast")
    if lower_bound is not None and upper_bound is not None:
        ax.vlines(days[-1], lower_bound, upper_bound, color="#f4b942", linewidth=4, alpha=0.8)
        ax.scatter([days[-1], days[-1]], [lower_bound, upper_bound], color="#f4b942", s=34)

    ax.set_xlabel("Days ahead", color="#a8b3c7")
    ax.set_ylabel("Price", color="#a8b3c7")
    ax.grid(color="#334155", alpha=0.35)
    ax.tick_params(colors="#cbd5e1")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.legend(facecolor="#111827", edgecolor="#334155", labelcolor="#f8fafc")
    fig.tight_layout()
    st.pyplot(fig)


def render_feature_importance(bundle: dict) -> None:
    importance = feature_importance_frame(
        bundle["model"], bundle["feature_columns"]
    ).head(12)

    values = importance["importance"].to_numpy(dtype=float)
    normalized = values / values.max() if values.max() else values
    colors = plt.cm.viridis(0.25 + normalized * 0.65)

    fig, ax = plt.subplots(figsize=(8, 5), facecolor="#0c111b")
    ax.set_facecolor("#0c111b")
    ax.barh(importance["feature"], importance["importance"], color=colors)
    ax.invert_yaxis()
    ax.set_xlabel("Importance", color="#a8b3c7")
    ax.set_ylabel("")
    ax.grid(axis="x", color="#334155", alpha=0.35)
    ax.tick_params(colors="#cbd5e1")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    fig.tight_layout()
    st.pyplot(fig)


def render_price_chart(price_chart: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.2), facecolor="#0c111b")
    ax.set_facecolor("#0c111b")
    ax.plot(
        price_chart["date"],
        price_chart["price"],
        color="#55b8ff",
        linewidth=2.1,
    )
    ax.fill_between(
        price_chart["date"],
        price_chart["price"],
        price_chart["price"].min(),
        color="#55b8ff",
        alpha=0.10,
    )
    ax.set_ylabel("Price", color="#a8b3c7")
    ax.grid(color="#334155", alpha=0.35)
    ax.tick_params(colors="#cbd5e1")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    fig.autofmt_xdate()
    fig.tight_layout()
    st.pyplot(fig)


def main() -> None:
    st.set_page_config(page_title="Crude Oil Price Forecast", layout="wide")
    apply_theme()

    if not MODEL_PATH.exists():
        st.error("Run `python train.py` first to create `models/oil_price_model.joblib`.")
        st.stop()

    bundle = cached_model_bundle(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)

    latest_price = latest_value(bundle, "price", 80.0)
    latest_tension = latest_value(bundle, "event_intensity", 0.0)
    latest_production = latest_value(bundle, "production_level", 0.0)
    latest_usd = latest_value(bundle, "usd_index", 100.0)
    latest_news_sentiment = latest_value(bundle, "news_sentiment", 0.0)
    latest_shock_intensity = latest_value(bundle, "shock_intensity", 0.0)
    tension_scale = dashboard_tension_scale(bundle, latest_tension)
    default_tension_score = round(
        min(max(float(latest_tension) / tension_scale * 100.0, 0.0), 100.0)
    )

    st.markdown(
        """
        <div class="hero-panel">
            <h1>Crude Oil Price Forecast</h1>
            <p>Scenario-driven Brent forecast using price momentum, geopolitical risk, and OPEC production.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Inputs")
        current_price = st.number_input(
            "Current oil price",
            min_value=0.01,
            value=latest_price,
            step=0.5,
            format="%.2f",
            help="Current Brent crude price in the same units as the training CSV, usually USD per barrel.",
        )
        st.caption("Use the latest Brent price or a scenario price you want to test.")

        tension_score = st.slider(
            "Geopolitical tension level",
            min_value=1,
            max_value=100,
            value=max(1, int(default_tension_score)),
            step=1,
            help="A normalized 1-100 score mapped back to the raw GPRD geopolitical-risk scale before prediction.",
        )
        st.caption(
            "1 is very low tension; 100 maps to a high historical GPRD level "
            f"near {tension_scale:.2f} raw index points."
        )

        production_level = st.number_input(
            "OPEC production level",
            min_value=0.0,
            value=max(float(latest_production), 0.0),
            step=0.1,
            format="%.2f",
            help="OPEC oil production in million barrels per day, matching the OPEC dataset.",
        )
        st.caption(training_range_text(bundle, "production_level", "Mb/d"))

        forecast_horizon_days = st.slider(
            "Forecast horizon (days)",
            min_value=1,
            max_value=30,
            value=1,
            step=1,
            help="The model is trained for next-day prediction. Longer horizons are estimated recursively.",
        )

        with st.expander("Advanced market scenario"):
            usd_index = st.number_input(
                "USD index / DXY",
                min_value=0.01,
                value=max(float(latest_usd), 0.01),
                step=0.25,
                format="%.2f",
                help="Higher USD values can pressure dollar-priced crude for non-U.S. buyers.",
            )
            news_sentiment = st.slider(
                "Oil news sentiment",
                min_value=-1.0,
                max_value=1.0,
                value=float(np.clip(latest_news_sentiment, -1.0, 1.0)),
                step=0.05,
                help="-1 is bearish oil news, 0 is neutral, +1 is bullish oil news.",
            )
            shock_intensity = st.slider(
                "Shock/event intensity",
                min_value=0.0,
                max_value=100.0,
                value=float(np.clip(latest_shock_intensity, 0.0, 100.0)),
                step=1.0,
                help="Manual scenario flag for war, sanctions, supply disruptions, or major OPEC surprises.",
            )
            alert_threshold_pct = st.slider(
                "Alert threshold (%)",
                min_value=0.5,
                max_value=10.0,
                value=2.0,
                step=0.5,
                help="Alerts trigger when the forecasted move exceeds this percentage.",
            )

        with st.expander("How the input ranges work"):
            st.markdown(
                f"""
- **Current oil price** is the price used as today's Brent value.
- **Geopolitical tension** is shown as a 1-100 score for usability. Internally, the app converts it back to the model's raw GPRD scale using: `raw tension = score / 100 * {tension_scale:.2f}`.
- **OPEC production** uses the same units as the dataset, million barrels per day.
- **USD index** captures dollar strength. Oil is priced in dollars, so a stronger dollar can affect global purchasing power.
- **News sentiment** is a -1 to +1 oil-news tone score. If a news CSV is provided, the model uses daily sentiment history.
- **Shock intensity** marks unusual disruptions such as war, sanctions, attacks, or abrupt supply decisions.
- **Forecast horizon** says how many coming days the forecast covers. For more than 1 day, the app repeatedly feeds each predicted price into the next day's prediction.
"""
            )

    raw_tension_level = float(tension_score) / 100.0 * tension_scale
    first_feature_row = build_dashboard_features(
        bundle,
        current_price=current_price,
        tension_level=raw_tension_level,
        production_level=production_level,
        usd_index=usd_index,
        news_sentiment=news_sentiment,
        shock_intensity=shock_intensity,
    )
    projected_prices = forecast_path(
        bundle,
        current_price=current_price,
        raw_tension_level=raw_tension_level,
        production_level=production_level,
        usd_index=usd_index,
        news_sentiment=news_sentiment,
        shock_intensity=shock_intensity,
        horizon_days=forecast_horizon_days,
    )
    predicted_price = projected_prices[-1]
    lower_bound, upper_bound = prediction_interval(
        bundle, predicted_price, forecast_horizon_days
    )
    up_probability = direction_probability(bundle, first_feature_row)
    forecast = prediction_output(
        float(current_price),
        predicted_price,
        horizon_days=forecast_horizon_days,
    )
    confidence = confidence_score(
        forecast,
        current_price=float(current_price),
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        up_probability=up_probability,
    )
    regime_name, regime_description = market_regime(
        first_feature_row, int(tension_score), float(current_price)
    )
    alerts = alert_messages(
        forecast,
        confidence,
        lower_bound,
        upper_bound,
        float(current_price),
        int(tension_score),
        regime_name,
        float(alert_threshold_pct),
    )

    render_scenario_strip(
        tension_score=int(tension_score),
        raw_tension_level=raw_tension_level,
        production_level=float(production_level),
        usd_index=float(usd_index),
        news_sentiment=float(news_sentiment),
        shock_intensity=float(shock_intensity),
        horizon_days=int(forecast_horizon_days),
    )

    metric_1, metric_2, metric_3, metric_4 = st.columns(4)
    metric_1.metric(
        f"Predicted price in {forecast_horizon_days} day"
        if forecast_horizon_days == 1
        else f"Predicted price in {forecast_horizon_days} days",
        f"{forecast['predicted_price']:.2f}",
    )
    metric_2.metric("% change", f"{forecast['percentage_change']:.2f}%")
    metric_3.metric("Direction", forecast["direction"])
    metric_4.metric("Confidence", f"{confidence}/100")

    detail_1, detail_2, detail_3 = st.columns(3)
    detail_1.metric("90% interval", f"{lower_bound:.2f} - {upper_bound:.2f}")
    detail_2.metric(
        "UP probability",
        "N/A" if up_probability is None else f"{up_probability * 100:.1f}%",
    )
    detail_3.metric("Market regime", regime_name)

    render_forecast_note(forecast["explanation"], forecast["direction"])

    st.caption(regime_description)

    forecast_tab, explain_tab, performance_tab, alerts_tab = st.tabs(
        ["Forecast", "Explainability", "Performance", "Alerts"]
    )

    with forecast_tab:
        st.subheader("Projected Path")
        st.caption(
            "This path is generated recursively from the next-day model, so longer horizons should be read as scenario estimates. The gold vertical bar marks the approximate 90% interval at the selected horizon."
        )
        render_projection_chart(projected_prices, lower_bound, upper_bound)

    with explain_tab:
        st.subheader("Feature Contributions")
        st.markdown(
            '<div class="small-muted">LightGBM contribution values show which features pushed this specific forecast up or down.</div>',
            unsafe_allow_html=True,
        )
        render_contributions(contribution_frame(bundle, first_feature_row))

    with performance_tab:
        st.subheader("Performance By Year")
        render_performance_by_year(bundle)

    with alerts_tab:
        st.subheader("Scenario Alerts")
        render_alerts(alerts)

    chart_1, chart_2 = st.columns([1.2, 1])

    with chart_1:
        st.subheader("Recent Oil Prices")
        st.markdown(
            '<div class="small-muted">Explore the historical Brent series used by the model.</div>',
            unsafe_allow_html=True,
        )
        price_history = bundle.get(
            "price_history", bundle.get("recent_prices", pd.DataFrame())
        )
        if isinstance(price_history, pd.DataFrame) and not price_history.empty:
            price_chart = price_history.copy()
            price_chart["date"] = pd.to_datetime(price_chart["date"])
            range_label = st.selectbox(
                "Display range",
                ("Last 120 observations", "Last 1 year", "Last 5 years", "Full history"),
            )
            if range_label == "Last 120 observations":
                price_chart = price_chart.tail(120)
            elif range_label == "Last 1 year":
                cutoff = price_chart["date"].max() - pd.DateOffset(years=1)
                price_chart = price_chart[price_chart["date"] >= cutoff]
            elif range_label == "Last 5 years":
                cutoff = price_chart["date"].max() - pd.DateOffset(years=5)
                price_chart = price_chart[price_chart["date"] >= cutoff]
            render_price_chart(price_chart)
        else:
            st.info("Recent prices will appear after training with oil price data.")

    with chart_2:
        st.subheader("Feature Importance")
        st.markdown(
            '<div class="small-muted">The strongest model signals appear at the top.</div>',
            unsafe_allow_html=True,
        )
        render_feature_importance(bundle)
        with st.expander("What these terms mean"):
            st.markdown(
                """
Feature importance shows how often LightGBM used each input while building its decision trees. A larger bar means the model relied on that feature more often, but it does not prove that feature caused the price move.

- **price**: today's oil price.
- **lag_1, lag_3, lag_7**: oil price 1, 3, and 7 days ago.
- **rolling_mean_7**: average oil price over the last 7 days.
- **rolling_std_7**: 7-day volatility; higher values mean recent prices moved more sharply.
- **event_intensity**: raw geopolitical-risk/conflict pressure from the conflict dataset.
- **event_lag_1**: previous day's geopolitical-risk value.
- **event_7d_rolling_sum**: total geopolitical-risk pressure over the last 7 days.
- **production_level**: OPEC production level.
- **production_lag_1**: previous production value.
- **production_change**: change in production from the previous period.
- **policy_indicator**: simple direction of OPEC policy or production movement.
- **usd_index / usd_change**: dollar strength and recent dollar movement.
- **shock_flag / shock_intensity**: unusual geopolitical, sanction, conflict, or supply-disruption conditions.
- **news_sentiment / news_volume**: oil-news tone and amount of news coverage.
- **event_price_interaction**, **production_price_interaction**, **usd_price_interaction**, **sentiment_price_interaction**, **event_production_interaction**: combined features that let the model learn whether tension, supply, dollar strength, or news matters more under different market conditions.
"""
            )


if __name__ == "__main__":
    main()
