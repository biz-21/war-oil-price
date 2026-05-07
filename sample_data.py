from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate_sample_datasets(
    data_dir: str | Path = "data",
    seed: int = 42,
) -> dict[str, Path]:
    """Create deterministic sample CSVs so the full pipeline can run locally.

    These files are for project smoke tests and dashboard demos. Replace them
    with real Brent/WTI, geopolitical event, and OPEC datasets for analysis.
    """

    rng = np.random.default_rng(seed)
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    daily_dates = pd.date_range("2019-01-01", "2024-12-31", freq="D")
    monthly_dates = pd.date_range("2018-12-01", "2024-12-01", freq="MS")

    production = []
    policies = []
    current_production = 31.0
    for month_number, date in enumerate(monthly_dates):
        seasonal = 0.18 * np.sin(month_number / 3.5)
        policy_shock = rng.choice([-0.45, 0.0, 0.35], p=[0.18, 0.62, 0.20])
        current_production = max(
            24.0,
            current_production + seasonal + policy_shock + rng.normal(0, 0.12),
        )
        production.append(round(current_production, 3))

        if policy_shock < -0.05:
            policies.append("cut")
        elif policy_shock > 0.05:
            policies.append("increase")
        else:
            policies.append("hold")

    opec_df = pd.DataFrame(
        {
            "date": monthly_dates,
            "production_level": production,
            "policy": policies,
        }
    )
    opec_daily = (
        opec_df.set_index("date")
        .reindex(daily_dates)
        .ffill()
        .reset_index()
        .rename(columns={"index": "date"})
    )
    opec_daily["production_change"] = (
        opec_daily["production_level"].diff().fillna(0.0)
    )

    conflict_rows = []
    conflict_daily = []
    for idx, date in enumerate(daily_dates):
        baseline_events = 0.45 + 0.25 * np.sin(idx / 45.0)
        shock_window = 1.0 if date.year in (2020, 2022) else 0.0
        event_count = rng.poisson(max(0.05, baseline_events + shock_window * 0.55))

        daily_intensity = 0.0
        for event_number in range(event_count):
            fatalities = int(rng.gamma(shape=2.0 + shock_window, scale=2.2))
            fatalities = max(fatalities, 1)
            severity = fatalities + rng.uniform(0.0, 2.5)
            daily_intensity += severity
            conflict_rows.append(
                {
                    "date": date,
                    "event_id": f"{date:%Y%m%d}-{event_number + 1}",
                    "fatalities": fatalities,
                    "severity": round(severity, 3),
                }
            )
        conflict_daily.append({"date": date, "event_intensity": daily_intensity})

    conflict_df = pd.DataFrame(conflict_rows)
    conflict_daily_df = pd.DataFrame(conflict_daily)

    price = 58.0
    price_rows = []
    previous_intensity = 0.0
    previous_production = float(opec_daily.loc[0, "production_level"])
    for idx, date in enumerate(daily_dates):
        event_intensity = float(conflict_daily_df.loc[idx, "event_intensity"])
        production_level = float(opec_daily.loc[idx, "production_level"])
        production_change = production_level - previous_production

        drift = 0.015 * np.sin(idx / 60.0)
        conflict_pressure = 0.055 * event_intensity + 0.025 * previous_intensity
        supply_pressure = -0.85 * production_change - 0.05 * (production_level - 30.0)
        market_noise = rng.normal(0, 0.75)

        price = max(
            20.0,
            price + drift + conflict_pressure + supply_pressure + market_noise,
        )
        price_rows.append({"date": date, "price": round(price, 3)})

        previous_intensity = event_intensity
        previous_production = production_level

    oil_df = pd.DataFrame(price_rows)

    oil_path = data_path / "oil_prices.csv"
    conflict_path = data_path / "conflicts.csv"
    opec_path = data_path / "opec.csv"

    oil_df.to_csv(oil_path, index=False)
    conflict_df.to_csv(conflict_path, index=False)
    opec_df.to_csv(opec_path, index=False)

    return {
        "oil": oil_path,
        "conflict": conflict_path,
        "opec": opec_path,
    }


if __name__ == "__main__":
    created = generate_sample_datasets()
    for name, path in created.items():
        print(f"{name}: {path}")
