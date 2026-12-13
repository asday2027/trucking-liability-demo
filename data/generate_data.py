"""Generate a SYNTHETIC history of trucking jobs and liability claims.

Real job-level claims data does not exist yet (that is part of our paper's point), so we
simulate it. Each job gets a claim drawn from a hidden "true risk" formula. The pricing model
never sees this formula; it has to learn the risk from the data, like it would in real life.
Claims are rare (about 1%), which recreates the imbalanced-class problem from the Fit deck.

Run:  python data/generate_data.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATA_DIR, CARGO_TYPES  # noqa: E402
from trip import night_share, trip_hours  # noqa: E402

N_JOBS = 300_000
MONTHS = 24
rng = np.random.default_rng(42)


def true_logit(df):
    """The hidden risk formula. Only this script knows it."""
    fatigue = np.clip(3.0 - df.hours_margin, 0, None)          # less than 3 spare legal hours = tired
    cargo = df.cargo.map({"general": 0.0, "refrigerated": 0.15, "equipment": 0.50, "aggregate": 0.35})
    return (-5.25
            + 0.60 * df.night_share
            + 0.45 * df.rain
            + 0.35 * df.night_share * df.rain                   # night AND rain is worse than either
            + 0.12 * fatigue
            + 0.30 * df.violations_3yr
            - 0.030 * df.years_experience
            + 0.25 * (df.miles - 240) / 100
            + cargo)


def main():
    miles = np.clip(rng.lognormal(np.log(230), 0.45, N_JOBS), 40, 575).round()   # max ~10.5 driving hours
    hours = trip_hours(miles)
    # departures lean toward daytime, with a real share of night runs
    dep = rng.choice(np.arange(24), N_JOBS, p=np.r_[np.full(6, 0.035), np.full(12, 0.055), np.full(6, 0.0217)] / 1.0002)
    dep = dep + rng.uniform(0, 1, N_JOBS)
    # forecast rain: mostly dry, sometimes wet
    rain = np.where(rng.uniform(size=N_JOBS) < 0.7, rng.beta(1, 9, N_JOBS), rng.beta(5, 3, N_JOBS))
    # only legal plans are ever run, so spare hours are never negative
    hours_left = np.minimum(11.0, hours + rng.uniform(0.25, 9.0, N_JOBS))
    df = pd.DataFrame({
        "job_id": np.arange(N_JOBS),
        "month": rng.integers(1, MONTHS + 1, N_JOBS),
        "departure_hour": dep.round(2),
        "miles": miles,
        "night_share": night_share(dep, hours).round(3),
        "rain": rain.round(3),
        "hours_margin": (hours_left - hours).round(2),
        "years_experience": np.clip(rng.gamma(2.2, 4.0, N_JOBS), 0, 35).round(1),
        "violations_3yr": np.minimum(rng.poisson(0.5, N_JOBS), 5),
        "cargo": rng.choice(CARGO_TYPES, N_JOBS, p=[0.55, 0.15, 0.15, 0.15]),
    })
    p = 1 / (1 + np.exp(-true_logit(df)))
    df["claim"] = (rng.uniform(size=N_JOBS) < p).astype(int)
    # claim cost (severity): lognormal, larger for heavy cargo and night crashes
    mean_sev = 2500 * np.exp(df.cargo.map({"general": 0, "refrigerated": 0.10, "equipment": 0.30, "aggregate": 0.15})
                             + 0.25 * df.night_share)
    sigma = 0.9
    sev = rng.lognormal(np.log(mean_sev) - sigma ** 2 / 2, sigma)
    df["claim_cost"] = np.where(df.claim == 1, sev.round(2), 0.0)
    df = df.sort_values(["month", "job_id"]).reset_index(drop=True)
    out = DATA_DIR / "jobs.csv"
    df.to_csv(out, index=False)
    print(f"Wrote {len(df):,} synthetic jobs to {out}")
    print(f"Claim rate: {df.claim.mean():.2%}  ({df.claim.sum():,} claims)  |  average claim cost: ${df.loc[df.claim == 1, 'claim_cost'].mean():,.0f}")


if __name__ == "__main__":
    main()
