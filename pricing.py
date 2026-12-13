"""Pricing: the ONLY place a price can come from.

price = expense per job + load factor x (claim probability x expected claim cost)
Also computes exact Shapley values, which split a price into the contribution of each factor
compared with an average job (e.g. "night driving +$14, rain +$9").
"""
from functools import lru_cache
from itertools import combinations
from math import factorial

import joblib
import numpy as np

from config import ARTIFACTS, FEATURES
from features import row_to_matrix
from trip import night_share, rain_along, trip_hours

LABELS = {
    "night_share": "Night driving",
    "rain": "Rain on the route",
    "hours_margin": "Driver's spare legal hours",
    "years_experience": "Driver experience",
    "violations_3yr": "Driver's violations",
    "miles": "Trip length",
    "cargo": "Cargo type",
}


@lru_cache(maxsize=1)
def model():
    path = ARTIFACTS / "pricing_model.joblib"
    if not path.exists():
        raise FileNotFoundError("No trained model yet. Run: python data/generate_data.py && python model/train.py")
    return joblib.load(path)


def plan_features(job, driver, departure_hour, hourly_rain):
    """Turn a plan into the facts the model reads (only facts known at bid time: no leakage)."""
    hrs = trip_hours(job.miles)
    return {
        "night_share": night_share(departure_hour, hrs),
        "rain": rain_along(departure_hour, hrs, hourly_rain),
        "hours_margin": driver.hours_left - hrs,
        "years_experience": driver.years_experience,
        "violations_3yr": driver.violations_3yr,
        "miles": job.miles,
        "cargo": job.cargo or "general",
    }


def price_features(f):
    m = model()
    X = row_to_matrix(f)
    pw = m["freq"].predict_proba(X)[0, 1]
    odds = pw / (1 - pw) * m["odds_k"]          # undo the class-weight distortion
    p = odds / (1 + odds)
    severity = float(np.exp(m["sev"].predict(X)[0]) * m["smear"])
    expected_loss = p * severity
    price = m["expense"] + m["load"] * expected_loss
    return {"claim_prob": float(p), "severity": severity, "expected_loss": float(expected_loss), "price": round(float(price), 2)}


def shapley(f):
    """Exact Shapley values over the 7 factors (2^7 = 128 coalitions), against the average job."""
    base = model()["baseline"]
    n = len(FEATURES)
    cache = {}

    def value(subset):
        key = frozenset(subset)
        if key not in cache:
            mixed = {k: (f[k] if k in subset else base[k]) for k in FEATURES}
            cache[key] = price_features(mixed)["price"]
        return cache[key]

    contrib = {}
    for k in FEATURES:
        others = [x for x in FEATURES if x != k]
        total = 0.0
        for r in range(n):
            for S in combinations(others, r):
                w = factorial(r) * factorial(n - r - 1) / factorial(n)
                total += w * (value(set(S) | {k}) - value(set(S)))
        contrib[LABELS[k]] = round(total, 2)
    return {"average_job_price": value(set()), "contributions": contrib}
