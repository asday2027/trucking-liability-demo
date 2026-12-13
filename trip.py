"""Small helpers that turn a plan into the facts the pricing model uses."""
import math
import numpy as np
from config import AVG_SPEED_MPH, NIGHT_START, NIGHT_END


def trip_hours(miles):
    return miles / AVG_SPEED_MPH


def night_share(departure_hour, hours, step=0.05):
    """Share of driving time between 10 PM and 5 AM. Works on numbers or numpy arrays."""
    dep = np.asarray(departure_hour, dtype=float)
    hrs = np.asarray(hours, dtype=float)
    steps = np.arange(0, 1, step) + step / 2            # sample points along the trip
    t = (dep[..., None] + hrs[..., None] * steps) % 24
    night = (t >= NIGHT_START) | (t < NIGHT_END)
    out = night.mean(axis=-1)
    return float(out) if out.ndim == 0 else out


def rain_along(departure_hour, hours, hourly_rain):
    """Average forecast rain probability over the hours the truck is driving."""
    samples = [hourly_rain[int(math.floor(departure_hour + hours * f)) % 24] for f in np.linspace(0.05, 0.95, 10)]
    return float(np.mean(samples))


def fmt_hour(h):
    h = h % 24
    hh, mm = int(h), int(round((h - int(h)) * 60))
    if mm == 60:
        hh, mm = hh + 1, 0
    return f"{hh % 24:02d}:{mm:02d}"


def parse_hour(text):
    hh, mm = text.strip().split(":")[:2]
    return int(hh) + int(mm) / 60
