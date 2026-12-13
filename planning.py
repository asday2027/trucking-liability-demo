"""Plain code (no LLM): load the scenario, build candidate plans, check the hard rules, price them."""
import json
import math

from config import DEMO_DIR, HOS_BUFFER_HOURS
from ontology import Driver, Plan, PricedPlan
from pricing import plan_features, price_features
from trip import fmt_hour, parse_hour, trip_hours


def load_context():
    """The 'MCP' data sources, faked as local files: drivers (ELD), weather, fleet and shipper notes."""
    read = lambda name: json.loads((DEMO_DIR / name).read_text())
    return {
        "drivers": {k: Driver(**v) for k, v in read("drivers.json").items()},
        "weather": read("weather.json"),
        "fleet": read("fleet.json"),
        "shipper": read("shipper.json"),
        "eld_scenarios": read("eld_scenarios.json"),
    }


def needed_appointment(arrival, current_appointment):
    """Keep the current appointment if the truck arrives in time; otherwise the next half hour after arrival + 15 min."""
    if arrival <= current_appointment:
        return current_appointment
    return math.ceil((arrival + 0.25) * 2) / 2


def evaluate(job, ctx, departure_hour, driver_id, appointment_hour=None):
    """Check one plan against the ontology's hard rules, then price it with the model."""
    driver = ctx["drivers"].get(driver_id)
    if driver is None:
        raise ValueError(f"Unknown driver {driver_id}")
    hrs = trip_hours(job.miles)
    arrival = departure_hour + hrs
    current = parse_hour(job.appointment_time)
    appt = needed_appointment(arrival, current) if appointment_hour is None else appointment_hour
    lo, hi = (parse_hour(t) for t in ctx["shipper"]["dock_window"])
    reasons = []
    if driver.hours_left < hrs + HOS_BUFFER_HOURS:
        reasons.append(f"breaks hours-of-service: {driver.name} has {driver.hours_left:g} h left, trip needs {hrs + HOS_BUFFER_HOURS:.1f} h")
    if not driver.approved:
        reasons.append(f"{driver.name} is not approved by the insurer")
    if departure_hour < parse_hour(ctx["fleet"]["earliest_departure"]):
        reasons.append("truck not available that early")
    if arrival > appt:
        reasons.append(f"arrives {fmt_hour(arrival)}, after the {fmt_hour(appt)} appointment")
    if not (lo <= appt <= hi):
        reasons.append(f"appointment {fmt_hour(appt)} is outside the dock window")
    priced = price_features(plan_features(job, driver, departure_hour, ctx["weather"]["hourly_rain"]))
    return PricedPlan(plan=Plan(departure_hour=departure_hour, driver_id=driver_id, appointment_hour=appt),
                      arrival_hour=arrival, feasible=not reasons, reasons=reasons, **priced)


def candidates(job, ctx):
    """Code generates variants (departures every hour, each driver); the model prices every one."""
    pickup = parse_hour(job.pickup_time)
    hours = sorted({pickup, *[float(h) for h in range(1, 9)]})
    return [evaluate(job, ctx, h, d) for h in hours for d in ctx["drivers"]]


def describe(pp):
    p = pp.plan
    return f"leave {fmt_hour(p.departure_hour)} with Driver {p.driver_id}, appointment {fmt_hour(p.appointment_hour)}"
