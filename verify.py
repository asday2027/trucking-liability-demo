"""Verification after the trip: compare the ELD record with the commitment (plain code)."""
from config import COMPLIANCE_TOLERANCE_MIN, MAJOR_RISK_RATIO, MINOR_SURCHARGE
from planning import evaluate
from trip import fmt_hour, parse_hour


def verify(commitment, eld, job, ctx, original_quote_price):
    plan = commitment.plan
    actual_dep = parse_hour(eld["actual_departure"])
    driver = ctx["drivers"].get(eld["driver_id"])
    minutes_off = abs(actual_dep - plan.departure_hour) * 60
    facts = (f"Committed: leave {fmt_hour(plan.departure_hour)} with Driver {plan.driver_id}. "
             f"ELD shows: left {eld['actual_departure']} with Driver {eld['driver_id']}.")

    if driver is None or not driver.approved:
        return _major("an unapproved driver ran the load", facts)
    if eld.get("hos_violation"):
        return _major("the driver broke hours-of-service limits", facts)
    if eld["driver_id"] == plan.driver_id and minutes_off <= COMPLIANCE_TOLERANCE_MIN:
        return {"tier": "Compliant", "facts": facts, "final_price": commitment.price,
                "consequence": f"Within {COMPLIANCE_TOLERANCE_MIN} minutes of the plan: the ${commitment.price:,.2f} price stands."}

    actual = evaluate(job, ctx, actual_dep, eld["driver_id"], plan.appointment_hour)
    if not actual.feasible:
        return _major(f"the plan actually driven broke a hard rule ({actual.reasons[0]})", facts)
    if actual.price >= commitment.price * MAJOR_RISK_RATIO:
        return _major(f"the plan actually driven carried far more risk than the one committed to (model price "
                      f"${actual.price:,.2f} vs. ${commitment.price:,.2f} committed; the original quote was "
                      f"${original_quote_price:,.2f})", facts)
    final = round(actual.price * (1 + MINOR_SURCHARGE), 2)
    return {"tier": "Minor deviation", "facts": facts, "final_price": final,
            "consequence": (f"Repriced to the plan actually driven (${actual.price:,.2f}) plus a "
                            f"{int(MINOR_SURCHARGE * 100)}% surcharge = ${final:,.2f}. Logged against the fleet's trust score.")}


def _major(why, facts):
    return {"tier": "Major violation", "facts": facts, "final_price": None,
            "consequence": (f"No coverage for this job because {why}. Under the MCS-90 endorsement the insurer still pays "
                            "any injured third party, then recovers the full cost from the fleet. Sent to a human claims reviewer.")}
