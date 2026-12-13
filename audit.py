"""The audit loop's checks: plain code, run before any menu is sent."""
from config import FLAT_RATE_PER_MILE, REVIEW_CEILING, REVIEW_RATIO
from planning import evaluate
from trip import fmt_hour


def audit_menu(menu, job, ctx):
    """Every price must match the model exactly; every plan must be legal and on time."""
    problems = []
    if not menu:
        problems.append("menu is empty")
    for opt in menu:
        pp = evaluate(job, ctx, opt.departure_hour, opt.driver_id, opt.appointment_hour)
        if abs(pp.price - opt.price) > 0.01:
            problems.append(f"'{opt.label}': stated price ${opt.price:,.2f} but the model prices this plan at ${pp.price:,.2f}")
        for r in pp.reasons:
            problems.append(f"'{opt.label}' ({fmt_hour(opt.departure_hour)}, Driver {opt.driver_id}): {r}")
    return problems


def review_reason(price, job):
    """A human underwriter must review any quote above the ceiling or far above the usual lane price."""
    usual = job.miles * FLAT_RATE_PER_MILE
    if price > REVIEW_CEILING:
        return f"${price:,.2f} is above the ${REVIEW_CEILING:,.0f} ceiling"
    if price > REVIEW_RATIO * usual:
        return f"${price:,.2f} is more than {int((REVIEW_RATIO - 1) * 100)}% above the usual ${usual:,.2f} for this lane"
    return None
