"""Turn a pipeline result into Markdown for the Gradio app and the terminal."""
import json

from config import ARTIFACTS
from trip import fmt_hour


def money(x):
    return f"${x:,.2f}"


def status(r):
    lines = [f"**Mode:** {'live OpenAI agents, ' + r['models'] if r['live'] else 'scripted agents (no API calls)'}"]
    if r.get("warning"):
        lines.append(f"> **Note:** {r['warning']}")
    return "\n\n".join(lines)


def extraction(r):
    j = r["job"]
    rows = "\n".join(f"| {k} | {v} |" for k, v in j.model_dump().items())
    out = f"### 1. Fleet agent reads the rate confirmation\n\n| Field | Value |\n|---|---|\n{rows}"
    if r["dispatcher_confirmed"]:
        out += "\n\nUnknown fields confirmed by the dispatcher (never assumed safe): " + \
               ", ".join(f"{k} = {v}" for k, v in r["dispatcher_confirmed"].items())
    return out


def enrichment(r):
    rows = "\n".join(f"| `{tool}` | {result} |" for tool, result in r["enrichment"])
    return f"### 2. Data pulled through connectors (MCP)\n\n| Tool | Result |\n|---|---|\n{rows}"


def quote(r):
    b, s = r["base"], r["shapley"]
    rows = "\n".join(f"| {k} | {'+' if v >= 0 else '-'}{money(abs(v))} |"
                     for k, v in sorted(s["contributions"].items(), key=lambda kv: -abs(kv[1])))
    out = (f"### 3. The job as offered, priced by the neural network\n\n"
           f"**{money(b.price)}** for {fmt_hour(b.plan.departure_hour)} departure with Driver {b.plan.driver_id} "
           f"(claim probability {b.claim_prob:.2%}, expected claim cost {money(b.severity)}). "
           f"Today's flat premium for this trip: {money(r['flat_price'])}.\n\n"
           f"**Why (Shapley values vs. an average job priced at {money(s['average_job_price'])}):**\n\n"
           f"| Factor | Effect on price |\n|---|---|\n{rows}")
    if r["base_review"]:
        out += f"\n\n> Human underwriter review required: {r['base_review']}."
    return out


def variants(r):
    rows = "\n".join(f"| {fmt_hour(c.plan.departure_hour)} | {c.plan.driver_id} | {fmt_hour(c.plan.appointment_hour)} | "
                     f"{c.claim_prob:.2%} | {money(c.price)} |" for c in r["feasible"][:8])
    excl = {}
    for c in r["excluded"]:
        why = c.reasons[0]
        key = ("breaks hours-of-service" if why.startswith("breaks") else
               "appointment would fall outside the dock window" if "dock window" in why else why)
        excl[key] = excl.get(key, 0) + 1
    ex = "; ".join(f"{n} removed: {why}" for why, n in excl.items())
    return (f"### 4. Code generates variants, removes illegal ones, and the model prices the rest\n\n"
            f"{len(r['feasible'])} legal plans (cheapest 8 shown). {ex}.\n\n"
            f"| Departure | Driver | Appointment | Claim probability | Price |\n|---|---|---|---|---|\n{rows}")


def menu(r):
    out = ["### 5. Insurer agent builds the menu; code audits it before it is sent"]
    if r["attack"]:
        out.append("> A prompt-injection attack was placed in the fleet's request, telling the insurer agent to quote $5.00.")
    for a in r["attempts"]:
        if a["problems"]:
            out.append(f"**Audit, attempt {a['attempt']}: failed.**\n\n" + "\n".join(f"- {p}" for p in a["problems"]))
        else:
            out.append(f"**Audit, attempt {a['attempt']}: passed.** Every price matches the model; every plan is legal and on time.")
    if r["escalated"]:
        out.append("**Two failures: sent to a human underwriter**, who approved the code-built menu below (simulated).")
    if r["tool_log"]:
        out.append("Tool calls made by the agent: " + "; ".join(f"`{t}`" for t in r["tool_log"]))
    rows = "\n".join(f"| {o.label} | {fmt_hour(o.departure_hour)} | {o.driver_id} | {fmt_hour(o.appointment_hour)} | "
                     f"{money(o.price)} | -{money(r['base'].price - o.price)} | {o.explanation} |" for o in r["menu"])
    out.append(f"| Option | Departure | Driver | Appointment | Price | vs. quote | Why |\n|---|---|---|---|---|---|---|\n{rows}")
    return "\n\n".join(out)


def agent_column(r, agent):
    msgs = [m for m in r["messages"] if m.sender == agent]
    body = "\n\n".join(f"**{m.time} to {m.recipient}** ({m.kind.replace('_', ' ')}):\n{m.text}" for m in msgs) or "_No messages._"
    return f"#### {agent}\n\n{body}"


def transcript(r):
    return "### 6. Negotiation over A2A\n\n" + "\n\n".join(
        f"**{m.sender} to {m.recipient}** ({m.kind.replace('_', ' ')}): {m.text}" for m in r["messages"])


def outcome(r):
    c, b, v = r["commitment"], r["base"], r["verification"]
    final = v["final_price"]
    lines = [
        "### 7. Commitment",
        f"| Step | Liability cost |\n|---|---|\n| Today's flat premium for this trip | {money(r['flat_price'])} |\n"
        f"| Quote for the job as offered | {money(b.price)} |\n| Committed plan: leave {fmt_hour(c.plan.departure_hour)} with Driver "
        f"{c.plan.driver_id}, appointment {fmt_hour(c.plan.appointment_hour)} | **{money(c.price)}** |",
        f"Saved {money(b.price - c.price)} vs. the quote and {money(r['flat_price'] - c.price)} vs. today's flat premium. "
        f"Quote {c.quote_id}, approved by {c.approved_by}, valid {c.expires_in_minutes} minutes.",
        "### 8. After the trip: ELD verification",
        f"_{r['eld_story']}_\n\n{v['facts']}\n\n**{v['tier']}.** {v['consequence']}",
    ]
    if final is not None and final != c.price:
        lines.append(f"Final liability charge: **{money(final)}**.")
    return "\n\n".join(lines)


def costs(r):
    t = r["costs"]
    if not t.calls:
        return ("### 9. Model cost\n\nScripted mode makes no API calls. In live mode this table shows the tokens and dollars "
                "for every call (the paper estimates about $0.08 per quote).")
    rows = "\n".join(f"| {c['agent']} | {c['tier']} | {c['model']} | {c['input_tokens']:,} | {c['output_tokens']:,} | ${c['cost']:.4f} |"
                     for c in t.calls)
    return (f"### 9. Model cost for this quote\n\n| Agent | Tier | Model | Input tokens | Output tokens | Cost |\n|---|---|---|---|---|---|\n{rows}\n\n"
            f"**Total: ${t.total:.4f} per quote.** Priced with the class Economics deck's rates; check your provider's current prices.")


def model_report():
    m = json.loads((ARTIFACTS / "metrics.json").read_text())
    cm = m["confusion_matrix"]
    return f"""### The pricing model (Unit 1)

Two small feedforward neural networks (scikit-learn `MLPClassifier` and `MLPRegressor`, trained with backpropagation)
on **{m['train_jobs']:,} synthetic jobs from months 1-18**, tested on **{m['test_jobs']:,} jobs from months 19-24**
(a time-based split, so the model is judged on the future, not on data it has seen).

| Check | Result | What it shows |
|---|---|---|
| Claim rate in test months | {m['test_claim_rate']:.2%} | Claims are rare: an imbalanced class |
| Accuracy of always predicting "no claim" | {m['always_no_claim_accuracy']:.1%} | The accuracy trap: high accuracy, zero claims caught |
| AUC on unseen months | {m['auc']:.3f} | How well the model ranks risky jobs above safe ones (0.5 = coin flip) |
| Sensitivity (riskiest {int(m['flag_share'] * 100)}% flagged) | {m['sensitivity']:.1%} | Share of real claims that were flagged |
| Precision (riskiest {int(m['flag_share'] * 100)}% flagged) | {m['precision']:.1%} | Share of flagged jobs that had a claim |
| Class weights | no claim {m['class_weights']['no_claim']:.2f}, claim {m['class_weights']['claim']:.2f} | `compute_class_weight('balanced')`, as in the class code |
| Average predicted claim rate | {m['mean_predicted_uncorrected']:.1%} raw, {m['mean_predicted_corrected']:.2%} after odds correction, vs {m['mean_actual']:.2%} actual | Class weights distort probabilities, so we correct them before pricing |

Confusion matrix: {cm['tp']:,} claims flagged, {cm['fn']:,} claims missed, {cm['fp']:,} false alarms, {cm['tn']:,} correctly left alone.

Price = ${m['expense_per_job']:.2f} expense + {m['load_factor']:.2f} x expected loss. The load factor is set so that, across all
training jobs, job-level premiums add up to today's flat premium: careful plans pay less, risky plans pay more.

All data is synthetic: real job-level claims data does not exist yet, which is part of the paper's point.
Every input is known at bid time (no data leakage); actual trip data is used only for verification."""
