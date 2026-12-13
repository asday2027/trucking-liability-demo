"""Train the pricing model: two small feedforward neural networks.

1. Frequency network (MLPClassifier): probability that a job produces a liability claim.
2. Severity network (MLPRegressor): expected cost of a claim, if one happens.
Expected loss = probability x severity. Price = expense load + (load factor x expected loss).

Course concepts on display:
- Held-out testing by TIME: train on months 1-18, test on months 19-24.
- Imbalanced classes: about 1% of jobs have a claim, so we use class weights
  (sklearn's compute_class_weight, as in the class code) and do not judge the model on accuracy.
- Class weights distort probabilities, so we correct the odds before pricing (calibration).
- Sensitivity, precision and a confusion matrix for jobs flagged as high risk.

Run:  python model/train.py
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import ARTIFACTS, DATA_DIR, EXPENSE_PER_JOB, FLAT_RATE_PER_MILE  # noqa: E402
from features import NUMERIC, to_matrix  # noqa: E402

TRAIN_MONTHS = 18
FLAG_SHARE = 0.10   # flag the riskiest 10% of jobs as "high risk"


def correct(p_weighted, odds_k):
    """Undo the effect of class weights: weighted odds = true odds x (w1/w0)."""
    odds = p_weighted / (1 - p_weighted) * odds_k
    return odds / (1 + odds)


def main():
    df = pd.read_csv(DATA_DIR / "jobs.csv")
    train, test = df[df.month <= TRAIN_MONTHS], df[df.month > TRAIN_MONTHS]
    Xtr, ytr, Xte, yte = to_matrix(train), train.claim.to_numpy(), to_matrix(test), test.claim.to_numpy()
    print(f"Train: months 1-{TRAIN_MONTHS}, {len(train):,} jobs | Test: months {TRAIN_MONTHS + 1}-24, {len(test):,} jobs")

    # --- 1. Frequency network, trained with class weights ---
    w0, w1 = compute_class_weight("balanced", classes=np.array([0, 1]), y=ytr)
    sample_weight = np.where(ytr == 1, w1, w0)
    freq = Pipeline([
        ("scale", StandardScaler()),
        ("mlp", MLPClassifier(hidden_layer_sizes=(32, 16), activation="relu", alpha=1e-3,
                              batch_size=1024, learning_rate_init=1e-3, max_iter=25, random_state=42)),
    ])
    print(f"Training frequency network (class weights: no claim {w0:.2f}, claim {w1:.2f})...")
    freq.fit(Xtr, ytr, mlp__sample_weight=sample_weight)
    odds_k = w0 / w1
    p_weighted = freq.predict_proba(Xte)[:, 1]
    p = correct(p_weighted, odds_k)

    # --- 2. Severity network, trained only on jobs that had a claim ---
    claims = train[train.claim == 1]
    sev = Pipeline([
        ("scale", StandardScaler()),
        ("mlp", MLPRegressor(hidden_layer_sizes=(16,), alpha=1e-2, max_iter=500, random_state=42)),
    ])
    print(f"Training severity network on {len(claims):,} claims...")
    sev.fit(to_matrix(claims), np.log(claims.claim_cost))
    resid = np.log(claims.claim_cost) - sev.predict(to_matrix(claims))
    smear = float(np.mean(np.exp(resid)))   # converts a log-scale prediction back to an average dollar cost

    # --- 3. Price load: total job-level premium equals today's flat premium on the same jobs ---
    p_tr = correct(freq.predict_proba(Xtr)[:, 1], odds_k)
    el_tr = p_tr * np.exp(sev.predict(Xtr)) * smear
    flat_tr = train.miles.to_numpy() * FLAT_RATE_PER_MILE
    load = float((flat_tr.mean() - EXPENSE_PER_JOB) / el_tr.mean())

    # --- 4. Evaluation on later, unseen months ---
    always_no = float((yte == 0).mean())
    threshold = float(np.quantile(p, 1 - FLAG_SHARE))
    flagged = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(yte, flagged).ravel()
    deciles = pd.qcut(p, 10, labels=False, duplicates="drop")
    calib = pd.DataFrame({"decile": deciles, "pred": p, "pred_uncorrected": p_weighted, "actual": yte}) \
        .groupby("decile").mean().reset_index()
    metrics = {
        "train_jobs": int(len(train)), "test_jobs": int(len(test)),
        "test_claim_rate": float(yte.mean()),
        "always_no_claim_accuracy": always_no,
        "auc": float(roc_auc_score(yte, p)),
        "flag_share": FLAG_SHARE,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "accuracy_at_flag": float((tp + tn) / len(yte)),
        "sensitivity": float(tp / (tp + fn)),
        "precision": float(tp / (tp + fp)),
        "mean_predicted_corrected": float(p.mean()),
        "mean_predicted_uncorrected": float(p_weighted.mean()),
        "mean_actual": float(yte.mean()),
        "calibration_by_decile": calib[["decile", "pred", "pred_uncorrected", "actual"]].round(5).to_dict("records"),
        "class_weights": {"no_claim": float(w0), "claim": float(w1)},
        "load_factor": load, "expense_per_job": EXPENSE_PER_JOB,
    }

    # --- 5. Charts ---
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.8))
    x = calib.decile + 1
    a1.plot(x, calib.actual * 100, "o-", label="Actual claim rate", color="#1f1f1f")
    a1.plot(x, calib.pred * 100, "s--", label="Predicted (odds corrected)", color="#4D1979")
    a1.set_title("After odds correction: matches reality")
    a2.plot(x, calib.actual * 100, "o-", label="Actual claim rate", color="#1f1f1f")
    a2.plot(x, calib.pred_uncorrected * 100, "^:", label="Predicted (raw, class-weighted)", color="#b07cc6")
    a2.set_title("Raw class-weighted output: far too high")
    for a in (a1, a2):
        a.set_xlabel("Risk decile (1 = safest, 10 = riskiest)")
        a.set_ylabel("Claim rate (%)")
        a.set_ylim(bottom=0)
        a.legend(frameon=False, fontsize=8)
    fig.suptitle("Calibration on held-out months 19-24", fontsize=11)
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "calibration.png", dpi=150)

    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    cm = np.array([[tn, fp], [fn, tp]])
    ax.imshow(cm, cmap="Purples")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center", color="black", fontsize=11)
    ax.set_xticks([0, 1], ["Not flagged", "Flagged high risk"])
    ax.set_yticks([0, 1], ["No claim", "Claim"])
    ax.set_title(f"Confusion matrix (top {int(FLAG_SHARE * 100)}% flagged)")
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "confusion.png", dpi=150)

    baseline = {c: float(train[c].mean()) for c in NUMERIC}
    baseline["cargo"] = "general"
    joblib.dump({"freq": freq, "sev": sev, "odds_k": odds_k, "smear": smear, "load": load,
                 "expense": EXPENSE_PER_JOB, "baseline": baseline}, ARTIFACTS / "pricing_model.joblib")
    (ARTIFACTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print(f"\nAlways predicting 'no claim' is {always_no:.1%} accurate and catches 0 claims (the accuracy trap).")
    print(f"AUC on unseen months: {metrics['auc']:.3f}")
    print(f"Flagging the riskiest {int(FLAG_SHARE * 100)}%: sensitivity {metrics['sensitivity']:.1%}, precision {metrics['precision']:.1%}")
    print(f"Calibration: predicted {p.mean():.2%} (raw class-weighted {p_weighted.mean():.1%}) vs actual {yte.mean():.2%}")
    print(f"Price load factor {load:.2f}, expense ${EXPENSE_PER_JOB:.2f} per job")
    print(f"Saved model, metrics and charts to {ARTIFACTS}")


if __name__ == "__main__":
    main()
