"""Ablation study: one model, with and without each group of inputs.

Every variant is run with the same walk-forward blocks and the same dates, so
the only thing that changes is the set of input columns. A group is a set of
column-name prefixes (edit GROUPS or pass --group name=prefix1,prefix2).

Run from the repo folder:
    python src/models/ablation.py --regimes data/clean/regimes_v0.csv
    python src/models/ablation.py --model logistic_regression --regimes data/clean/regimes_v0.csv
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from direction import LABEL, TRAIN_END, VAL_END, log_experiment
import walk_forward as wf

# Column-name prefixes that define each group of inputs
GROUPS = {
    "sentiment": ["sent_"],
    "regime": ["regime_", "trend_strength"],
    "events": ["ev_"],
    "hourly": ["hr_"],
}


# AUC differences smaller than this are treated as noise
noise_band = wf.auc_noise_band


def group_columns(cols, prefixes):
    """Columns whose name starts with any of the prefixes."""
    return [c for c in cols if any(c.startswith(p) for p in prefixes)]


def run_variant(df, cols, factory, folds):
    """Walk-forward score (calibrated probabilities) and number of predictions."""
    preds = wf.walk_forward(df, cols, factory, folds)
    return wf.score(preds[LABEL], preds["prob_cal"]), len(preds)


def verdict(delta_auc: float, n_rows: int) -> str:
    """What happens to AUC when the group is removed."""
    band = noise_band(n_rows)
    if delta_auc < -band:
        return "worse without it (group helps)"
    if delta_auc > band:
        return "better without it (group hurts)"
    return "no clear difference"


def main(features_path, regimes_path, hourly_path, sentiment_path, train_end,
         val_end, step_months, label, model_name, groups):
    suffix = f"_{label}" if label else ""
    df, cols = wf.prepare(features_path, regimes_path, val_end, hourly_path,
                          sentiment_path)
    eval_start = pd.Timestamp(train_end) + pd.Timedelta(days=1)
    folds = wf.make_folds(eval_start, val_end, step_months)

    registry = wf.build_registry(wf.tune_logistic_C(df, cols, eval_start), df)
    if model_name not in registry:
        raise SystemExit(f"Unknown model. Available: {list(registry)}")
    factory = registry[model_name]

    full, n_rows = run_variant(df, cols, factory, folds)
    rows = [{"variant": "all features", "n_features": len(cols), **full}]
    present = {}
    for name, prefixes in groups.items():
        gcols = group_columns(cols, prefixes)
        if not gcols:
            print(f"Group '{name}': no matching columns, skipped")
            continue
        present[name] = gcols
        keep = [c for c in cols if c not in gcols]
        if not keep:
            print(f"Group '{name}': would remove every feature, skipped")
            continue
        m, _ = run_variant(df, keep, factory, folds)
        rows.append({"variant": f"without {name}", "n_features": len(keep), **m,
                     "delta_auc": m["auc"] - full["auc"],
                     "delta_log_loss": m["log_loss"] - full["log_loss"],
                     "effect": verdict(m["auc"] - full["auc"], n_rows)})

    table = pd.DataFrame(rows).set_index("variant").round(4)
    print(f"\nAblation for {model_name} (calibrated probabilities, "
          f"{eval_start.date()} to {val_end}):")
    print(table[["n_features", "accuracy", "balanced_acc", "auc", "log_loss",
                 "delta_auc", "effect"]].to_string())
    print(f"\nAUC differences under {noise_band(n_rows):.3f} "
          f"(about two standard errors for {n_rows} predictions) are treated as noise.")
    for name, gcols in present.items():
        print(f"  {name}: {gcols}")

    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    for variant, r in table.iterrows():
        log_experiment({"time": stamp, "data": label or "default",
                        "model": f"{model_name}_ablation_{variant.replace(' ', '_')}",
                        "features": json.dumps(cols),
                        "settings": f"step_months={step_months}",
                        "split": f"walk-forward {eval_start.date()}..{val_end}",
                        "val_accuracy": r["accuracy"],
                        "val_balanced_acc": r["balanced_acc"],
                        "val_auc": r["auc"], "val_log_loss": r["log_loss"]})
    wf.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(wf.REPORTS_DIR / f"ablation_{model_name}{suffix}.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=str(wf.FEATURES_PATH))
    ap.add_argument("--regimes", default=None)
    ap.add_argument("--hourly", default=None, help="hourly features parquet to merge")
    ap.add_argument("--sentiment", default=None, help="sentiment csv to merge")
    ap.add_argument("--train-end", default=TRAIN_END)
    ap.add_argument("--val-end", default=VAL_END)
    ap.add_argument("--step-months", type=int, default=6)
    ap.add_argument("--label", default="")
    ap.add_argument("--model", default="lightgbm" if wf.LGBMClassifier
                    else "hist_gradient_boosting")
    ap.add_argument("--group", action="append", default=[],
                    help="name=prefix1,prefix2 (adds or replaces a group)")
    a = ap.parse_args()
    groups = {k: list(v) for k, v in GROUPS.items()}
    for g in a.group:
        n, _, pre = g.partition("=")
        groups[n.strip()] = [p for p in pre.split(",") if p]
    opt = lambda p: Path(p) if p else None
    main(Path(a.features), opt(a.regimes), opt(a.hourly), opt(a.sentiment),
         a.train_end, a.val_end, a.step_months, a.label, a.model, groups)
