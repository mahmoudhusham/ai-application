"""Zero-shot foundation model reference for next-day direction.

A pretrained time-series model (Chronos-Bolt) is given the recent daily returns
of one pair and forecasts the distribution of the next day's return. The share
of that distribution above zero is used as prob_up. Nothing is trained, so
there is no tuning and no calibration.

It is scored on exactly the same dates and with the same metrics as the
walk-forward benchmark.

Setup:
    pip install chronos-forecasting torch
Run from the repo folder:
    python src/models/zero_shot.py
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from direction import LABEL, TRAIN_END, VAL_END, log_experiment
import walk_forward as wf

MODEL_NAME = "amazon/chronos-bolt-small"
LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


# ----------------------------------------------------------- probabilities
def prob_up_from_quantiles(levels, values) -> float:
    """P(next return > 0) from quantiles of the forecast distribution.

    Linear interpolation of the quantile function at 0. If 0 is outside the
    forecast quantiles, the probability is capped by the outermost level.
    """
    levels = np.asarray(levels, dtype=float)
    values = np.maximum.accumulate(np.asarray(values, dtype=float))
    below = np.interp(0.0, values, levels,
                      left=levels[0] / 2, right=(1 + levels[-1]) / 2)
    return float(1.0 - below)


def zero_shot_probs(df, return_col, start, end, context, predict_quantiles,
                    batch_size=256) -> pd.DataFrame:
    """prob_up for every row with start <= date <= end.

    The context for a row is that pair's returns up to and including the row's
    own date, at most `context` days. predict_quantiles(list_of_1d_arrays)
    must return an array of shape (n, len(LEVELS)).
    """
    contexts, keep = [], []
    for _, g in df.groupby("pair", sort=False):
        r = g[return_col].to_numpy(dtype=float)
        for pos, (ix, d) in enumerate(zip(g.index, g["date"])):
            if start <= d <= end:
                contexts.append(r[max(0, pos - context + 1): pos + 1])
                keep.append(ix)

    probs = []
    for b in range(0, len(contexts), batch_size):
        q = np.asarray(predict_quantiles(contexts[b:b + batch_size]))
        probs.extend(prob_up_from_quantiles(LEVELS, row) for row in q)

    out = df.loc[keep, ["date", "pair", LABEL]].copy()
    out["prob_up"] = probs
    return out


# --------------------------------------------------------------- the model
def load_chronos(name: str):
    """Return a predict_quantiles(list_of_arrays) function backed by Chronos."""
    import torch
    from chronos import BaseChronosPipeline

    pipeline = BaseChronosPipeline.from_pretrained(name, device_map="cpu")
    return make_predictor(pipeline)


def make_predictor(pipeline):
    """Wrap a Chronos pipeline as predict_quantiles(list_of_arrays)."""
    import torch

    def predict(contexts):
        tensors = [torch.tensor(c, dtype=torch.float32) for c in contexts]
        quantiles, _ = pipeline.predict_quantiles(
            tensors, prediction_length=1, quantile_levels=LEVELS)
        return quantiles[:, 0, :].float().numpy()   # (n, len(LEVELS))

    return predict


# -------------------------------------------------------------------- main
def main(features_path, train_end, val_end, return_col, context, model_name,
         label):
    suffix = f"_{label}" if label else ""
    df, cols = wf.prepare(features_path, None, val_end)
    if return_col not in df.columns:
        hints = [c for c in df.columns if "ret" in c]
        raise SystemExit(f"Return column '{return_col}' not found. "
                         f"Columns containing 'ret': {hints}. Use --return-col.")
    start = pd.Timestamp(train_end) + pd.Timedelta(days=1)

    preds = zero_shot_probs(df, return_col, start, pd.Timestamp(val_end),
                            context, load_chronos(model_name))
    m = wf.score(preds[LABEL], preds["prob_up"])
    rows = wf.score_baselines(df, preds) + [
        {"model": "chronos_zero_shot", "probs": "zero_shot", **m}]
    table = pd.DataFrame(rows).set_index(["model", "probs"]).round(4)
    print(f"Zero-shot results, {start.date()} to {val_end} "
          f"({len(preds)} predictions):")
    print(table.to_string())
    print("prob_up spread:", preds["prob_up"].describe().round(4).to_dict())

    wf.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    wf.PRED_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(wf.REPORTS_DIR / f"zero_shot_results{suffix}.csv")
    out = preds[["date", "pair", "prob_up"]].copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    out.round(4).to_csv(wf.PRED_DIR / f"zero_shot_predictions{suffix}.csv", index=False)
    log_experiment({"time": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    "data": label or "default", "model": "chronos_zero_shot",
                    "features": json.dumps([return_col]),
                    "settings": f"{model_name}, context={context}",
                    "split": f"{start.date()}..{val_end}",
                    **{f"val_{k}": round(v, 4) for k, v in m.items()}})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=str(wf.FEATURES_PATH))
    ap.add_argument("--train-end", default=TRAIN_END)
    ap.add_argument("--val-end", default=VAL_END)
    ap.add_argument("--return-col", default="ret_1d",
                    help="column holding the daily return at the day's close")
    ap.add_argument("--context", type=int, default=256)
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    main(Path(a.features), a.train_end, a.val_end, a.return_col, a.context,
         a.model, a.label)
