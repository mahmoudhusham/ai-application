"""Walk-forward benchmark for next-day direction.

For each block of time (default 6 months) the model is retrained on all data
before the block and predicts the block. The probabilities are then calibrated
with a sigmoid fitted on the most recent slice of the training window. Only
data up to VAL_END is used; the test period is never read.

Run from the repo folder:
    python src/models/walk_forward.py --regimes data/clean/regimes_v0.csv
    python src/models/walk_forward.py --models logistic_regression,lightgbm
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             brier_score_loss, f1_score, log_loss,
                             roc_auc_score)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from direction import (LABEL, ROOT, SEED, TRAIN_END, VAL_END, baseline_predictions,
                       load_features, log_experiment, pick_features,
                       yesterday_direction)

try:
    from lightgbm import LGBMClassifier
except ImportError:  # falls back to scikit-learn boosting
    LGBMClassifier = None

try:
    from sequence_model import GRUDirectionClassifier
except ImportError:  # PyTorch not installed, the GRU is left out
    GRUDirectionClassifier = None

FEATURES_PATH = ROOT / "data" / "clean" / "features_v2.parquet"
REPORTS_DIR = ROOT / "reports"
PRED_DIR = ROOT / "predictions"
MODEL_VERSION = "v2.0"


# ------------------------------------------------------------------ data
def add_regimes(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Merge the regime file on (date, pair) as numeric columns."""
    r = pd.read_csv(path)
    r.columns = [c.strip().lower() for c in r.columns]
    r["date"] = pd.to_datetime(r["date"])
    r["regime_trending"] = (r["regime"].astype(str).str.upper() == "TRENDING").astype(int)
    keep = ["date", "pair", "regime_trending"]
    if "trend_strength" in r.columns:
        keep.append("trend_strength")
    out = df.merge(r[keep], on=["date", "pair"], how="left")
    missing = out["regime_trending"].isna().sum()
    if missing:
        print(f"{missing} rows have no regime label and are dropped")
    return out


def add_table(df: pd.DataFrame, path: Path, val_end: str) -> pd.DataFrame:
    """Merge extra per-(date, pair) columns, e.g. hourly or sentiment features.
    Rows without a match are dropped later, so the table must cover the
    evaluation period."""
    path = Path(path)
    extra = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    extra.columns = [str(c).strip().lower() for c in extra.columns]
    extra["date"] = pd.to_datetime(extra["date"])
    if extra["date"].min() > pd.Timestamp(val_end):
        raise SystemExit(
            f"{path.name} starts on {extra['date'].min().date()}, after the end of "
            f"the evaluation period ({val_end}). Using it would mean training and "
            "scoring inside the test period, so it cannot be tested yet.")
    new = [c for c in extra.columns if c not in ("date", "pair")]
    return df.merge(extra[["date", "pair"] + new], on=["date", "pair"], how="left")


def prepare(features_path: Path, regimes_path: Path | None, val_end: str,
            hourly_path: Path | None = None, sentiment_path: Path | None = None):
    """Load, merge, clean and cut the data at val_end. Returns (df, feature_cols)."""
    df = load_features(features_path)
    df["_yesterday"] = yesterday_direction(df)
    if regimes_path is not None:
        df = add_regimes(df, regimes_path)
    for extra in (hourly_path, sentiment_path):
        if extra is not None:
            df = add_table(df, extra, val_end)
    feature_cols, dropped = pick_features(df)
    for name, why in dropped:
        print(f"Skipping column '{name}' ({why})")
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=feature_cols + [LABEL]).reset_index(drop=True)
    df[LABEL] = df[LABEL].astype(int)
    df = df[df["date"] <= pd.Timestamp(val_end)].reset_index(drop=True)
    return df, feature_cols


# ----------------------------------------------------------------- folds
def make_folds(eval_start, eval_end, step_months: int):
    """Consecutive blocks (start, end), both inclusive."""
    folds, cur = [], pd.Timestamp(eval_start)
    end = pd.Timestamp(eval_end)
    while cur <= end:
        nxt = cur + pd.DateOffset(months=step_months)
        folds.append((cur, min(nxt - pd.Timedelta(days=1), end)))
        cur = nxt
    return folds


# ----------------------------------------------------------- calibration
def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


class PlattCalibrator:
    """Sigmoid calibration: maps raw probabilities to calibrated ones.

    If the fitted slope is zero or negative, the model ranked the calibration
    days the wrong way round. Flipping it on that evidence would be fitting
    noise, so the calibrator returns the share of UP days instead (no opinion).
    """

    def fit(self, p, y):
        y = np.asarray(y)
        self.lr, self.constant = None, None
        if len(np.unique(y)) == 2:
            lr = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p), y)
            if lr.coef_[0, 0] > 0:
                self.lr = lr
            else:
                self.constant = float(y.mean())
        return self

    def transform(self, p):
        p = np.asarray(p, dtype=float)
        if self.constant is not None:
            return np.full(len(p), self.constant)
        if self.lr is None:
            return p
        return self.lr.predict_proba(_logit(p))[:, 1]


# ---------------------------------------------------------------- models
def tune_logistic_C(df, cols, before, grid=(0.001, 0.01, 0.1, 1.0, 10.0)):
    """Pick C with time-ordered cross-validation on data before `before`."""
    d = df[df["date"] < pd.Timestamp(before)].sort_values("date")
    search = GridSearchCV(
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        {"logisticregression__C": list(grid)},
        cv=TimeSeriesSplit(n_splits=4), scoring="neg_log_loss")
    search.fit(d[cols], d[LABEL])
    return search.best_params_["logisticregression__C"]


def build_registry(C: float, frame: pd.DataFrame | None = None) -> dict:
    """Models available to the benchmark. The GRU needs the prepared frame
    (it reads past rows) and PyTorch."""
    reg = {
        "logistic_regression": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(C=C, max_iter=1000)),
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=300, max_depth=5, min_samples_leaf=50,
            n_jobs=-1, random_state=SEED),
    }
    if LGBMClassifier is not None:
        reg["lightgbm"] = lambda: LGBMClassifier(
            n_estimators=200, learning_rate=0.03, num_leaves=8,
            min_child_samples=100, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, reg_lambda=5.0, random_state=SEED,
            verbose=-1, n_jobs=-1)
    else:
        reg["hist_gradient_boosting"] = lambda: HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.03, max_leaf_nodes=8,
            min_samples_leaf=100, l2_regularization=5.0, random_state=SEED)
    if frame is not None and GRUDirectionClassifier is not None:
        reg["gru"] = lambda: GRUDirectionClassifier(frame)
    return reg


# ----------------------------------------------------------- walk-forward
def walk_forward(df, cols, factory, folds, calib_frac=0.2, min_train=500):
    """Return out-of-sample predictions (raw and calibrated) for every fold."""
    parts = []
    for fs, fe in folds:
        train = df[df["date"] < fs]
        test = df[(df["date"] >= fs) & (df["date"] <= fe)]
        if len(test) == 0 or len(train) < min_train:
            continue
        # latest slice of the training dates is held out to fit the calibrator
        dates = np.sort(train["date"].unique())
        cut = dates[int(len(dates) * (1 - calib_frac))]
        fit, cal = train[train["date"] < cut], train[train["date"] >= cut]

        model = factory()
        model.fit(fit[cols], fit[LABEL])
        calibrator = PlattCalibrator().fit(
            model.predict_proba(cal[cols])[:, 1], cal[LABEL])

        out = test[["date", "pair", LABEL]].copy()
        out["prob_raw"] = model.predict_proba(test[cols])[:, 1]
        out["prob_cal"] = calibrator.transform(out["prob_raw"])
        parts.append(out)
    if not parts:
        raise SystemExit("No walk-forward folds could be run. Check the dates.")
    return pd.concat(parts)


# --------------------------------------------------------------- scoring
def score(y, prob) -> dict:
    y = np.asarray(y)
    pred = (np.asarray(prob) >= 0.5).astype(int)
    two = len(np.unique(y)) == 2
    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_acc": balanced_accuracy_score(y, pred),
        "f1": f1_score(y, pred, zero_division=0),
        "auc": roc_auc_score(y, prob) if two else np.nan,
        "brier": brier_score_loss(y, prob),
        "log_loss": log_loss(y, np.clip(prob, 1e-6, 1 - 1e-6), labels=[0, 1]),
    }


def base_rate_probs(df, preds: pd.DataFrame, folds) -> np.ndarray:
    """Share of UP days in the training data before each block. This is the
    probability a model with no information should give; its log loss is the
    bar a real model has to beat."""
    p = pd.Series(np.nan, index=preds.index)
    for fs, fe in folds:
        in_block = (preds["date"] >= fs) & (preds["date"] <= fe)
        p[in_block] = df.loc[df["date"] < fs, LABEL].mean()
    return p.to_numpy()


def score_baselines(df, preds: pd.DataFrame, folds=None, seed=SEED) -> list:
    rng = np.random.default_rng(seed)
    y = preds[LABEL].to_numpy()
    base = baseline_predictions(len(y), df.loc[preds.index, "_yesterday"], rng)
    rows = []
    for name, p in base.items():
        m = score(y, p.astype(float))
        rows.append({"model": name, "probs": "baseline",
                     **{k: m[k] for k in ("accuracy", "balanced_acc", "f1")}})
    if folds is not None:
        m = score(y, base_rate_probs(df, preds, folds))
        rows.append({"model": "base_rate", "probs": "baseline",
                     **{k: m[k] for k in ("brier", "log_loss")}})
    return rows


def auc_noise_band(n_rows: int) -> float:
    """About two standard errors of an AUC near 0.5 for n_rows predictions."""
    return 2 * (1 / (3 * n_rows)) ** 0.5


def choose_model(table: pd.DataFrame, names: list, n_rows: int,
                 simplest: str = "logistic_regression"):
    """Pick the model with the lowest calibrated log loss, but only if it beats
    the base rate and its AUC is above 0.5 by more than noise. Otherwise keep
    the simplest model. Returns (name, reason)."""
    cal = table.xs("calibrated", level="probs").loc[names]
    bar = table.loc[("base_rate", "baseline"), "log_loss"]
    band = auc_noise_band(n_rows)
    good = cal[(cal["log_loss"] < bar) & (cal["auc"] > 0.5 + band)]
    if len(good):
        best = good["log_loss"].idxmin()
        return best, (f"lowest calibrated log loss ({cal.loc[best, 'log_loss']:.4f}), "
                      f"below the base rate ({bar:.4f}), AUC {cal.loc[best, 'auc']:.4f}")
    fallback = simplest if simplest in names else names[0]
    return fallback, (f"no model beats the base rate log loss ({bar:.4f}) with an AUC "
                      f"above 0.5 + {band:.3f} (noise); keeping the simplest model")


# ------------------------------------------------------------------ main
def main(features_path, regimes_path, hourly_path, sentiment_path, train_end,
         val_end, step_months, label, model_names):
    suffix = f"_{label}" if label else ""
    df, cols = prepare(features_path, regimes_path, val_end, hourly_path,
                       sentiment_path)
    eval_start = pd.Timestamp(train_end) + pd.Timedelta(days=1)
    folds = make_folds(eval_start, val_end, step_months)

    C = tune_logistic_C(df, cols, eval_start)
    registry = build_registry(C, df)
    names = [n for n in (model_names or registry) if n in registry]
    if not names:
        raise SystemExit(f"Unknown models. Available: {list(registry)}")

    print(f"Features used : {cols}")
    print(f"Evaluation    : {eval_start.date()} to {val_end}, "
          f"{len(folds)} blocks of {step_months} months (test period not read)")
    print(f"Logistic C chosen on data before {eval_start.date()}: {C}\n")

    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    rows, results = [], {}
    for name in names:
        preds = walk_forward(df, cols, registry[name], folds)
        results[name] = preds
        for kind, col in (("raw", "prob_raw"), ("calibrated", "prob_cal")):
            m = score(preds[LABEL], preds[col])
            rows.append({"model": name, "probs": kind, **m})
            log_experiment({
                "time": stamp, "data": label or "default",
                "model": f"{name}_walk_forward_{kind}",
                "features": json.dumps(cols),
                "settings": f"step_months={step_months}",
                "split": f"walk-forward {eval_start.date()}..{val_end}",
                **{f"val_{k}": round(v, 4) for k, v in m.items()}})

    first = results[names[0]]
    rows = score_baselines(df, first, folds) + rows
    table = pd.DataFrame(rows).set_index(["model", "probs"]).round(4)
    table = table[["accuracy", "balanced_acc", "f1", "auc", "brier", "log_loss"]]
    print("Walk-forward results (same dates for every row):")
    print(table.to_string(), "\n")

    cal = table.xs("calibrated", level="probs").loc[names]
    best, reason = choose_model(table, names, len(first))
    print(f"Chosen model: {best} ({reason})")
    if (cal["accuracy"] > 0.60).any():
        print("WARNING: accuracy above 60% on FX direction is suspicious; "
              "check for look-ahead leakage.")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(REPORTS_DIR / f"walk_forward_results{suffix}.csv")

    out = results[best][["date", "pair"]].copy()
    out["prob_up"] = results[best]["prob_cal"].round(4)
    out["model_version"] = MODEL_VERSION
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    path = PRED_DIR / f"predictions_v2{suffix}.csv"
    out.to_csv(path, index=False)
    print(f"Wrote {path} ({len(out)} rows, out-of-sample only)")
    print("prob_up spread:", out["prob_up"].describe().round(4).to_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=str(FEATURES_PATH))
    ap.add_argument("--regimes", default=None, help="regimes csv to merge")
    ap.add_argument("--hourly", default=None, help="hourly features parquet to merge")
    ap.add_argument("--sentiment", default=None, help="sentiment csv to merge")
    ap.add_argument("--train-end", default=TRAIN_END)
    ap.add_argument("--val-end", default=VAL_END)
    ap.add_argument("--step-months", type=int, default=6)
    ap.add_argument("--label", default="")
    ap.add_argument("--models", default="", help="comma list, default all")
    a = ap.parse_args()
    opt = lambda p: Path(p) if p else None
    main(Path(a.features), opt(a.regimes), opt(a.hourly), opt(a.sentiment),
         a.train_end, a.val_end, a.step_months, a.label,
         [m for m in a.models.split(",") if m])
