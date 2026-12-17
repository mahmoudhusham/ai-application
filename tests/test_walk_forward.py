"""Tests for the walk-forward and ablation code.

Run from the repo folder:
    python -m pytest tests/test_walk_forward.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "models"))
import ablation as ab  # noqa: E402
import walk_forward as wf  # noqa: E402


def make_df(n_days=1500):
    rng = np.random.default_rng(1)
    dates = pd.bdate_range("2014-01-01", periods=n_days)
    rows = []
    for pair in ["EURUSD", "GBPUSD"]:
        f = rng.normal(size=n_days)
        # label depends weakly on the feature, so a model has something to find
        y = (f + rng.normal(scale=2.0, size=n_days) > 0).astype(int)
        rows.append(pd.DataFrame({"date": dates, "pair": pair, "f1": f,
                                  "sent_mean": rng.normal(size=n_days),
                                  "next_day_up": y}))
    return pd.concat(rows, ignore_index=True)


def test_folds_are_consecutive_and_cover_the_period():
    folds = wf.make_folds("2020-01-01", "2022-12-31", 6)
    assert folds[0][0] == pd.Timestamp("2020-01-01")
    assert folds[-1][1] == pd.Timestamp("2022-12-31")
    for (s1, e1), (s2, e2) in zip(folds, folds[1:]):
        assert e1 + pd.Timedelta(days=1) == s2
        assert s1 <= e1


def test_training_data_is_always_before_the_predicted_block():
    df = make_df()
    folds = wf.make_folds("2018-01-01", "2019-12-31", 6)
    factory = wf.build_registry(1.0)["logistic_regression"]
    preds = wf.walk_forward(df, ["f1"], factory, folds)
    assert preds.date.min() >= pd.Timestamp("2018-01-01")
    assert preds.date.max() <= pd.Timestamp("2019-12-31")
    assert preds.index.is_unique
    assert preds[["prob_raw", "prob_cal"]].apply(lambda s: s.between(0, 1)).all().all()


def test_data_after_val_end_is_never_used():
    df = make_df()
    df.loc[df.date > "2019-06-30", "f1"] = 1e9  # would wreck any model that saw it
    folds = wf.make_folds("2018-01-01", "2019-06-30", 6)
    factory = wf.build_registry(1.0)["logistic_regression"]
    preds = wf.walk_forward(df, ["f1"], factory, folds)
    assert preds.date.max() <= pd.Timestamp("2019-06-30")
    assert preds.prob_raw.between(0.01, 0.99).all()


def test_calibrator_keeps_order_and_range():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.3, 0.7, 2000)
    y = (rng.uniform(size=2000) < p).astype(int)
    out = wf.PlattCalibrator().fit(p, y).transform(np.array([0.35, 0.5, 0.65]))
    assert (np.diff(out) > 0).all()
    assert out.min() >= 0 and out.max() <= 1


def test_calibrator_never_flips_a_model():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.3, 0.7, 2000)
    y = (rng.uniform(size=2000) > p).astype(int)        # model ranks days backwards
    out = wf.PlattCalibrator().fit(p, y).transform(np.array([0.35, 0.5, 0.65]))
    assert np.allclose(out, y.mean())


def test_choose_model_falls_back_to_the_simplest_without_an_edge():
    idx = pd.MultiIndex.from_tuples(
        [("base_rate", "baseline"), ("logistic_regression", "calibrated"),
         ("lightgbm", "calibrated")], names=["model", "probs"])
    table = pd.DataFrame({"log_loss": [0.6930, 0.6943, 0.6935],
                          "auc": [np.nan, 0.496, 0.477]}, index=idx)
    best, _ = wf.choose_model(table, ["logistic_regression", "lightgbm"], 2349)
    assert best == "logistic_regression"

    table.loc[("lightgbm", "calibrated")] = [0.6850, 0.56]
    best, _ = wf.choose_model(table, ["logistic_regression", "lightgbm"], 2349)
    assert best == "lightgbm"


def test_calibrator_handles_a_single_class():
    out = wf.PlattCalibrator().fit(np.array([0.4, 0.6]), np.array([1, 1])).transform(
        np.array([0.4, 0.6]))
    assert np.allclose(out, [0.4, 0.6])


def test_ablation_groups_select_the_right_columns():
    cols = ["f1", "sent_mean", "sent_count", "ev_rate_tomorrow", "ev_days_to_next",
            "hr_ret_6h", "regime_trending", "trend_strength"]
    assert ab.group_columns(cols, ab.GROUPS["sentiment"]) == ["sent_mean", "sent_count"]
    assert ab.group_columns(cols, ab.GROUPS["events"]) == ["ev_rate_tomorrow", "ev_days_to_next"]
    assert ab.group_columns(cols, ab.GROUPS["hourly"]) == ["hr_ret_6h"]
    assert ab.group_columns(cols, ab.GROUPS["regime"]) == ["regime_trending", "trend_strength"]
    assert ab.group_columns(cols, ["nothing_"]) == []


def test_verdict_uses_the_noise_band():
    band = ab.noise_band(2000)
    assert ab.verdict(-2 * band, 2000).startswith("worse")
    assert ab.verdict(2 * band, 2000).startswith("better")
    assert ab.verdict(band / 4, 2000) == "no clear difference"
    assert ab.noise_band(500) > ab.noise_band(5000)
