"""Tests for the GRU model and the zero-shot reference.

Run from the repo folder:
    python -m pytest tests/test_models_extra.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "models"))
import zero_shot as zs  # noqa: E402


def make_frame(n_days=400):
    rng = np.random.default_rng(2)
    dates = pd.bdate_range("2018-01-01", periods=n_days)
    parts = []
    for pair in ["EURUSD", "GBPUSD"]:
        f1 = rng.normal(size=n_days)
        parts.append(pd.DataFrame({
            "date": dates, "pair": pair, "f1": f1, "f2": rng.normal(size=n_days),
            "ret_1": rng.normal(0, 0.005, n_days),
            "next_day_up": (f1 + rng.normal(scale=2, size=n_days) > 0).astype(int)}))
    return pd.concat(parts, ignore_index=True)


# ------------------------------------------------------------------ GRU
def test_gru_outputs_probabilities_and_no_opinion_without_history():
    pytest.importorskip("torch")
    from sequence_model import GRUDirectionClassifier
    df = make_frame()
    model = GRUDirectionClassifier(df, window=10, epochs=2)
    tr = df.iloc[:300]
    model.fit(tr[["f1", "f2"]], tr["next_day_up"])
    p = model.predict_proba(df[["f1", "f2"]])
    assert p.shape == (len(df), 2)
    assert ((p >= 0) & (p <= 1)).all()
    # first 9 rows of each pair have no full window, so they get 0.5
    first_rows = df.groupby("pair").head(9).index
    assert np.allclose(p[first_rows, 1], 0.5)


def test_gru_ignores_future_rows():
    pytest.importorskip("torch")
    from sequence_model import GRUDirectionClassifier
    df = make_frame()
    cut = 250
    tr = df.iloc[:cut]
    a = GRUDirectionClassifier(df, window=10, epochs=2).fit(
        tr[["f1", "f2"]], tr["next_day_up"])
    pa = a.predict_proba(df.iloc[:cut][["f1", "f2"]])[:, 1]

    changed = df.copy()
    changed.loc[cut:, ["f1", "f2"]] = 1e6      # rewrite everything after the cut
    b = GRUDirectionClassifier(changed, window=10, epochs=2).fit(
        tr[["f1", "f2"]], tr["next_day_up"])
    pb = b.predict_proba(changed.iloc[:cut][["f1", "f2"]])[:, 1]
    assert np.allclose(pa, pb)


# ------------------------------------------------------------ zero-shot
def test_prob_up_from_quantiles():
    levels = zs.LEVELS
    centred = np.linspace(-0.02, 0.02, len(levels))
    assert abs(zs.prob_up_from_quantiles(levels, centred) - 0.5) < 0.02
    assert zs.prob_up_from_quantiles(levels, centred + 0.05) > 0.9
    assert zs.prob_up_from_quantiles(levels, centred - 0.05) < 0.1
    assert 0 <= zs.prob_up_from_quantiles(levels, np.zeros(len(levels))) <= 1


def test_zero_shot_context_ends_on_the_row_and_stays_inside_the_pair():
    df = make_frame(60)
    seen = []

    def fake_predict(contexts):
        seen.extend(contexts)
        return np.tile(np.linspace(-0.01, 0.01, len(zs.LEVELS)), (len(contexts), 1))

    start, end = pd.Timestamp("2018-02-01"), pd.Timestamp("2018-02-05")
    out = zs.zero_shot_probs(df, "ret_1", start, end, context=5,
                             predict_quantiles=fake_predict)
    assert out["date"].between(start, end).all()
    assert len(out) == len(seen) == 2 * 3          # 3 weekdays x 2 pairs
    assert all(len(c) == 5 for c in seen)
    # the last value of the first context is that row's own return
    first = out.index[0]
    assert seen[0][-1] == df.loc[first, "ret_1"]
    assert np.allclose(seen[0], df.loc[first - 4:first, "ret_1"].to_numpy())
