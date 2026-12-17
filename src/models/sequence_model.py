"""GRU challenger for next-day direction.

The model reads the last `window` days of features for one pair and predicts
the probability that the next day closes higher. It follows the scikit-learn
convention (fit / predict_proba), so the walk-forward code can use it like any
other model.

X passed to fit / predict_proba must keep the index of `frame`, the prepared
data sorted by pair and date with a plain 0..n-1 index. A window only ever
contains the row itself and earlier rows of the same pair.
"""
import numpy as np
import pandas as pd
import torch
from torch import nn

from sklearn.preprocessing import StandardScaler


class _GRUNet(nn.Module):
    def __init__(self, n_features: int, hidden: int, dropout: float):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):
        _, h = self.gru(x)                     # h: (1, batch, hidden)
        return self.out(self.drop(h[-1])).squeeze(-1)


class GRUDirectionClassifier:
    def __init__(self, frame: pd.DataFrame, window=20, hidden=16, dropout=0.2,
                 epochs=15, lr=1e-3, weight_decay=1e-3, batch_size=256, seed=42):
        self.frame = frame
        self.window, self.hidden, self.dropout = window, hidden, dropout
        self.epochs, self.lr, self.weight_decay = epochs, lr, weight_decay
        self.batch_size, self.seed = batch_size, seed
        # first row position of each pair, so a window never crosses pairs
        pair = frame["pair"].to_numpy()
        starts = {}
        for i, p in enumerate(pair):
            starts.setdefault(p, i)
        self._pair_start = np.array([starts[p] for p in pair])

    # ---------------------------------------------------------- windows
    def _valid(self, idx):
        """Rows that have a full window of history inside their own pair."""
        return idx - (self.window - 1) >= self._pair_start[idx]

    def _windows(self, idx):
        offsets = np.arange(-self.window + 1, 1)
        return torch.tensor(self._Z[idx[:, None] + offsets], dtype=torch.float32)

    # -------------------------------------------------------------- fit
    def fit(self, X: pd.DataFrame, y):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.cols_ = list(X.columns)
        self.scaler_ = StandardScaler().fit(X)          # training rows only
        self._Z = self.scaler_.transform(self.frame[self.cols_])

        idx = X.index.to_numpy()
        ok = self._valid(idx)
        idx, y = idx[ok], np.asarray(y)[ok]
        xs = self._windows(idx)
        ys = torch.tensor(y, dtype=torch.float32)

        self.net_ = _GRUNet(len(self.cols_), self.hidden, self.dropout)
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr,
                               weight_decay=self.weight_decay)
        loss_fn = nn.BCEWithLogitsLoss()
        g = torch.Generator().manual_seed(self.seed)
        self.net_.train()
        for _ in range(self.epochs):
            order = torch.randperm(len(xs), generator=g)
            for b in range(0, len(xs), self.batch_size):
                sel = order[b:b + self.batch_size]
                opt.zero_grad()
                loss_fn(self.net_(xs[sel]), ys[sel]).backward()
                opt.step()
        return self

    # --------------------------------------------------------- predict
    def predict_proba(self, X: pd.DataFrame):
        idx = X.index.to_numpy()
        ok = self._valid(idx)
        p = np.full(len(idx), 0.5)                     # no history -> no opinion
        if ok.any():
            self.net_.eval()
            with torch.no_grad():
                p[ok] = torch.sigmoid(self.net_(self._windows(idx[ok]))).numpy()
        return np.column_stack([1 - p, p])
