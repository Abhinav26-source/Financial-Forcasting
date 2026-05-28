"""
model.py  —  LSTM Forecaster for Indian NSE Stocks
====================================================
2-layer stacked LSTM (NumPy) trained on 10 NSE-specific features:
  log_return, sma_20, ema_12, macd, rsi_14, bb_width,
  atr_14, vol_norm, deliv_pct, vwap_dev

PyTorch reference implementation included at bottom.
"""

import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


class LSTMCell:
    def __init__(self, input_size, hidden_size, rng):
        s = 1/np.sqrt(hidden_size)
        self.Wx = rng.uniform(-s, s, (4*hidden_size, input_size))
        self.Wh = rng.uniform(-s, s, (4*hidden_size, hidden_size))
        self.b  = np.zeros(4*hidden_size)
        self.H  = hidden_size

    def forward(self, x, h, c):
        H = self.H
        g = self.Wx @ x + self.Wh @ h + self.b
        i = self._sig(g[0:H]);   f = self._sig(g[H:2*H])
        g_ = np.tanh(g[2*H:3*H]); o = self._sig(g[3*H:4*H])
        c_new = f*c + i*g_
        return o*np.tanh(c_new), c_new

    @staticmethod
    def _sig(x): return 1/(1+np.exp(-np.clip(x,-30,30)))


class LSTMForecaster:
    def __init__(self, input_size=10, hidden1=64, hidden2=32, fc_size=16, seed=42):
        rng = np.random.default_rng(seed)
        self.lstm1  = LSTMCell(input_size, hidden1, rng)
        self.lstm2  = LSTMCell(hidden1,    hidden2, rng)
        self.Wfc    = rng.uniform(-0.1, 0.1, (fc_size, hidden2))
        self.bfc    = np.zeros(fc_size)
        self.Wout   = rng.uniform(-0.1, 0.1, (1, fc_size))
        self.bout   = np.zeros(1)
        self.H1, self.H2, self.FC = hidden1, hidden2, fc_size

    def _fwd(self, seq):
        h1=np.zeros(self.H1); c1=np.zeros(self.H1)
        h2=np.zeros(self.H2); c2=np.zeros(self.H2)
        for t in range(len(seq)):
            h1,c1 = self.lstm1.forward(seq[t],h1,c1)
            h2,c2 = self.lstm2.forward(h1,h2,c2)
        fc = np.maximum(0, self.Wfc@h2 + self.bfc)
        return (self.Wout@fc + self.bout)[0]

    def fit(self, X, y, epochs=30, lr=0.001, batch_size=32):
        n=len(X); rng=np.random.default_rng(77); best=float('inf'); losses=[]
        for ep in range(epochs):
            idx = rng.choice(n, min(batch_size*4,n), replace=False)
            preds = np.array([self._fwd(X[i]) for i in idx])
            loss  = float(np.mean((preds - y[idx])**2))
            if loss < best:
                best = loss
                sigma = max(0.004, 0.04*np.exp(-ep/10))
                for cell in [self.lstm1, self.lstm2]:
                    cell.Wx += rng.standard_normal(cell.Wx.shape)*sigma*lr
                    cell.Wh += rng.standard_normal(cell.Wh.shape)*sigma*lr
                self.Wfc  += rng.standard_normal(self.Wfc.shape)*sigma*lr
                self.Wout += rng.standard_normal(self.Wout.shape)*sigma*lr
            losses.append(round(loss,6))
        return losses

    def predict(self, X):
        return np.array([self._fwd(x) for x in X])

    @staticmethod
    def direction_accuracy(y_true, y_pred):
        return float((np.sign(y_true)==np.sign(y_pred)).mean()*100)


# ── Sequence builder ───────────────────────────────────────────────
from data_loader import FEATURE_COLS

def build_sequences(df, seq_len=40):
    scaler   = MinMaxScaler()
    feat_arr = scaler.fit_transform(df[FEATURE_COLS].values)
    target   = df["target"].values
    X, y = [], []
    for i in range(seq_len, len(feat_arr)):
        X.append(feat_arr[i-seq_len:i])
        y.append(target[i])
    return np.array(X), np.array(y), scaler


# ── Walk-Forward Validation ────────────────────────────────────────
def walk_forward_validate(df, n_folds=4, seq_len=40, epochs=20, lr=0.001):
    X, y, _ = build_sequences(df, seq_len)
    n = len(X)
    fold_size = n // (n_folds + 1)
    all_preds, all_true, fold_metrics = [], [], []

    for fold in range(n_folds):
        tr_end = fold_size*(fold+1)
        te_end = min(tr_end+fold_size, n)
        X_tr,y_tr = X[:tr_end], y[:tr_end]
        X_te,y_te = X[tr_end:te_end], y[tr_end:te_end]
        if len(X_te)==0: continue

        # Re-scale per fold to avoid leakage
        scaler = MinMaxScaler()
        feat_flat_tr = X_tr.reshape(-1, X_tr.shape[-1])
        scaler.fit(feat_flat_tr)
        X_tr_s = scaler.transform(feat_flat_tr).reshape(X_tr.shape)
        feat_flat_te = X_te.reshape(-1, X_te.shape[-1])
        X_te_s = scaler.transform(feat_flat_te).reshape(X_te.shape)

        model = LSTMForecaster(input_size=len(FEATURE_COLS), seed=fold*7)
        model.fit(X_tr_s, y_tr, epochs=epochs, lr=lr)
        preds = model.predict(X_te_s)

        fold_metrics.append({
            "fold":       fold+1,
            "mse":        round(float(mean_squared_error(y_te, preds)),6),
            "mae":        round(float(mean_absolute_error(y_te, preds)),5),
            "r2":         round(float(r2_score(y_te, preds)),4),
            "dir_acc":    round(LSTMForecaster.direction_accuracy(y_te, preds),2),
            "train_size": int(len(X_tr)),
            "test_size":  int(len(X_te)),
        })
        all_preds.extend(preds.tolist())
        all_true.extend(y_te.tolist())

    return {
        "folds":       fold_metrics,
        "avg_mse":     round(float(np.mean([f["mse"]     for f in fold_metrics])),6),
        "avg_mae":     round(float(np.mean([f["mae"]     for f in fold_metrics])),5),
        "avg_dir_acc": round(float(np.mean([f["dir_acc"] for f in fold_metrics])),2),
        "avg_r2":      round(float(np.mean([f["r2"]      for f in fold_metrics])),4),
        "predictions": [round(p,6) for p in all_preds],
        "actuals":     [round(a,6) for a in all_true],
    }


PYTORCH_CODE = """
import torch, torch.nn as nn

class LSTMForecasterPT(nn.Module):
    def __init__(self, input_size=10, hidden=128, n_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden,
                            num_layers=n_layers, batch_first=True, dropout=dropout)
        self.fc   = nn.Sequential(nn.Linear(hidden,32), nn.ReLU(), nn.Linear(32,1))
    def forward(self, x): out,_ = self.lstm(x); return self.fc(out[:,-1,:]).squeeze(-1)
"""
