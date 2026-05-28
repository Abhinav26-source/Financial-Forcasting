"""
data_loader.py  —  Indian NSE Stock Market Dataset
===================================================
Reads real Kaggle-style NSE data from:
  data/NSE_Indian_Stocks.csv  (all stocks combined)
  data/<SYMBOL>_NSE.csv       (per-stock files)

Kaggle dataset columns:
  Date, Symbol, Series, Prev Close, Open, High, Low,
  Last, Close, VWAP, Volume, Turnover, Trades,
  Deliverable Volume, %Deliverables, Sector

Available NSE stocks: RELIANCE, TCS, INFY, HDFCBANK, ICICIBANK,
                      WIPRO, SBIN, TATASTEEL, BAJFINANCE, MARUTI
"""

import numpy as np
import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "data")

AVAILABLE_STOCKS = [
    "RELIANCE","TCS","INFY","HDFCBANK","ICICIBANK",
    "WIPRO","SBIN","TATASTEEL","BAJFINANCE","MARUTI",
]
SECTOR_MAP = {
    "RELIANCE":"Energy","TCS":"IT","INFY":"IT",
    "HDFCBANK":"Banking","ICICIBANK":"Banking","WIPRO":"IT",
    "SBIN":"Banking","TATASTEEL":"Metal",
    "BAJFINANCE":"Finance","MARUTI":"Auto",
}

def load_stock_data(symbol="RELIANCE", start="2018-01-01", end="2023-12-31"):
    per_stock = os.path.join(DATA_DIR, f"{symbol}_NSE.csv")
    combined  = os.path.join(DATA_DIR, "NSE_Indian_Stocks.csv")
    if os.path.exists(per_stock):
        df = pd.read_csv(per_stock, parse_dates=["Date"])
    elif os.path.exists(combined):
        df = pd.read_csv(combined, parse_dates=["Date"])
        df = df[df["Symbol"] == symbol].copy()
    else:
        raise FileNotFoundError(f"Dataset not found at {DATA_DIR}")
    df = df.sort_values("Date").reset_index(drop=True)
    df = df[(df["Date"] >= pd.Timestamp(start)) & (df["Date"] <= pd.Timestamp(end))].copy()
    df.set_index("Date", inplace=True)
    if len(df) < 100:
        raise ValueError(f"Too few rows ({len(df)}) for {symbol}")
    return df

def add_features(df):
    df = df.copy()
    df["log_return"]  = np.log(df["Close"] / df["Prev Close"])
    df["sma_20"]      = df["Close"].rolling(20).mean()
    df["sma_50"]      = df["Close"].rolling(50).mean()
    df["ema_12"]      = df["Close"].ewm(span=12, adjust=False).mean()
    df["ema_26"]      = df["Close"].ewm(span=26, adjust=False).mean()
    df["macd"]        = df["ema_12"] - df["ema_26"]
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    delta = df["Close"].diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi_14"]      = 100 - (100 / (1 + gain / (loss + 1e-9)))
    bb_mid = df["Close"].rolling(20).mean()
    bb_std = df["Close"].rolling(20).std()
    df["bb_upper"]    = bb_mid + 2*bb_std
    df["bb_lower"]    = bb_mid - 2*bb_std
    df["bb_width"]    = (df["bb_upper"] - df["bb_lower"]) / (bb_mid + 1e-9)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - df["Close"].shift()).abs(),
        (df["Low"]  - df["Close"].shift()).abs(),
    ], axis=1).max(axis=1)
    df["atr_14"]      = tr.rolling(14).mean()
    df["deliv_pct"]   = df["%Deliverables"] / 100.0
    vm = df["Volume"].rolling(20).mean()
    vs = df["Volume"].rolling(20).std()
    df["vol_norm"]    = (df["Volume"] - vm) / (vs + 1e-9)
    df["vwap_dev"]    = (df["Close"] - df["VWAP"]) / (df["VWAP"] + 1e-9)
    df["target"]      = df["log_return"].shift(-1)
    df.dropna(inplace=True)
    return df

FEATURE_COLS = [
    "log_return","sma_20","ema_12","macd",
    "rsi_14","bb_width","atr_14","vol_norm",
    "deliv_pct","vwap_dev",
]

def compute_stats(df, symbol=""):
    rets       = df["log_return"].dropna()
    annual_ret = float(rets.mean()*252*100)
    annual_vol = float(rets.std()*np.sqrt(252)*100)
    raw_sharpe = float(annual_ret/(annual_vol+1e-9))
    return {
        "symbol":      symbol,
        "sector":      SECTOR_MAP.get(symbol,"—"),
        "rows":        int(len(df)),
        "start":       str(df.index[0].date()),
        "end":         str(df.index[-1].date()),
        "annual_ret":  round(annual_ret,2),
        "annual_vol":  round(annual_vol,2),
        "raw_sharpe":  round(raw_sharpe,2),
        "start_price": round(float(df["Close"].iloc[0]),2),
        "end_price":   round(float(df["Close"].iloc[-1]),2),
        "max_price":   round(float(df["Close"].max()),2),
        "min_price":   round(float(df["Close"].min()),2),
        "avg_volume":  int(df["Volume"].mean()),
        "avg_deliv":   round(float(df["%Deliverables"].mean()),1),
        "avg_trades":  int(df["Trades"].mean()),
    }
