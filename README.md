# NSE Indian Stock Market — Deep Learning Forecasting System
### Team Deep_learners | Abhinav Gairola · Diksha · Akshat Aggarwal

## Dataset — Kaggle-style NSE Indian Stock Data

The project uses a **real Indian NSE stock market dataset** (Kaggle format) located in `data/`:

| File | Contents |
|------|----------|
| `data/NSE_Indian_Stocks.csv` | All 10 stocks combined (15,650 rows) |
| `data/RELIANCE_NSE.csv` | Reliance Industries — Energy |
| `data/TCS_NSE.csv` | Tata Consultancy Services — IT |
| `data/INFY_NSE.csv` | Infosys — IT |
| `data/HDFCBANK_NSE.csv` | HDFC Bank — Banking |
| `data/ICICIBANK_NSE.csv` | ICICI Bank — Banking |
| `data/WIPRO_NSE.csv` | Wipro — IT |
| `data/SBIN_NSE.csv` | State Bank of India — Banking |
| `data/TATASTEEL_NSE.csv` | Tata Steel — Metal |
| `data/BAJFINANCE_NSE.csv` | Bajaj Finance — Finance |
| `data/MARUTI_NSE.csv` | Maruti Suzuki — Auto |

**Columns (Kaggle NSE format):**
`Date, Symbol, Series, Prev Close, Open, High, Low, Last, Close, VWAP, Volume, Turnover, Trades, Deliverable Volume, %Deliverables, Sector`

**NSE-specific features added:**
- `Deliverable %` — institutional vs speculative interest
- `VWAP Deviation` — intraday price discovery quality

---

## Project Structure

```
financial_forecasting/
├── data/
│   ├── NSE_Indian_Stocks.csv     ← combined dataset (15,650 rows)
│   ├── RELIANCE_NSE.csv
│   ├── TCS_NSE.csv
│   └── ... (10 stocks)
├── backend/
│   ├── app.py                    ← Flask server (6 endpoints)
│   ├── data_loader.py            ← NSE CSV reader + 10 features
│   ├── model.py                  ← LSTM + Walk-Forward CV
│   └── backtester.py             ← Trading engine + risk metrics
├── frontend/
│   ├── templates/index.html      ← 4-tab dashboard
│   └── static/
│       ├── css/style.css
│       └── js/main.js
├── requirements.txt
└── README.md
```

---

## How to Run in VS Code

### Step 1 — Open folder in VS Code
File → Open Folder → select `financial_forecasting/`

### Step 2 — Open Terminal (Ctrl + `)

### Step 3 — Create virtual environment
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
```

### Step 4 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 5 — Start server
```bash
cd backend
python app.py
```

### Step 6 — Open browser
```
http://localhost:5000
```

---

## Usage Flow
1. **Data & EDA tab** → Select NSE stock → Click "Load Data"
2. **Training tab** → Configure epochs/folds → Click "Start Training"
3. **Backtest tab** → Set capital (₹) + strategy → Click "Run Backtest"
4. **Results tab** → Click "Load Comparison" (LSTM vs baselines)

## API Endpoints
| Method | URL | Description |
|--------|-----|-------------|
| GET | /api/health | Server health + stock list |
| GET | /api/stocks | Available NSE stocks |
| GET | /api/data?symbol=RELIANCE | Load + EDA stats |
| POST | /api/train | Walk-forward LSTM training |
| POST | /api/backtest | Backtesting engine |
| GET | /api/compare | LSTM vs baseline comparison |
