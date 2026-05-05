import sys
import json
import os
import socket
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings

warnings.filterwarnings("ignore")
socket.setdefaulttimeout(10)
pd.options.mode.chained_assignment = None

# -----------------------------
# Parse arguments
# -----------------------------
if len(sys.argv) < 3:
    ticker = "TSLA"
    sector = "Consumer Discretionary"
else:
    ticker = sys.argv[1]
    sector = sys.argv[2]

# -----------------------------
# Load S&P500 companies
# -----------------------------
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, "sp500_companies.csv")

if not os.path.exists(csv_path):
    print(json.dumps({"error": f"Missing CSV file: {csv_path}"}))
    sys.exit()

df_sp500 = pd.read_csv(csv_path)
df_sector = df_sp500[df_sp500["Sector"] == sector]

if df_sector.empty:
    print(json.dumps({"error": f"No companies found for sector '{sector}'"}))
    sys.exit()

# -----------------------------
# Fetch data for all symbols in sector
# -----------------------------
symbols = df_sector["Symbol"].dropna().tolist()
rows = []

for t in symbols:
    try:
        stock = yf.Ticker(t)

        # EPS 1 quarter ago
        earnings_df = stock.earnings_history
        if isinstance(earnings_df, pd.DataFrame) and len(earnings_df) > 2:
            eps_1q_ago = earnings_df.iloc[2]["epsActual"]
            quarter_end = pd.to_datetime(earnings_df.index[2])
        else:
            eps_1q_ago, quarter_end = None, None

        # Quarterly Financials
        fin_df = stock.quarterly_financials
        if isinstance(fin_df, pd.DataFrame):
            fin_df = fin_df.T
            net_income = fin_df.iloc[1]["Net Income"] if "Net Income" in fin_df.columns and len(fin_df) > 1 else None
            ebitda = fin_df.iloc[1]["EBITDA"] if "EBITDA" in fin_df.columns and len(fin_df) > 1 else None
        else:
            net_income, ebitda = None, None

        # Price History for the next quarter (50/200 DMA and last close)
        if quarter_end is not None:
            hist_nextq = stock.history(start=quarter_end, end=quarter_end + pd.Timedelta(days=90))
            if not hist_nextq.empty:
                ma_50 = hist_nextq["Close"].rolling(window=50).mean().iloc[-1]
                ma_200 = hist_nextq["Close"].rolling(window=200, min_periods=1).mean().iloc[-1]
                nextq_last_close = hist_nextq["Close"].iloc[-1]
            else:
                ma_50 = ma_200 = nextq_last_close = None
        else:
            ma_50 = ma_200 = nextq_last_close = None

        rows.append({
            "Symbol": t,
            "EPS_1Q_Ago": eps_1q_ago,
            "Net_Income_1Q_Ago": net_income,
            "EBITDA_1Q_Ago": ebitda,
            "50DMA_NextQ": ma_50,
            "200DMA_NextQ": ma_200,
            "NextQ_Last_Close": nextq_last_close
        })
    except Exception:
        rows.append({
            "Symbol": t,
            "EPS_1Q_Ago": None,
            "Net_Income_1Q_Ago": None,
            "EBITDA_1Q_Ago": None,
            "50DMA_NextQ": None,
            "200DMA_NextQ": None,
            "NextQ_Last_Close": None
        })

# -----------------------------
# Prepare data
# -----------------------------
df_model = pd.DataFrame(rows).dropna()

if df_model.empty:
    print(json.dumps({"error": "Insufficient data for training"}))
    sys.exit()

X = df_model[[
    "EPS_1Q_Ago",
    "Net_Income_1Q_Ago",
    "EBITDA_1Q_Ago",
    "50DMA_NextQ",
    "200DMA_NextQ"
]]
y = df_model["NextQ_Last_Close"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=101)

# -----------------------------
# Train Random Forest
# -----------------------------
rf_model = RandomForestRegressor(n_estimators=200, random_state=101)
rf_model.fit(X_train, y_train)

# -----------------------------
# Predict for the given ticker
# -----------------------------
def predict_ticker_rf(ticker, model):
    try:
        stock = yf.Ticker(ticker)

        earnings_df = stock.earnings_history
        if isinstance(earnings_df, pd.DataFrame) and len(earnings_df) > 2:
            eps_1q_ago = earnings_df.iloc[2]["epsActual"]
            quarter_end = pd.to_datetime(earnings_df.index[2])
        else:
            return None

        fin_df = stock.quarterly_financials
        if isinstance(fin_df, pd.DataFrame):
            fin_df = fin_df.T
            net_income = fin_df.iloc[1]["Net Income"] if "Net Income" in fin_df.columns and len(fin_df) > 1 else None
            ebitda = fin_df.iloc[1]["EBITDA"] if "EBITDA" in fin_df.columns and len(fin_df) > 1 else None
        else:
            net_income = ebitda = None

        if quarter_end is not None:
            hist_nextq = stock.history(start=quarter_end, end=quarter_end + pd.Timedelta(days=90))
            if not hist_nextq.empty:
                ma_50 = hist_nextq["Close"].rolling(window=50).mean().iloc[-1]
                ma_200 = hist_nextq["Close"].rolling(window=200, min_periods=1).mean().iloc[-1]
            else:
                ma_50 = ma_200 = None
        else:
            ma_50 = ma_200 = None

        feature_values = [eps_1q_ago, net_income, ebitda, ma_50, ma_200]

        if any(v is None or (isinstance(v, float) and np.isnan(v)) for v in feature_values):
            return None

        pred = model.predict([feature_values])[0]
        return round(float(pred), 2)

    except Exception:
        return None

pred_price = predict_ticker_rf(ticker, rf_model)

# -----------------------------
# Return ONLY the number
# -----------------------------
if pred_price is None:
    print(json.dumps({"error": f"Prediction failed for {ticker}"}))
else:
    print(pred_price)
