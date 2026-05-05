import os
import sys
import joblib
import numpy as np
import pandas as pd
import yfinance as yf
import warnings

warnings.filterwarnings("ignore")

if len(sys.argv) < 3:
    ticker = "TSLA"
    sector = "Consumer Discretionary"
else:
    ticker = sys.argv[1].upper()
    sector = sys.argv[2]


stock = yf.Ticker(ticker)

eps_1q_ago = None
net_income = None
ebitda = None
ma_50 = None
ma_200 = None

try:
    earnings_df = stock.earnings_history
    if isinstance(earnings_df, pd.DataFrame) and len(earnings_df) > 0:
        eps_1q_ago = earnings_df.iloc[0]["epsActual"]
except Exception:
    pass

try:
    fin_df = stock.quarterly_financials
    if isinstance(fin_df, pd.DataFrame):
        fin_df = fin_df.T
        if "Net Income" in fin_df.columns:
            net_income = fin_df.iloc[0]["Net Income"]
        if "EBITDA" in fin_df.columns:
            ebitda = fin_df.iloc[0]["EBITDA"]
except Exception:
    pass

try:
    info = stock.info
    ma_50 = info.get("fiftyDayAverage")
    ma_200 = info.get("twoHundredDayAverage")
except Exception:
    pass

features = {
    "EPS_1Q_Ago": eps_1q_ago,
    "Net_Income_1Q_Ago": net_income,
    "EBITDA_1Q_Ago": ebitda,
    "50DMA_NextQ": ma_50,
    "200DMA_NextQ": ma_200
}

df_features = pd.DataFrame([features])

script_dir = os.path.dirname(os.path.abspath(__file__))
model_filename = f"rf_model_{sector.replace(' ', '_')}.joblib"
model_path = os.path.join(script_dir, model_filename)

if not os.path.exists(model_path):
    print("0")
    sys.exit(1)

rf_model = joblib.load(model_path)

try:
    pred_price = rf_model.predict(df_features)[0]
    print(round(float(pred_price), 2))  
except Exception:
    print("0")
