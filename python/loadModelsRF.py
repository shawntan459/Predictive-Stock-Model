import os
import socket
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
import joblib
import warnings

warnings.filterwarnings("ignore")
socket.setdefaulttimeout(10)
pd.options.mode.chained_assignment = None


script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, "sp500_companies.csv")

if not os.path.exists(csv_path):
    print(f"ERROR: Missing CSV file: {csv_path}")
    exit()


df_sp500 = pd.read_csv(csv_path)
sectors = df_sp500["Sector"].dropna().unique()


for sector in sectors:
    print(f"\nTraining Random Forest for sector: {sector}")
    df_sector = df_sp500[df_sp500["Sector"] == sector]
    symbols = df_sector["Symbol"].dropna().tolist()

    rows = []
    for t in symbols:
        try:
            stock = yf.Ticker(t)

            earnings_df = stock.earnings_history
            if isinstance(earnings_df, pd.DataFrame) and len(earnings_df) > 2:
                eps_1q_ago = earnings_df.iloc[2]["epsActual"]
                quarter_end = pd.to_datetime(earnings_df.index[2])
            else:
                eps_1q_ago = None
                quarter_end = None

            fin_df = stock.quarterly_financials
            if isinstance(fin_df, pd.DataFrame):
                fin_df = fin_df.T
                net_income = fin_df.iloc[1]["Net Income"] if "Net Income" in fin_df.columns and len(fin_df) > 1 else None
                ebitda = fin_df.iloc[1]["EBITDA"] if "EBITDA" in fin_df.columns and len(fin_df) > 1 else None
            else:
                net_income, ebitda = None, None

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
        except Exception as e:
            rows.append({
                "Symbol": t,
                "EPS_1Q_Ago": None,
                "Net_Income_1Q_Ago": None,
                "EBITDA_1Q_Ago": None,
                "50DMA_NextQ": None,
                "200DMA_NextQ": None,
                "NextQ_Last_Close": None
            })

    df_model = pd.DataFrame(rows).dropna()
    if df_model.empty:
        print(f"Insufficient data for sector {sector}, skipping.")
        continue

    X = df_model[["EPS_1Q_Ago","Net_Income_1Q_Ago","EBITDA_1Q_Ago","50DMA_NextQ","200DMA_NextQ"]]
    y = df_model["NextQ_Last_Close"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=101)

    rf_model = RandomForestRegressor(n_estimators=200, random_state=101)
    rf_model.fit(X_train, y_train)

    y_pred = rf_model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    print(f"Trained RF for sector '{sector}' | MSE: {mse:.2f}, MAE: {mae:.2f}")

    model_filename = os.path.join(script_dir, f"rf_model_{sector.replace(' ', '_')}.joblib")
    joblib.dump(rf_model, model_filename)
    print(f"Saved model to {model_filename}")
