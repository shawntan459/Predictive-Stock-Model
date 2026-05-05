import sys
import json
import os
import socket
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error


socket.setdefaulttimeout(10)
pd.options.mode.chained_assignment = None


# Fixed period
period_string = "3 month"
period_map = {"5 day": "5d", "1 month": "1mo", "3 month": "3mo"}
period = period_map.get(period_string.lower(), "3mo")


# CSV path for S&P500 companies
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, "sp500_companies.csv")

if not os.path.exists(csv_path):
    print(json.dumps({"error": f"Missing CSV file: {csv_path}"}))
    sys.exit()

df_sp500 = pd.read_csv(csv_path)

# List of sectors to process
sectors = [
    "Communication Services",
    "Consumer Discretionary",
    "Consumer Staples",
    "Energy",
    "Financials",
    "Healthcare",
    "Industrials",
    "Information Technology",
    "Materials",
    "Real Estate",
    "Utilities"
]

# Dictionary to store trained models
sector_models = {}

# For storing metrics
mse_list = []
mae_list = []
mape_list = []

# Loop through each sector
for sector in sectors:
    print(f"\n--- Processing sector: {sector} ---")
    
    df_sector = df_sp500[df_sp500["Sector"] == sector]
    if df_sector.empty:
        print(f"No companies found for sector '{sector}'")
        continue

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
                    ma_50, ma_200, nextq_last_close = None, None, None
            else:
                ma_50, ma_200, nextq_last_close = None, None, None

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
            print(f"Error fetching data for {t}: {e}")

    df_model = pd.DataFrame(rows).dropna()

    if df_model.empty:
        print(f"No valid data to train model for sector '{sector}'")
        continue

    X = df_model[[
        "EPS_1Q_Ago",
        "Net_Income_1Q_Ago",
        "EBITDA_1Q_Ago",
        "50DMA_NextQ",
        "200DMA_NextQ"
    ]]
    y = df_model["NextQ_Last_Close"]


    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=101)

    model = LinearRegression()
    model.fit(X_train, y_train)

    sector_label = f"model_{sector.replace(' ', '_')}"
    sector_models[sector_label] = model

    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

    mse_list.append(mse)
    mae_list.append(mae)
    mape_list.append(mape)

    print(f"{sector_label} trained successfully")
    print("Model Coefficients:", dict(zip(X.columns, model.coef_)))
    print("Intercept:", model.intercept_)
    print(f"MSE: {mse:.2f}, MAE: {mae:.2f}, MAPE: {mape:.2f}%")

# Store coefficients to CSV
rows_to_store = []
for sector_label, model in sector_models.items():
    rows_to_store.append({
        "Model": sector_label,
        "Parameter": "Intercept",
        "Value": model.intercept_
    })
    for feature_name, coef_value in zip(model.feature_names_in_, model.coef_):
        rows_to_store.append({
            "Model": sector_label,
            "Parameter": feature_name,
            "Value": coef_value
        })

df_coef_long = pd.DataFrame(rows_to_store)

csv_output_path = os.path.join(script_dir, "models.csv")
df_coef_long.to_csv(csv_output_path, index=False)

print(f"\n✅ Model coefficients successfully written to: {csv_output_path}")

# Average Metrics Across Sectors
if mse_list:
    print("\n=== AVERAGE METRICS ===")
    print(f"Average MSE: {np.mean(mse_list):.2f}")
    print(f"Average MAE: {np.mean(mae_list):.2f}")
print(f"Average MAPE: {np.mean(mape_list):.2f}%")
