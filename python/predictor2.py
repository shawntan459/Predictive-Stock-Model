import sys
import os
import numpy as np
import pandas as pd
import yfinance as yf

def main():
    if len(sys.argv) < 3:
        print("Usage: python predict_price.py <TICKER> <SECTOR>", file=sys.stderr)
        sys.exit()
    
    ticker = sys.argv[1]
    sector = sys.argv[2]
    model_name = "model_" + sector.replace(" ", "_")
    
    # Load model coefficients
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(script_dir, "models.csv")
    
    if not os.path.exists(csv_path):
        print(f"ERROR: models.csv not found in {script_dir}", file=sys.stderr)
        sys.exit()
    
    df_models = pd.read_csv(csv_path)
    df_model = df_models[df_models["Model"] == model_name]
    
    if df_model.empty:
        print(f"ERROR: Model for sector '{sector}' not found", file=sys.stderr)
        sys.exit()
    
    intercept = float(df_model[df_model["Parameter"]=="Intercept"]["Value"].values[0])
    feature_names = ["EPS_1Q_Ago","Net_Income_1Q_Ago","EBITDA_1Q_Ago","50DMA_NextQ","200DMA_NextQ"]
    
    coef = []
    for f in feature_names:
        coef_row = df_model[df_model["Parameter"]==f]
        coef_value = float(coef_row["Value"].values[0]) if not coef_row.empty else 0.0
        coef.append(coef_value)
    
    print(f"\nModel coefficients for {model_name}:", file=sys.stderr)
    for name, c in zip(feature_names, coef):
        print(f"{name}: {c}", file=sys.stderr)
    print(f"Intercept: {intercept}", file=sys.stderr)
    
    stock = yf.Ticker(ticker)
    
    try:
        earnings_df = stock.earnings_history
        if isinstance(earnings_df, pd.DataFrame) and len(earnings_df) > 0:
            eps = earnings_df.iloc[3]["epsActual"]
        else:
            eps = 0.0
    except Exception as e:
        print(f"Error fetching EPS from earnings_history for {ticker}: {e}", file=sys.stderr)
        eps = 0.0
    
    try:
        fin_df = stock.quarterly_financials
        if isinstance(fin_df, pd.DataFrame):
            fin_df = fin_df.T
            net_income = fin_df.iloc[0]["Net Income"] if "Net Income" in fin_df.columns and len(fin_df) > 0 else 0.0
            ebitda = fin_df.iloc[0]["EBITDA"] if "EBITDA" in fin_df.columns and len(fin_df) > 0 else 0.0
        else:
            net_income, ebitda = 0.0, 0.0
    except Exception as e:
        print(f"Error fetching quarterly_financials for {ticker}: {e}", file=sys.stderr)
        net_income, ebitda = 0.0, 0.0
    
    try:
        info = stock.info
        ma_50 = float(info.get("fiftyDayAverage", 0.0))
        ma_200 = float(info.get("twoHundredDayAverage", 0.0))
    except Exception as e:
        print(f"Error fetching moving averages for {ticker}: {e}", file=sys.stderr)
        ma_50, ma_200 = 0.0, 0.0
    
    features = np.array([eps, net_income, ebitda, ma_50, ma_200], dtype=float)
    
    print(f"\nFeatures for {ticker}:", file=sys.stderr)
    print("-" * 50, file=sys.stderr)
    for name, val in zip(feature_names, features):
        print(f"{name}: {val}", file=sys.stderr)
    print("-" * 50, file=sys.stderr)
    
    predicted_price = np.dot(features, coef) + intercept
    
    print(predicted_price)

if __name__ == "__main__":
    main()
