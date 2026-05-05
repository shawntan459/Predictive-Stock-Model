import sys
import os
import numpy as np
import pandas as pd
import yfinance as yf
print(yf.Ticker('AAPL').earnings_history)
print(yf.Ticker('AAPL').earnings_history.iloc[2]["epsActual"])
print(yf.Ticker('AAPL').quarterly_financials)
print(yf.Ticker('AAPL').quarterly_financials.T.iloc[1]["Net Income"])
print(yf.Ticker('AAPL').quarterly_financials.T.iloc[2]["Net Income"])



