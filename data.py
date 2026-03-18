# data.py
import time
import datetime
import pandas as pd
import yfinance as yf
import finnhub
from config import FINNHUB_API_KEY, TICKERS, START_DATE, END_DATE

FINNHUB_SYMBOL_MAP = {
    "INFY.NS":        "INFY",
    "TCS.NS":         "TCS",
    "HDFCBANK.NS":    "HDFCB",
    "ICICIBANK.NS":   "IBN",
    "RELIANCE.NS":    "RELIANCE",
    "WIPRO.NS":       "WIT",
    "TATAMOTORS.NS":  "TTM",
    "HINDUNILVR.NS":  "HINDUNILVR",
    "BAJFINANCE.NS":  "BAJFINANCE",
    "SUNPHARMA.NS":   "SUNPHARMA",
}

# ── Download ALL tickers in one batch (avoids rate limiting) ──────────────────
_CACHE = {}

def load_all_data():
    """Download all tickers at once — called once at startup."""
    global _CACHE
    if _CACHE:
        return  # already loaded

    print("  Downloading all stock data in one batch...")
    raw = yf.download(
        tickers=" ".join(TICKERS),
        start=START_DATE,
        end=END_DATE,
        progress=False,
        auto_adjust=True,
        group_by="ticker",
    )
    for ticker in TICKERS:
        try:
            if len(TICKERS) == 1:
                df = raw
            else:
                df = raw[ticker].copy()
            df.dropna(how="all", inplace=True)
            _CACHE[ticker] = df
        except Exception:
            _CACHE[ticker] = pd.DataFrame()
    print(f"  Loaded {sum(1 for v in _CACHE.values() if not v.empty)}/{len(TICKERS)} stocks.\n")


def get_price_data(ticker: str, start: str = None, end: str = None) -> dict:
    """Returns price indicators for a ticker from the cached batch download."""
    if ticker not in _CACHE or _CACHE[ticker].empty:
        return {"error": f"No price data found for {ticker}"}

    df    = _CACHE[ticker]
    close = df["Close"].squeeze()

    if len(close) < 2:
        return {"error": f"Not enough data for {ticker}"}

    latest_close = round(float(close.iloc[-1]), 2)
    prev_close   = round(float(close.iloc[-2]), 2)
    price_change = round(((latest_close - prev_close) / prev_close) * 100, 2)
    ma20         = round(float(close.rolling(20).mean().iloc[-1]), 2)
    ma50         = round(float(close.rolling(50).mean().iloc[-1]), 2)
    avg_volume   = int(df["Volume"].squeeze().mean())

    return {
        "ticker":       ticker,
        "latest_close": latest_close,
        "prev_close":   prev_close,
        "price_change": f"{price_change}%",
        "ma20":         ma20,
        "ma50":         ma50,
        "avg_volume":   avg_volume,
        "trend":        "BULLISH" if ma20 > ma50 else "BEARISH",
    }


def get_news(ticker: str, days_back: int = 7) -> list[str]:
    """Fetches recent news headlines from Finnhub."""
    client       = finnhub.Client(api_key=FINNHUB_API_KEY)
    clean_ticker = FINNHUB_SYMBOL_MAP.get(ticker, ticker.replace(".NS", ""))
    today        = datetime.date.today()
    from_date    = str(today - datetime.timedelta(days=days_back))
    to_date      = str(today)
    try:
        news_items = client.company_news(clean_ticker, _from=from_date, to=to_date)
        headlines  = [item["headline"] for item in news_items[:5]]
        return headlines if headlines else ["No recent news found."]
    except Exception as e:
        return [f"News fetch failed: {str(e)}"]