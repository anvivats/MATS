import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY    = os.getenv("GROQ_API_KEY")
FINNHUB_API_KEY = os.getenv("FINNHUB_API_KEY")

LLM_MODEL  = "llama-3.1-8b-instant"
LLM_TEMP   = 0.2

TICKERS = [
    "INFY.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS",
    "RELIANCE.NS", "WIPRO.NS", "TATAMOTORS.NS",
    "HINDUNILVR.NS", "BAJFINANCE.NS", "SUNPHARMA.NS",
]

START_DATE   = "2025-01-01"
END_DATE     = "2025-12-31"
MEMORY_FILE  = "storage/memory.json"
RESULTS_FILE = "storage/results.json"
 