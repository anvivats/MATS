# main.py
import sys
import datetime
import yfinance as yf

from config   import TICKERS, START_DATE, END_DATE
from data     import get_price_data, get_news, load_all_data
from agent    import run_agent
from memory   import TradeMemory
from evaluate import save_result, print_comparison


def get_actual_return(ticker: str, decision_date: str, days_forward: int = 5) -> float:
    """Checks what the stock actually did 5 days after decision."""
    end = str(
        datetime.date.fromisoformat(decision_date)
        + datetime.timedelta(days=days_forward + 5)
    )
    df = yf.download(ticker, start=decision_date, end=end, progress=False, auto_adjust=True)
    if len(df) < 2:
        return 0.0
    close = df["Close"].squeeze()
    entry = float(close.iloc[0])
    exit_ = float(close.iloc[min(days_forward, len(close)-1)])
    return ((exit_ - entry) / entry) * 100


def run_condition(condition: str, tickers: list, use_memory: bool):
    print(f"\n{'='*50}")
    print(f"  Running: {condition.upper().replace('_', ' ')}")
    print(f"{'='*50}")

    memory        = TradeMemory()
    decision_date = "2025-06-01"

    if not use_memory:
        memory.clear()

    for ticker in tickers:
        print(f"\n  Analysing {ticker}...")

        price_data = get_price_data(ticker)
        if "error" in price_data:
            print(f"  ⚠ Skipping {ticker}: {price_data['error']}")
            continue

        news           = get_news(ticker)
        memory_summary = memory.summarize(ticker) if use_memory else ""

        decision, reason, _ = run_agent(
            price_data, news, memory_summary, use_memory=use_memory
        )

        print(f"  Decision : {decision}")
        print(f"  Reason   : {reason}")

        actual_return = get_actual_return(ticker, decision_date)
        print(f"  Actual 5d return: {actual_return:+.2f}%")

        save_result(condition, ticker, decision_date, decision, actual_return)

        if use_memory:
            memory.store(
                ticker      = ticker,
                date        = decision_date,
                decision    = decision,
                reasoning   = reason,
                outcome_pct = actual_return
            )


def main():
    if "--metrics" in sys.argv:
        print_comparison()
        return

    print("\n🚀 Nifty 50 AI Trading Agent — 2025 Backtest")
    print(f"   Stocks: {len(TICKERS)} | Period: {START_DATE} → {END_DATE}\n")

    # Download all stock data ONCE at startup
    load_all_data()

    run_condition("no_memory",   TICKERS, use_memory=False)
    run_condition("with_memory", TICKERS, use_memory=True)

    print_comparison()
    print("Results saved to storage/results.json")
    print("Memory saved  to storage/memory.json")


if __name__ == "__main__":
    main()