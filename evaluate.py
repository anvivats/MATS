# evaluate.py
# ─────────────────────────────────────────────────
# Tracks whether the agent's decisions made money.
# Computes Sharpe ratio, max drawdown, and accuracy.
# These metrics go directly into the research paper.
# ─────────────────────────────────────────────────

import json
import os
import math
from config import RESULTS_FILE


def save_result(condition: str, ticker: str, date: str,
                decision: str, actual_return_pct: float):
    """
    Saves one trade result to results.json.

    condition        — "no_memory" or "with_memory"
    actual_return_pct — % price change 5 days after decision
                        positive = stock went up, negative = went down
    """
    os.makedirs(os.path.dirname(RESULTS_FILE), exist_ok=True)

    # Load existing results
    if os.path.exists(RESULTS_FILE):
        with open(RESULTS_FILE) as f:
            all_results = json.load(f)
    else:
        all_results = {"no_memory": [], "with_memory": []}

    all_results[condition].append({
        "ticker":         ticker,
        "date":           date,
        "decision":       decision,
        "actual_return":  round(actual_return_pct, 4)
    })

    with open(RESULTS_FILE, "w") as f:
        json.dump(all_results, f, indent=2)


def compute_metrics(condition: str) -> dict:
    """
    Reads results.json and computes key metrics for a condition.

    Returns:
        accuracy    — % of decisions that were directionally correct
        sharpe      — risk-adjusted return (higher is better, >1 is good)
        max_drawdown— worst peak-to-trough loss (lower magnitude is better)
        avg_return  — average return per trade
    """
    if not os.path.exists(RESULTS_FILE):
        return {"error": "No results file found. Run main.py first."}

    with open(RESULTS_FILE) as f:
        all_results = json.load(f)

    trades = all_results.get(condition, [])
    if not trades:
        return {"error": f"No trades found for condition: {condition}"}

    returns = []
    correct = 0

    for t in trades:
        ret      = t["actual_return"]
        decision = t["decision"]

        returns.append(ret)

        # A BUY decision is correct if price went UP (positive return)
        # A SELL decision is correct if price went DOWN (negative return)
        # HOLD is always neutral — counted as correct
        if decision == "BUY"  and ret > 0: correct += 1
        elif decision == "SELL" and ret < 0: correct += 1
        elif decision == "HOLD": correct += 1

    n          = len(returns)
    avg_return = sum(returns) / n

    # Sharpe Ratio (annualised, assuming weekly decisions, risk-free = 0)
    if n > 1:
        variance   = sum((r - avg_return) ** 2 for r in returns) / (n - 1)
        std_dev    = math.sqrt(variance)
        sharpe     = (avg_return / std_dev * math.sqrt(52)) if std_dev > 0 else 0
    else:
        sharpe = 0

    # Max Drawdown — worst cumulative loss from a peak
    peak      = 0
    drawdown  = 0
    cumulative = 0
    for r in returns:
        cumulative += r
        if cumulative > peak:
            peak = cumulative
        dd = peak - cumulative
        if dd > drawdown:
            drawdown = dd

    return {
        "condition":    condition,
        "total_trades": n,
        "accuracy":     f"{round(correct / n * 100, 1)}%",
        "avg_return":   f"{round(avg_return, 3)}%",
        "sharpe_ratio": round(sharpe, 3),
        "max_drawdown": f"-{round(drawdown, 3)}%",
    }


def print_comparison():
    """Prints a side-by-side comparison of both conditions."""
    no_mem   = compute_metrics("no_memory")
    with_mem = compute_metrics("with_memory")

    print("\n" + "="*55)
    print("  RESULTS: No Memory  vs  With Memory")
    print("="*55)
    metrics = ["accuracy", "avg_return", "sharpe_ratio", "max_drawdown"]
    for m in metrics:
        print(f"  {m:<14} {str(no_mem.get(m,'—')):>12}   →   {str(with_mem.get(m,'—')):>12}")
    print("="*55 + "\n")