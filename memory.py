# memory.py
# ─────────────────────────────────────────────────
# Stores every trade decision + outcome to a JSON file.
# The agent reads its own past trades before deciding,
# so it can "learn" from previous mistakes.
# This is the NOVEL CONTRIBUTION for the research paper.
# ─────────────────────────────────────────────────

import json
import os
from config import MEMORY_FILE


class TradeMemory:

    def __init__(self):
        # Create storage folder if it doesn't exist
        os.makedirs(os.path.dirname(MEMORY_FILE), exist_ok=True)
        self.memory = self._load()

    def _load(self) -> dict:
        """Load existing memory from disk, or start fresh."""
        if os.path.exists(MEMORY_FILE):
            with open(MEMORY_FILE, "r") as f:
                return json.load(f)
        return {}

    def _save(self):
        """Write current memory to disk."""
        with open(MEMORY_FILE, "w") as f:
            json.dump(self.memory, f, indent=2)

    def store(self, ticker: str, date: str, decision: str,
              reasoning: str, outcome_pct: float = None):
        """
        Save a trade decision after it's made.
        outcome_pct is filled in later once we know if it was right.
        """
        if ticker not in self.memory:
            self.memory[ticker] = []

        self.memory[ticker].append({
            "date":        date,
            "decision":    decision,       # BUY / SELL / HOLD
            "reasoning":   reasoning[:200],# Trim to avoid huge files
            "outcome_pct": outcome_pct     # % gain/loss after decision
        })
        self._save()

    def retrieve(self, ticker: str, last_n: int = 3) -> list:
        """Get the last N trade records for a ticker."""
        return self.memory.get(ticker, [])[-last_n:]

    def summarize(self, ticker: str) -> str:
        """
        Returns a plain-English summary of past trades.
        This is injected into the LLM prompt so the agent
        can reflect on what worked and what didn't.
        """
        trades = self.retrieve(ticker)

        if not trades:
            return "No previous trading history for this stock."

        lines = ["Your past decisions for this stock:"]
        for t in trades:
            outcome_str = (
                f"{t['outcome_pct']:+.2f}%" if t["outcome_pct"] is not None
                else "outcome pending"
            )
            lines.append(
                f"  [{t['date']}] {t['decision']} → {outcome_str} | {t['reasoning'][:80]}"
            )

        return "\n".join(lines)

    def clear(self):
        """Wipe all memory — used when running the no-memory baseline."""
        self.memory = {}
        self._save()