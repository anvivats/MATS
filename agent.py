# agent.py
# ─────────────────────────────────────────────────
# The core AI agent. Takes price data + news + memory
# and asks the LLM to reason and make a decision.
# Uses chain-of-thought prompting for explainability.
# ─────────────────────────────────────────────────

import re
from groq import Groq
from config import GROQ_API_KEY, LLM_MODEL, LLM_TEMP


# Initialise Groq client once
client = Groq(api_key=GROQ_API_KEY)


def build_prompt(price_data: dict, news: list[str],
                 memory_summary: str, use_memory: bool) -> str:
    """
    Builds the LLM prompt with price data, news, and optionally memory.
    The memory block is included only in the WITH-MEMORY condition.
    """
    news_block = "\n".join([f"  - {h}" for h in news])

    prompt = f"""You are a professional stock analyst specialising in Indian equity markets.

## Stock Data
- Ticker:         {price_data.get('ticker')}
- Latest Close:   ₹{price_data.get('latest_close')}
- Previous Close: ₹{price_data.get('prev_close')}
- Price Change:   {price_data.get('price_change')}
- 20-Day MA:      ₹{price_data.get('ma20')}
- 50-Day MA:      ₹{price_data.get('ma50')}
- Trend Signal:   {price_data.get('trend')}
- Avg Volume:     {price_data.get('avg_volume'):,}

## Recent News Headlines
{news_block}
"""

    # ── Memory block (only in WITH-MEMORY condition) ──
    if use_memory:
        prompt += f"""
## Your Trading History (reflect on this)
{memory_summary}

Consider what worked and what didn't in your past decisions above.
"""

    prompt += """
## Your Task
Think step-by-step and then give a final recommendation.

Step 1 — Technical Analysis: What do the price and moving averages suggest?
Step 2 — News Sentiment: Is the news positive, negative, or neutral?
Step 3 — Memory Reflection: (if available) Did similar past signals work out?
Step 4 — Final Decision: BUY, SELL, or HOLD with a one-line reason.

End your response with exactly this line:
DECISION: [BUY|SELL|HOLD] | REASON: <one sentence>
"""
    return prompt


def parse_decision(response_text: str) -> tuple[str, str]:
    """
    Extracts the structured DECISION and REASON from LLM output.
    Falls back to HOLD if parsing fails.
    """
    pattern = r"DECISION:\s*(BUY|SELL|HOLD)\s*\|\s*REASON:\s*(.+)"
    match = re.search(pattern, response_text, re.IGNORECASE)

    if match:
        decision = match.group(1).upper()
        reason   = match.group(2).strip()
        return decision, reason

    # Fallback if LLM didn't follow format
    return "HOLD", "Could not parse LLM output — defaulting to HOLD."


def run_agent(price_data: dict, news: list[str],
              memory_summary: str, use_memory: bool = True) -> tuple[str, str, str]:
    """
    Main agent function. Returns (decision, reason, full_reasoning).

    Parameters:
        price_data     — dict from data.get_price_data()
        news           — list of headlines from data.get_news()
        memory_summary — string from memory.summarize()
        use_memory     — True = WITH-MEMORY condition, False = baseline
    """
    prompt = build_prompt(price_data, news, memory_summary, use_memory)

    response = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=LLM_TEMP,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a disciplined stock analyst for Indian equity markets. "
                    "Always reason carefully before deciding. "
                    "Never hallucinate stock prices or news."
                )
            },
            {"role": "user", "content": prompt}
        ]
    )

    full_reasoning = response.choices[0].message.content
    decision, reason = parse_decision(full_reasoning)

    return decision, reason, full_reasoning