import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))

from app.agent.state import ResearchState


PLAN_FACT = [
    {
        "step": "retrieve",
        "tool": "search_disclosures"
    },
    {
        "step": "act",
        "tool": "get_financials"
    },
    {
        "step": "act",
        "tool": "calc_metrics"
    }
]

PLAN_COMPARE = [
    {
        "step": "retrieve",
        "tool": "search_disclosures"
    },
    {
        "step": "retrieve",
        "tool": "search_disclosures"
    },
    {
        "step": "act",
        "tool": "calc_metrics"
    },
    {
        "step": "act",
        "tool": "calc_metrics"
    },
    {
        "step": "compose", 
        "tool": None
    }
]

PLAN_ANALYZE = [
    {
        "step": "retrieve",
        "tool": "search_disclosures"
    },
    {
        "step": "act",
        "tool": "get_financials"
    },
    {
        "step": "act",
        "tool": "calc_metrics"
    },
    {
        "step": "compose", 
        "tool": None
    }
]


PLAN_SCREEN = [
    {
        "step": "act",
        "tool": "screen_stocks"
    },
    {
        "step": "retrieve",
        "tool": "search_disclosures"
    },
    {
        "step": "compose", 
        "tool": None
    }
]

PLAN_BACKTEST = [
    {
        "step": "act",
        "tool": "screen_stocks"
    },
    {
        "step": "compose",
        "tool": None
    }
]

INTENT_PLANNERS = {
    "fact": PLAN_FACT,
    "compare": PLAN_COMPARE,
    "analyze": PLAN_ANALYZE,
    "screen": PLAN_SCREEN,
    "backtest": PLAN_BACKTEST,
}

def plan(state: ResearchState) -> ResearchState:
    intent = str(state.get("intent") or "analyze").strip().lower()


    plan_name = INTENT_PLANNERS.get(intent, PLAN_ANALYZE)
    return {"plan": plan_name}

if __name__ == "__main__":
    state: ResearchState = {
        "question": "中国神华 2025 年营收多少",
        "intent": "fact",
        "code": "601088",
        "messages": [("user", "中国神华 2025 年营收多少")],
        "trace_id": "trc_20261222_002",
        "retry_count": 0,
        "usage": {},
    }

    print(plan(state).get("plan"))
