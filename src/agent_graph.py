import logging

from langgraph.graph import StateGraph, END

from src.agent_state import FinancialAgentState
from src.agent_nodes import run_rag_node, run_forecast_node, synthesizer_node

logger = logging.getLogger(__name__)


def build_financial_agent() -> StateGraph:
    workflow = StateGraph(FinancialAgentState)

    workflow.add_node("run_rag", run_rag_node)
    workflow.add_node("run_forecast", run_forecast_node)
    workflow.add_node("synthesizer", synthesizer_node)

    workflow.set_entry_point("run_rag")

    workflow.add_edge("run_rag", "run_forecast")
    workflow.add_edge("run_forecast", "synthesizer")
    workflow.add_edge("synthesizer", END)

    compiled = workflow.compile()
    logger.info("LangGraph financial agent compiled successfully")
    return compiled


def run_analysis(ticker: str, pdf_path: str) -> dict:
    agent = build_financial_agent()

    initial_state: FinancialAgentState = {
        "ticker": ticker,
        "pdf_path": pdf_path,
        "rag_insights": None,
        "quantitative_forecast": None,
        "final_report": None,
        "error": None,
    }

    result = agent.invoke(initial_state)
    return result
