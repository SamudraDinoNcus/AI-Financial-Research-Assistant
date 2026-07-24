import logging
from datetime import datetime
from typing import Dict, Any

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_groq import ChatGroq

from src.agent_state import FinancialAgentState
from src.rag_engine import FinancialRAGEngine
from src.forecast_engine import FinancialForecastEngine
from src.config import (
    OPENAI_API_KEY,
    GROQ_API_KEY,
    LLM_PROVIDER,
    LLM_MODEL,
    LLM_TEMPERATURE,
)

logger = logging.getLogger(__name__)


def _get_llm():
    if LLM_PROVIDER == "groq" and GROQ_API_KEY:
        return ChatGroq(
            model=LLM_MODEL,
            temperature=LLM_TEMPERATURE,
            groq_api_key=GROQ_API_KEY,
        )
    return ChatOpenAI(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        openai_api_key=OPENAI_API_KEY,
    )


def _format_insights(insights: Dict[str, Any]) -> str:
    if not insights:
        return "No fundamental insights extracted."
    sections = []
    for key, value in insights.items():
        heading = key.replace("_", " ").title()
        sections.append(f"### {heading}\n{value[:1500]}")
    return "\n\n".join(sections)


def _format_forecast(forecast: Dict[str, Any]) -> str:
    if not forecast:
        return "No quantitative forecast available."
    lines = [
        f"- **Signal:** {forecast.get('signal', 'N/A')}",
        f"- **Confidence:** {forecast.get('confidence', 'N/A'):.2%}",
        f"- **Probability Up:** {forecast.get('probability_up', 0):.2%}",
        f"- **Expected 14-Day Return:** {forecast.get('expected_return_14d_pct', 'N/A')}%",
        f"- **Annualized Volatility:** {forecast.get('annualized_volatility_pct', 'N/A')}%",
        f"- **Latest Price:** ${forecast.get('latest_price', 'N/A')}",
    ]
    importance = forecast.get("feature_importance", {})
    if importance:
        top_features = list(importance.items())[:5]
        lines.append("\n- **Top Predictive Features:**")
        for feat, imp in top_features:
            lines.append(f"  - {feat}: {imp:.3f}")
    metrics = [
        ("Model Accuracy", "model_accuracy"),
        ("Precision", "model_precision"),
        ("Recall", "model_recall"),
        ("F1 Score", "model_f1"),
    ]
    lines.append("\n- **Model Performance (Test Set):**")
    for label, key in metrics:
        val = forecast.get(key)
        if val is not None:
            lines.append(f"  - {label}: {val:.2%}")
    return "\n".join(lines)


def _build_fallback_report(
    state: FinancialAgentState,
    insights: Dict[str, Any],
    forecast: Dict[str, Any],
) -> str:
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        f"# Investment Research Report: {state['ticker']}",
        f"*Generated: {now}*",
        "",
        "## Executive Summary",
        "",
        f"**Ticker:** {state['ticker']}",
        f"**RAG Insights:** {len(insights)} document sections parsed",
        f"**Forecast Signal:** {forecast.get('signal', 'N/A')} "
        f"(Confidence: {forecast.get('confidence', 0):.2%})",
        "",
        "## Fundamental Analysis Highlights",
        "",
        str(insights.get("financial_metrics", "N/A"))[:2000],
        "",
        "## Key Risks",
        "",
        str(insights.get("risks", "N/A"))[:1500],
        "",
        "## Quantitative Forecast",
        "",
        f"- **Signal:** {forecast.get('signal', 'N/A')}",
        f"- **Confidence:** {forecast.get('confidence', 0):.2%}",
        f"- **Expected 14d Return:** {forecast.get('expected_return_14d_pct', 'N/A')}%",
        f"- **Annualized Volatility:** {forecast.get('annualized_volatility_pct', 'N/A')}%",
        f"- **Model Accuracy:** {forecast.get('model_accuracy', 'N/A')}",
        "",
        "## Disclaimer",
        "",
        "This report is for educational and informational purposes only. "
        "It does not constitute financial advice. Past performance does not "
        "guarantee future results. Always consult a licensed financial advisor.",
    ]
    return "\n".join(lines)


def run_rag_node(state: FinancialAgentState) -> Dict[str, Any]:
    logger.info("=== Node: RAG Analysis ===")
    logger.info("Processing PDF: %s for ticker: %s", state["pdf_path"], state["ticker"])

    try:
        rag = FinancialRAGEngine()
        num_chunks = rag.ingest_pdf(state["pdf_path"])
        logger.info("Ingested %d chunks", num_chunks)

        insights = rag.query_financial_insights(state["ticker"])
        logger.info("Extracted insights for %s", state["ticker"])

        return {"rag_insights": insights}
    except Exception as e:
        logger.error("RAG node failed: %s", str(e), exc_info=True)
        return {"error": f"RAG analysis failed: {str(e)}"}


def run_forecast_node(state: FinancialAgentState) -> Dict[str, Any]:
    logger.info("=== Node: Quantitative Forecast ===")
    logger.info("Forecasting for ticker: %s", state["ticker"])

    try:
        forecast = FinancialForecastEngine()
        result = forecast.train(state["ticker"])
        logger.info(
            "Forecast complete: signal=%s, confidence=%.2f",
            result.get("signal"),
            result.get("confidence", 0),
        )
        return {"quantitative_forecast": result}
    except Exception as e:
        logger.error("Forecast node failed: %s", str(e), exc_info=True)
        return {"error": f"Quantitative forecast failed: {str(e)}"}


def synthesizer_node(state: FinancialAgentState) -> Dict[str, Any]:
    logger.info("=== Node: Report Synthesis ===")
    logger.info("Synthesizing RAG + Forecast for %s", state["ticker"])

    if state.get("error"):
        logger.warning("Skipping synthesis due to prior error: %s", state["error"])
        return {
            "final_report": (
                f"Report generation skipped due to error: {state['error']}"
            )
        }

    insights = state.get("rag_insights", {})
    forecast = state.get("quantitative_forecast", {})

    try:
        llm = _get_llm()

        system_prompt = (
            "You are a Senior Financial Analyst AI at a top-tier investment firm. "
            "Your role is to synthesize fundamental analysis from financial documents "
            "with quantitative market forecasts to produce a professional, well-structured "
            "Investment Research Report.\n\n"
            "**IMPORTANT DISCLAIMER**: This report is for educational and informational "
            "purposes only. It does not constitute financial advice, investment advice, "
            "or a recommendation to buy or sell any security. Always conduct your own "
            "research and consult with a licensed financial advisor before making "
            "investment decisions."
        )

        formatted_insights = _format_insights(insights)
        formatted_forecast = _format_forecast(forecast)

        user_prompt = (
            f"Generate a comprehensive Investment Research Report for **{state['ticker']}**.\n\n"
            f"## Context\n"
            f"- Ticker: {state['ticker']}\n"
            f"- Analysis Date: {datetime.now().strftime('%Y-%m-%d')}\n\n"
            f"## Fundamental Analysis (Extracted from Financial Documents)\n"
            f"{formatted_insights}\n\n"
            f"## Quantitative & Technical Forecast (ML Model Output)\n"
            f"{formatted_forecast}\n\n"
            f"## Report Template\n"
            f"Generate a markdown report with the following sections:\n\n"
            f"1. **Executive Summary** - 2-3 paragraph synthesis of the key findings "
            f"from both fundamental and quantitative analysis.\n\n"
            f"2. **Fundamental Analysis** - Summarize revenue trends, margins, debt "
            f"levels, cash flow, competitive positioning, and strategic outlook "
            f"extracted from the financial documents.\n\n"
            f"3. **Quantitative & Technical Forecast** - Present the ML model's price "
            f"direction prediction, confidence level, expected return estimate, "
            f"volatility assessment, and key technical indicators.\n\n"
            f"4. **Key Risks** - List the top risks identified from both the financial "
            f"documents and the quantitative volatility analysis.\n\n"
            f"5. **Final Verdict** - A balanced conclusion weighing fundamental strength "
            f"against technical/quantitative signals.\n\n"
            f"6. **Disclaimer & Risk Warning** - Include the standard disclaimer that "
            f"this is not financial advice and that past performance does not guarantee "
            f"future results.\n\n"
            f"Use professional financial language. Be balanced and objective - highlight "
            f"both positive and negative factors."
        )

        response = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ])

        report = response.content
        logger.info("Report generated successfully (%d chars)", len(report))
        return {"final_report": report}

    except Exception as e:
        logger.error("LLM synthesis failed, using fallback report: %s", str(e))
        fallback = _build_fallback_report(state, insights, forecast)
        return {"final_report": fallback}
