from typing import TypedDict, Optional, Dict, Any


class FinancialAgentState(TypedDict):
    ticker: str
    pdf_path: str
    rag_insights: Optional[Dict[str, Any]]
    quantitative_forecast: Optional[Dict[str, Any]]
    final_report: Optional[str]
    error: Optional[str]
