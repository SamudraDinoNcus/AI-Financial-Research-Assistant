import logging
import tempfile
from pathlib import Path

import streamlit as st
import plotly.graph_objects as go
import pandas as pd

from src.agent_graph import run_analysis
from src.forecast_engine import FinancialForecastEngine
from src.config import DEFAULT_TICKER

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

st.set_page_config(
    page_title="AI Financial Research Assistant",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ─────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    @import url('https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.1/css/all.min.css');

    * { font-family: 'Inter', -apple-system, sans-serif; }

    .stApp {
        background: linear-gradient(135deg, #0a1628 0%, #1a1a2e 100%);
    }

    /* Header */
    .header {
        background: linear-gradient(135deg, #1e3a5f 0%, #2d1b69 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(255,255,255,0.08);
    }
    .header h1 {
        color: #fff;
        font-size: 2.2rem;
        font-weight: 700;
        margin: 0 0 0.3rem 0;
        letter-spacing: -0.5px;
    }
    .header p {
        color: rgba(255,255,255,0.7);
        font-size: 1rem;
        margin: 0 0 1rem 0;
    }
    .badge {
        display: inline-block;
        background: rgba(255,255,255,0.1);
        color: #fff;
        padding: 0.25rem 0.8rem;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 500;
        margin-right: 0.5rem;
        border: 1px solid rgba(255,255,255,0.08);
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f1a2e 0%, #162033 100%);
        border-right: 1px solid rgba(255,255,255,0.05);
    }
    section[data-testid="stSidebar"] .stApp {
        background: transparent;
    }
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
        color: rgba(255,255,255,0.85);
    }
    section[data-testid="stSidebar"] hr {
        border-color: rgba(255,255,255,0.08);
        margin: 1rem 0;
    }

    /* Card */
    .card {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        backdrop-filter: blur(8px);
    }
    .card-title {
        color: rgba(255,255,255,0.5);
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 0.75rem;
    }

    /* Signal badges */
    .signal-bullish {
        display: inline-block;
        background: rgba(0,200,83,0.15);
        color: #00c853;
        padding: 0.2rem 1rem;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.9rem;
        border: 1px solid rgba(0,200,83,0.3);
    }
    .signal-bearish {
        display: inline-block;
        background: rgba(255,82,82,0.15);
        color: #ff5252;
        padding: 0.2rem 1rem;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.9rem;
        border: 1px solid rgba(255,82,82,0.3);
    }
    .signal-neutral {
        display: inline-block;
        background: rgba(255,193,7,0.15);
        color: #ffc107;
        padding: 0.2rem 1rem;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.9rem;
        border: 1px solid rgba(255,193,7,0.3);
    }

    /* Report card */
    .report-card {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 12px;
        padding: 2rem;
        backdrop-filter: blur(8px);
    }
    .report-card h1, .report-card h2, .report-card h3 {
        color: #fff !important;
    }
    .report-card p, .report-card li {
        color: rgba(255,255,255,0.8) !important;
    }
    .report-card strong {
        color: #fff !important;
    }

    /* Streamlit overrides */
    .stButton > button {
        width: 100%;
        border-radius: 10px;
        font-weight: 600;
        height: 3rem;
        font-size: 1rem;
        border: none;
        transition: all 0.2s;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 20px rgba(0,0,0,0.3);
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #4a6cf7 0%, #6c3ce0 100%);
        color: #fff;
    }
    div[data-testid="stMetricValue"] {
        color: #fff !important;
        font-weight: 700;
    }
    div[data-testid="stMetricLabel"] {
        color: rgba(255,255,255,0.5) !important;
        font-weight: 500;
    }
    div[data-testid="stTab"] button {
        color: rgba(255,255,255,0.6);
        font-weight: 500;
    }
    div[data-testid="stTab"] button[aria-selected="true"] {
        color: #fff;
    }
    div[data-testid="stStatusWidget"] {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 12px;
    }
    .stTextInput > div > div > input {
        background: rgba(255,255,255,0.06) !important;
        border: 1px solid rgba(255,255,255,0.1) !important;
        color: #fff !important;
        border-radius: 8px !important;
    }
    .stTextInput > div > div > input:focus {
        border-color: #4a6cf7 !important;
        box-shadow: 0 0 0 2px rgba(74,108,247,0.2) !important;
    }
    .stFileUploader > div {
        background: rgba(255,255,255,0.04) !important;
        border: 1px dashed rgba(255,255,255,0.15) !important;
        border-radius: 10px !important;
    }
    div[data-testid="stMarkdownContainer"] .disclaimer {
        color: rgba(255,255,255,0.35);
        font-size: 0.75rem;
        text-align: center;
        border-top: 1px solid rgba(255,255,255,0.06);
        padding-top: 1rem;
        margin-top: 1rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        border-bottom: 1px solid rgba(255,255,255,0.08);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 0.5rem 1.2rem;
    }
    .footer-text {
        color: rgba(255,255,255,0.35);
        font-size: 0.75rem;
        text-align: center;
    }

    /* Scrollbar */
    ::-webkit-scrollbar { width: 8px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.1); border-radius: 4px; }
</style>
""", unsafe_allow_html=True)

# ── Session state ───────────────────────────────────
if "preview_data" not in st.session_state:
    st.session_state.preview_data = None
if "preview_error" not in st.session_state:
    st.session_state.preview_error = None
if "report_generated" not in st.session_state:
    st.session_state.report_generated = False
if "report_content" not in st.session_state:
    st.session_state.report_content = None
if "report_error" not in st.session_state:
    st.session_state.report_error = None

# ── Header ──────────────────────────────────────────
st.markdown("""
<div class="header">
    <h1><i class="fas fa-chart-line" style="margin-right: 0.5rem;"></i>AI Financial Research Assistant</h1>
    <p>Agentic RAG + Machine Learning Forecasting — Automated pipeline for investment research</p>
    <div>
        <span class="badge"><i class="fas fa-bolt"></i> LangGraph</span>
        <span class="badge"><i class="fas fa-circle" style="color: #a855f7;"></i> XGBoost</span>
        <span class="badge"><i class="fas fa-database"></i> ChromaDB</span>
        <span class="badge"><i class="fas fa-robot"></i> Groq / OpenAI</span>
        <span class="badge"><i class="fas fa-chart-bar"></i> Streamlit</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ──────────────────────────────────────────
with st.sidebar:
    st.markdown("### <i class='fas fa-cog'></i> Configuration", unsafe_allow_html=True)

    ticker = st.text_input(
        "Stock Ticker",
        value=DEFAULT_TICKER,
        help="NASDAQ/NYSE ticker symbol (e.g., AAPL, NVDA, TSLA, MSFT)",
    ).strip().upper()

    pdf_file = st.file_uploader(
        "Upload Financial Document (PDF)",
        type=["pdf"],
        help="10-K, 10-Q, Earnings Call Transcript, or any financial report",
    )

    st.markdown("---")

    generate = st.button(
        "🚀 Generate Research Report",  # keep rocket emoji for button icon
        type="primary",
        disabled=not (ticker and pdf_file),
        help="Upload a PDF and enter a ticker to run the full pipeline",
        use_container_width=True,
    )

    st.markdown("---")
    st.markdown("""
    <div style="color: rgba(255,255,255,0.4); font-size: 0.75rem;">
        <b>How it works</b><br>
        <i class="fas fa-file-alt"></i> <b>RAG</b>: PDF → Vector Store → Fundamental Insights<br>
        <i class="fas fa-chart-line"></i> <b>Forecast</b>: 3y Market Data → XGBoost → Direction Signal<br>
        <i class="fas fa-robot"></i> <b>Synthesis</b>: RAG + Forecast → LLM → Investment Report
    </div>
    """, unsafe_allow_html=True)

# ── Main content ─────────────────────────────────────
preview_col, gen_col = st.columns([2, 1])

with preview_col:
    run_preview = st.button("🔍 Run Quick Preview", use_container_width=True)  # keep magnifying glass emoji

with gen_col:
    pdf_status = '<i class="fas fa-check-circle" style="color:#4caf50"></i> Loaded' if pdf_file else '<i class="fas fa-times-circle" style="color:#ff5252"></i> None'
    st.markdown(
        f"<div style='background: rgba(255,255,255,0.04); border: 1px solid rgba(255,255,255,0.08); border-radius: 10px; padding: 0.6rem 1rem; text-align: center; color: rgba(255,255,255,0.6); font-size: 0.85rem;'><b>Ticker:</b> {ticker or DEFAULT_TICKER} &nbsp;|&nbsp; <b>PDF:</b> {pdf_status}</div>",
        unsafe_allow_html=True,
    )

tab_preview, tab_report = st.tabs(["📊 Market Preview", "📝 Research Report"])  # keep tab emojis

# ── TAB 1: Preview ──────────────────────────────────
with tab_preview:
    placeholder_preview = st.container()

    with placeholder_preview:
        if run_preview or st.session_state.preview_data is not None:
            quick_ticker = ticker or DEFAULT_TICKER
            try:
                if run_preview:
                    with st.spinner(f"Fetching data for {quick_ticker}..."):
                        fc = FinancialForecastEngine()
                        st.session_state.preview_data = fc.train(quick_ticker)

                preview = st.session_state.preview_data
                if preview is None:
                    raise ValueError("No preview data")

                signal = preview.get("signal", "N/A")
                if signal == "Bullish":
                    signal_html = f'<span class="signal-bullish">▲ {signal}</span>'
                elif signal == "Bearish":
                    signal_html = f'<span class="signal-bearish">▼ {signal}</span>'
                else:
                    signal_html = f'<span class="signal-neutral">◆ {signal}</span>'

                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Latest Price", f"${preview.get('latest_price', 'N/A')}")
                col2.markdown(f"**Signal**<br>{signal_html}", unsafe_allow_html=True)
                col3.metric("Confidence", f"{preview.get('confidence', 0):.0%}")
                col4.metric(
                    "14d Expected Return",
                    f"{preview.get('expected_return_14d_pct', 0):.1f}%",
                )

                with st.expander("📈 Price Chart & Moving Averages", expanded=True):  # keep chart emoji
                    fc2 = FinancialForecastEngine()
                    fc2.data = None
                    if hasattr(fc, 'data') and fc.data is not None and not fc.data.empty:
                        data = fc.data.tail(180)
                        fig = go.Figure()
                        fig.add_trace(
                            go.Scatter(
                                x=data.index, y=data["close"],
                                mode="lines", name="Close Price",
                                line=dict(color="#4a6cf7", width=2),
                            )
                        )
                        fig.add_trace(
                            go.Scatter(
                                x=data.index, y=data["sma_20"],
                                mode="lines", name="SMA 20",
                                line=dict(color="#ff9800", width=1, dash="dash"),
                            )
                        )
                        fig.add_trace(
                            go.Scatter(
                                x=data.index, y=data["sma_50"],
                                mode="lines", name="SMA 50",
                                line=dict(color="#4caf50", width=1, dash="dash"),
                            )
                        )
                        fig.update_layout(
                            title=f"{quick_ticker} — Price & Moving Averages (Last 180 days)",
                            xaxis_title="Date",
                            yaxis_title="Price ($)",
                            hovermode="x unified",
                            template="plotly_dark",
                            height=400,
                            margin=dict(l=20, r=20, t=40, b=20),
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)",
                            font=dict(color="rgba(255,255,255,0.8)"),
                            xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
                            yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
                        )
                        st.plotly_chart(fig, use_container_width=True)

                importance = preview.get("feature_importance", {})
                if importance:
                    with st.expander("🔬 Top Predictive Features (XGBoost)", expanded=True):  # keep microscope emoji
                        imp_df = pd.DataFrame(
                            list(importance.items()), columns=["Feature", "Importance"]
                        ).sort_values("Importance", ascending=True)
                        fig2 = go.Figure(
                            go.Bar(
                                x=imp_df["Importance"],
                                y=imp_df["Feature"],
                                orientation="h",
                                marker_color="#4a6cf7",
                            )
                        )
                        fig2.update_layout(
                            title="",
                            xaxis_title="Importance",
                            yaxis_title="",
                            template="plotly_dark",
                            height=300,
                            margin=dict(l=20, r=20, t=10, b=20),
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)",
                            font=dict(color="rgba(255,255,255,0.8)"),
                            xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
                            yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
                        )
                        st.plotly_chart(fig2, use_container_width=True)

                st.session_state.preview_error = None

            except Exception as e:
                st.warning(f"Preview not available for {quick_ticker}: {e}")
                st.session_state.preview_error = str(e)
                st.session_state.preview_data = None
        else:
            st.markdown("""
            <div class="card" style="text-align: center; padding: 3rem;">
                <div style="font-size: 3rem; margin-bottom: 1rem;"><i class="fas fa-chart-bar"></i></div>
                <div class="card-title">Quick Preview</div>
                <p style="color: rgba(255,255,255,0.5);">
                    Enter a ticker and click <b>"Run Quick Preview"</b><br>
                    to see price charts, technical indicators, and ML signals.
                </p>
            </div>
            """, unsafe_allow_html=True)

# ── TAB 2: Report ───────────────────────────────────
with tab_report:
    if generate and ticker and pdf_file:
        with st.status("Running AI Financial Analysis...", expanded=True) as status:
            st.write("**Step 1/3:** Parsing PDF & building RAG index...")

            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(pdf_file.getvalue())
                pdf_path = tmp.name

            try:
                st.write("**Step 2/3:** Fetching market data & training forecast model...")
                result = run_analysis(ticker=ticker, pdf_path=pdf_path)

                st.write("**Step 3/3:** Synthesizing report with LLM...")
                status.update(label="✅ Analysis complete!", state="complete")

                if result.get("error"):
                    st.session_state.report_error = result["error"]
                    st.session_state.report_content = None
                elif result.get("final_report"):
                    st.session_state.report_content = result["final_report"]
                    st.session_state.report_error = None
                else:
                    st.session_state.report_error = "No report was generated."
                    st.session_state.report_content = None

            except Exception as e:
                st.error(f"Pipeline failed: {str(e)}")
                logging.error("Pipeline error", exc_info=True)
                st.session_state.report_error = str(e)
                st.session_state.report_content = None
            finally:
                Path(pdf_path).unlink(missing_ok=True)

    if st.session_state.report_content:
        st.markdown(
            '<button onclick="window.print()" style="background: rgba(255,255,255,0.06); color: #fff; border: 1px solid rgba(255,255,255,0.1); padding: 0.5rem 1.5rem; border-radius: 8px; cursor: pointer; font-size: 0.85rem; margin-bottom: 1rem;"><i class="fas fa-print"></i> Print / Save PDF</button>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="report-card">{st.session_state.report_content}</div>',
            unsafe_allow_html=True,
        )
    elif st.session_state.report_error:
        st.error(f"Pipeline failed: {st.session_state.report_error}")
    else:
        st.markdown("""
        <div class="card" style="text-align: center; padding: 3rem;">
            <div style="font-size: 3rem; margin-bottom: 1rem;"><i class="fas fa-file-invoice"></i></div>
            <div class="card-title">Research Report</div>
            <p style="color: rgba(255,255,255,0.5);">
                Configure a ticker, upload a PDF, and click <b>"Generate Research Report"</b><br>
                to receive a comprehensive investment analysis.
            </p>
        </div>
        """, unsafe_allow_html=True)

# ── Footer ───────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div class="footer-text">
    <i class="fas fa-exclamation-triangle" style="margin-right: 0.3rem;"></i> This tool is for <b>educational and informational purposes only</b>. It does not constitute financial advice.<br>
    Past performance does not guarantee future results. Always consult a licensed financial advisor.
</div>
""", unsafe_allow_html=True)
