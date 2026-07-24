# 📈 AI Financial Research Assistant with Agentic RAG & Stock Forecasting

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![LangGraph](https://img.shields.io/badge/🤖-LangGraph-purple)](https://langchain-ai.github.io/langgraph/)
[![XGBoost](https://img.shields.io/badge/⚡-XGBoost-orange)](https://xgboost.readthedocs.io/)
[![ChromaDB](https://img.shields.io/badge/🗄️-ChromaDB-yellow)](https://www.trychroma.com/)
[![Streamlit](https://img.shields.io/badge/🖥️-Streamlit-red)](https://streamlit.io/)

An end-to-end AI-powered Financial Research Assistant that accepts a stock ticker (e.g., AAPL, NVDA, TSLA) and a financial document PDF (10-K, earnings call transcript, or financial report), then dynamically orchestrates:

1. **🔍 RAG Pipeline** — Extracts fundamental insights, financial metrics, risks, and strategic goals from PDF reports using hybrid retrieval (vector + BM25).
2. **📊 Quant Forecasting Engine** — Predicts short-term market trends using XGBoost on engineered features from 3+ years of historical data.
3. **🤖 LLM Synthesis** — Merges fundamental (RAG) and quantitative (Forecast) signals into a professional Investment Recommendation Report with strict financial guardrails.

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────┐
│                     User Input                           │
│          Stock Ticker + Financial PDF                    │
└────────────────────┬─────────────────────────────────────┘
                     │
                     ▼
┌──────────────────────────────────────────────────────────┐
│               LangGraph Agent Pipeline                   │
├────────────────────┬──────────────────┬──────────────────┤
│    Node 1: RAG     │  Node 2: Quant   │  Node 3: LLM     │
│    Analysis        │  Forecast        │  Synthesizer     │
├────────────────────┼──────────────────┼──────────────────┤
│ PDF → Chunks →     │ yfinance →       │ RAG Insights +   │
│ ChromaDB + BM25 →  │ Feature Eng. →   │ Quant Forecast → │
│ Hybrid Retrieval   │ XGBoost →        │ GPT-4o →         │
│ → Insights         │ Signal + Metrics │ Markdown Report   │
└────────────────────┴──────────────────┴──────────────────┘
```

### Directory Structure

```
financial_agent/
├── data/                        # PDF reports, cached stock data, ChromaDB
│   └── chroma_db/
├── src/
│   ├── __init__.py
│   ├── config.py                # API keys, DB config, hyperparameters
│   ├── rag_engine.py            # PDF parser, chunking, vector storage, hybrid retrieval
│   ├── forecast_engine.py       # yfinance loader, feature engineering, XGBoost predictor
│   ├── agent_state.py           # LangGraph TypedDict state schema
│   ├── agent_nodes.py           # Individual graph nodes (RAG, Quant, Synthesis)
│   └── agent_graph.py           # LangGraph state machine workflow
├── app.py                       # Streamlit UI dashboard
├── requirements.txt
├── .env.example
└── README.md
```

---

## ✨ Features

### 1. Financial RAG Engine (`src/rag_engine.py`)
- **PDF Parsing**: Extracts text from any financial document (10-K, 10-Q, earnings transcripts).
- **Intelligent Chunking**: Recursive character text splitting with overlap for context preservation.
- **Hybrid Retrieval**: Vector search (ChromaDB with cosine similarity) + BM25 keyword search fused via reciprocal rank fusion.
- **Structured Extraction**: Automatically queries financial metrics, risks, strategic outlook, profitability, and competitive position.

### 2. Time-Series Forecasting (`src/forecast_engine.py`)
- **Data Pipeline**: Fetches 3 years of daily OHLCV data via `yfinance`.
- **Feature Engineering**: 25+ engineered features including:
  - Moving Averages (SMA_10/20/50, EMA_12/26)
  - RSI, MACD, MACD Histogram
  - Volatility (20-day, 50-day)
  - Price ratios, volume analysis
  - Lag features (1,2,3,5,10 days)
- **Model**: XGBoost Classifier with hyperparameter tuning for direction prediction (up/down).
- **Performance Metrics**: Accuracy, precision, recall, F1, feature importance analysis.

### 3. Agentic Orchestration (`src/agent_nodes.py` + `src/agent_graph.py`)
- **LangGraph State Machine**: Typed, deterministic workflow with clear node boundaries.
- **Sequential Execution**: RAG → Forecast → Synthesis (each node produces structured output).
- **Error Recovery**: Graceful fallback reports when LLM synthesis fails.
- **Extensible**: Easy to add new nodes (e.g., Sentiment Analysis, News Scraper, Portfolio Optimizer).

### 4. Interactive Dashboard (`app.py`)
- **Streamlit UI**: Clean, professional interface with real-time progress feedback.
- **Quick Preview**: Interactive price charts with moving averages + feature importance visualization.
- **Full Report**: One-click generation of the complete research report.

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- OpenAI API key (for LLM synthesis)

### Installation

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/financial_agent.git
cd financial_agent

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
cp .env.example .env
# Edit .env with your OPENAI_API_KEY
```

### Usage

```bash
# Launch the Streamlit app
streamlit run app.py
```

### Run Headless (No UI)

```python
from src.agent_graph import run_analysis

result = run_analysis(
    ticker="AAPL",
    pdf_path="path/to/apple_10k.pdf",
)

print(result["final_report"])
```

---

## 🧪 Testing & Evaluation

### Unit Tests
```bash
# Coming soon: pytest tests/
```

### Key Evaluation Metrics

| Component | Metric | Target |
|-----------|--------|--------|
| RAG Retrieval | Precision@K, Recall@K | >0.8 |
| RAG Retrieval | MRR (Mean Reciprocal Rank) | >0.7 |
| Forecast Model | Directional Accuracy | >55% |
| Forecast Model | Sharpe Ratio (of predictions) | >0.5 |
| Forecast Model | Feature Importance Stability | Low variance |
| Synthesis | Report Coherence | Human evaluation |
| Pipeline | End-to-end latency | <120s |

### Model Validation Strategy
- **Walk-forward validation** for time-series (no look-ahead bias)
- **Feature importance analysis** to prevent overfitting
- **Out-of-sample testing** on the most recent 20% of data
- **Confidence calibration** using probability outputs

---

## 📂 Example: Using Real Financial Data

1. Download a 10-K or earnings transcript PDF (e.g., from SEC EDGAR or company IR pages).
2. Place it in `data/`.
3. Launch the UI, enter the ticker, upload the PDF, and click "Generate Research Report".

**Sample PDF sources:**
- [SEC EDGAR](https://www.sec.gov/cgi-bin/browse-edgar) — Official company filings
- [Apple Investor Relations](https://investor.apple.com/) — Earnings transcripts & reports
- [Microsoft Investor Relations](https://www.microsoft.com/en-us/Investor)

---

## 🛠️ Tech Stack

| Category | Technology |
|----------|-----------|
| **Language** | Python 3.10+ |
| **Agent Framework** | LangGraph, LangChain |
| **Vector Store** | ChromaDB (persistent) |
| **Embeddings** | OpenAI text-embedding-3-small / SentenceTransformers |
| **PDF Parsing** | pdfplumber, RecursiveCharacterTextSplitter |
| **Financial Data** | yfinance API |
| **ML Model** | XGBoost, scikit-learn |
| **Keyword Retrieval** | BM25 (rank-bm25) |
| **LLM** | OpenAI GPT-4o-mini / GPT-4o, Groq |
| **UI** | Streamlit, Plotly |

---

## 🎯 GitHub Presentation Tips for MLE Roles

### README Structure
1. **Architecture Diagram** (included above) — Shows system design thinking.
2. **Performance Metrics** — Quantify model accuracy and retrieval precision.
3. **Code Quality Signals**:
   - Type hints throughout
   - Factory pattern (EmbeddingFactory)
   - Strategy pattern (RAG vs. Forecast)
   - Clean separation of concerns
   - Comprehensive error handling
   - Logging infrastructure
4. **Demo GIF** — Record a short screen capture of the Streamlit app in action.
5. **Results Gallery** — Show 2-3 sample reports for well-known tickers.

### What Recruiters Look For
- **System Design**: Clear modular architecture with documented data flow.
- **Production Readiness**: Error handling, logging, configuration management, graceful degradation.
- **ML Best Practices**: No look-ahead bias, train/test split respecting time order, feature importance analysis, confidence calibration.
- **Financial Domain Knowledge**: Understanding of financial metrics, RAG for structured document analysis, proper disclaimers.

### Enhance for Impact
- Add a `Dockerfile` for easy deployment.
- Add a `Makefile` with common commands.
- Add CI/CD with GitHub Actions (lint → test → build).
- Create a `notebooks/` directory with exploratory analysis.
- Implement hyperparameter optimization (Optuna).

---

## ⚠️ Disclaimer

**This project is for educational and research purposes only.** It does not constitute financial advice, investment advice, or a recommendation to buy or sell any security. Past performance does not guarantee future results. Always conduct your own research and consult with a licensed financial advisor before making investment decisions.

The authors are not responsible for any financial losses incurred through the use of this software.

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
