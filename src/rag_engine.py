from typing import List, Dict, Any, Optional
import logging

import pdfplumber
import chromadb
from chromadb.config import Settings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

from src.config import (
    CHROMA_DB_DIR,
    CHROMA_COLLECTION_NAME,
    CHROMA_N_RESULTS,
    OPENAI_API_KEY,
    EMBEDDING_MODEL,
    EMBEDDING_PROVIDER,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)

logger = logging.getLogger(__name__)


class EmbeddingFactory:
    @staticmethod
    def create():
        if EMBEDDING_PROVIDER == "openai" and OPENAI_API_KEY:
            from langchain_openai import OpenAIEmbeddings

            return OpenAIEmbeddings(
                model=EMBEDDING_MODEL,
                openai_api_key=OPENAI_API_KEY,
            )
        from sentence_transformers import SentenceTransformer

        class LocalEmbeddings:
            def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
                self.model = SentenceTransformer(model_name)

            def embed_documents(self, texts: List[str]) -> List[List[float]]:
                return self.model.encode(texts, show_progress_bar=False).tolist()

            def embed_query(self, text: str) -> List[float]:
                return self.model.encode(text, show_progress_bar=False).tolist()

        logger.info("Using local SentenceTransformer embeddings (all-MiniLM-L6-v2)")
        return LocalEmbeddings()


class FinancialRAGEngine:
    def __init__(self):
        self.embedding_fn = EmbeddingFactory.create()
        self.chroma_client = chromadb.PersistentClient(
            path=str(CHROMA_DB_DIR),
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection: Optional[chromadb.Collection] = None
        self.documents: List[str] = []
        self.bm25: Optional[BM25Okapi] = None

    def _extract_text_from_pdf(self, pdf_path: str) -> str:
        text_pages = []
        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages, 1):
                page_text = page.extract_text() or ""
                text_pages.append(f"--- Page {page_num} ---\n{page_text}")
        return "\n\n".join(text_pages)

    def _chunk_text(self, text: str) -> List[str]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n--- Page", "\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )
        return splitter.split_text(text)

    def _tokenize(self, text: str) -> List[str]:
        return text.lower().split()

    def _build_bm25_index(self, chunks: List[str]):
        tokenized_corpus = [self._tokenize(chunk) for chunk in chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def ingest_pdf(self, pdf_path: str) -> int:
        logger.info("Extracting text from PDF: %s", pdf_path)
        text = self._extract_text_from_pdf(pdf_path)

        logger.info("Chunking text...")
        chunks = self._chunk_text(text)
        self.documents = chunks
        logger.info("Created %d chunks", len(chunks))

        existing_collections = self.chroma_client.list_collections()
        collection_names = [c.name for c in existing_collections]
        if CHROMA_COLLECTION_NAME in collection_names:
            logger.info("Resetting existing collection: %s", CHROMA_COLLECTION_NAME)
            self.chroma_client.delete_collection(CHROMA_COLLECTION_NAME)

        self.collection = self.chroma_client.create_collection(
            name=CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

        logger.info("Generating embeddings and populating vector store...")
        batch_size = 32
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            batch_ids = [f"chunk_{j}" for j in range(i, min(i + batch_size, len(chunks)))]
            batch_embeddings = self.embedding_fn.embed_documents(batch)
            self.collection.add(
                embeddings=batch_embeddings,
                documents=batch,
                ids=batch_ids,
            )

        self._build_bm25_index(chunks)
        return len(chunks)

    def vector_search(self, query: str, top_k: int = CHROMA_N_RESULTS) -> List[str]:
        if self.collection is None:
            raise RuntimeError("No document ingested. Call ingest_pdf() first.")

        query_embedding = self.embedding_fn.embed_query(query)
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
        )
        return results["documents"][0] if results.get("documents") else []

    def bm25_search(self, query: str, top_k: int = CHROMA_N_RESULTS) -> List[str]:
        if self.bm25 is None:
            raise RuntimeError("No BM25 index. Call ingest_pdf() first.")

        tokenized_query = self._tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)
        top_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[:top_k]
        return [self.documents[i] for i in top_indices]

    def hybrid_retrieve(
        self, query: str, top_k: int = CHROMA_N_RESULTS
    ) -> List[str]:
        vector_docs = self.vector_search(query, top_k=top_k * 2)
        bm25_docs = self.bm25_search(query, top_k=top_k * 2)

        seen = set()
        merged = []
        for doc in vector_docs + bm25_docs:
            if doc not in seen:
                seen.add(doc)
                merged.append(doc)
        return merged[:top_k]

    def query_financial_insights(self, ticker: str) -> Dict[str, Any]:
        query_aspects = {
            "financial_metrics": (
                f"What are the key financial metrics, revenue, and earnings trends for {ticker}? "
                "Include growth rates and margins."
            ),
            "risks": (
                f"What are the main business risks, challenges, and uncertainties facing {ticker}?"
            ),
            "strategic_outlook": (
                f"What is the strategic outlook, growth guidance, and forward-looking statements for {ticker}?"
            ),
            "profitability": (
                f"What are {ticker}'s profit margins, debt levels, cash flow, and capital allocation priorities?"
            ),
            "competitive_position": (
                f"What competitive advantages, market position, and economic moats does {ticker} have?"
            ),
        }

        insights = {}
        for key, query in query_aspects.items():
            results = self.hybrid_retrieve(query)
            insights[key] = "\n\n".join(results) if results else "No relevant information found."

        return insights
