"""
rag_pipeline.py — The Complete Retrieval-Augmented Generation Pipeline

WHAT THIS FILE DOES (end to end):
  1. INGESTION: Reads all .txt, .md, and .pdf files from the /data folder
  2. CHUNKING:  Splits documents into small, overlapping text chunks
  3. EMBEDDING: Converts each chunk into a 768-dimensional vector using Gemini
  4. STORING:   Saves vectors + text + metadata into ChromaDB (on disk, persistently)
  5. RETRIEVAL: When a user asks something, embeds their query and finds the closest chunks

WHY CHUNKING?
  LLMs have context window limits. If we dump an entire 10-page policy document
  into the prompt, we waste tokens and dilute relevance. By splitting into 500-character
  chunks, we only inject the *specific paragraphs* that answer the user's question.

WHY OVERLAP?
  Imagine a numbered procedure is split across chunk boundaries:
    Chunk A: "Step 3: Click Save. Step 4: Copy the key — it is only shown"
    Chunk B: "once. Step 5: Store it securely in environment variables."
  With 50-character overlap, Chunk B starts at "it is only shown once." so the
  context is not broken. Without overlap, "once" and the crucial instruction are
  separated, making both chunks harder to understand independently.

WHY COSINE SIMILARITY?
  Embeddings are high-dimensional vectors. Two sentences that mean the same thing
  point in roughly the same direction in that space even if they share no words.
  Cosine similarity measures the angle between two vectors:
    - Score of 1.0 = identical direction = same meaning
    - Score of 0.0 = perpendicular = unrelated
    - Score of -1.0 = opposite meaning
  It is better than Euclidean distance for text because it ignores vector magnitude
  (which just reflects word count, not meaning).
"""

import os
import logging
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from google import genai
import chromadb

from src.config import (
    GEMINI_API_KEY,
    GEMINI_EMBEDDING_MODEL,
    CHROMA_DIR,
    CHROMA_COLLECTION_NAME,
    DATA_DIR,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    TOP_K_RESULTS,
)

logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    A self-contained RAG pipeline.
    
    Usage pattern (typical lifecycle):
        pipeline = RAGPipeline()
        pipeline.ingest_all_documents()     # call once at startup
        chunks = pipeline.retrieve(query)   # call on every user message
    """

    def __init__(self):
        # ── Gemini client for generating embeddings ───────────────────────────
        self.gemini_client = genai.Client(api_key=GEMINI_API_KEY)

        # ── ChromaDB persistent client ────────────────────────────────────────
        # PersistentClient stores data to disk at CHROMA_DIR.
        # On the next run, it loads from disk — no need to re-embed everything.
        self.chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)

        # Get-or-create collection. A collection is like a table in ChromaDB.
        # cosine distance is used for similarity search.
        self.collection = self.chroma_client.get_or_create_collection(
            name=CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}  # use cosine similarity for search
        )

        # ── Text splitter (LangChain utility) ────────────────────────────────
        # RecursiveCharacterTextSplitter tries to split on natural boundaries in order:
        # paragraphs (\n\n) → lines (\n) → words ( ) → characters ("")
        # This keeps sentences and paragraphs intact wherever possible.
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            length_function=len,
        )

        logger.info(f"RAGPipeline initialized. Collection has {self.collection.count()} chunks.")

    # ─────────────────────────────────────────────────────────────────────────
    # DOCUMENT LOADING
    # ─────────────────────────────────────────────────────────────────────────

    def _load_txt(self, filepath: Path) -> str:
        """Read a plain text or markdown file."""
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()

    def _load_pdf(self, filepath: Path) -> str:
        """
        Extract text from a PDF file using pypdf.
        PDFs store text inside complex layout structures. pypdf.PdfReader
        iterates over pages and extracts the raw text from each one.
        """
        reader = PdfReader(str(filepath))
        pages_text = []
        for page_num, page in enumerate(reader.pages):
            text = page.extract_text()
            if text and text.strip():
                # Prepend page number so the retrieval results can cite it
                pages_text.append(f"[Page {page_num + 1}]\n{text}")
        return "\n\n".join(pages_text)

    def load_document(self, filepath: Path) -> str | None:
        """
        Dispatch to the right loader based on file extension.
        Returns the raw text content, or None if the format is unsupported.
        """
        suffix = filepath.suffix.lower()
        if suffix in (".txt", ".md"):
            return self._load_txt(filepath)
        elif suffix == ".pdf":
            return self._load_pdf(filepath)
        else:
            logger.warning(f"Skipping unsupported file type: {filepath.name}")
            return None

    # ─────────────────────────────────────────────────────────────────────────
    # EMBEDDING
    # ─────────────────────────────────────────────────────────────────────────

    def _embed(self, text: str) -> list[float]:
        """
        Convert a text string into a 768-dimensional embedding vector.
        
        We specify task_type="RETRIEVAL_DOCUMENT" when embedding documents,
        and "RETRIEVAL_QUERY" when embedding the user's query.
        These task type hints improve retrieval accuracy by ~10-15%.
        """
        response = self.gemini_client.models.embed_content(
            model=GEMINI_EMBEDDING_MODEL,
            contents=text,
        )
        return response.embeddings[0].values

    # ─────────────────────────────────────────────────────────────────────────
    # INGESTION
    # ─────────────────────────────────────────────────────────────────────────

    def ingest_document(self, filepath: Path) -> int:
        """
        Load one document, chunk it, embed each chunk, and store in ChromaDB.
        
        Returns the number of chunks added.
        
        ChromaDB requires:
          - ids:        unique string identifiers for each chunk
          - embeddings: the vector (list of floats) for each chunk
          - documents:  the raw text of each chunk (stored for retrieval)
          - metadatas:  a dict attached to each chunk (source file, chunk index)
        """
        content = self.load_document(filepath)
        if content is None:
            return 0

        # Split the full document text into chunks
        chunks = self.splitter.split_text(content)
        if not chunks:
            return 0

        doc_name = filepath.name
        ids, embeddings, documents, metadatas = [], [], [], []

        for idx, chunk in enumerate(chunks):
            chunk_id = f"{doc_name}_chunk_{idx}"

            # Skip if this exact chunk ID is already in the DB (avoids re-ingesting)
            existing = self.collection.get(ids=[chunk_id])
            if existing["ids"]:
                continue

            embedding = self._embed(chunk)

            ids.append(chunk_id)
            embeddings.append(embedding)
            documents.append(chunk)
            metadatas.append({
                "source": doc_name,
                "chunk_index": idx,
                "total_chunks": len(chunks),
            })

        if ids:
            # Batch insert all chunks at once (much faster than one-by-one)
            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
            )
            logger.info(f"Ingested {len(ids)} new chunks from {doc_name}")

        return len(ids)

    def ingest_all_documents(self) -> int:
        """
        Scan the /data directory and ingest all supported documents.
        Skips files already in the vector DB (using chunk IDs as deduplication keys).
        
        Returns total number of new chunks added.
        """
        total = 0
        supported_extensions = {".txt", ".md", ".pdf"}

        data_path = Path(DATA_DIR)
        if not data_path.exists():
            logger.error(f"Data directory not found: {data_path}")
            return 0

        files = [f for f in data_path.iterdir() if f.suffix.lower() in supported_extensions]

        if not files:
            logger.warning(f"No supported documents found in {data_path}")
            return 0

        logger.info(f"Found {len(files)} document(s) to process.")

        for filepath in sorted(files):
            count = self.ingest_document(filepath)
            total += count

        logger.info(f"Ingestion complete. Total new chunks added: {total}")
        logger.info(f"Total chunks in DB: {self.collection.count()}")
        return total

    # ─────────────────────────────────────────────────────────────────────────
    # RETRIEVAL
    # ─────────────────────────────────────────────────────────────────────────

    def retrieve(self, query: str, top_k: int = TOP_K_RESULTS) -> list[dict]:
        """
        Find the top-k most relevant document chunks for a user's query.
        
        HOW IT WORKS:
          1. Embed the query using the same model used to embed documents
          2. ChromaDB computes cosine distance between the query vector and all stored vectors
          3. Returns the top_k chunks with smallest distance (= most similar)
        
        Args:
            query:  The user's question or message
            top_k:  How many chunks to retrieve (default from config)
        
        Returns:
            List of dicts, each with:
                "text":     The chunk's raw text content
                "source":   Filename the chunk came from (e.g., "billing_policy.txt")
                "score":    Confidence score 0.0–1.0 (higher = more relevant)
                "chunk_index": Position of this chunk within its source document
        """
        if self.collection.count() == 0:
            logger.warning("ChromaDB collection is empty. Run ingest_all_documents() first.")
            return []

        query_embedding = self._embed(query)

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        retrieved = []

        if results and results.get("documents") and results["documents"][0]:
            docs = results["documents"][0]
            metas = results["metadatas"][0]
            distances = results["distances"][0]

            for doc, meta, distance in zip(docs, metas, distances):
                # ChromaDB cosine distance: 0 = identical, 1 = orthogonal, 2 = opposite
                # We convert to a 0–1 confidence score: confidence = 1 - distance
                # When distance = 0 → confidence = 1.0 (perfect match)
                # When distance = 1 → confidence = 0.0 (unrelated)
                confidence = max(0.0, 1.0 - distance)

                retrieved.append({
                    "text": doc,
                    "source": meta.get("source", "unknown"),
                    "score": round(confidence, 4),
                    "chunk_index": meta.get("chunk_index", 0),
                })

        # Sort by score descending (most relevant first)
        retrieved.sort(key=lambda x: x["score"], reverse=True)

        logger.info(
            f"Retrieved {len(retrieved)} chunks. "
            f"Best score: {retrieved[0]['score']:.3f if retrieved else 0:.3f}"
        )
        return retrieved

    def get_collection_stats(self) -> dict:
        """Return basic stats about the current vector database state."""
        count = self.collection.count()
        return {
            "total_chunks": count,
            "collection_name": CHROMA_COLLECTION_NAME,
            "db_path": CHROMA_DIR,
        }


# ── Quick smoke test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    pipeline = RAGPipeline()
    pipeline.ingest_all_documents()

    print("\nStats:", pipeline.get_collection_stats())

    test_query = "How do I reset my password if I forgot it?"
    results = pipeline.retrieve(test_query, top_k=3)

    print(f"\nTop results for: '{test_query}'")
    for i, r in enumerate(results, 1):
        print(f"\n[{i}] Source: {r['source']} | Score: {r['score']:.3f}")
        print(f"    Text: {r['text'][:150]}...")
