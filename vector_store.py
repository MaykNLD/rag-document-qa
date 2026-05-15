"""
vector_store.py — Gestiona ChromaDB para almacenar y recuperar embeddings.

Usa la colección 'documents' de ChromaDB (en disco, persistente).
Los embeddings los genera Gemini Embedding-001 (gratuito).
"""
import logging
import chromadb
from chromadb.utils import embedding_functions
from google import genai
from google.genai import types as genai_types
import os

logger = logging.getLogger("rag")

COLLECTION_NAME = "documents"
EMBED_MODEL     = "models/text-embedding-004"
CHROMA_PATH     = "./chroma_db"


class VectorStore:
    def __init__(self):
        self._client     = None
        self._collection = None
        self._genai      = None

    def _init(self):
        """Inicialización lazy — se ejecuta en el primer uso."""
        if self._client:
            return
        api_key = os.getenv("GEMINI_API_KEY", "")
        self._genai = genai.Client(api_key=api_key)

        self._client = chromadb.PersistentClient(path=CHROMA_PATH)
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(f"ChromaDB listo. Documentos en colección: {self._collection.count()}")

    def _embed(self, texts: list[str]) -> list[list[float]]:
        """Genera embeddings vía Gemini text-embedding-004."""
        result = self._genai.models.embed_content(
            model=EMBED_MODEL,
            contents=texts,
        )
        return [e.values for e in result.embeddings]

    def add_chunks(self, chunks: list[dict]) -> int:
        """
        Inserta chunks en ChromaDB. Ignora duplicados (same id).
        Retorna cuántos chunks se añadieron.
        """
        self._init()
        if not chunks:
            return 0

        ids        = [f"{c['doc_id']}_chunk_{c['chunk_index']}" for c in chunks]
        texts      = [c["text"] for c in chunks]
        metadatas  = [{"doc_id": c["doc_id"], "chunk_index": c["chunk_index"]} for c in chunks]

        # Eliminar IDs ya existentes para evitar errores de duplicado
        existing = self._collection.get(ids=ids)["ids"]
        if existing:
            new_mask   = [i for i, id_ in enumerate(ids) if id_ not in existing]
            ids        = [ids[i]       for i in new_mask]
            texts      = [texts[i]     for i in new_mask]
            metadatas  = [metadatas[i] for i in new_mask]

        if not ids:
            logger.info("Todos los chunks ya existían en el vector store.")
            return 0

        # Generar embeddings en lotes de 50 (límite API)
        all_embeddings = []
        batch_size = 50
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            all_embeddings.extend(self._embed(batch))

        self._collection.add(
            ids=ids,
            documents=texts,
            metadatas=metadatas,
            embeddings=all_embeddings,
        )
        logger.info(f"Añadidos {len(ids)} chunks al vector store.")
        return len(ids)

    def query(self, question: str, n_results: int = 5, doc_id: str | None = None) -> list[dict]:
        """
        Busca los chunks más relevantes para la pregunta.
        Opcionalmente filtra por doc_id para buscar solo en un documento.
        """
        self._init()
        if self._collection.count() == 0:
            return []

        where = {"doc_id": doc_id} if doc_id else None

        q_embedding = self._embed([question])[0]
        results = self._collection.query(
            query_embeddings=[q_embedding],
            n_results=min(n_results, self._collection.count()),
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        chunks = []
        for text, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            chunks.append({
                "text":        text,
                "doc_id":      meta["doc_id"],
                "chunk_index": meta["chunk_index"],
                "relevance":   round(1 - dist, 4),  # cosine → similarity
            })
        return chunks

    def delete_document(self, doc_id: str) -> int:
        """Elimina todos los chunks de un documento del vector store."""
        self._init()
        existing = self._collection.get(where={"doc_id": doc_id})
        ids = existing["ids"]
        if ids:
            self._collection.delete(ids=ids)
        logger.info(f"Eliminados {len(ids)} chunks de '{doc_id}'")
        return len(ids)

    def list_documents(self) -> list[str]:
        """Retorna los doc_ids únicos almacenados."""
        self._init()
        if self._collection.count() == 0:
            return []
        all_meta = self._collection.get(include=["metadatas"])["metadatas"]
        return sorted(set(m["doc_id"] for m in all_meta))

    def stats(self) -> dict:
        self._init()
        return {"total_chunks": self._collection.count()}


# Singleton
vector_store = VectorStore()
