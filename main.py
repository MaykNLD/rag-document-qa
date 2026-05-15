"""
main.py — FastAPI app para el sistema RAG de Q&A sobre documentos.

Endpoints:
  POST /upload          — Sube PDF o TXT, extrae texto, crea chunks, indexa en ChromaDB
  POST /ask             — Pregunta sobre documentos cargados
  GET  /documents       — Lista documentos indexados
  DELETE /documents/{id} — Elimina un documento del vector store
  GET  /stats           — Estadísticas del sistema
  GET  /health          — Health check
  GET  /                — Dashboard UI (HTML)
"""
import logging
import os
import uuid
from pathlib import Path
from typing import Annotated

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi import Request
from pydantic import BaseModel

from chunker import extract_text_from_pdf, extract_text_from_txt, split_into_chunks
from vector_store import vector_store
from qa_engine import qa_engine

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s — %(message)s")
logger = logging.getLogger("rag")

# ── App Setup ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="RAG Document Q&A",
    description="Sube documentos (PDF/TXT) y hazles preguntas con Gemini 2.0 Flash.",
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
)

BASE_DIR  = Path(__file__).parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

# Directorio static (si existe)
static_dir = BASE_DIR / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# ── In-memory document registry ──────────────────────────────────────────────
# {doc_id: {"filename": str, "size_bytes": int, "num_chunks": int, "uploaded_at": str}}
document_registry: dict[str, dict] = {}


# ── Schemas ──────────────────────────────────────────────────────────────────
class AskRequest(BaseModel):
    question: str
    doc_id: str | None = None   # None = busca en todos los documentos
    n_results: int = 5


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[str]
    chunks_used: int


# ── Routes ───────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def dashboard(request: Request):
    """Dashboard UI principal."""
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/health")
def health():
    """Health check para monitoreo."""
    has_key = bool(os.getenv("GEMINI_API_KEY"))
    stats   = vector_store.stats()
    return {
        "status":     "ok",
        "gemini_key": "configured" if has_key else "missing",
        **stats,
    }


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Sube un PDF o TXT.
    - Extrae texto
    - Divide en chunks con overlap
    - Genera embeddings con Gemini text-embedding-004
    - Indexa en ChromaDB
    """
    allowed_types = {
        "application/pdf":  "pdf",
        "text/plain":       "txt",
        "application/octet-stream": None,  # fallback por extensión
    }

    # Validar extensión
    ext = Path(file.filename or "").suffix.lower()
    if ext not in (".pdf", ".txt"):
        raise HTTPException(400, f"Formato no soportado: '{ext}'. Solo PDF y TXT.")

    file_bytes = await file.read()
    if len(file_bytes) > 20 * 1024 * 1024:  # 20 MB límite
        raise HTTPException(400, "Archivo demasiado grande. Máximo 20 MB.")
    if len(file_bytes) == 0:
        raise HTTPException(400, "El archivo está vacío.")

    # Extraer texto
    logger.info(f"Procesando '{file.filename}' ({len(file_bytes):,} bytes)")
    try:
        if ext == ".pdf":
            text = extract_text_from_pdf(file_bytes)
        else:
            text = extract_text_from_txt(file_bytes)
    except Exception as e:
        logger.error(f"Error extrayendo texto: {e}", exc_info=True)
        raise HTTPException(422, f"No se pudo extraer texto del archivo: {str(e)}")

    if not text.strip():
        raise HTTPException(422, "No se encontró texto en el archivo. ¿Es un PDF de imagen escaneada?")

    # Generar doc_id único y crear chunks
    doc_id = str(uuid.uuid4())[:8] + "_" + Path(file.filename or "doc").stem[:20]
    doc_id = doc_id.replace(" ", "_")
    chunks = split_into_chunks(text, doc_id)

    if not chunks:
        raise HTTPException(422, "No se generaron chunks. El documento puede ser demasiado corto.")

    # Indexar en vector store
    try:
        added = vector_store.add_chunks(chunks)
    except Exception as e:
        logger.error(f"Error indexando en ChromaDB/Gemini: {e}", exc_info=True)
        raise HTTPException(500, f"Error al indexar documento: {str(e)}")

    # Registrar en memoria
    from datetime import datetime
    document_registry[doc_id] = {
        "filename":    file.filename,
        "size_bytes":  len(file_bytes),
        "num_chunks":  len(chunks),
        "chars":       len(text),
        "uploaded_at": datetime.now().isoformat(timespec="seconds"),
    }

    return {
        "doc_id":     doc_id,
        "filename":   file.filename,
        "num_chunks": len(chunks),
        "chars":      len(text),
        "indexed":    added,
        "message":    f"✅ '{file.filename}' indexado correctamente en {len(chunks)} chunks.",
    }


@app.post("/ask", response_model=AskResponse)
def ask_question(body: AskRequest):
    """
    Responde una pregunta sobre los documentos cargados usando RAG + Gemini.
    """
    if not body.question.strip():
        raise HTTPException(400, "La pregunta no puede estar vacía.")

    # Recuperar chunks relevantes
    try:
        chunks = vector_store.query(
            question=body.question,
            n_results=body.n_results,
            doc_id=body.doc_id,
        )
    except Exception as e:
        logger.error(f"Error en vector_store.query: {e}", exc_info=True)
        raise HTTPException(500, f"Error al buscar en el vector store: {str(e)}")

    # Generar respuesta
    try:
        result = qa_engine.answer(question=body.question, chunks=chunks)
    except Exception as e:
        logger.error(f"Error en qa_engine.answer: {e}", exc_info=True)
        raise HTTPException(500, f"Error al generar respuesta: {str(e)}")

    return AskResponse(
        question=body.question,
        answer=result["answer"],
        sources=result["sources"],
        chunks_used=result["chunks_used"],
    )


@app.get("/documents")
def list_documents():
    """Lista todos los documentos indexados."""
    docs_in_store = vector_store.list_documents()
    result = []
    for doc_id in docs_in_store:
        info = document_registry.get(doc_id, {})
        result.append({
            "doc_id":      doc_id,
            "filename":    info.get("filename", doc_id),
            "num_chunks":  info.get("num_chunks", "—"),
            "size_bytes":  info.get("size_bytes", "—"),
            "uploaded_at": info.get("uploaded_at", "—"),
        })
    return {"documents": result, "total": len(result)}


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str):
    """Elimina un documento y todos sus chunks del vector store."""
    deleted = vector_store.delete_document(doc_id)
    document_registry.pop(doc_id, None)
    if deleted == 0:
        raise HTTPException(404, f"Documento '{doc_id}' no encontrado.")
    return {"message": f"✅ '{doc_id}' eliminado. {deleted} chunks borrados."}


@app.get("/stats")
def stats():
    """Estadísticas del sistema."""
    vs_stats = vector_store.stats()
    return {
        **vs_stats,
        "documents_uploaded": len(document_registry),
        "gemini_model": "gemini-2.0-flash",
        "embed_model":  "text-embedding-004",
    }
