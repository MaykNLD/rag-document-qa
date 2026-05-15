"""
chunker.py — Divide documentos en fragmentos (chunks) para el vector store.

Estrategia:
- Chunk size: 800 caracteres
- Overlap: 150 caracteres (para no perder contexto en los bordes)
- Cleaning: elimina líneas vacías repetidas y espacios excesivos
"""
import re
import logging
import pdfplumber

logger = logging.getLogger("rag")

CHUNK_SIZE    = 800
CHUNK_OVERLAP = 150


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extrae todo el texto de un PDF en memoria."""
    import io
    text_pages = []
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for i, page in enumerate(pdf.pages):
            raw = page.extract_text()
            if raw:
                text_pages.append(raw)
            else:
                logger.warning(f"Página {i+1} sin texto extraíble (posiblemente imagen)")
    return "\n\n".join(text_pages)


def extract_text_from_txt(file_bytes: bytes) -> str:
    """Decodifica un archivo .txt con fallback de encoding."""
    for enc in ("utf-8", "latin-1", "cp1252"):
        try:
            return file_bytes.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
    return file_bytes.decode("utf-8", errors="replace")


def clean_text(text: str) -> str:
    """Normaliza el texto eliminando basura visual."""
    text = re.sub(r"\n{3,}", "\n\n", text)        # Múltiples líneas vacías → 2
    text = re.sub(r"[ \t]{2,}", " ", text)          # Espacios múltiples → 1
    text = re.sub(r" \n", "\n", text)               # Espacios antes de salto
    return text.strip()


def split_into_chunks(text: str, doc_id: str) -> list[dict]:
    """
    Divide el texto en chunks con overlap.
    Retorna lista de dicts con 'text', 'doc_id', 'chunk_index'.
    """
    text = clean_text(text)
    chunks = []
    start  = 0
    index  = 0

    while start < len(text):
        end  = start + CHUNK_SIZE
        chunk_text = text[start:end]

        # Intentar cortar en límite de oración/párrafo
        if end < len(text):
            cut = max(
                chunk_text.rfind(". "),
                chunk_text.rfind("\n"),
                chunk_text.rfind("? "),
                chunk_text.rfind("! "),
            )
            if cut > CHUNK_SIZE // 2:  # Solo si el corte es en la mitad o más
                end   = start + cut + 1
                chunk_text = text[start:end]

        chunk_text = chunk_text.strip()
        if chunk_text:
            chunks.append({
                "text":        chunk_text,
                "doc_id":      doc_id,
                "chunk_index": index,
            })
            index += 1

        start = end - CHUNK_OVERLAP

    logger.info(f"[{doc_id}] Dividido en {len(chunks)} chunks (avg {len(text)//max(len(chunks),1)} chars/chunk)")
    return chunks
