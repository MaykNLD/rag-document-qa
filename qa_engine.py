"""
qa_engine.py — Construye el prompt RAG y llama a Gemini 2.0 Flash.

Flujo:
1. Recuperar chunks relevantes del vector store.
2. Construir contexto concatenado.
3. Enviar a Gemini con instrucción de responder SOLO con el contexto.
4. Retornar respuesta + fuentes usadas.
"""
import logging
import os
from google import genai

logger = logging.getLogger("rag")

CHAT_MODEL = "gemini-2.0-flash"

SYSTEM_PROMPT = """Eres un asistente de análisis de documentos altamente preciso.
Tu tarea es responder preguntas EXCLUSIVAMENTE basándote en el contexto proporcionado a continuación.

REGLAS:
- Si la respuesta no está en el contexto, responde exactamente: "No encuentro esa información en los documentos cargados."
- NO uses conocimiento externo ni inventes información.
- Sé conciso pero completo. Usa viñetas si la respuesta tiene múltiples puntos.
- Si el contexto es en español, responde en español. Adapta el idioma al del documento.
- Cita secciones relevantes cuando sea útil.
"""


class QAEngine:
    def __init__(self):
        self._client = None

    def _get_client(self):
        if not self._client:
            api_key = os.getenv("GEMINI_API_KEY", "")
            if not api_key:
                raise ValueError("GEMINI_API_KEY no configurada.")
            self._client = genai.Client(api_key=api_key)
        return self._client

    def answer(self, question: str, chunks: list[dict]) -> dict:
        """
        Genera una respuesta con RAG.

        Args:
            question: Pregunta del usuario.
            chunks:   Lista de chunks recuperados del vector store.

        Returns:
            dict con 'answer', 'sources', 'chunks_used'
        """
        if not chunks:
            return {
                "answer":       "No hay documentos cargados. Sube un PDF o TXT primero.",
                "sources":      [],
                "chunks_used":  0,
            }

        # Construir contexto
        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            context_parts.append(
                f"[Fragmento {i} — {chunk['doc_id']} — relevancia {chunk['relevance']}]\n{chunk['text']}"
            )
        context = "\n\n---\n\n".join(context_parts)

        # Prompt final
        user_message = f"""CONTEXTO DEL DOCUMENTO:
{context}

---

PREGUNTA DEL USUARIO:
{question}

Responde basándote únicamente en el contexto anterior."""

        try:
            client = self._get_client()
            response = client.models.generate_content(
                model=CHAT_MODEL,
                contents=user_message,
                config={
                    "system_instruction": SYSTEM_PROMPT,
                    "temperature":        0.1,  # Bajo para respuestas factuales precisas
                    "max_output_tokens":  2048,
                },
            )
            answer_text = response.text.strip()
            logger.info(f"Respuesta generada — {len(answer_text)} chars, {len(chunks)} chunks usados")

        except Exception as e:
            logger.error(f"Error llamando a Gemini: {e}", exc_info=True)
            answer_text = f"Error al generar respuesta: {str(e)}"

        return {
            "answer":      answer_text,
            "sources":     list({c["doc_id"] for c in chunks}),
            "chunks_used": len(chunks),
        }


# Singleton
qa_engine = QAEngine()
