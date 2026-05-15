# RAG Document Q&A 🧠📄

![Status](https://img.shields.io/badge/status-active-brightgreen)
![Stack](https://img.shields.io/badge/stack-FastAPI%20%2B%20ChromaDB%20%2B%20Gemini-blue)
![Python](https://img.shields.io/badge/python-3.10%2B-informational)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

> Sistema de Recuperación Aumentada (RAG) end-to-end. Sube documentos (PDF/TXT), indexa el contenido en una base de datos vectorial y obtén respuestas precisas basadas *únicamente* en tus documentos utilizando Google Gemini 2.0 Flash.

---

## For the Technical Recruiter

> Este proyecto demuestra conocimientos avanzados en IA aplicada y Backend:
> - **Ingeniería RAG**: Extracción de texto robusta (PDFs), partición inteligente (chunking con overlap), e indexación vectorial (Embeddings).
> - **Vector Database**: Integración con ChromaDB local persistente usando `cosine similarity`.
> - **LLM Integration**: Uso de `google-genai` (modelos `text-embedding-004` y `gemini-2.0-flash`) con System Prompts estrictos para evitar alucinaciones.
> - **Backend (FastAPI)**: Arquitectura limpia, manejo de endpoints asíncronos para subida de archivos pesados, validaciones con Pydantic, e inyección de dependencias.
> - **Frontend Reactivo**: Vanilla JS / HTML5 con un diseño "Chat UI", soporte de Drag & Drop, notificaciones asíncronas y atribución de fuentes (cita los chunks utilizados).

---

## 🚀 Instalación y Uso

Necesitarás una API Key de Google AI Studio (es gratuita).

```bash
# 1. Clonar el repositorio
git clone https://github.com/MaykNLD/rag-document-qa.git
cd rag-document-qa

# 2. Entorno virtual e instalación
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Configurar variables de entorno
cp .env.example .env
# Edita .env y añade tu GEMINI_API_KEY (https://aistudio.google.com)

# 4. Iniciar servidor
uvicorn main:app --reload
```

Abre **http://localhost:8000** en tu navegador.

---

## 🛠️ Cómo funciona internamente

1. **Upload**: El usuario sube un PDF. `pdfplumber` extrae el texto bruto.
2. **Chunking**: `chunker.py` limpia el texto y lo divide en trozos de 800 caracteres con 150 caracteres de solapamiento para no perder contexto (sentence-boundary aware).
3. **Embedding**: `vector_store.py` envía los chunks a Gemini (`text-embedding-004`) para convertirlos en vectores multidimensionales y los guarda en ChromaDB.
4. **Retrieval**: Cuando el usuario hace una pregunta, la pregunta se vectoriza. ChromaDB busca los $N$ vectores matemáticamente más similares (cosine similarity).
5. **Generation**: `qa_engine.py` ensambla un System Prompt estricto ("Eres un asistente... responde SOLO con el contexto...") insertando los chunks recuperados, y Gemini 2.0 Flash genera la respuesta.

---

## 🔌 API REST Endpoints

| Endpoint | Método | Descripción |
|---|---|---|
| `/upload` | POST | Sube un archivo, lo procesa y guarda en ChromaDB |
| `/ask` | POST | Realiza una pregunta. Permite filtrar por `doc_id` |
| `/documents` | GET | Lista todos los documentos indexados |
| `/documents/{id}` | DELETE | Elimina un documento y todos sus vectores asociados |
| `/stats` | GET | Métricas del sistema vectorial |
| `/health` | GET | Comprobación de estado y API Key |

---

*Construido por [Michael Lascano](https://github.com/MaykNLD) · [Portfolio](https://mi-portafolio-beta-one.vercel.app)*
