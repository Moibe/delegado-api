# delegado-api

API (FastAPI) del front `delegado` (puerto 2027): el RAG. Guarda bases de conocimiento
(una colección de Chroma por base), lee PDF —con OCR para páginas escaneadas—, Word, txt
y md, los parte en fragmentos, calcula embeddings con OpenAI y busca por similitud.

```bash
python -m venv .venv
.venv/Scripts/activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8008
```

En desarrollo no hace falta levantarla a mano: `npm run dev` en `delegado` la arranca.

## Configuración (.env)

| Variable | Para qué |
| --- | --- |
| `API_TOKEN` | Obligatoria. El mismo valor va en el `.env` de `delegado`; sin ella todo menos `/health` responde 503. |
| `OPENAI_API_KEY` | Embeddings. Sin ella se pueden ver bases y documentos, pero no integrar ni buscar. |
| `DATOS_DIR` | Opcional; por default `./datos` (Chroma, originales y temporales). |
| `TESSERACT_CMD`, `POPPLER_PATH`, `OCR_IDIOMAS` | Opcionales, por si tesseract o poppler no están en el PATH (default `spa+eng`). |

OCR: hace falta `tesseract` con el idioma `spa` y `pdftoppm` (poppler). En el droplet el
deploy los instala con apt si faltan.

## Endpoints

Todos menos `/health` piden el header `X-Api-Token`. El navegador nunca llama al API
directo: lo hace el servidor de SvelteKit desde `/admin`.

- `GET /health` → `{status, version}`
- `GET /estado` → si hay OpenAI y OCR, modelos, límites de fragmento, extensiones y tamaño máximo
- `GET /bases` · `POST /bases {nombre, modelo_embedding, chunk_size}`
- `GET /bases/{base}` · `PATCH /bases/{base} {nombre}` · `DELETE /bases/{base}`
- `GET /bases/{base}/documentos`
- `POST /bases/{base}/documentos` (multipart `archivo` + `nombre` opcional) → 202 con el trabajo; la ingesta corre en segundo plano
- `GET /trabajos/{id}` · `GET /bases/{base}/trabajos` → avance de la ingesta
- `POST /bases/{base}/textos {nombre, contenido}` → integra un texto pegado (síncrono)
- `GET /bases/{base}/documentos/{documento}` → el original · `DELETE` → lo quita de la base (el original se queda)
- `POST /bases/{base}/buscar {pregunta, k}` → fragmentos más parecidos, con documento, página y similitud
- `GET /historial?base=` → todos los originales guardados, activos o no
- Docs: http://127.0.0.1:8008/docs
