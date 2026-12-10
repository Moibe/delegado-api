# delegado-api

API (FastAPI) del front `delegado` (puerto 2027).

```bash
python -m venv .venv
.venv/Scripts/activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8008
```

- `GET /health` → `{"status": "ok"}`
- Docs: http://127.0.0.1:8008/docs
