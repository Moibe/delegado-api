"""
API de delegado.

Arranca con:        uvicorn main:app --reload --port 8008
Docs interactivas:  http://127.0.0.1:8008/docs
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="delegado-api")

# El front (delegado) corre en el 2027.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:2027",
        "http://127.0.0.1:2027",
        "https://delegado.moibe.me",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8008, reload=True)
