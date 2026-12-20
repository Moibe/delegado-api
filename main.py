"""
API de delegado: el RAG (bases de conocimiento, documentos, búsqueda).

Arranca con:        uvicorn main:app --reload --port 8008
Docs interactivas:  http://127.0.0.1:8008/docs

Quien la usa es el servidor de delegado (SvelteKit), no el navegador: el panel /admin
llama a sus propios endpoints y esos llaman aquí con el header X-Api-Token.
"""

import hmac
import uuid
from pathlib import Path

import config  # primero: carga el .env antes que los demás módulos

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

import keys_openai
import lectores
import rag
import respuestas
import trabajos

VERSION = '0.4.0'

app = FastAPI(title='delegado-api', version=VERSION)

# El front (delegado) corre en el 2027.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        'http://localhost:2027',
        'http://127.0.0.1:2027',
        'https://delegado.moibe.me',
    ],
    allow_methods=['*'],
    allow_headers=['*'],
)

# Restos de subidas que no alcanzaron a procesarse antes de un reinicio.
for resto in config.TEMPORAL_DIR.iterdir():
    if resto.is_file():
        resto.unlink(missing_ok=True)


@app.exception_handler(rag.ErrorRag)
def _error_rag(_request: Request, e: rag.ErrorRag):
    return JSONResponse(status_code=e.estado, content={'detail': str(e)})


def requiere_token(x_api_token: str | None = Header(default=None)) -> None:
    if not config.API_TOKEN:
        raise HTTPException(503, 'Falta API_TOKEN en el .env de delegado-api.')
    if not x_api_token or not hmac.compare_digest(x_api_token, config.API_TOKEN):
        raise HTTPException(401, 'Token inválido.')


protegido = [Depends(requiere_token)]


@app.get('/health')
def health():
    return {'status': 'ok', 'version': VERSION}


@app.get('/estado', dependencies=protegido, tags=['General'])
def estado():
    """Lo que el panel necesita saber antes de usar el RAG: si hay key de OpenAI (y cuáles,
    nunca su valor), si el OCR puede correr aquí, qué modelos y límites aplican."""
    return {
        'openai': keys_openai.hay_key(),
        'openai_keys': keys_openai.estado(),
        'ocr': lectores.estado_ocr(),
        'modelos_embedding': list(config.MODELOS_EMBEDDING),
        'modelo_embedding_default': config.MODELO_EMBEDDING_DEFAULT,
        'chunk': {'min': config.CHUNK_MIN, 'max': config.CHUNK_MAX, 'default': config.CHUNK_DEFAULT},
        'extensiones': sorted(config.EXTENSIONES),
        'tamano_max_bytes': config.TAMANO_MAX_BYTES,
    }


# ── Bases ────────────────────────────────────────────────────────────────────

class BaseNueva(BaseModel):
    nombre: str
    modelo_embedding: str = config.MODELO_EMBEDDING_DEFAULT
    chunk_size: int = config.CHUNK_DEFAULT


class BaseRenombrar(BaseModel):
    nombre: str


@app.get('/bases', dependencies=protegido, tags=['Bases'])
def listar_bases():
    return rag.listar_bases()


@app.post('/bases', dependencies=protegido, tags=['Bases'], status_code=201)
def crear_base(datos: BaseNueva):
    return rag.crear_base(datos.nombre, datos.modelo_embedding, datos.chunk_size)


@app.get('/bases/{base}', dependencies=protegido, tags=['Bases'])
def obtener_base(base: str):
    return rag.obtener_base(base)


@app.patch('/bases/{base}', dependencies=protegido, tags=['Bases'])
def renombrar_base(base: str, datos: BaseRenombrar):
    return rag.renombrar_base(base, datos.nombre)


class BasePrincipal(BaseModel):
    base: str


@app.put('/principal', dependencies=protegido, tags=['Bases'])
def fijar_principal(datos: BasePrincipal):
    """Elige la base que contesta en la página principal. Sin elegir, contesta la más antigua."""
    return rag.fijar_base_principal(datos.base)


@app.delete('/bases/{base}', dependencies=protegido, tags=['Bases'])
def borrar_base(base: str):
    """Borra la colección. Los originales se quedan en disco y siguen en el historial."""
    rag.borrar_base(base)
    return {'borrada': base}


# ── Documentos ───────────────────────────────────────────────────────────────

class TextoNuevo(BaseModel):
    nombre: str
    contenido: str


@app.get('/bases/{base}/documentos', dependencies=protegido, tags=['Documentos'])
def listar_documentos(base: str):
    return rag.listar_documentos(base)


@app.post('/bases/{base}/documentos', dependencies=protegido, tags=['Documentos'], status_code=202)
async def subir_documento(base: str, archivo: UploadFile = File(...), nombre: str | None = Form(default=None)):
    """Guarda el archivo y lo deja en la cola de ingesta. Contesta de inmediato con el
    trabajo; el avance se consulta en /trabajos/{id}. Si ya hay un documento con ese
    nombre en la base, al terminar lo reemplaza.

    `nombre` (opcional) gana sobre el nombre que trae el archivo: un campo de texto llega
    siempre en UTF-8, el encabezado del archivo no siempre (acentos)."""
    rag.obtener_base(base)  # 404 antes de recibir nada si la base no existe
    nombre = rag.normalizar_nombre_documento(nombre or archivo.filename or '')
    extension = rag.extension_valida(nombre)

    temporal = config.TEMPORAL_DIR / f'{uuid.uuid4().hex}{extension}'
    recibidos = 0
    try:
        with open(temporal, 'wb') as destino:
            while bloque := await archivo.read(1 << 20):
                recibidos += len(bloque)
                if recibidos > config.TAMANO_MAX_BYTES:
                    raise HTTPException(413, f'El archivo pasa de {config.TAMANO_MAX_BYTES // (1024 * 1024)} MB.')
                destino.write(bloque)
    except BaseException:
        temporal.unlink(missing_ok=True)
        raise
    if recibidos == 0:
        temporal.unlink(missing_ok=True)
        raise HTTPException(400, 'El archivo está vacío.')

    return trabajos.encolar(base, nombre, temporal).publico()


@app.post('/bases/{base}/textos', dependencies=protegido, tags=['Documentos'])
def agregar_texto(base: str, datos: TextoNuevo):
    """Un texto suelto (una nota, una pregunta con su respuesta) sin subir archivo. Entra
    como un documento .txt (o .md) más; si ya existe ese nombre, lo reemplaza."""
    rag.obtener_base(base)
    nombre = rag.normalizar_nombre_documento(datos.nombre)
    if Path(nombre).suffix.lower() not in ('.txt', '.md'):
        nombre += '.txt'
    contenido = datos.contenido.strip()
    if not contenido:
        raise HTTPException(400, 'El texto está vacío.')

    temporal = config.TEMPORAL_DIR / f'{uuid.uuid4().hex}{rag.extension_valida(nombre)}'
    temporal.write_text(contenido, encoding='utf-8')
    try:
        hash_ = rag.hash_archivo(temporal)
        existente = rag.documento_con_hash(base, hash_)
        if existente is not None:
            return {'estado': 'duplicado', 'documento': existente,
                    'mensaje': f"Ese mismo texto ya estaba en la base como '{existente}'."}
        resultado = rag.integrar(base, temporal, nombre, hash_, origen='texto')
        return {'estado': 'listo', **resultado}
    finally:
        temporal.unlink(missing_ok=True)


@app.get('/bases/{base}/documentos/{documento}', dependencies=protegido, tags=['Documentos'])
def ver_documento(base: str, documento: str):
    """El original. Funciona también con documentos quitados o de bases borradas."""
    ruta = rag.ruta_documento(base, documento)
    return FileResponse(ruta, content_disposition_type='inline', filename=ruta.name)


@app.delete('/bases/{base}/documentos/{documento}', dependencies=protegido, tags=['Documentos'])
def quitar_documento(base: str, documento: str):
    """Saca sus fragmentos de la base. El original se queda en disco (historial)."""
    return {'quitado': documento, 'fragmentos': rag.quitar_documento(base, documento)}


@app.get('/bases/{base}/trabajos', dependencies=protegido, tags=['Documentos'])
def trabajos_de_base(base: str):
    return [t.publico() for t in trabajos.de_base(rag.validar_id_base(base))]


@app.get('/trabajos/{trabajo}', dependencies=protegido, tags=['Documentos'])
def ver_trabajo(trabajo: str):
    t = trabajos.obtener(trabajo)
    if t is None:
        raise HTTPException(404, 'Ese trabajo ya no existe (¿se reinició el API?). Vuelve a subir el archivo.')
    return t.publico()


# ── Búsqueda e historial ─────────────────────────────────────────────────────

class Busqueda(BaseModel):
    pregunta: str
    k: int = Field(default=4, ge=1, le=20)


@app.post('/bases/{base}/buscar', dependencies=protegido, tags=['Búsqueda'])
def buscar(base: str, datos: Busqueda):
    """Los fragmentos más parecidos a la pregunta: lo que el RAG le pasaría al modelo."""
    return rag.buscar(base, datos.pregunta, datos.k)


class Turno(BaseModel):
    pregunta: str
    respuesta: str


class Pregunta(BaseModel):
    pregunta: str
    # La conversación hasta ahora, la más vieja primero. Solo se usan los últimos turnos.
    historial: list[Turno] = Field(default_factory=list, max_length=50)


@app.post('/preguntar', dependencies=protegido, tags=['Búsqueda'])
def preguntar(datos: Pregunta):
    """La respuesta para la página principal, con la base de la portada y la conversación que
    traiga `historial`. Sale en streaming, una línea JSON por evento: {"tipo": "fuentes"}
    (con `consulta`: con qué se buscó), luego {"tipo": "texto", "texto": "…"}
    por cada pedazo, y al final {"tipo": "fin"} o {"tipo": "error", "mensaje": "…"}.
    Lo que falla antes de empezar a contestar sale como un error HTTP normal."""
    respuesta = respuestas.preparar(datos.pregunta, [t.model_dump() for t in datos.historial])
    return StreamingResponse(
        respuestas.eventos(respuesta),
        media_type='application/x-ndjson',
        headers={'Cache-Control': 'no-store', 'X-Accel-Buffering': 'no'},
    )


@app.get('/historial', dependencies=protegido, tags=['Historial'])
def historial(base: str | None = Query(default=None)):
    return rag.historial(base)


if __name__ == '__main__':
    import uvicorn

    uvicorn.run('main:app', host='127.0.0.1', port=8008, reload=True)
