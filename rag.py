"""El RAG: bases de conocimiento, sus documentos, la ingesta y la búsqueda.

Cada base es una colección de Chroma. Su metadata guarda el nombre visible, el modelo de
embedding y el tamaño de fragmento (las dos últimas se fijan al crearla). Cada fragmento
lleva en su metadata el documento del que salió, el hash del archivo, la página y si
vino de OCR. El original de cada documento se guarda en DOCUMENTOS_DIR/<base>/<archivo>,
para verlo después y para el historial; al quitarlo de la base el archivo se queda ahí.
"""

import bisect
import hashlib
import re
import shutil
import threading
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import chromadb
from chromadb.config import Settings

import config
import keys_openai
import lectores


class ErrorRag(Exception):
    """Error que se le puede mostrar a quien usa el panel. `estado` es el HTTP sugerido."""

    def __init__(self, mensaje: str, estado: int = 400):
        super().__init__(mensaje)
        self.estado = estado


_cliente: Optional[chromadb.ClientAPI] = None
_cliente_lock = threading.Lock()


def _chroma() -> chromadb.ClientAPI:
    global _cliente
    with _cliente_lock:
        if _cliente is None:
            _cliente = chromadb.PersistentClient(
                path=str(config.CHROMA_DIR),
                settings=Settings(anonymized_telemetry=False),
            )
        return _cliente


def _ahora() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


# ── Nombres ──────────────────────────────────────────────────────────────────

_ID_BASE = re.compile(r'^base-(\d+)$')


def validar_id_base(base: str) -> str:
    if not _ID_BASE.match(base or ''):
        raise ErrorRag(f"Identificador de base inválido: '{base}'.", 404)
    return base


def normalizar_nombre_documento(nombre: str) -> str:
    """El nombre del archivo es la identidad del documento dentro de su base (y el nombre
    del original en disco), así que no puede traer rutas ni caracteres raros."""
    nombre = unicodedata.normalize('NFC', (nombre or '').strip())
    if not nombre:
        raise ErrorRag('El documento necesita un nombre.')
    if len(nombre) > 180:
        raise ErrorRag('El nombre del documento no puede pasar de 180 caracteres.')
    if '/' in nombre or '\\' in nombre or nombre in ('.', '..') or nombre.startswith('.'):
        raise ErrorRag(f"Nombre de documento inválido: '{nombre}'.")
    if any(unicodedata.category(c) == 'Cc' for c in nombre):
        raise ErrorRag('El nombre del documento tiene caracteres de control.')
    return nombre


def extension_valida(nombre: str) -> str:
    extension = Path(nombre).suffix.lower()
    if extension not in config.EXTENSIONES:
        aceptadas = ', '.join(sorted(config.EXTENSIONES))
        raise ErrorRag(f"Formato no soportado: '{extension or 'sin extensión'}'. Se aceptan: {aceptadas}.")
    return extension


def _ruta_original(base: str, documento: str) -> Path:
    carpeta = (config.DOCUMENTOS_DIR / base).resolve()
    ruta = (carpeta / documento).resolve()
    if ruta.parent != carpeta:  # defensa extra contra rutas que escapen de la carpeta
        raise ErrorRag('Ruta de documento inválida.')
    return ruta


# ── Embeddings ───────────────────────────────────────────────────────────────

def embeber(textos: list[str], modelo: str, avance: Optional[Callable[[int, int], None]] = None) -> list[list[float]]:
    """Pide los vectores en lotes: OpenAI acepta hasta 2048 textos y ~300 mil tokens por
    llamada; con 96 textos y ~400 mil caracteres por lote se queda lejos de ambos. Cada
    lote usa la key principal y, si OpenAI la rechaza, la de respaldo (keys_openai)."""
    from openai import OpenAIError

    if not keys_openai.hay_key():
        raise ErrorRag('Falta OPENAI_API_KEY en el .env de delegado-api.', 503)
    vectores: list[list[float]] = []
    lote: list[str] = []
    caracteres = 0

    def enviar():
        try:
            respuesta = keys_openai.ejecutar(modelo, lambda cliente: cliente.embeddings.create(model=modelo, input=lote))
        except (OpenAIError, keys_openai.TodasFallaron) as e:
            raise ErrorRag(f'OpenAI no pudo calcular los embeddings: {e}', 502) from e
        vectores.extend(d.embedding for d in respuesta.data)
        if avance:
            avance(len(vectores), len(textos))

    for texto in textos:
        if lote and (len(lote) >= 96 or caracteres + len(texto) > 400_000):
            enviar()
            lote, caracteres = [], 0
        lote.append(texto)
        caracteres += len(texto)
    if lote:
        enviar()
    return vectores


# ── Bases ────────────────────────────────────────────────────────────────────

def _coleccion(base: str):
    validar_id_base(base)
    try:
        return _chroma().get_collection(name=base)
    except Exception as e:  # chromadb cambia la clase del error entre versiones
        raise ErrorRag(f"La base '{base}' no existe.", 404) from e


def _resumen_base(coleccion) -> dict:
    meta = coleccion.metadata or {}
    metadatas = coleccion.get(include=['metadatas'])['metadatas'] or []
    documentos = {m.get('documento') for m in metadatas if m.get('documento')}
    return {
        'id': coleccion.name,
        'nombre': meta.get('nombre') or coleccion.name,
        'modelo_embedding': meta.get('modelo_embedding'),
        'chunk_size': meta.get('chunk_size'),
        'creada': meta.get('creada'),
        'documentos': len(documentos),
        'fragmentos': len(metadatas),
    }


def _ids_bases() -> list[str]:
    ids = [c.name for c in _chroma().list_collections() if _ID_BASE.match(c.name)]
    return sorted(ids, key=lambda b: int(b.split('-')[1]))


def listar_bases() -> list[dict]:
    principal = base_principal()
    bases = []
    for base in _ids_bases():
        resumen = _resumen_base(_chroma().get_collection(name=base))
        bases.append({**resumen, 'principal': base == principal})
    return bases


def obtener_base(base: str) -> dict:
    return {**_resumen_base(_coleccion(base)), 'principal': base == base_principal()}


def nombres_documentos(base: str) -> list[str]:
    """Los nombres de los documentos activos de la base, en orden alfabético."""
    metadatas = _coleccion(base).get(include=['metadatas'])['metadatas'] or []
    return sorted({m['documento'] for m in metadatas if m.get('documento')})


# ── Base de la página principal ──────────────────────────────────────────────

_ajustes_lock = threading.Lock()


def _leer_ajustes() -> dict:
    import json

    try:
        return json.loads(config.AJUSTES.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def base_principal() -> Optional[str]:
    """La base que contesta en la página principal: la elegida en /admin o, si no se ha
    elegido ninguna (o la elegida se borró), la más antigua que exista."""
    ids = _ids_bases()
    elegida = _leer_ajustes().get('base_principal')
    if elegida in ids:
        return elegida
    return ids[0] if ids else None


def fijar_base_principal(base: str) -> dict:
    import json

    _coleccion(base)  # 404 claro si no existe
    with _ajustes_lock:
        ajustes = {**_leer_ajustes(), 'base_principal': base}
        temporal = config.AJUSTES.with_suffix('.tmp')
        temporal.write_text(json.dumps(ajustes, ensure_ascii=False, indent=2), encoding='utf-8')
        temporal.replace(config.AJUSTES)  # atómico: nunca queda un ajustes.json a medias
    return obtener_base(base)


def _siguiente_id() -> str:
    """base-N con N mayor a todo lo usado, contando también las carpetas de originales:
    un id de una base borrada no se reusa, así su historial no se mezcla con la nueva."""
    usados = [0]
    for coleccion in _chroma().list_collections():
        if m := _ID_BASE.match(coleccion.name):
            usados.append(int(m.group(1)))
    for carpeta in config.DOCUMENTOS_DIR.iterdir():
        if carpeta.is_dir() and (m := _ID_BASE.match(carpeta.name)):
            usados.append(int(m.group(1)))
    return f'base-{max(usados) + 1}'


def _validar_nombre_base(nombre: str) -> str:
    nombre = (nombre or '').strip()
    if not nombre:
        raise ErrorRag('La base necesita un nombre.')
    if len(nombre) > 120:
        raise ErrorRag('El nombre no puede pasar de 120 caracteres.')
    return nombre


def crear_base(nombre: str, modelo_embedding: str, chunk_size: int) -> dict:
    nombre = _validar_nombre_base(nombre)
    if modelo_embedding not in config.MODELOS_EMBEDDING:
        raise ErrorRag(f"Modelo de embedding no soportado: '{modelo_embedding}'.")
    if not config.CHUNK_MIN <= chunk_size <= config.CHUNK_MAX:
        raise ErrorRag(
            f'El tamaño de fragmento debe estar entre {config.CHUNK_MIN} y {config.CHUNK_MAX} caracteres.'
        )
    # Calcular el id y crear la colección van juntos: dos altas a la vez sacarían el mismo id.
    with _crear_lock:
        base = _siguiente_id()
        coleccion = _chroma().create_collection(
            name=base,
            metadata={
                'nombre': nombre,
                'modelo_embedding': modelo_embedding,
                'chunk_size': chunk_size,
                'creada': _ahora(),
            },
        )
        _guardar_nombre_en_disco(base, nombre)
    return {**_resumen_base(coleccion), 'principal': base == base_principal()}


def renombrar_base(base: str, nombre: str) -> dict:
    coleccion = _coleccion(base)
    meta = dict(coleccion.metadata or {})
    meta['nombre'] = _validar_nombre_base(nombre)
    coleccion.modify(metadata=meta)
    _guardar_nombre_en_disco(base, meta['nombre'])
    return obtener_base(base)


_crear_lock = threading.Lock()
_ARCHIVO_NOMBRE = '.base.json'  # ningún documento empieza con punto, así que no choca


def _guardar_nombre_en_disco(base: str, nombre: str) -> None:
    """Copia del nombre junto a los originales: si la base se borra, el historial sigue
    sabiendo cómo se llamaba. También aparta el id (ver _siguiente_id)."""
    import json

    carpeta = config.DOCUMENTOS_DIR / base
    carpeta.mkdir(parents=True, exist_ok=True)
    (carpeta / _ARCHIVO_NOMBRE).write_text(json.dumps({'nombre': nombre}, ensure_ascii=False), encoding='utf-8')


def _nombre_en_disco(base: str) -> Optional[str]:
    import json

    try:
        return json.loads((config.DOCUMENTOS_DIR / base / _ARCHIVO_NOMBRE).read_text(encoding='utf-8'))['nombre']
    except Exception:
        return None


def borrar_base(base: str) -> None:
    _coleccion(base)  # 404 claro si no existe
    _chroma().delete_collection(name=base)


# ── Documentos ───────────────────────────────────────────────────────────────

def listar_documentos(base: str) -> list[dict]:
    coleccion = _coleccion(base)
    metadatas = coleccion.get(include=['metadatas'])['metadatas'] or []

    por_documento: dict[str, dict] = {}
    for m in metadatas:
        nombre = m.get('documento')
        if not nombre:
            continue
        d = por_documento.setdefault(nombre, {
            'nombre': nombre,
            'fragmentos': 0,
            'origen': m.get('origen'),
            'paginas': m.get('paginas_documento') or None,
            'paginas_ocr': m.get('paginas_ocr_documento') or 0,
        })
        d['fragmentos'] += 1

    documentos = []
    for d in por_documento.values():
        ruta = _ruta_original(base, d['nombre'])
        existe = ruta.is_file()
        documentos.append({
            'nombre': d['nombre'],
            'fragmentos': d['fragmentos'],
            'paginas': d['paginas'],
            'paginas_ocr': d['paginas_ocr'],
            'origen': d['origen'],  # 'archivo' o 'texto'
            'tamano_bytes': ruta.stat().st_size if existe else None,
            'subido': datetime.fromtimestamp(ruta.stat().st_mtime, timezone.utc).isoformat(timespec='seconds') if existe else None,
        })
    return sorted(documentos, key=lambda d: d['nombre'].lower())


def ruta_documento(base: str, documento: str) -> Path:
    """Ruta del original. Sirve también para documentos ya quitados o bases borradas
    (el historial los sigue mostrando)."""
    validar_id_base(base)
    ruta = _ruta_original(base, normalizar_nombre_documento(documento))
    if not ruta.is_file():
        raise ErrorRag(f"No se encontró el documento '{documento}'.", 404)
    return ruta


def quitar_documento(base: str, documento: str) -> int:
    coleccion = _coleccion(base)
    documento = normalizar_nombre_documento(documento)
    ids = coleccion.get(where={'documento': documento}, include=[])['ids']
    if not ids:
        raise ErrorRag(f"La base no tiene un documento '{documento}'.", 404)
    coleccion.delete(ids=ids)
    return len(ids)


def hash_archivo(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, 'rb') as archivo:
        for bloque in iter(lambda: archivo.read(1 << 16), b''):
            h.update(bloque)
    return h.hexdigest()


def documento_con_hash(base: str, hash_: str) -> Optional[str]:
    """Si ese mismo contenido ya está en la base, el nombre con el que está."""
    resultado = _coleccion(base).get(where={'hash': hash_}, limit=1, include=['metadatas'])
    if resultado['ids']:
        return resultado['metadatas'][0].get('documento')
    return None


def integrar(
    base: str,
    ruta: Path,
    documento: str,
    hash_: str,
    origen: str = 'archivo',
    avance: Optional[Callable[[str], None]] = None,
) -> dict:
    """Lee el archivo, lo parte en fragmentos, calcula sus vectores y los guarda.
    Si ya había un documento con ese nombre, lo reemplaza: primero entra lo nuevo y solo
    después se borra lo viejo, así un error a medio camino no deja la base sin él."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    avisar = avance or (lambda _mensaje: None)
    coleccion = _coleccion(base)
    meta = coleccion.metadata or {}
    chunk_size = int(meta.get('chunk_size') or config.CHUNK_DEFAULT)
    modelo = meta.get('modelo_embedding') or config.MODELO_EMBEDDING_DEFAULT

    try:
        paginas = lectores.leer(ruta, avisar)
    except lectores.ErrorLectura as e:
        raise ErrorRag(str(e)) from e

    # Un solo texto con todas las páginas, recordando dónde empieza cada una: así un
    # fragmento puede cruzar de página y aun así se sabe en cuál empieza.
    partes, inicios = [], []
    posicion = 0
    for pagina in paginas:
        inicios.append(posicion)
        partes.append(pagina.texto)
        posicion += len(pagina.texto) + 2
    texto = '\n\n'.join(partes)

    divisor = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=min(config.SOLAPE_MAX, chunk_size // 5),
        add_start_index=True,
    )
    fragmentos = [f for f in divisor.create_documents([texto]) if f.page_content.strip()]
    if not fragmentos:
        raise ErrorRag('No se encontró texto en el documento.')

    avisar(f'Calculando embeddings de {len(fragmentos)} fragmento{"" if len(fragmentos) == 1 else "s"}')
    vectores = embeber(
        [f.page_content for f in fragmentos],
        modelo,
        lambda hechos, total: avisar(f'Embeddings: {hechos} de {total} fragmentos'),
    )

    total_paginas = sum(1 for p in paginas if p.numero is not None)
    total_ocr = sum(1 for p in paginas if p.ocr)

    ids, metadatas = [], []
    for indice, fragmento in enumerate(fragmentos):
        # Un fragmento puede empezar en una página y acabar en otra: se guarda el rango, y
        # cuenta como OCR si cualquiera de sus páginas lo fue.
        inicio = fragmento.metadata['start_index']
        primera = bisect.bisect_right(inicios, inicio) - 1
        ultima = bisect.bisect_right(inicios, inicio + len(fragmento.page_content) - 1) - 1
        suyas = paginas[primera:ultima + 1]
        m = {
            'documento': documento,
            'hash': hash_,
            'indice': indice,
            'origen': origen,
            'ocr': any(p.ocr for p in suyas),
            # Totales del documento, repetidos en cada fragmento para listar sin releerlo.
            'paginas_documento': total_paginas,
            'paginas_ocr_documento': total_ocr,
        }
        if suyas[0].numero is not None:
            m['pagina'] = suyas[0].numero
            if suyas[-1].numero != suyas[0].numero:
                m['pagina_fin'] = suyas[-1].numero
        metadatas.append(m)
        ids.append(f'{hash_[:16]}-{indice}')

    avisar('Guardando en la base')
    # Chroma limita el tamaño de cada add; 1000 queda muy por debajo.
    for i in range(0, len(ids), 1000):
        coleccion.upsert(
            ids=ids[i:i + 1000],
            embeddings=vectores[i:i + 1000],
            documents=[f.page_content for f in fragmentos[i:i + 1000]],
            metadatas=metadatas[i:i + 1000],
        )
    viejos = coleccion.get(where={'$and': [{'documento': documento}, {'hash': {'$ne': hash_}}]}, include=[])['ids']
    if viejos:
        coleccion.delete(ids=viejos)

    destino = _ruta_original(base, documento)
    destino.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ruta, destino)

    return {
        'documento': documento,
        'fragmentos': len(fragmentos),
        'paginas': total_paginas or None,
        'paginas_ocr': total_ocr,
        'reemplazo': bool(viejos),
    }


# ── Búsqueda ─────────────────────────────────────────────────────────────────

def buscar(base: str, pregunta: str, k: int = 4) -> list[dict]:
    pregunta = (pregunta or '').strip()
    if not pregunta:
        raise ErrorRag('Escribe qué buscar.')
    coleccion = _coleccion(base)
    if coleccion.count() == 0:
        return []
    modelo = (coleccion.metadata or {}).get('modelo_embedding') or config.MODELO_EMBEDDING_DEFAULT
    vector = embeber([pregunta], modelo)[0]
    resultado = coleccion.query(
        query_embeddings=[vector],
        n_results=max(1, min(k, 20)),
        include=['documents', 'metadatas', 'distances'],
    )
    salida = []
    for texto, meta, distancia in zip(resultado['documents'][0], resultado['metadatas'][0], resultado['distances'][0]):
        salida.append({
            'documento': meta.get('documento'),
            'pagina': meta.get('pagina'),
            'pagina_fin': meta.get('pagina_fin'),
            'ocr': bool(meta.get('ocr')),
            # Los vectores de OpenAI vienen normalizados y Chroma da la distancia L2 al
            # cuadrado: d = 2 − 2·cos, así que cos = 1 − d/2.
            'similitud': round(1 - distancia / 2, 4),
            'texto': texto,
        })
    return salida


# ── Historial ────────────────────────────────────────────────────────────────

def historial(base: Optional[str] = None) -> list[dict]:
    """Todos los originales guardados en disco, marcando si siguen en su base."""
    if base is not None:
        validar_id_base(base)
    carpetas = sorted(
        (c for c in config.DOCUMENTOS_DIR.iterdir() if c.is_dir() and _ID_BASE.match(c.name)),
        key=lambda c: int(c.name.split('-')[1]),
    )
    vivas = {c.name: c for c in _chroma().list_collections()}

    elementos = []
    for carpeta in carpetas:
        if base is not None and carpeta.name != base:
            continue
        base_viva = carpeta.name in vivas
        nombre_base = _nombre_en_disco(carpeta.name) or carpeta.name
        activos: set[str] = set()
        if base_viva:
            coleccion = _chroma().get_collection(name=carpeta.name)
            nombre_base = (coleccion.metadata or {}).get('nombre') or nombre_base
            activos = {m.get('documento') for m in coleccion.get(include=['metadatas'])['metadatas'] or []}
        for archivo in sorted(carpeta.iterdir(), key=lambda a: a.name.lower()):
            if not archivo.is_file() or archivo.name.startswith('.'):
                continue
            estadistica = archivo.stat()
            elementos.append({
                'base': carpeta.name,
                'base_nombre': nombre_base,
                'base_activa': base_viva,
                'documento': archivo.name,
                'activo': base_viva and archivo.name in activos,
                'tamano_bytes': estadistica.st_size,
                'modificado': datetime.fromtimestamp(estadistica.st_mtime, timezone.utc).isoformat(timespec='seconds'),
            })
    return elementos
