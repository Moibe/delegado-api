"""Cola de ingesta. Integrar un PDF escaneado puede tardar minutos (OCR página por página),
más de lo que aguanta una petición HTTP detrás de nginx. Por eso la subida solo deja el
archivo en la cola y contesta; el panel consulta el avance con /trabajos/{id}.

Un solo hilo de trabajo: los documentos se procesan de uno en uno, para no juntar varios
OCR en un droplet de 2 CPU y 4 GB. La cola vive en memoria: si el proceso se reinicia,
los trabajos pendientes se pierden (el panel lo dice y se vuelve a subir).
"""

import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import rag

_ejecutor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='ingesta')
_trabajos: dict[str, 'Trabajo'] = {}
_lock = threading.Lock()
_RETENCION_S = 60 * 60  # un trabajo terminado se puede consultar durante una hora


@dataclass
class Trabajo:
    id: str
    base: str
    documento: str
    estado: str = 'en_cola'  # en_cola | procesando | listo | duplicado | error
    mensaje: str = 'En cola'
    resultado: Optional[dict] = None
    creado: float = field(default_factory=time.time)
    terminado: Optional[float] = None

    def publico(self) -> dict:
        return asdict(self)


def _limpiar_viejos() -> None:
    limite = time.time() - _RETENCION_S
    for id_ in [i for i, t in _trabajos.items() if t.terminado and t.terminado < limite]:
        del _trabajos[id_]


def encolar(base: str, documento: str, ruta_temporal: Path) -> Trabajo:
    trabajo = Trabajo(id=uuid.uuid4().hex, base=base, documento=documento)
    with _lock:
        _limpiar_viejos()
        _trabajos[trabajo.id] = trabajo
    _ejecutor.submit(_procesar, trabajo, ruta_temporal)
    return trabajo


def obtener(id_: str) -> Optional[Trabajo]:
    with _lock:
        return _trabajos.get(id_)


def de_base(base: str) -> list[Trabajo]:
    """Los trabajos de una base que siguen en curso o terminaron hace poco."""
    with _lock:
        _limpiar_viejos()
        return sorted((t for t in _trabajos.values() if t.base == base), key=lambda t: t.creado)


def _procesar(trabajo: Trabajo, ruta: Path) -> None:
    def avisar(mensaje: str) -> None:
        trabajo.mensaje = mensaje

    trabajo.estado = 'procesando'
    avisar('Revisando el archivo')
    try:
        hash_ = rag.hash_archivo(ruta)
        # La revisión de duplicados va aquí y no al subir: dos copias del mismo archivo
        # en la misma tanda solo se distinguen cuando la primera ya entró.
        existente = rag.documento_con_hash(trabajo.base, hash_)
        if existente is not None:
            trabajo.estado = 'duplicado'
            trabajo.mensaje = (
                'Este documento ya estaba en la base.'
                if existente == trabajo.documento
                else f"Este contenido ya estaba en la base como '{existente}'."
            )
            trabajo.resultado = {'existente': existente}
            return

        trabajo.resultado = rag.integrar(trabajo.base, ruta, trabajo.documento, hash_, avance=avisar)
        trabajo.estado = 'listo'
        r = trabajo.resultado
        trabajo.mensaje = f"{r['fragmentos']} fragmento{'s' if r['fragmentos'] != 1 else ''}"
        if r.get('paginas_ocr'):
            trabajo.mensaje += f" · {r['paginas_ocr']} página{'s' if r['paginas_ocr'] != 1 else ''} con OCR"
    except rag.ErrorRag as e:
        trabajo.estado = 'error'
        trabajo.mensaje = str(e)
    except Exception as e:  # que un error inesperado quede en el trabajo y no mate el hilo
        trabajo.estado = 'error'
        trabajo.mensaje = f'Error inesperado: {type(e).__name__}: {e}'
    finally:
        trabajo.terminado = time.time()
        ruta.unlink(missing_ok=True)
