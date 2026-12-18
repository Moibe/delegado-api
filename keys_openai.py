"""Keys de OpenAI: la principal (OPENAI_API_KEY) y una de respaldo opcional
(OPENAI_API_KEY_RESPALDO).

Mismo método que constructor-agente-rag, sin selector de modo: siempre se intenta la
principal, y si OpenAI la rechaza por algo propio de esa key o cuenta (inválida o
revocada, sin saldo, límite de uso, sin acceso al modelo), la MISMA llamada se repite con
la de respaldo. Sin respaldo configurada, todo funciona igual que con una sola key.

Una key que acaba de fallar pasa al final de la fila durante ENFRIAMIENTO_S: sin eso,
cada llamada pagaría primero el intento fallido, y un 429 por saldo tarda varios segundos
porque el cliente de OpenAI lo reintenta dos veces antes de rendirse. Si el error es de la
cuenta entera (key inválida, sin saldo) la pausa aplica a todos los modelos; si es de un
modelo, solo a ese. Las pausas viven en memoria y se borran al reiniciar.

Un modelo de embedding da los mismos vectores con cualquier cuenta, así que una base
puede tener fragmentos calculados con las dos keys.

El valor de las keys nunca sale de este módulo: estado() solo dice cuáles hay.
"""

import logging
import threading
import time
from typing import Callable, TypeVar

import config

logger = logging.getLogger('delegado.openai')

ENFRIAMIENTO_S = 300
_TODOS = '*'  # "modelo" de una pausa que aplica a la cuenta entera

_lock = threading.Lock()
_pausas: dict[tuple[str, str], float] = {}  # (etiqueta, modelo | _TODOS) → hasta cuándo
_clientes: dict[str, object] = {}

T = TypeVar('T')


class TodasFallaron(Exception):
    """Se intentaron todas las keys y todas fallaron por algo de la key o la cuenta."""


def estado() -> dict[str, bool]:
    return {etiqueta: key is not None for etiqueta, key in config.OPENAI_KEYS}


def hay_key() -> bool:
    return any(key for _, key in config.OPENAI_KEYS)


def _cliente(api_key: str):
    with _lock:
        cliente = _clientes.get(api_key)
        if cliente is None:
            from openai import OpenAI

            cliente = _clientes[api_key] = OpenAI(api_key=api_key)
        return cliente


def _candidatas(modelo: str) -> list[tuple[str, str]]:
    disponibles = [(etiqueta, key) for etiqueta, key in config.OPENAI_KEYS if key]
    ahora = time.time()
    with _lock:
        pausadas = {
            etiqueta for etiqueta, _ in disponibles
            if _pausas.get((etiqueta, _TODOS), 0) > ahora or _pausas.get((etiqueta, modelo), 0) > ahora
        }
    # Las pausadas van al final, no se descartan: si la otra también falla, vale la pena
    # volver a intentar la primera.
    return [c for c in disponibles if c[0] not in pausadas] + [c for c in disponibles if c[0] in pausadas]


def amerita_respaldo(exc: BaseException) -> bool:
    """¿El error es de la key o de la cuenta, de modo que otra key podría no tenerlo?
    Sí: 401, 403, 404 (el modelo no existe para esa cuenta) y 429. No: 400 (el request
    está mal para cualquier key), 5xx y errores de red, que fallarían igual con las dos."""
    import openai

    return isinstance(exc, (
        openai.AuthenticationError,
        openai.PermissionDeniedError,
        openai.NotFoundError,
        openai.RateLimitError,
    ))


def _es_de_cuenta(exc: BaseException) -> bool:
    """La key inválida y el 429 por saldo agotado afectan a toda la cuenta; el 429 por
    límite de uso es por modelo (OpenAI mide tokens por minuto por modelo)."""
    import openai

    if isinstance(exc, openai.AuthenticationError):
        return True
    return isinstance(exc, openai.RateLimitError) and getattr(exc, 'code', None) == 'insufficient_quota'


def ejecutar(modelo: str, llamada: Callable[[object], T]) -> T:
    """Corre llamada(cliente_openai) con cada key hasta que una responda. Un error que no
    es de la key se propaga de inmediato. Con una sola key se propaga el error original."""
    lista = _candidatas(modelo)
    if not lista:
        raise TodasFallaron('No hay ninguna key de OpenAI configurada.')
    fallas: list[tuple[str, BaseException]] = []
    for i, (etiqueta, api_key) in enumerate(lista):
        try:
            return llamada(_cliente(api_key))
        except Exception as e:
            if not amerita_respaldo(e):
                raise
            with _lock:
                _pausas[(etiqueta, _TODOS if _es_de_cuenta(e) else modelo)] = time.time() + ENFRIAMIENTO_S
            fallas.append((etiqueta, e))
            if i + 1 < len(lista):
                logger.warning("La key '%s' falló con %s (%s); se reintenta con '%s'.",
                               etiqueta, modelo, type(e).__name__, lista[i + 1][0])

    if len(fallas) == 1:
        raise fallas[0][1]
    # OpenAI ya enmascara las keys en sus mensajes (sk-...abcd).
    detalle = ' | '.join(f'{etiqueta}: {e}' for etiqueta, e in fallas)
    raise TodasFallaron(f'Ninguna key de OpenAI pudo responder — {detalle}') from fallas[-1][1]
