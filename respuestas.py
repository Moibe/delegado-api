"""Respuestas de la página principal: busca en la base de la portada los fragmentos más
parecidos a la pregunta y le pide a un modelo de OpenAI que conteste solo con ellos, en
streaming (una línea JSON por evento).

Preguntas de seguimiento: la conversación la guarda el navegador y llega con cada pregunta.
Si hay conversación, un modelo barato reescribe primero la pregunta para que se entienda
sola ("¿y si tengo 25 años?" → "¿Cuántos días de vacaciones me tocan con 25 años de
antigüedad?") y se busca con esa; el modelo que contesta recibe la conversación completa.

Privacidad: la llamada lleva store=config.OPENAI_STORE (False), así la pregunta no queda
guardada en los Logs de la plataforma de OpenAI. Pasa por keys_openai.ejecutar: si OpenAI
rechaza la key principal, se usa la de respaldo.

Lo que sale de aquí llega a una página pública: los errores de OpenAI (que pueden traer
pedazos enmascarados de la key) se quedan en el log del servidor, y a quien pregunta le
llega un mensaje genérico.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import PurePath
from typing import Iterator

import config
import keys_openai
import rag

logger = logging.getLogger('delegado.respuestas')

NO_DISPONIBLE = 'No pude contestar en este momento. Intenta de nuevo en un momento.'
SIN_DOCUMENTOS = 'Todavía no hay documentos para responder.'

INSTRUCCIONES = """\
Contestas preguntas sobre estos documentos: {documentos}. Con cada pregunta recibes \
extractos de ellos: los más parecidos a la pregunta.

- Puede haber preguntas de seguimiento («¿y si tengo 25 años?»): usa la conversación para \
entender a qué se refieren. Los datos salen de los extractos y de lo que ya contestaste con \
ellos.
- Contesta en español y solo con lo que dicen los extractos. No uses conocimiento propio \
ni supongas lo que no está escrito; no inventes cifras, plazos ni requisitos.
- Si los extractos no traen la respuesta, dilo claramente (por ejemplo: «No encontré eso \
en los documentos») y, si sirve, menciona lo más cercano que sí dicen.
- Di de dónde sale cada dato: la cláusula o el artículo si el texto lo numera, y la \
página entre paréntesis. Por ejemplo: «según la cláusula 45 (p. 123)».
- Ve directo a la respuesta, en un tono claro y amable, para alguien que no es abogado. \
Incluye las condiciones o excepciones que ponga el texto.
- Formato: párrafos cortos, listas con «- » cuando haya varios puntos y **negritas** solo \
para cifras o plazos clave. Sin encabezados ni tablas.
- Para quien pregunta, los extractos son «los documentos»: no hables de extractos ni de \
cómo funcionas.
- Si la pregunta es de otro tema, no la contestes aunque sepas la respuesta: di en una \
frase que solo puedes responder sobre esos documentos. A un saludo, devuelve el saludo y \
di en qué puedes ayudar.
"""


REESCRITURA = """\
Recibes una conversación sobre unos documentos y la última pregunta de quien consulta. \
Reescribe esa última pregunta para que se entienda sola, sin la conversación: completa lo \
que deja sobreentendido (de qué tema, prestación o cláusula habla). Si ya se entiende sola, \
devuélvela igual. Contesta solo con la pregunta reescrita, en español, sin comillas ni \
explicaciones."""


def _lista_documentos(nombres: list[str], tope: int = 15) -> str:
    """«A», «B» y «C», sin extensión. El nombre interno de la base no se usa: es del admin
    ("Base General") y no le dice nada a quien pregunta."""
    nombres = [f'«{PurePath(n).stem}»' for n in nombres]
    if not nombres:
        return 'los documentos cargados'
    if len(nombres) > tope:
        nombres = nombres[:tope] + [f'{len(nombres) - tope} más']
    return nombres[0] if len(nombres) == 1 else ', '.join(nombres[:-1]) + ' y ' + nombres[-1]


def _paginas(fragmento: dict) -> str:
    if fragmento.get('pagina') is None:  # Word, txt y textos pegados no tienen páginas
        return ''
    if fragmento.get('pagina_fin'):
        return f"pp. {fragmento['pagina']}–{fragmento['pagina_fin']}"
    return f"p. {fragmento['pagina']}"


def _entrada(pregunta: str, fragmentos: list[dict]) -> str:
    # La pregunta va al final: el modelo la tiene más presente después de leer los extractos.
    partes = []
    for i, f in enumerate(fragmentos, start=1):
        donde = ', '.join(x for x in (PurePath(f['documento'] or '').stem, _paginas(f)) if x)
        partes.append(f'[{i}] {donde}\n{f["texto"].strip()}')
    return 'Extractos de los documentos:\n\n' + '\n\n'.join(partes) + f'\n\nPregunta: {pregunta}'


def _turnos(historial: list[dict] | None) -> list[dict]:
    """Los últimos turnos de la conversación, limpios y recortados. Llegan del navegador: no
    se confía en su tamaño."""
    turnos = []
    for turno in (historial or [])[-config.HISTORIAL_TURNOS:]:
        pregunta = (turno.get('pregunta') or '').strip()[:config.PREGUNTA_MAX]
        respuesta = (turno.get('respuesta') or '').strip()
        if not pregunta or not respuesta:
            continue
        if len(respuesta) > config.HISTORIAL_RESPUESTA_MAX:
            respuesta = respuesta[:config.HISTORIAL_RESPUESTA_MAX].rstrip() + ' […]'
        turnos.append({'pregunta': pregunta, 'respuesta': respuesta})
    return turnos


def _reescribir(pregunta: str, turnos: list[dict]) -> str:
    """La pregunta como se entendería sin la conversación, para buscar con ella. Si la
    reescritura falla, se busca con la pregunta anterior y la nueva juntas."""
    conversacion = '\n'.join(f"Pregunta: {t['pregunta']}\nRespuesta: {t['respuesta'][:800]}" for t in turnos[-3:])
    entrada = f'Conversación:\n{conversacion}\n\nÚltima pregunta: {pregunta}'
    modelo = config.MODELO_REESCRITURA
    try:
        respuesta = keys_openai.ejecutar(modelo, lambda cliente: cliente.responses.create(
            model=modelo,
            instructions=REESCRITURA,
            input=entrada,
            reasoning={'effort': 'low'},
            max_output_tokens=300,
            store=config.OPENAI_STORE,
        ))
        reescrita = (respuesta.output_text or '').strip().strip('"«»“”').strip()
        if reescrita and len(reescrita) <= 500:
            return reescrita
        logger.warning('La reescritura no sirvió (%d caracteres); se busca con las dos preguntas.', len(reescrita))
    except Exception as e:
        logger.warning('No se pudo reescribir la pregunta con %s: %s: %s', modelo, type(e).__name__, e)
    return f"{turnos[-1]['pregunta']} {pregunta}"


def _mensajes(pregunta: str, turnos: list[dict], fragmentos: list[dict]) -> list[dict]:
    """La conversación anterior tal cual y, al final, la pregunta nueva con sus extractos."""
    mensajes = []
    for t in turnos:
        mensajes.append({'role': 'user', 'content': t['pregunta']})
        mensajes.append({'role': 'assistant', 'content': t['respuesta']})
    mensajes.append({'role': 'user', 'content': _entrada(pregunta, fragmentos)})
    return mensajes


@dataclass
class Respuesta:
    fuentes: list[dict]
    flujo: object  # el stream de eventos de OpenAI
    consulta: str  # con qué se buscó: la pregunta, o su versión reescrita si era de seguimiento


def preparar(pregunta: str, historial: list[dict] | None = None) -> Respuesta:
    """Todo lo que puede fallar antes de empezar a contestar: validar, buscar y abrir el
    stream con OpenAI. Así esos errores salen como un HTTP normal (4xx/5xx) y no a media
    respuesta."""
    pregunta = (pregunta or '').strip()
    if not pregunta:
        raise rag.ErrorRag('Escribe una pregunta.')
    if len(pregunta) > config.PREGUNTA_MAX:
        raise rag.ErrorRag(f'La pregunta no puede pasar de {config.PREGUNTA_MAX:,} caracteres.')

    base = rag.base_principal()
    if base is None:
        raise rag.ErrorRag(SIN_DOCUMENTOS, 503)
    turnos = _turnos(historial)
    consulta = _reescribir(pregunta, turnos) if turnos else pregunta
    try:
        fragmentos = rag.buscar(base, consulta, config.FRAGMENTOS_RESPUESTA)
    except rag.ErrorRag as e:
        if e.estado < 500:
            raise
        logger.warning('No se pudo buscar en %s: %s', base, e)
        raise rag.ErrorRag(NO_DISPONIBLE, 503) from e
    if not fragmentos:
        raise rag.ErrorRag(SIN_DOCUMENTOS, 503)

    instrucciones = INSTRUCCIONES.format(documentos=_lista_documentos(rag.nombres_documentos(base)))
    entrada = _mensajes(pregunta, turnos, fragmentos)
    modelo = config.MODELO_RESPUESTA
    try:
        flujo = keys_openai.ejecutar(modelo, lambda cliente: cliente.responses.create(
            model=modelo,
            instructions=instrucciones,
            input=entrada,
            reasoning={'effort': config.ESFUERZO_RESPUESTA},
            max_output_tokens=config.SALIDA_MAX_TOKENS,
            store=config.OPENAI_STORE,
            stream=True,
        ))
    except Exception as e:
        logger.warning('OpenAI no abrió la respuesta con %s: %s: %s', modelo, type(e).__name__, e)
        raise rag.ErrorRag(NO_DISPONIBLE, 502) from e

    # El modelo lee todos los fragmentos, pero a la página solo van como fuentes los que de
    # verdad se parecen a la pregunta (ver config.SIMILITUD_MIN_FUENTE).
    fuentes = [
        {'documento': f['documento'], 'pagina': f['pagina'], 'pagina_fin': f['pagina_fin']}
        for f in fragmentos
        if f['similitud'] >= config.SIMILITUD_MIN_FUENTE
    ]
    return Respuesta(fuentes, flujo, consulta)


def _linea(evento: dict) -> bytes:
    return (json.dumps(evento, ensure_ascii=False) + '\n').encode('utf-8')


def eventos(respuesta: Respuesta) -> Iterator[bytes]:
    """fuentes → texto, texto, … → fin. Si algo se rompe a media respuesta: error (y nada
    después). Un aviso puede llegar antes del fin (p. ej. si la respuesta quedó cortada)."""
    yield _linea({'tipo': 'fuentes', 'fuentes': respuesta.fuentes, 'consulta': respuesta.consulta})
    escribio = False
    try:
        for evento in respuesta.flujo:
            tipo = getattr(evento, 'type', '')
            if tipo in ('response.output_text.delta', 'response.refusal.delta'):
                escribio = True
                yield _linea({'tipo': 'texto', 'texto': evento.delta})
            elif tipo == 'response.incomplete':
                detalles = getattr(evento.response, 'incomplete_details', None)
                logger.warning('Respuesta incompleta: %s', getattr(detalles, 'reason', detalles))
                yield _linea({'tipo': 'aviso', 'mensaje': (
                    'La respuesta quedó incompleta.' if escribio else
                    'No alcancé a redactar la respuesta. Intenta con una pregunta más concreta.'
                )})
            elif tipo == 'response.failed':
                error = getattr(evento.response, 'error', None)
                logger.warning('La respuesta falló: %s', getattr(error, 'message', error))
                yield _linea({'tipo': 'error', 'mensaje': NO_DISPONIBLE})
                return
            elif tipo == 'error':
                logger.warning('OpenAI mandó un error a media respuesta: %s', getattr(evento, 'message', evento))
                yield _linea({'tipo': 'error', 'mensaje': NO_DISPONIBLE})
                return
    except Exception:
        logger.exception('Se cortó la respuesta de OpenAI')
        yield _linea({'tipo': 'error', 'mensaje': 'Se cortó la respuesta. Intenta de nuevo.'})
        return
    finally:
        cerrar = getattr(respuesta.flujo, 'close', None)
        if callable(cerrar):
            cerrar()
    yield _linea({'tipo': 'fin'})
