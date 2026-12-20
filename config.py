"""Configuración de delegado-api. Se importa antes que todo lo demás: carga el .env
y fija rutas y límites, así ningún módulo lee una variable antes de que exista."""

import os
from pathlib import Path

from dotenv import load_dotenv

RAIZ = Path(__file__).resolve().parent
load_dotenv(RAIZ / '.env')

# Datos del RAG, fuera de git (.gitignore): un deploy (git reset --keep) no los toca.
DATOS = Path(os.getenv('DATOS_DIR') or RAIZ / 'datos').resolve()
CHROMA_DIR = DATOS / 'chroma'            # una colección de Chroma por base de conocimiento
DOCUMENTOS_DIR = DATOS / 'documentos'    # el original de cada documento: <base>/<archivo>
TEMPORAL_DIR = DATOS / 'temporal'        # subidas que esperan turno para procesarse

# Secreto compartido con el front (delegado): todo lo que no sea /health lo exige en el
# header X-Api-Token. Sin él, esos endpoints contestan 503 en vez de quedar abiertos.
API_TOKEN = os.getenv('API_TOKEN') or None

# Keys de OpenAI, en el orden en que se intentan: la de respaldo (opcional) entra solo
# cuando OpenAI rechaza la principal por algo de la key o de su cuenta. Ver keys_openai.py.
OPENAI_KEYS = (
    ('principal', (os.getenv('OPENAI_API_KEY') or '').strip() or None),
    ('respaldo', (os.getenv('OPENAI_API_KEY_RESPALDO') or '').strip() or None),
)

# Privacidad: toda llamada de generación (chat o Responses) que se agregue lleva
# store=False, para que las preguntas no queden guardadas en los Logs de la plataforma de
# OpenAI. Los embeddings no tienen esa opción porque OpenAI no los guarda en Logs.
OPENAI_STORE = False

# Modelos de embedding de OpenAI → tokens máximos por texto. El modelo de una base se
# elige al crearla y no cambia: los vectores de modelos distintos no son comparables.
MODELOS_EMBEDDING = {
    'text-embedding-3-small': 8191,
    'text-embedding-3-large': 8191,
}
MODELO_EMBEDDING_DEFAULT = 'text-embedding-3-small'

# Tamaño de fragmento en caracteres. El máximo sigue la regla de constructor-agente-rag:
# tokens del modelo × 3 caracteres (conservador; en español un token son ~4).
CHUNK_DEFAULT = 1500
CHUNK_MIN = 200
CHUNK_MAX = 8191 * 3
SOLAPE_MAX = 150

# Respuestas de la página principal (respuestas.py). El modelo redacta con los fragmentos
# más parecidos a la pregunta. Medido el 2026-12-19 con el contrato colectivo (6 fragmentos
# de 2,000 caracteres, ~2,500 tokens de entrada):
#   gpt-6.1-terra  1.00 / 5.00 USD por millón (entrada / salida)  ≈ 3.4 USD por mil preguntas,
#                  las respuestas más completas (incluye condiciones y excepciones)
#   gpt-6-luna     0.10 / 0.50                                     ≈ 0.3 USD por mil, más escuetas
# gpt-5-mini, el primero que se usó, lo retiró OpenAI el 2026-12-11 (404 "deprecated").
MODELO_RESPUESTA = os.getenv('MODELO_RESPUESTA') or 'gpt-6.1-terra'
# Cuánto razona antes de contestar: minimal | low | medium | high. Más = más lento y caro.
ESFUERZO_RESPUESTA = os.getenv('ESFUERZO_RESPUESTA') or 'low'
FRAGMENTOS_RESPUESTA = 6
PREGUNTA_MAX = 2000  # caracteres
# Un fragmento se muestra como fuente solo si se parece al menos esto a la pregunta. Con
# text-embedding-3-large, las preguntas sobre el contrato dieron 0.45 o más y las ajenas
# ("hola", el mundial) 0.27 o menos: sin este filtro, esas listaban páginas sin relación.
SIMILITUD_MIN_FUENTE = 0.35
# Tope de lo que el modelo puede escribir por respuesta, contando su razonamiento.
SALIDA_MAX_TOKENS = 4000

# Preguntas de seguimiento. La conversación la guarda el navegador y la manda con cada
# pregunta (OpenAI no guarda nada: store=False). Al modelo le llegan los últimos turnos,
# y cada respuesta anterior recortada.
HISTORIAL_TURNOS = 4
HISTORIAL_RESPUESTA_MAX = 3000  # caracteres
# La búsqueda por significado no entiende "¿y si tengo 25 años?": antes de buscar, un
# modelo barato reescribe la pregunta para que se entienda sola ("¿Cuántos días de
# vacaciones me tocan con 25 años de antigüedad?"). gpt-6-luna: 0.10 / 0.50 USD por millón,
# una fracción de centavo por pregunta. Solo corre cuando hay conversación previa.
MODELO_REESCRITURA = os.getenv('MODELO_REESCRITURA') or 'gpt-6-luna'

# Ajustes que se cambian desde /admin (hoy: qué base contesta en la página principal).
AJUSTES = DATOS / 'ajustes.json'

EXTENSIONES = {'.pdf', '.docx', '.txt', '.md'}
TAMANO_MAX_BYTES = 50 * 1024 * 1024

# OCR. Si tesseract o poppler no están en el PATH, sus rutas van aquí.
TESSERACT_CMD = os.getenv('TESSERACT_CMD') or None
POPPLER_PATH = os.getenv('POPPLER_PATH') or None
OCR_IDIOMAS = os.getenv('OCR_IDIOMAS') or 'spa+eng'
OCR_DPI = 300
# Una página de PDF con menos caracteres que esto se considera escaneada y va a OCR.
MIN_CARACTERES_PAGINA = 25

for carpeta in (CHROMA_DIR, DOCUMENTOS_DIR, TEMPORAL_DIR):
    carpeta.mkdir(parents=True, exist_ok=True)
