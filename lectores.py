"""Sacan el texto de cada formato que acepta el RAG.

PDF: cada página se lee con pypdf; si una página no trae texto (está escaneada) se
pasa por OCR. Así un PDF mixto solo paga OCR en las páginas que lo necesitan.
Word: párrafos y tablas con python-docx (no con unstructured: en constructor-agente-rag
ese lector reventaba con segfault). txt/md: texto directo.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import config


class ErrorLectura(Exception):
    """Un error que se le puede mostrar tal cual a quien subió el archivo."""


@dataclass
class Pagina:
    numero: Optional[int]  # None en formatos sin páginas (Word, txt, md)
    texto: str
    ocr: bool = False


Avance = Callable[[str], None]


def leer(ruta: Path, avance: Optional[Avance] = None) -> list[Pagina]:
    avisar = avance or (lambda _mensaje: None)
    extension = ruta.suffix.lower()

    if extension == '.pdf':
        paginas = _leer_pdf(ruta, avisar)
    elif extension == '.docx':
        paginas = [Pagina(None, _leer_docx(ruta))]
    elif extension in ('.txt', '.md'):
        paginas = [Pagina(None, _leer_texto_plano(ruta))]
    else:
        raise ErrorLectura(f"Formato no soportado: '{extension or 'sin extensión'}'.")

    if not any(p.texto.strip() for p in paginas):
        raise ErrorLectura('No se encontró texto en el documento.')
    return paginas


# ── PDF ──────────────────────────────────────────────────────────────────────

def _leer_pdf(ruta: Path, avisar: Avance) -> list[Pagina]:
    from pypdf import PdfReader
    from pypdf.errors import DependencyError, PdfReadError

    # Muchos PDFs oficiales vienen cifrados con AES aunque abran sin contraseña (solo
    # restringen copiar o imprimir). pypdf los descifra con la contraseña vacía, pero
    # para AES necesita `cryptography` (pypdf[crypto] en requirements.txt).
    sin_libreria = 'El PDF viene cifrado y al servidor le falta la librería para descifrarlo (cryptography).'
    try:
        lector = PdfReader(str(ruta))
        if lector.is_encrypted and not lector.decrypt(''):
            raise ErrorLectura('El PDF está protegido con contraseña: quítasela y vuelve a subirlo.')
        total = len(lector.pages)
    except ErrorLectura:
        raise
    except DependencyError as e:
        raise ErrorLectura(sin_libreria) from e
    except (PdfReadError, ValueError, OSError) as e:
        raise ErrorLectura(f'No se pudo abrir el PDF: {e}') from e

    paginas = []
    for numero, pagina in enumerate(lector.pages, start=1):
        try:
            texto = pagina.extract_text() or ''
        except DependencyError as e:  # sin esto, todo el PDF se iría a OCR sin avisar
            raise ErrorLectura(sin_libreria) from e
        except Exception:  # una página rota no debe tumbar las demás: se intenta con OCR
            texto = ''

        if len(texto.strip()) >= config.MIN_CARACTERES_PAGINA:
            avisar(f'Leyendo página {numero} de {total}')
            paginas.append(Pagina(numero, texto))
        else:
            avisar(f'Página {numero} de {total}: leyendo con OCR')
            paginas.append(Pagina(numero, _ocr_pagina(ruta, numero), ocr=True))
    return paginas


def _ocr_pagina(ruta: Path, numero: int) -> str:
    """Vuelve imagen una sola página (poppler) y la lee con tesseract. Una página a la
    vez: una hoja a 300 dpi ocupa ~25 MB en memoria y el droplet tiene 4 GB."""
    import pytesseract
    from pdf2image import convert_from_path
    from pdf2image.exceptions import PDFInfoNotInstalledError, PDFPageCountError

    if config.TESSERACT_CMD:
        pytesseract.pytesseract.tesseract_cmd = config.TESSERACT_CMD

    try:
        imagenes = convert_from_path(
            str(ruta),
            dpi=config.OCR_DPI,
            first_page=numero,
            last_page=numero,
            poppler_path=config.POPPLER_PATH,
        )
    except PDFInfoNotInstalledError as e:
        raise ErrorLectura(
            'El PDF tiene páginas escaneadas y el servidor no tiene poppler para leerlas con OCR.'
        ) from e
    except PDFPageCountError as e:
        raise ErrorLectura(f'No se pudo convertir la página {numero} a imagen: {e}') from e

    try:
        return pytesseract.image_to_string(imagenes[0], lang=config.OCR_IDIOMAS)
    except pytesseract.TesseractNotFoundError as e:
        raise ErrorLectura(
            'El PDF tiene páginas escaneadas y el servidor no tiene tesseract para leerlas con OCR.'
        ) from e
    except pytesseract.TesseractError as e:
        raise ErrorLectura(f'Falló el OCR de la página {numero}: {e}') from e


def estado_ocr() -> dict:
    """Si el OCR puede correr aquí: qué tesseract hay, con qué idiomas, y si hay poppler."""
    import shutil

    import pytesseract

    if config.TESSERACT_CMD:
        pytesseract.pytesseract.tesseract_cmd = config.TESSERACT_CMD

    estado = {'tesseract': None, 'idiomas': [], 'poppler': False}
    try:
        estado['tesseract'] = str(pytesseract.get_tesseract_version())
        estado['idiomas'] = sorted(pytesseract.get_languages(config=''))
    except Exception:
        pass

    if config.POPPLER_PATH:
        estado['poppler'] = (Path(config.POPPLER_PATH) / 'pdftoppm').exists() or (
            Path(config.POPPLER_PATH) / 'pdftoppm.exe'
        ).exists()
    else:
        estado['poppler'] = shutil.which('pdftoppm') is not None

    requeridos = set(config.OCR_IDIOMAS.split('+'))
    estado['disponible'] = bool(
        estado['tesseract'] and estado['poppler'] and requeridos <= set(estado['idiomas'])
    )
    return estado


# ── Word ─────────────────────────────────────────────────────────────────────

def _leer_docx(ruta: Path) -> str:
    """Párrafos y tablas en orden de aparición. No lee encabezados, pies ni cuadros de
    texto flotantes, ni texto dentro de imágenes."""
    import docx

    try:
        documento = docx.Document(str(ruta))
    except Exception as e:
        raise ErrorLectura(f'No se pudo abrir el archivo de Word: {e}') from e

    partes = [p.text.strip() for p in documento.paragraphs if p.text.strip()]
    for tabla in documento.tables:
        for fila in tabla.rows:
            # Una celda combinada aparece repetida en la fila: se filtra por identidad
            # de su elemento XML para no duplicar el texto.
            vistas, celdas = set(), []
            for celda in fila.cells:
                if id(celda._tc) in vistas:
                    continue
                vistas.add(id(celda._tc))
                if celda.text.strip():
                    celdas.append(celda.text.strip())
            if celdas:
                partes.append(' | '.join(celdas))
    return '\n'.join(partes)


# ── Texto plano ──────────────────────────────────────────────────────────────

def _leer_texto_plano(ruta: Path) -> str:
    """Prueba codificaciones; latin-1 nunca falla, así que cierra la lista y un acento
    mal guardado no tumba la ingesta."""
    for codificacion in ('utf-8-sig', 'utf-8', 'latin-1'):
        try:
            return ruta.read_text(encoding=codificacion)
        except UnicodeDecodeError:
            continue
    return ''
