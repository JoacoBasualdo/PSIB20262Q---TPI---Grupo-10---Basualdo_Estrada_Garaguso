import io
import sys
import time
import traceback

from PySide6.QtCore import QObject, Signal

from Funciones import Reporte
from main import ejecutar_pipeline


class _EmisorTexto:

    encoding = "utf-8"

    def __init__(self, senal):
        self.senal = senal

    def write(self, texto):
        if texto:
            self.senal.emit(texto)
            if sys.__stdout__ is not None:
                sys.__stdout__.write(texto)

    def flush(self):
        if sys.__stdout__ is not None:
            sys.__stdout__.flush()

    def isatty(self):
        return False


def _figura_a_png(fig):
    memoria = io.BytesIO()
    fig.savefig(memoria, format="png", dpi=100)
    return memoria.getvalue()


def _preparar_vista(elementos_por_etapa):
    return [
        (etapa, [
            (tipo, _figura_a_png(contenido) if tipo == "figura" else contenido)
            for tipo, contenido in elementos
        ])
        for etapa, elementos in elementos_por_etapa
    ]


def mensaje_amigable(error):
    if isinstance(error, FileNotFoundError):
        return f"No se encontró un archivo necesario:\n{error.filename or error}"
    if isinstance(error, MemoryError):
        return ("La computadora se quedó sin memoria.\n"
                "Probá procesando menos visitas.")
    if isinstance(error, PermissionError):
        return (f"No se pudo escribir el archivo:\n{error.filename or error}\n"
                "Revisá que no esté abierto en otro programa.")
    if isinstance(error, (ConnectionError, OSError)) and "atlas" in str(error).lower():
        return ("No se pudo descargar el atlas.\n"
                "La primera ejecución necesita conexión a internet.")
    if isinstance(error, ValueError):
        return f"Los datos no permiten continuar el análisis:\n{error}"
    return f"Error inesperado ({type(error).__name__}):\n{error}"


class Trabajador(QObject):

    progreso = Signal(int, int, str)
    texto_emitido = Signal(str)
    terminado = Signal(object, float)
    fallo = Signal(str, str)

    def __init__(self, parametros):
        super().__init__()
        self.parametros = parametros

    def ejecutar(self):
        consola_original = sys.stdout
        inicio = time.perf_counter()
        try:
            Reporte.cambiar_consola(_EmisorTexto(self.texto_emitido))
            sys.stdout = _EmisorTexto(self.texto_emitido)
            resultados = ejecutar_pipeline(
                **self.parametros,
                al_progreso=self.progreso.emit
            )
        except Exception as error:
            self.fallo.emit(mensaje_amigable(error), traceback.format_exc())
        else:
            self.texto_emitido.emit("\nPreparando los gráficos para mostrarlos...\n")
            resultados["vista"] = _preparar_vista(resultados["elementos"])
            self.terminado.emit(resultados, time.perf_counter() - inicio)
        finally:
            sys.stdout = consola_original
            Reporte.cambiar_consola(consola_original)


# Corre clasificador.py (entrenamiento y evaluación) en segundo plano, para el botón
# "Re-entrenar" de la interfaz. Lo que imprime va a la consola de la interfaz.
class TrabajadorClasificador(QObject):

    texto_emitido = Signal(str)
    terminado = Signal(str, float)
    fallo = Signal(str, str)

    def ejecutar(self):
        consola_original = sys.stdout
        inicio = time.perf_counter()
        try:
            sys.stdout = _EmisorTexto(self.texto_emitido)
            from Funciones.Diagnostico import clasificador
            carpeta = clasificador.ejecutar_clasificacion()
        except Exception as error:
            self.fallo.emit(mensaje_amigable(error), traceback.format_exc())
        else:
            self.terminado.emit(carpeta, time.perf_counter() - inicio)
        finally:
            sys.stdout = consola_original