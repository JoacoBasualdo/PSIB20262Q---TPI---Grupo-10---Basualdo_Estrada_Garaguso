import os
import sys
from datetime import datetime

RAIZ_PROYECTO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ_PROYECTO)
os.chdir(RAIZ_PROYECTO)

import matplotlib
matplotlib.use("Agg")

from PySide6.QtCore import Qt, QThread, QUrl
from PySide6.QtGui import QDesktopServices, QFont, QIcon, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QProgressBar,
    QScrollArea,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from Funciones import Reporte
import Estilo
from Panel_parametros import PanelParametros
from Trabajador import Trabajador, TrabajadorClasificador
from Vista_resultados import PestanaEtapa
from Funciones.Diagnostico import elementos_clasificacion


class VentanaPrincipal(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle(f"{Estilo.NOMBRE_APP} - {Estilo.SUBTITULO_APP}")
        self.setWindowIcon(QIcon(Estilo.RUTA_LOGO))
        self.resize(1280, 800)

        self.hilo = None
        self.trabajador = None
        self.resultados = None
        self.parametros = None

        contenedor = QWidget()
        contenedor.setObjectName("contenedor")
        disposicion_general = QVBoxLayout(contenedor)
        disposicion_general.setContentsMargins(0, 0, 0, 0)
        disposicion_general.addWidget(self._crear_encabezado())

        disposicion = QHBoxLayout()
        disposicion.setContentsMargins(12, 12, 12, 12)
        disposicion.setSpacing(12)
        disposicion_general.addLayout(disposicion)

        self.panel_parametros = PanelParametros()
        self.panel_parametros.ejecutar_solicitado.connect(self._al_solicitar_ejecucion)
        self.panel_parametros.reentrenar_solicitado.connect(self._al_solicitar_reentrenar)

        desplazable = QScrollArea()
        desplazable.setObjectName("panelIzquierdo")
        desplazable.setWidget(self.panel_parametros)
        desplazable.setWidgetResizable(True)
        desplazable.setMinimumWidth(380)
        desplazable.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        disposicion.addWidget(desplazable, 1)
        disposicion.addWidget(self._crear_panel_resultados(), 3)

        self.setCentralWidget(contenedor)
        self.statusBar().showMessage("Listo")

    def _crear_encabezado(self):
        encabezado = QFrame()
        encabezado.setObjectName("encabezado")
        disposicion = QHBoxLayout(encabezado)
        disposicion.setContentsMargins(20, 10, 20, 10)
        disposicion.setSpacing(18)

        logo = QLabel()
        logo.setPixmap(QPixmap(Estilo.RUTA_LOGO).scaledToHeight(48, Qt.SmoothTransformation))
        disposicion.addWidget(logo)

        textos = QVBoxLayout()
        textos.setSpacing(0)
        titulo = QLabel(Estilo.NOMBRE_APP)
        titulo.setObjectName("tituloApp")
        subtitulo = QLabel(Estilo.SUBTITULO_APP)
        subtitulo.setObjectName("subtituloApp")
        textos.addWidget(titulo)
        textos.addWidget(subtitulo)
        disposicion.addLayout(textos)

        disposicion.addStretch()
        integrantes = QLabel(Estilo.INTEGRANTES)
        integrantes.setObjectName("integrantes")
        disposicion.addWidget(integrantes, alignment=Qt.AlignBottom)

        return encabezado

    def _crear_panel_resultados(self):
        panel = QFrame()
        panel.setObjectName("panelResultados")
        disposicion = QVBoxLayout(panel)
        disposicion.setContentsMargins(14, 14, 14, 14)

        encabezado = QHBoxLayout()
        self.etiqueta_etapa = QLabel("Elegí un paciente y apretá «Ejecutar».")
        self.etiqueta_etapa.setObjectName("etiquetaEtapa")
        encabezado.addWidget(self.etiqueta_etapa)
        encabezado.addStretch()
        self.boton_pdf = QPushButton("Guardar PDF")
        self.boton_pdf.setCursor(Qt.PointingHandCursor)
        self.boton_pdf.setEnabled(False)
        self.boton_pdf.clicked.connect(self._al_guardar_pdf)
        encabezado.addWidget(self.boton_pdf)
        self.boton_carpeta = QPushButton("Abrir carpeta de resultados")
        self.boton_carpeta.setCursor(Qt.PointingHandCursor)
        self.boton_carpeta.setEnabled(False)
        self.boton_carpeta.clicked.connect(self._al_abrir_carpeta)
        encabezado.addWidget(self.boton_carpeta)
        disposicion.addLayout(encabezado)

        self.barra_progreso = QProgressBar()
        self.barra_progreso.setRange(0, 1)
        self.barra_progreso.setValue(0)
        self.barra_progreso.setFormat("%p %")
        disposicion.addWidget(self.barra_progreso)

        self.texto_salida = QPlainTextEdit()
        self.texto_salida.setReadOnly(True)
        self.texto_salida.setFont(QFont("Consolas", 9))

        self.pestanas = QTabWidget()
        self.pestanas.addTab(self.texto_salida, "Consola")
        disposicion.addWidget(self.pestanas)

        # Pestaña fija al final: resultados guardados del clasificador (no re-entrena)
        self.pestana_clasificacion = None
        self._actualizar_pestana_clasificacion()

        return panel

    def _actualizar_pestana_clasificacion(self):
        if self.pestana_clasificacion is not None:
            self.pestanas.removeTab(self.pestanas.indexOf(self.pestana_clasificacion))
            self.pestana_clasificacion.deleteLater()
            self.pestana_clasificacion = None
        try:
            elementos = elementos_clasificacion()
        except Exception as error:
            elementos = [("texto", f"No se pudieron leer los resultados del clasificador:\n{error}")]
        if not elementos:
            elementos = [("texto", "Todavía no hay resultados del clasificador.\n"
                                   "Usar «Re-entrenar» en el panel de la izquierda.")]
        self.pestana_clasificacion = PestanaEtapa("Clasificación: sin demencia (CDR 0) vs con demencia (CDR > 0)",
                                                  elementos)
        self.pestanas.addTab(self.pestana_clasificacion, "Clasificación")

    def _limpiar_pestanas(self):
        # Borra las pestañas del paciente anterior; quedan la consola y "Clasificación"
        for indice in range(self.pestanas.count() - 1, 0, -1):
            pestana = self.pestanas.widget(indice)
            if pestana is self.pestana_clasificacion:
                continue
            self.pestanas.removeTab(indice)
            pestana.deleteLater()
        self.pestanas.setCurrentIndex(0)

    def _mostrar_resultados(self, vista):
        # Las pestañas del paciente van antes de "Clasificación" (la primera es "Diagnóstico")
        posicion = self.pestanas.indexOf(self.pestana_clasificacion)
        if posicion < 0:
            posicion = self.pestanas.count()
        for numero, (etapa, elementos) in enumerate(vista):
            titulo = etapa if numero == 0 else f"Etapa {numero}: {etapa}"
            indice = self.pestanas.insertTab(posicion + numero, PestanaEtapa(titulo, elementos), etapa)
            self.pestanas.setTabToolTip(indice, titulo)
        if vista:
            self.pestanas.setCurrentIndex(1)

    def _al_solicitar_ejecucion(self, parametros):
        self._limpiar_pestanas()
        self.texto_salida.clear()
        self.parametros = parametros
        self.resultados = None
        self.boton_pdf.setEnabled(False)
        self.boton_carpeta.setEnabled(False)
        self.barra_progreso.setRange(0, 1)
        self.barra_progreso.setValue(0)
        self.panel_parametros.setEnabled(False)
        self.etiqueta_etapa.setText("Iniciando...")
        self.statusBar().showMessage(f"Procesando el paciente {parametros['paciente_id']}...")

        self.hilo = QThread()
        self.trabajador = Trabajador(parametros)
        self.trabajador.moveToThread(self.hilo)

        self.hilo.started.connect(self.trabajador.ejecutar)
        self.trabajador.progreso.connect(self._al_progresar)
        self.trabajador.texto_emitido.connect(self._agregar_texto)
        self.trabajador.terminado.connect(self._al_terminar)
        self.trabajador.fallo.connect(self._al_fallar)
        self.trabajador.terminado.connect(self.hilo.quit)
        self.trabajador.fallo.connect(self.hilo.quit)
        self.hilo.finished.connect(self._al_finalizar_hilo)

        self.hilo.start()

    def _al_progresar(self, paso, total, texto):
        self.barra_progreso.setRange(0, total)
        self.barra_progreso.setValue(paso)
        self.etiqueta_etapa.setText(texto)

    def _agregar_texto(self, texto):
        self.texto_salida.moveCursor(self.texto_salida.textCursor().MoveOperation.End)
        self.texto_salida.insertPlainText(texto)
        self.texto_salida.ensureCursorVisible()

    def _al_terminar(self, resultados, duracion):
        self.resultados = resultados
        self._mostrar_resultados(resultados["vista"])
        self.boton_pdf.setEnabled(True)
        self.boton_carpeta.setEnabled(True)
        self.barra_progreso.setValue(self.barra_progreso.maximum())
        self.etiqueta_etapa.setText("Procesamiento terminado.")
        self.statusBar().showMessage(f"Terminado en {duracion / 60:.1f} min")

    def _al_fallar(self, mensaje, detalle):
        self.barra_progreso.setRange(0, 1)
        self._agregar_texto("\n" + detalle)
        self.pestanas.setCurrentIndex(0)
        self.etiqueta_etapa.setText("El procesamiento se detuvo por un error.")
        self.statusBar().showMessage("Error")
        QMessageBox.critical(
            self,
            "Error en el procesamiento",
            mensaje + "\n\nEl detalle completo está en la pestaña «Consola»."
        )

    def _al_abrir_carpeta(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(self.resultados["carpeta"]))

    def _al_guardar_pdf(self):
        paciente_id = self.parametros["paciente_id"]
        nombre = f"resultados_{paciente_id}_{datetime.now():%Y%m%d_%H%M}.pdf"
        ruta, _ = QFileDialog.getSaveFileName(
            self,
            "Guardar resultados",
            os.path.join(self.resultados["carpeta"], nombre),
            "PDF (*.pdf)"
        )
        if not ruta:
            return
        if not ruta.lower().endswith(".pdf"):
            ruta += ".pdf"
        if self.guardar_pdf_en(ruta):
            respuesta = QMessageBox.question(
                self,
                "PDF guardado",
                f"Se guardó el PDF en:\n{ruta}\n\n¿Querés abrirlo?"
            )
            if respuesta == QMessageBox.Yes:
                QDesktopServices.openUrl(QUrl.fromLocalFile(ruta))

    def guardar_pdf_en(self, ruta):
        self.statusBar().showMessage("Guardando el PDF...")
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            Reporte.guardar_pdf(ruta, titulo=f"Resultados - Paciente {self.parametros['paciente_id']}")
        except PermissionError:
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(
                self,
                "No se pudo guardar",
                f"No se pudo escribir:\n{ruta}\n\nSi el PDF está abierto en otro programa, cerralo y probá de nuevo."
            )
            self.statusBar().showMessage("No se pudo guardar el PDF")
            return False
        QApplication.restoreOverrideCursor()
        self.statusBar().showMessage(f"PDF guardado en {ruta}")
        return True

    # ---- Re-entrenar el clasificador ----
    def _al_solicitar_reentrenar(self):
        respuesta = QMessageBox.question(
            self,
            "Re-entrenar el clasificador",
            "Se van a entrenar y evaluar todos los modelos con la tabla de la cohorte.\n"
            "Tarda unos minutos.\n\n"
            "Con la misma tabla los resultados son idénticos a los guardados: solo hace falta "
            "si cambió la tabla de la cohorte.\n\n¿Continuar?"
        )
        if respuesta != QMessageBox.Yes:
            return
        self.texto_salida.clear()
        self.pestanas.setCurrentIndex(0)
        self.panel_parametros.setEnabled(False)
        self.barra_progreso.setRange(0, 0)   # barra "ocupada", sin porcentaje
        self.etiqueta_etapa.setText("Entrenando el clasificador...")
        self.statusBar().showMessage("Entrenando el clasificador...")

        self.hilo = QThread()
        self.trabajador = TrabajadorClasificador()
        self.trabajador.moveToThread(self.hilo)
        self.hilo.started.connect(self.trabajador.ejecutar)
        self.trabajador.texto_emitido.connect(self._agregar_texto)
        self.trabajador.terminado.connect(self._al_terminar_reentrenar)
        self.trabajador.fallo.connect(self._al_fallar)
        self.trabajador.terminado.connect(self.hilo.quit)
        self.trabajador.fallo.connect(self.hilo.quit)
        self.hilo.finished.connect(self._al_finalizar_hilo)
        self.hilo.start()

    def _al_terminar_reentrenar(self, carpeta, duracion):
        self.barra_progreso.setRange(0, 1)
        self.barra_progreso.setValue(1)
        self._actualizar_pestana_clasificacion()
        self.panel_parametros.actualizar_estado_modelo()
        self.pestanas.setCurrentWidget(self.pestana_clasificacion)
        self.etiqueta_etapa.setText("Clasificador entrenado.")
        self.statusBar().showMessage(f"Clasificador entrenado en {duracion / 60:.1f} min. Resultados en {carpeta}")

    def _al_finalizar_hilo(self):
        self.trabajador.deleteLater()
        self.hilo.deleteLater()
        self.trabajador = None
        self.hilo = None
        self.panel_parametros.setEnabled(True)

    def closeEvent(self, evento):
        if self.hilo is not None and self.hilo.isRunning():
            QMessageBox.information(
                self,
                "Procesamiento en curso",
                "Esperá a que termine el procesamiento antes de cerrar la ventana."
            )
            evento.ignore()
            return
        evento.accept()


def main():
    app = QApplication(sys.argv)
    Estilo.aplicar_estilo(app)
    ventana = VentanaPrincipal()
    ventana.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()