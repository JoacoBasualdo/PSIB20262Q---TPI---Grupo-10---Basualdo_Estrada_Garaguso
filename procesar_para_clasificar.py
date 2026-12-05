# =============================================================================
# PROCESAMIENTO DE LA COHORTE (150 sujetos de OASIS-2) PARA EL CLASIFICADOR
# =============================================================================
# Cada integrante corre su parte en su computadora y la deja andando:
#
#   1. Cambiar PARTE (abajo): Joaquín = 1, Bautista = 2, Facundo = 3.
#   2. Dejar en la carpeta Dataset/ los dos archivos, SIN descomprimir:
#         Dataset/OAS2_RAW_PART1.tar.gz
#         Dataset/OAS2_RAW_PART2.tar.gz
#         Dataset/oasis_longitudinal_demographics.xlsx
#   3. Desde la carpeta del repo:  python procesar_cohorte.py
#
# Qué hace:
#   - Arma la lista de los 150 sujetos desde el Excel y se queda con su parte (~50).
#   - Extrae de los .tar.gz SOLO la primera visita de esos sujetos, comprimida sin
#     pérdida (.nii.gz). Si ya estaba extraída, no la vuelve a extraer.
#   - Procesa cada visita con el MISMO código que main.py (procesar_paciente), pero sin
#     figuras ni PDF, así va más rápido.
#   - Guarda cada sujeto apenas termina en Resultados/Cohorte/caracteristicas_parteN.csv.
#     Si se corta (luz, Ctrl+C, se apagó la compu), al volver a correrlo sigue desde
#     donde quedó.
#   - Si un sujeto falla, lo anota en Resultados/Cohorte/errores_parteN.csv y sigue.
#
# Al final, uno solo pone MODO = "juntar" y lo corre: une las 3 partes en
# Resultados/Cohorte/caracteristicas_cohorte.csv (la tabla del clasificador).

import os
import sys
import time
import shutil
import traceback
from datetime import datetime

import numpy as np
import pandas as pd

# ------------------------------- PARÁMETROS -------------------------------
PARTE = 3                 # Joaquín = 1, Bautista = 2, Facundo = 3
CANTIDAD_PARTES = 3
MODO = "procesar"         # "procesar" = procesar mi parte | "juntar" = unir las 3 partes
VISITAS_POR_SUJETO = 1    # 1 = solo la primera visita (alternativa 1 del anteproyecto)
REINTENTAR_ERRORES = True # al volver a correr, reintenta los sujetos que fallaron
ESPACIO_POR_VISITA_GB = 0.05   # estimación con margen (cada visita comprimida ocupa ~20-30 MB)
# ---------------------------------------------------------------------------

# Todo se busca respecto de la carpeta del repo, aunque se corra desde otro lado
CARPETA_REPO = os.path.dirname(os.path.abspath(__file__))
os.chdir(CARPETA_REPO)
sys.path.insert(0, CARPETA_REPO)

import main as pipeline  # noqa: E402  (mismo procesamiento que main.py)
from Funciones.Lectura import buscar_carpeta_visita, listar_adquisiciones  # noqa: E402
from Funciones import Descarga, Reporte  # noqa: E402

CARPETA_COHORTE = os.path.join(pipeline.RUTA_RESULTADOS, "Cohorte")
ARCHIVOS_TAR = [os.path.join(pipeline.RUTA_DATASET, f"OAS2_RAW_PART{n}.tar.gz") for n in (1, 2)]


def ruta_caracteristicas(parte):
    return os.path.join(CARPETA_COHORTE, f"caracteristicas_parte{parte}.csv")


def ruta_errores(parte):
    return os.path.join(CARPETA_COHORTE, f"errores_parte{parte}.csv")


# Lista de sujetos de esta parte. Se ordenan por ID y se cortan en partes seguidas
# (la parte 1 tiene los primeros ~50, etc.). Así las 3 compus arman siempre las mismas
# listas sin ponerse de acuerdo.
def sujetos_de_la_parte(datos, parte, cantidad_partes):
    sujetos = sorted(datos["Subject ID"].unique())
    return list(np.array_split(np.array(sujetos), cantidad_partes)[parte - 1])


def visitas_de(datos, sujeto):
    filas = datos[datos["Subject ID"] == sujeto].sort_values("Visit")
    return list(filas["MRI ID"].head(VISITAS_POR_SUJETO))


def visita_extraida(mri_id):
    carpeta = buscar_carpeta_visita(pipeline.RUTA_DATASET, mri_id)
    return carpeta is not None and len(listar_adquisiciones(carpeta)) > 0


def formato_tiempo(segundos):
    horas, resto = divmod(int(segundos), 3600)
    return f"{horas} h {resto // 60:02d} min" if horas else f"{resto // 60} min {resto % 60:02d} s"


# ---------------------------------------------------------------------------
# 1. EXTRACCIÓN
# ---------------------------------------------------------------------------
def extraer_lo_que_falta(visitas):
    faltan = [v for v in visitas if not visita_extraida(v)]
    if not faltan:
        print("Todas las visitas de esta parte ya están extraídas.")
        return

    print(f"Faltan extraer {len(faltan)} visitas.")

    # Control de espacio en disco antes de empezar
    libre_gb = shutil.disk_usage(pipeline.RUTA_DATASET).free / 1024 ** 3
    necesario_gb = len(faltan) * ESPACIO_POR_VISITA_GB + 1.0
    print(f"Espacio libre en disco: {libre_gb:.1f} GB (se necesitan ~{necesario_gb:.1f} GB)")
    if libre_gb < necesario_gb:
        sys.exit("No hay espacio suficiente. Liberá espacio y volvé a correr.")

    for ruta_tar in ARCHIVOS_TAR:
        faltan = [v for v in faltan if not visita_extraida(v)]
        if not faltan:
            break
        if not os.path.isfile(ruta_tar):
            sys.exit(f"No se encontró {ruta_tar}. Copiar los dos .tar.gz a la carpeta Dataset.")
        if os.path.exists(ruta_tar + ".aria2"):
            sys.exit(f"{ruta_tar} todavía se está descargando (existe el .aria2).")
        Descarga.extraer_visitas_comprimidas(ruta_tar, faltan, pipeline.RUTA_DATASET)

    faltan = [v for v in visitas if not visita_extraida(v)]
    if faltan:
        print(f"AVISO: no se encontraron en los .tar.gz: {faltan}. Esos sujetos se saltean.")


# ---------------------------------------------------------------------------
# 2. PROCESAMIENTO
# ---------------------------------------------------------------------------
def anotar_error(parte, sujeto, mri_id, error):
    fila = pd.DataFrame([{
        "paciente": sujeto,
        "mri_id": mri_id,
        "error": f"{type(error).__name__}: {error}",
        "fecha": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }])
    ruta = ruta_errores(parte)
    fila.to_csv(ruta, mode="a", header=not os.path.exists(ruta), index=False)


# Datos del Excel que no están en la fila de procesar_paciente y le sirven al clasificador
def datos_demograficos(datos, mri_id):
    fila = datos[datos["MRI ID"] == mri_id].iloc[0]
    return {"sexo": fila["M/F"], "educacion": fila["EDUC"], "ses": fila["SES"]}


def procesar_parte(parte):
    os.makedirs(CARPETA_COHORTE, exist_ok=True)
    datos = pd.read_excel(pipeline.RUTA_DATOS_CLINICOS)
    sujetos = sujetos_de_la_parte(datos, parte, CANTIDAD_PARTES)
    visitas = [v for s in sujetos for v in visitas_de(datos, s)]

    print(f"===== PARTE {parte} de {CANTIDAD_PARTES}: {len(sujetos)} sujetos "
          f"({sujetos[0]} a {sujetos[-1]}), {len(visitas)} visitas =====")

    extraer_lo_que_falta(visitas)

    # Lo que ya está hecho (para seguir desde donde quedó)
    ruta_csv = ruta_caracteristicas(parte)
    tabla = pd.read_csv(ruta_csv) if os.path.exists(ruta_csv) else pd.DataFrame()
    hechas = set(tabla["mri_id"]) if not tabla.empty else set()
    fallidas = set()
    if not REINTENTAR_ERRORES and os.path.exists(ruta_errores(parte)):
        fallidas = set(pd.read_csv(ruta_errores(parte))["mri_id"])

    pendientes = [s for s in sujetos
                  if any(v not in hechas and v not in fallidas and visita_extraida(v)
                         for v in visitas_de(datos, s))]
    print(f"\nYa procesados: {len(hechas)} visitas. Pendientes: {len(pendientes)} sujetos.\n")

    tiempos = []
    for k, sujeto in enumerate(pendientes, start=1):
        print(f"\n########## [{k}/{len(pendientes)}] {sujeto} ##########", flush=True)
        inicio = time.time()
        try:
            filas = pipeline.procesar_paciente(sujeto, cantidad_visitas=VISITAS_POR_SUJETO,
                                               guardar_pdf=False, generar_figuras=False)
            if not filas:
                raise RuntimeError("no se pudo procesar ninguna visita")
            for fila in filas:
                fila.update(datos_demograficos(datos, fila["mri_id"]))
                fila["parte"] = parte
            nuevas = pd.DataFrame(filas)
            tabla = nuevas if tabla.empty else pd.concat([tabla, nuevas], ignore_index=True)
            tabla.to_csv(ruta_csv, index=False)   # se guarda después de CADA sujeto
        except KeyboardInterrupt:
            raise
        except Exception as error:
            sys.stdout = Reporte._consola
            print(f"ERROR en {sujeto}: {error}")
            traceback.print_exc()
            anotar_error(parte, sujeto, visitas_de(datos, sujeto)[0], error)
        finally:
            sys.stdout = Reporte._consola   # procesar_paciente redirige la salida para el PDF

        tiempos.append(time.time() - inicio)
        promedio = np.mean(tiempos)
        restante = promedio * (len(pendientes) - k)
        print(f"Tiempo de {sujeto}: {formato_tiempo(tiempos[-1])}  |  promedio por sujeto: "
              f"{formato_tiempo(promedio)}  |  falta aprox.: {formato_tiempo(restante)}", flush=True)

    print(f"\n===== PARTE {parte} TERMINADA =====")
    print(f"Visitas procesadas: {len(tabla)}  ->  {ruta_csv}")
    if os.path.exists(ruta_errores(parte)):
        errores = pd.read_csv(ruta_errores(parte))
        print(f"Errores registrados: {len(errores)}  ->  {ruta_errores(parte)}")
        print("(Si se arregla la causa, volver a correr: se reintentan solos.)")


# ---------------------------------------------------------------------------
# 3. JUNTAR LAS PARTES
# ---------------------------------------------------------------------------
def juntar_partes():
    tablas = []
    for parte in range(1, CANTIDAD_PARTES + 1):
        ruta = ruta_caracteristicas(parte)
        if os.path.exists(ruta):
            tabla = pd.read_csv(ruta)
            print(f"Parte {parte}: {len(tabla)} visitas")
            tablas.append(tabla)
        else:
            print(f"Parte {parte}: FALTA {ruta}")
    if not tablas:
        sys.exit("No hay ninguna parte para juntar.")

    cohorte = pd.concat(tablas, ignore_index=True).drop_duplicates(subset="mri_id", keep="last")
    datos = pd.read_excel(pipeline.RUTA_DATOS_CLINICOS)
    esperadas = sum(len(visitas_de(datos, s)) for s in datos["Subject ID"].unique())
    ruta = os.path.join(CARPETA_COHORTE, "caracteristicas_cohorte.csv")
    cohorte.to_csv(ruta, index=False)

    print(f"\nTabla de la cohorte: {len(cohorte)} de {esperadas} visitas esperadas -> {ruta}")
    print("Sujetos por CDR:")
    print(cohorte["cdr"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    if MODO == "juntar":
        juntar_partes()
    else:
        if PARTE not in range(1, CANTIDAD_PARTES + 1):
            sys.exit(f"PARTE tiene que ser un número entre 1 y {CANTIDAD_PARTES}.")
        try:
            procesar_parte(PARTE)
        except KeyboardInterrupt:
            sys.stdout = Reporte._consola
            print("\nInterrumpido. Lo procesado quedó guardado; al volver a correr sigue desde acá.")