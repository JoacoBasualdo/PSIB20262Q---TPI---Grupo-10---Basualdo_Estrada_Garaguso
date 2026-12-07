# =============================================================================
# INTERPRETACIÓN
# =============================================================================
# A partir de la tabla de volúmenes por visita (Resultados/volumenes.csv) calcula cómo
# cambia cada paciente en el tiempo:
#   - Volumen cerebral: cambio desde MR1 y entre visitas, tasas en ml/año.
#   - Ventrículos: cambio desde MR1 (ml, % y fracción ventricular).
#   - Relación con la clínica: CDR y MMSE junto con los cambios morfológicos.
#   - Textura del tejido periventricular: cambio de cada característica desde MR1
#     (GLCM 2D, GLCM 3D sin borde y wavelets).
#   - Hipocampo: volumen, fracción y ocupación en cada visita y tasa de cambio.
#   - Variación del umbral de k-medias entre visitas.
# No procesa imágenes: solo trabaja sobre la tabla. Los gráficos están en Visualizacion.py.

import numpy as np
import pandas as pd


# Valor de una columna en la primera y la última visita (o NaN si la columna no está)
def _primera_y_ultima(visitas, columna):
    if columna not in visitas.columns:
        return np.nan, np.nan
    return round(float(visitas[columna].iloc[0]), 3), round(float(visitas[columna].iloc[-1]), 3)


# ============================================================
# VOLUMEN CEREBRAL
# ============================================================

def calcular_evolucion(datos):
    """
    Calcula la evolución del volumen cerebral para cada paciente,
    comparando cada visita con la inicial y con la anterior.
    """

    tabla = datos.copy()

    # Ordenar las visitas cronológicamente
    tabla = tabla.sort_values(
        ["paciente", "anios_desde_primera", "visita"]
    ).reset_index(drop=True)

    grupos = tabla.groupby("paciente", sort=False)

    volumen = tabla["volumen_tejido_ml"].astype(float)
    tiempo = tabla["anios_desde_primera"].astype(float)

    # Valores correspondientes a la primera visita
    volumen_inicial = grupos["volumen_tejido_ml"].transform("first")
    tiempo_inicial = grupos["anios_desde_primera"].transform("first")

    # Valores de la visita anterior
    volumen_anterior = grupos["volumen_tejido_ml"].shift(1)
    tiempo_anterior = grupos["anios_desde_primera"].shift(1)

    # --------------------------------------------------------
    # CAMBIOS RESPECTO DE LA PRIMERA VISITA
    # --------------------------------------------------------

    tabla["cambio_desde_inicio_ml"] = (
        volumen - volumen_inicial
    )

    tabla["cambio_desde_inicio_pct"] = (
        100 * (volumen - volumen_inicial) / volumen_inicial
    )

    # --------------------------------------------------------
    # CAMBIOS ENTRE VISITAS CONSECUTIVAS
    # --------------------------------------------------------

    tabla["cambio_desde_anterior_ml"] = (
        volumen - volumen_anterior
    )

    tabla["cambio_desde_anterior_pct"] = (
        100 * (volumen - volumen_anterior) / volumen_anterior
    )

    # --------------------------------------------------------
    # TASA DE CAMBIO EN mL/AÑO
    # --------------------------------------------------------

    intervalo = tiempo - tiempo_anterior

    tabla["tasa_intervalo_ml_anio"] = np.where(
        intervalo > 0,
        (volumen - volumen_anterior) / intervalo,
        np.nan
    )

    # Tasa promedio desde la primera visita
    duracion = tiempo - tiempo_inicial

    tabla["tasa_promedio_desde_inicio_ml_anio"] = np.where(
        duracion > 0,
        (volumen - volumen_inicial) / duracion,
        np.nan
    )

    # --------------------------------------------------------
    # COMPARACIÓN CON nWBV DE OASIS-2
    # --------------------------------------------------------

    nwbv = tabla["nwbv_oasis"].astype(float)

    nwbv_inicial = grupos["nwbv_oasis"].transform("first")

    tabla["cambio_relativo_nwbv_oasis_pct"] = (
        100 * (nwbv - nwbv_inicial) / nwbv_inicial
    )

    return tabla


def resumir_pacientes(evolucion):
    """
    Genera un resumen de la evolución de cada paciente
    entre la primera y la última visita.
    """

    filas = []

    for paciente, grupo in evolucion.groupby("paciente"):

        grupo = grupo.sort_values("anios_desde_primera")

        primera = grupo.iloc[0]
        ultima = grupo.iloc[-1]

        volumen_inicial = primera["volumen_tejido_ml"]
        volumen_final = ultima["volumen_tejido_ml"]

        anios = (
            ultima["anios_desde_primera"]
            - primera["anios_desde_primera"]
        )

        cambio_ml = volumen_final - volumen_inicial

        cambio_pct = (
            100 * cambio_ml / volumen_inicial
        )

        tasa_anual = (
            cambio_ml / anios if anios > 0 else np.nan
        )

        filas.append({
            "paciente": paciente,
            "grupo": primera["grupo"],
            "cantidad_visitas": len(grupo),
            "anios_seguimiento": anios,
            "volumen_inicial_ml": volumen_inicial,
            "volumen_final_ml": volumen_final,
            "cambio_total_ml": cambio_ml,
            "cambio_total_pct": cambio_pct,
            "tasa_promedio_ml_anio": tasa_anual,
            "nwbv_oasis_inicial": primera["nwbv_oasis"],
            "nwbv_oasis_final": ultima["nwbv_oasis"],
            "cdr_inicial": primera["cdr"],
            "cdr_final": ultima["cdr"],
            "mmse_inicial": primera["mmse"],
            "mmse_final": ultima["mmse"]
        })

    return pd.DataFrame(filas)


# ============================================================
# VENTRÍCULOS
# ============================================================

def calcular_cambios_ventriculares(datos):

    tabla = datos.copy().sort_values(
        ["paciente", "anios_desde_primera", "visita"]
    ).reset_index(drop=True)

    grupos = tabla.groupby(
        "paciente",
        sort=False
    )

    # No saltarse el NaN de MR1: una referencia inválida no debe sustituirse
    # silenciosamente por MR2 al comparar las visitas.
    inicial_vent = grupos[
        "volumen_ventricular_ml"
    ].transform(
        lambda x: x.iloc[0]
    )

    inicial_cerebro = grupos[
        "volumen_tejido_ml"
    ].transform("first")

    tiempo = (
        tabla["anios_desde_primera"]
        - grupos["anios_desde_primera"].transform("first")
    )

    tabla["cambio_ventricular_ml"] = (
        tabla["volumen_ventricular_ml"]
        - inicial_vent
    )

    tabla["cambio_ventricular_pct"] = np.where(
        inicial_vent > 0,
        100 * tabla["cambio_ventricular_ml"] / inicial_vent,
        np.nan
    )

    tabla["cambio_cerebral_pct"] = np.where(
        inicial_cerebro > 0,
        100 * (
            tabla["volumen_tejido_ml"] - inicial_cerebro
        ) / inicial_cerebro,
        np.nan
    )

    tabla["tasa_ventricular_ml_anio"] = np.where(
        tiempo > 0,
        tabla["cambio_ventricular_ml"]
        / tiempo.replace(0, np.nan),
        np.nan
    )

    # Fracción ventricular (ventrículos / zona intracraneal, en %): cambio en puntos
    # porcentuales desde MR1. Permite comparar pacientes con cabezas de distinto tamaño.
    if "fraccion_ventricular_pct" in tabla.columns:
        fraccion_inicial = grupos["fraccion_ventricular_pct"].transform(lambda x: x.iloc[0])
        tabla["cambio_fraccion_ventricular_puntos"] = (
            tabla["fraccion_ventricular_pct"] - fraccion_inicial
        )

    return tabla


# ============================================================
# ANÁLISIS MORFOLÓGICO Y CLÍNICO LONGITUDINAL
# ============================================================

def analizar_evolucion_clinica(datos):
    """
    Compara la evolución del volumen cerebral, los candidatos
    ventriculares y los indicadores clínicos CDR y MMSE.

    Devuelve una tabla por visita y un resumen por paciente. Los gráficos
    los arma Visualizacion.graficar_analisis_clinico y el guardado main.py.
    """

    requeridas = {
        "paciente", "grupo", "visita", "anios_desde_primera",
        "volumen_tejido_ml", "volumen_ventricular_ml",
        "nwbv_oasis", "cdr", "mmse"
    }

    faltantes = requeridas - set(datos.columns)

    if faltantes:
        raise ValueError(
            f"Faltan columnas: {sorted(faltantes)}. "
            "Ejecutar primero la segmentación ventricular."
        )

    tabla = datos.copy().sort_values(
        ["paciente", "anios_desde_primera", "visita"]
    ).reset_index(drop=True)

    columnas_numericas = [
        "anios_desde_primera",
        "volumen_tejido_ml",
        "volumen_ventricular_ml",
        "nwbv_oasis",
        "cdr",
        "mmse"
    ]

    for columna in columnas_numericas:
        tabla[columna] = pd.to_numeric(
            tabla[columna], errors="coerce"
        )

    resultados = []
    resumen = []

    # --------------------------------------------------------
    # COMPARACIÓN LONGITUDINAL POR PACIENTE
    # --------------------------------------------------------

    for paciente, visitas in tabla.groupby("paciente", sort=False):

        visitas = visitas.copy().sort_values(
            "anios_desde_primera"
        )

        primera = visitas.iloc[0]
        ultima = visitas.iloc[-1]

        tiempo = visitas["anios_desde_primera"]

        duracion = float(
            tiempo.iloc[-1] - tiempo.iloc[0]
        )

        # Primera visita como referencia
        cerebro_0 = float(primera["volumen_tejido_ml"])
        ventriculos_0 = float(primera["volumen_ventricular_ml"])
        nwbv_0 = float(primera["nwbv_oasis"])

        # ----------------------------------------------------
        # CAMBIOS DEL VOLUMEN CEREBRAL
        # ----------------------------------------------------

        visitas["cambio_cerebral_ml"] = (
            visitas["volumen_tejido_ml"] - cerebro_0
        )

        visitas["cambio_cerebral_pct"] = (
            100 * visitas["cambio_cerebral_ml"] / cerebro_0
            if np.isfinite(cerebro_0) and cerebro_0 > 0
            else np.nan
        )

        # ----------------------------------------------------
        # CAMBIOS DEL VOLUMEN VENTRICULAR
        # ----------------------------------------------------

        visitas["cambio_ventricular_ml"] = (
            visitas["volumen_ventricular_ml"] - ventriculos_0
            if np.isfinite(ventriculos_0) and ventriculos_0 > 0
            else np.nan
        )

        visitas["cambio_ventricular_pct"] = (
            100 * visitas["cambio_ventricular_ml"] / ventriculos_0
            if np.isfinite(ventriculos_0) and ventriculos_0 > 0
            else np.nan
        )

        # ----------------------------------------------------
        # COMPARACIÓN CON nWBV DE OASIS
        # ----------------------------------------------------

        visitas["cambio_nwbv_oasis_pct"] = (
            100 * (visitas["nwbv_oasis"] - nwbv_0) / nwbv_0
            if np.isfinite(nwbv_0) and nwbv_0 > 0
            else np.nan
        )

        # ----------------------------------------------------
        # EVOLUCIÓN CLÍNICA
        # ----------------------------------------------------

        visitas["cambio_cdr"] = (
            visitas["cdr"] - primera["cdr"]
        )

        visitas["cambio_mmse_puntos"] = (
            visitas["mmse"] - primera["mmse"]
        )

        # ----------------------------------------------------
        # RELACIÓN ENTRE CEREBRO Y VENTRÍCULOS
        # ----------------------------------------------------

        cambio_cerebro = float(
            visitas["cambio_cerebral_ml"].iloc[-1]
        )

        cambio_vent = float(
            visitas["cambio_ventricular_ml"].iloc[-1]
        )

        if not np.isfinite(cambio_vent):
            patron = "No evaluable: volumen ventricular inicial inválido"

        elif cambio_cerebro < 0 and cambio_vent > 0:
            patron = "Menor volumen cerebral y mayor volumen ventricular"

        elif cambio_cerebro >= 0 and cambio_vent <= 0:
            patron = "Sin patrón de atrofia global y expansión ventricular"

        else:
            patron = "Cambios morfológicos no concordantes"

        # ----------------------------------------------------
        # RESUMEN POR PACIENTE
        # ----------------------------------------------------

        resumen.append({
            "paciente": paciente,
            "grupo": primera["grupo"],
            "visitas": len(visitas),
            "anios_seguimiento": round(duracion, 3),
            "cambio_cerebral_ml": round(cambio_cerebro, 2),
            "cambio_cerebral_pct": round(
                float(visitas["cambio_cerebral_pct"].iloc[-1]), 2
            ),
            "cambio_ventricular_ml": (
                round(cambio_vent, 2)
                if np.isfinite(cambio_vent) else np.nan
            ),
            "cambio_ventricular_pct": (
                round(float(visitas["cambio_ventricular_pct"].iloc[-1]), 2)
                if np.isfinite(visitas["cambio_ventricular_pct"].iloc[-1])
                else np.nan
            ),
            "cdr_inicial": primera["cdr"],
            "cdr_final": ultima["cdr"],
            "cambio_cdr": ultima["cdr"] - primera["cdr"],
            "mmse_inicial": primera["mmse"],
            "mmse_final": ultima["mmse"],
            "cambio_mmse_puntos": ultima["mmse"] - primera["mmse"],
            "fraccion_ventricular_inicial_pct": _primera_y_ultima(visitas, "fraccion_ventricular_pct")[0],
            "fraccion_ventricular_final_pct": _primera_y_ultima(visitas, "fraccion_ventricular_pct")[1],
            "patron_morfologico": patron,
            "ventriculos_sin_validar": True
        })

        resultados.append(visitas)

    # --------------------------------------------------------
    # GUARDAR RESULTADOS
    # --------------------------------------------------------

    detalle = pd.concat(resultados, ignore_index=True)
    resumen = pd.DataFrame(resumen)

    return detalle, resumen


# ============================================================
# TEXTURA DEL TEJIDO PERIVENTRICULAR
# ============================================================

# Para cada característica de textura (columnas '<prefijo><caracteristica>' de la tabla):
#   - cambio desde MR1 en % (cambio_<caracteristica>_pct)
#   - tasa de cambio en % por año, como pendiente de la recta sobre todas las visitas
#     dividida por el valor de MR1 (tasa_<caracteristica>_pct_anio)
# prefijo: "textura_" (GLCM 2D), "textura3d_" (GLCM 3D sin borde) o "wavelet_".
# Devuelve la tabla por visita con los cambios y un resumen por paciente con las tasas.
def calcular_cambios_textura(datos, caracteristicas=("contraste", "homogeneidad", "energia",
                                                     "correlacion", "entropia"), prefijo="textura_"):
    columnas = [f"{prefijo}{c}" for c in caracteristicas if f"{prefijo}{c}" in datos.columns]
    tabla = datos.copy().sort_values(["paciente", "anios_desde_primera", "visita"]).reset_index(drop=True)
    grupos = tabla.groupby("paciente", sort=False)

    for columna in columnas:
        nombre = columna[len(prefijo):]
        inicial = grupos[columna].transform(lambda x: x.iloc[0])
        tabla[f"cambio_{nombre}_pct"] = np.where(
            np.isfinite(inicial) & (inicial != 0),
            100 * (tabla[columna] - inicial) / inicial,
            np.nan
        )

    resumen = []
    for paciente, visitas in tabla.groupby("paciente", sort=False):
        fila = {
            "paciente": paciente,
            "grupo": visitas["grupo"].iloc[0],
            "visitas": len(visitas),
            "anios_seguimiento": round(float(visitas["anios_desde_primera"].max()), 2),
        }
        for columna in columnas:
            nombre = columna[len(prefijo):]
            validas = visitas[np.isfinite(visitas[columna])]
            if len(validas) >= 2 and validas[columna].iloc[0] != 0:
                pendiente = np.polyfit(validas["anios_desde_primera"], validas[columna], 1)[0]
                fila[f"tasa_{nombre}_pct_anio"] = round(100 * pendiente / validas[columna].iloc[0], 2)
            else:
                fila[f"tasa_{nombre}_pct_anio"] = np.nan
        resumen.append(fila)

    return tabla, pd.DataFrame(resumen)
# =============================================================================
# VARIACIÓN DEL UMBRAL DE K-MEDIAS ENTRE VISITAS
# =============================================================================
# El umbral que separa tejido de LCR se calcula de nuevo en cada visita. Si se mueve, el
# cerebro puede "achicarse" o "agrandarse" sin que haya cambiado nada: cambió la regla.
# Para medir cuánto pesa eso, cada visita se midió también con el umbral de la PRIMERA
# visita (columna volumen_tejido_umbral_fijo_ml, "la misma balanza") y se comparan las
# tasas de atrofia de las dos formas:
#   - si dan parecido, el cambio de umbral no está metiendo error;
#   - si dan distinto, parte de la atrofia medida se debe al umbral.
#
# Para saber POR QUÉ se movió el umbral se usan los centros del k-medias (brillo medio de
# cada clase). El umbral es el punto medio entre el centro oscuro (LCR) y el gris:
#   umbral = (centro_oscuro + centro_gris) / 2
# El centro de la sustancia blanca no interviene en el umbral, así que sirve de testigo:
#   - si la blanca se mueve igual que el umbral, se aclaró u oscureció TODA la imagen y el
#     umbral se movió con razón (el umbral fijo sería el equivocado);
#   - si la blanca queda quieta y el umbral se mueve, el cambio viene de las clases que lo
#     definen (por ejemplo, más LCR por atrofia cambia el promedio de la clase oscura).

# Pendiente de la recta (valor vs. años) como % por año del valor de la primera visita.
def _tasa_pct_anio(anios, valores):
    anios = np.asarray(anios, dtype=float)
    valores = np.asarray(valores, dtype=float)
    validos = np.isfinite(anios) & np.isfinite(valores)
    if validos.sum() < 2 or valores[validos][0] == 0:
        return np.nan
    pendiente = np.polyfit(anios[validos], valores[validos], 1)[0]
    return 100.0 * pendiente / valores[validos][0]


# Devuelve dos tablas:
#   por_visita: umbral y volumen de tejido (umbral propio y umbral fijo) en cada visita.
#   resumen:    por paciente, cuánto varió el umbral y las dos tasas de atrofia.
def analizar_variacion_umbral(datos):
    filas_visita = []
    filas_resumen = []

    for paciente, visitas in datos.groupby("paciente", sort=False):
        visitas = visitas.sort_values("anios_desde_primera")
        anios = visitas["anios_desde_primera"].to_numpy(dtype=float)
        umbral = visitas["umbral_tejido"].to_numpy(dtype=float)
        propio = visitas["volumen_tejido_ml"].to_numpy(dtype=float)
        fijo = visitas["volumen_tejido_umbral_fijo_ml"].to_numpy(dtype=float)

        for k, (_, fila) in enumerate(visitas.iterrows()):
            filas_visita.append({
                "paciente": paciente,
                "grupo": fila["grupo"],
                "visita": int(fila["visita"]),
                "anios_desde_primera": anios[k],
                "umbral_tejido": umbral[k],
                "cambio_umbral": umbral[k] - umbral[0],
                "volumen_tejido_ml": propio[k],
                "volumen_tejido_umbral_fijo_ml": fijo[k],
                "diferencia_ml": propio[k] - fijo[k],
                "diferencia_pct": 100.0 * (propio[k] - fijo[k]) / fijo[k] if fijo[k] > 0 else np.nan,
            })
            for clase in ("oscuro", "gris", "blanca"):
                columna = f"centro_{clase}"
                if columna in visitas.columns:
                    valores = visitas[columna].to_numpy(dtype=float)
                    filas_visita[-1][columna] = valores[k]
                    filas_visita[-1][f"cambio_{columna}"] = valores[k] - valores[0]

        tasa_propio = _tasa_pct_anio(anios, propio)
        tasa_fijo = _tasa_pct_anio(anios, fijo)
        media = float(np.mean(umbral))
        pendiente_umbral = float(np.polyfit(anios, umbral, 1)[0]) if len(umbral) >= 2 else np.nan

        # Testigo: ¿el centro de la blanca acompaña al umbral? (correlación entre visitas)
        correlacion_blanca = np.nan
        if "centro_blanca" in visitas.columns and len(visitas) >= 3:
            blanca = visitas["centro_blanca"].to_numpy(dtype=float)
            if np.std(blanca) > 0 and np.std(umbral) > 0:
                correlacion_blanca = float(np.corrcoef(umbral, blanca)[0, 1])

        filas_resumen.append({
            "paciente": paciente,
            "grupo": visitas["grupo"].iloc[0],
            "visitas": len(visitas),
            "umbral_inicial": umbral[0],
            "umbral_medio": media,
            "umbral_desvio": float(np.std(umbral, ddof=1)) if len(umbral) >= 2 else np.nan,
            "umbral_rango": float(umbral.max() - umbral.min()),
            "umbral_cv_pct": 100.0 * float(np.std(umbral, ddof=1)) / media if len(umbral) >= 2 and media > 0 else np.nan,
            "tendencia_umbral_por_anio": pendiente_umbral,
            "tasa_atrofia_umbral_propio_pct_anio": tasa_propio,
            "tasa_atrofia_umbral_fijo_pct_anio": tasa_fijo,
            # Diferencia entre las dos tasas (puntos porcentuales por año): lo que "aporta" el umbral
            "diferencia_tasas_pp_anio": tasa_propio - tasa_fijo,
            "correlacion_umbral_blanca": correlacion_blanca,
        })

    return pd.DataFrame(filas_visita), pd.DataFrame(filas_resumen)


# ============================================================
# HIPOCAMPO
# ============================================================

# Evolución del hipocampo en cada paciente:
#   por_visita: volumen izquierdo, derecho y total, fracción y ocupación, y el cambio del
#               volumen total desde MR1 (en %).
#   resumen:    tasa de cambio por año (regresión lineal sobre todas las visitas, en % del
#               valor de MR1) del volumen total, de la fracción y de la ocupación.
def calcular_evolucion_hipocampo(datos):
    columnas = ["volumen_hipocampo_izquierdo_ml", "volumen_hipocampo_derecho_ml", "volumen_hipocampo_ml",
                "fraccion_hipocampal_pct", "ocupacion_hipocampal"]
    presentes = [c for c in columnas if c in datos.columns]
    tabla = datos.copy().sort_values(["paciente", "anios_desde_primera", "visita"]).reset_index(drop=True)
    base = ["paciente", "grupo", "visita", "anios_desde_primera", "cdr", "mmse"]
    tabla = tabla[[c for c in base if c in tabla.columns] + presentes]
    grupos = tabla.groupby("paciente", sort=False)
    if "volumen_hipocampo_ml" in tabla.columns:
        inicial = grupos["volumen_hipocampo_ml"].transform(lambda x: x.iloc[0])
        tabla["cambio_hipocampo_pct"] = np.where(inicial > 0, 100 * (tabla["volumen_hipocampo_ml"] - inicial) / inicial, np.nan)

    resumen = []
    for paciente, visitas in tabla.groupby("paciente", sort=False):
        fila = {"paciente": paciente, "grupo": visitas["grupo"].iloc[0], "visitas": len(visitas),
                "anios_seguimiento": round(float(visitas["anios_desde_primera"].max()), 2)}
        for columna, nombre in (("volumen_hipocampo_ml", "volumen"), ("fraccion_hipocampal_pct", "fraccion"),
                                ("ocupacion_hipocampal", "ocupacion")):
            if columna in visitas.columns:
                fila[f"{nombre}_inicial"] = round(float(visitas[columna].iloc[0]), 4)
                fila[f"{nombre}_final"] = round(float(visitas[columna].iloc[-1]), 4)
                tasa = _tasa_pct_anio(visitas["anios_desde_primera"], visitas[columna])
                fila[f"tasa_{nombre}_pct_anio"] = round(tasa, 2) if np.isfinite(tasa) else np.nan
        resumen.append(fila)
    return tabla, pd.DataFrame(resumen)