# =============================================================================
# DIAGNÓSTICO DE APOYO
# =============================================================================
# Usa los modelos que entrenó clasificador.py (Resultados/Clasificacion/modelo.joblib) para
# dar la probabilidad de demencia de UN paciente, a partir de las características de su
# primera visita (las mismas que mide main.py).
#
# Cuidado de honestidad: los pacientes de la interfaz son de OASIS, así que ya están en la
# cohorte con la que se entrenó.
#   - Si el sujeto fue de PRUEBA, el modelo no lo vio: se usa su predicción directa.
#   - Si fue de ENTRENAMIENTO, el modelo ya lo vio y su probabilidad saldría artificialmente
#     buena. Se usa en cambio la probabilidad de validación cruzada (calculada con el modelo
#     entrenado en las otras particiones, sin él), que guarda probabilidades_por_sujeto.csv.
#   - Si no está en la cohorte (sujeto nuevo), se usa la predicción directa.
#
# También arma los elementos de la pestaña "Clasificación" a partir de lo que guardó
# clasificador.py, sin volver a entrenar.

import os
import sys

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# La raíz del repo se agrega a la ruta de búsqueda por si este archivo se importa desde otra
# carpeta (por ejemplo Interfaz/). clasificador.py está en Funciones/ (si alguna vez se mueve a
# la raíz del repo, también se encuentra).
RAIZ_PROYECTO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RAIZ_PROYECTO not in sys.path:
    sys.path.insert(0, RAIZ_PROYECTO)

try:
    from Funciones import clasificador  # noqa: E402
except ImportError:
    import clasificador  # noqa: E402

# Modelo que define la clasificación del paciente: el de mejor desempeño en la prueba.
MODELO_PRINCIPAL = "MLP"
CANTIDAD_EN_FIGURA = 10   # variables más importantes que se muestran en la figura

ORIGENES = {
    "prueba": "El sujeto formó parte del conjunto de PRUEBA: el modelo no lo vio al entrenar.",
    "entrenamiento": ("El sujeto formó parte del conjunto de ENTRENAMIENTO. Para no mostrar una probabilidad "
                      "artificialmente buena, se muestra la calculada SIN él (validación cruzada)."),
    "nuevo": "El sujeto no está en la cohorte con la que se entrenó: es una predicción sobre un caso nuevo.",
}


def ruta_modelo(carpeta=clasificador.CARPETA_SALIDA):
    return os.path.join(carpeta, clasificador.NOMBRE_MODELO)


_cache = {}


# Se guarda en memoria y se vuelve a leer solo si el archivo cambió (por ejemplo, al re-entrenar)
def cargar_modelo(carpeta=clasificador.CARPETA_SALIDA):
    ruta = ruta_modelo(carpeta)
    if not os.path.exists(ruta):
        return None
    clave = (os.path.abspath(ruta), os.path.getmtime(ruta))
    if clave not in _cache:
        _cache.clear()
        _cache[clave] = joblib.load(ruta)
    return _cache[clave]


# Texto corto para el panel de la interfaz
def estado_modelo(carpeta=clasificador.CARPETA_SALIDA):
    paquete = cargar_modelo(carpeta)
    if paquete is None:
        return "No hay un modelo entrenado todavía."
    metrica = paquete["metricas"].get(MODELO_PRINCIPAL, {})
    auc = metrica.get("auc", np.nan)
    return (f"Modelo entrenado el {paquete['fecha']}\n"
            f"{MODELO_PRINCIPAL}: AUC en prueba = {auc:.2f}\n"
            f"{len(paquete['sujetos_entrenamiento'])} sujetos de entrenamiento, "
            f"{len(paquete['sujetos_prueba'])} de prueba")


def _importancia(paquete, carpeta, columnas):
    ruta = os.path.join(carpeta, "importancia_variables.csv")
    if os.path.exists(ruta):
        tabla = pd.read_csv(ruta, index_col=0)
        return tabla["permutacion_vc"].reindex(columnas)
    modelo = paquete["modelos"]["Random forest"]["modelo"]   # el MLP no estima importancias
    return pd.Series(modelo.named_steps["modelo"].feature_importances_, index=columnas)


# fila_paciente: diccionario o Serie con las columnas que devuelve procesar_paciente para la
# PRIMERA visita, más "sexo" ("M"/"F"). Devuelve None si no hay modelo entrenado.
def diagnosticar(fila_paciente, carpeta=clasificador.CARPETA_SALIDA, ruta_cohorte=clasificador.RUTA_CSV):
    paquete = cargar_modelo(carpeta)
    if paquete is None:
        return None

    paciente = clasificador.agregar_derivadas(pd.DataFrame([dict(fila_paciente)]))
    mri_id = paciente["mri_id"].iloc[0]
    if mri_id in paquete["sujetos_prueba"]:
        origen = "prueba"
    elif mri_id in paquete["sujetos_entrenamiento"]:
        origen = "entrenamiento"
    else:
        origen = "nuevo"

    # Probabilidad según cada modelo
    sin_ver = None
    if origen == "entrenamiento":
        ruta = os.path.join(carpeta, "probabilidades_por_sujeto.csv")
        if os.path.exists(ruta):
            tabla = pd.read_csv(ruta)
            filas = tabla[tabla["mri_id"] == mri_id]
            sin_ver = filas.iloc[0] if len(filas) else None
    probabilidades = {}
    for nombre, info in paquete["modelos"].items():
        if sin_ver is not None and nombre in sin_ver:
            probabilidades[nombre] = float(sin_ver[nombre])
        else:
            columnas = [c for c in info["columnas"]]
            datos = paciente.reindex(columns=columnas)   # si falta una columna queda NaN (se imputa)
            probabilidades[nombre] = float(info["modelo"].predict_proba(datos)[:, 1][0])
    if origen == "entrenamiento" and sin_ver is None:
        origen = "entrenamiento_sin_cv"

    # Todas las características del paciente, comparadas con la cohorte
    columnas = paquete["columnas"]
    importancia = _importancia(paquete, carpeta, columnas)
    cohorte = clasificador.leer_tabla(ruta_cohorte) if ruta_cohorte and os.path.exists(ruta_cohorte) else None
    filas = []
    for c in columnas:
        valor = paciente[c].iloc[0] if c in paciente else np.nan
        fila = {"variable": c, "familia": clasificador.familia_de(c), "valor": valor,
                "importancia": importancia.get(c, np.nan)}
        if cohorte is not None and c in cohorte:
            sanos = cohorte.loc[cohorte["demencia"] == 0, c].dropna()
            dementes = cohorte.loc[cohorte["demencia"] == 1, c].dropna()
            fila["mediana_sin_demencia"] = sanos.median()
            fila["mediana_con_demencia"] = dementes.median()
            # Qué porcentaje de los sanos tiene un valor más bajo que el paciente
            fila["percentil_en_sin_demencia"] = 100 * (sanos < valor).mean() if pd.notna(valor) and len(sanos) else np.nan
        filas.append(fila)
    caracteristicas = pd.DataFrame(filas).sort_values("importancia", ascending=False, na_position="last")

    umbral = paquete["umbral"]
    principal = probabilidades[MODELO_PRINCIPAL]
    return {
        "paciente": paciente["paciente"].iloc[0],
        "mri_id": mri_id,
        "origen": origen,
        "umbral": umbral,
        "modelo_principal": MODELO_PRINCIPAL,
        "probabilidad": principal,
        "clasificacion": "CON DEMENCIA" if principal >= umbral else "SIN DEMENCIA",
        "probabilidades": probabilidades,
        "caracteristicas": caracteristicas,
        "cohorte": cohorte,
        "clinicos": {k: paciente[k].iloc[0] for k in ("grupo", "edad", "cdr", "mmse", "sexo") if k in paciente},
        "fecha_modelo": paquete["fecha"],
    }


def imprimir_diagnostico(r):
    umbral = r["umbral"]
    print(f"Paciente {r['paciente']}  -  primera visita {r['mri_id']}")
    print(f"Modelo entrenado el {r['fecha_modelo']}")
    print()
    print(f"PROBABILIDAD DE DEMENCIA ({r['modelo_principal']}): {100 * r['probabilidad']:.0f} %"
          f"   ->   {r['clasificacion']}  (umbral {100 * umbral:.0f} %)")
    print()
    texto_origen = ORIGENES.get(r["origen"], "El sujeto fue de entrenamiento y no se encontró su probabilidad "
                                              "de validación cruzada: la probabilidad puede estar sobreestimada.")
    print(texto_origen)
    c = r["clinicos"]
    cdr = c.get("cdr", np.nan)
    real = "con demencia" if pd.notna(cdr) and cdr > 0 else "sin demencia"
    print(f"Diagnóstico real en OASIS: grupo {c.get('grupo', '?')}, CDR {cdr:g} ({real}), "
          f"MMSE {c.get('mmse', np.nan):g}, edad {c.get('edad', np.nan):g}, sexo {c.get('sexo', '?')}")
    print()
    print("Probabilidad de demencia según cada modelo:")
    for nombre, p in r["probabilidades"].items():
        print(f"  {nombre:26s} {100 * p:5.0f} %   {'con demencia' if p >= umbral else 'sin demencia'}")
    print()
    print("Herramienta de apoyo: no reemplaza el diagnóstico clínico.")
    print()
    print("Características del paciente (ordenadas por importancia según el random forest, el único modelo que la estima):")
    print("  percentil_en_sin_demencia = qué % de los sujetos sin demencia de la cohorte tiene un valor más bajo")
    tabla = r["caracteristicas"].copy()
    columnas = [c for c in ["variable", "familia", "valor", "mediana_sin_demencia", "mediana_con_demencia",
                            "percentil_en_sin_demencia", "importancia"] if c in tabla]
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(tabla[columnas].to_string(index=False, float_format=lambda v: f"{v:.4g}"))


# =============================================================================
# TODAS LAS VISITAS
# =============================================================================
# El modelo se entrenó con PRIMERAS visitas; en las siguientes se aplica igual (el paciente
# es más grande, así que es usarlo algo fuera de lo que aprendió). Para la primera visita se
# mantiene el cuidado de honestidad de diagnosticar(); en las demás se usa la predicción
# directa (si el sujeto fue de entrenamiento, el modelo conoce su primera visita).

COLOR_CON = "#c0392b"
COLOR_SIN = "#1e8449"


# filas: una por visita (las columnas de procesar_paciente, más "sexo").
# Devuelve None si no hay modelo entrenado.
def diagnosticar_visitas(filas, carpeta=clasificador.CARPETA_SALIDA, ruta_cohorte=clasificador.RUTA_CSV):
    paquete = cargar_modelo(carpeta)
    if paquete is None:
        return None
    filas = sorted((dict(f) for f in filas), key=lambda f: f["visita"])
    paciente = filas[0]["paciente"]
    prefijo = f"{paciente}_MR"
    if any(m.startswith(prefijo) for m in paquete["sujetos_prueba"]):
        origen = "prueba"
    elif any(m.startswith(prefijo) for m in paquete["sujetos_entrenamiento"]):
        origen = "entrenamiento"
    else:
        origen = "nuevo"

    detalle = []
    for fila in filas:
        r = diagnosticar(fila, carpeta, ruta_cohorte)
        cdr = fila.get("cdr", np.nan)
        detalle.append({
            "visita": int(fila["visita"]),
            "mri_id": fila["mri_id"],
            "anios": fila.get("anios_desde_primera", np.nan),
            "edad": fila.get("edad", np.nan),
            "cdr": cdr,
            "mmse": fila.get("mmse", np.nan),
            "real_demencia": bool(pd.notna(cdr) and cdr > 0),
            "probabilidad": r["probabilidad"],
            "demencia": r["probabilidad"] >= r["umbral"],
            "probabilidades": r["probabilidades"],
            "resultado": r,
        })
    return {"paciente": paciente, "origen": origen, "umbral": paquete["umbral"],
            "modelo_principal": MODELO_PRINCIPAL, "visitas": detalle,
            "primera": detalle[0]["resultado"], "fecha_modelo": paquete["fecha"]}


def _texto_clasificacion(demencia):
    return "CON DEMENCIA" if demencia else "SIN DEMENCIA"


def imprimir_visitas(r):
    umbral = r["umbral"]
    ultima = r["visitas"][-1]
    print(f"RESULTADO: {_texto_clasificacion(ultima['demencia'])}   (última visita procesada, "
          f"MR{ultima['visita']}: probabilidad {100 * ultima['probabilidad']:.1f} % según {r['modelo_principal']}, "
          f"umbral {100 * umbral:.0f} %)")
    print()
    if r["origen"] == "prueba":
        print("El modelo NUNCA vio a este sujeto (formó parte del conjunto de prueba).")
    elif r["origen"] == "entrenamiento":
        print("El sujeto formó parte del ENTRENAMIENTO. En la primera visita se muestra la probabilidad calculada")
        print("sin él (validación cruzada). Las visitas siguientes el modelo no las vio, pero sí conoce la primera:")
        print("esas probabilidades pueden estar algo sobreestimadas.")
    else:
        print("El sujeto no está en la cohorte con la que se entrenó el modelo (caso nuevo).")
    print("El modelo se entrenó con primeras visitas: en las siguientes se aplica igual, con el paciente más grande.")
    print()
    print(f"Visita por visita ({r['modelo_principal']}):")
    print(f"  {'Visita':8s}{'Años':>6s}{'Edad':>6s}{'CDR real':>10s}{'MMSE':>6s}   {'Real':14s}"
          f"{'Probabilidad':>13s}   {'Modelo':14s}{'¿Coincide?':>11s}")
    for v in r["visitas"]:
        print(f"  {'MR' + str(v['visita']):8s}{v['anios']:6.1f}{v['edad']:6.0f}{v['cdr']:10g}{v['mmse']:6.0f}   "
              f"{('con demencia' if v['real_demencia'] else 'sin demencia'):14s}{100 * v['probabilidad']:12.1f} %   "
              f"{('con demencia' if v['demencia'] else 'sin demencia'):14s}{('sí' if v['demencia'] == v['real_demencia'] else 'NO'):>11s}")
    print()
    print("Probabilidad de demencia según cada modelo (%):")
    nombres = list(r["visitas"][0]["probabilidades"])
    print("  " + f"{'Modelo':26s}" + "".join(f"{'MR' + str(v['visita']):>8s}" for v in r["visitas"]))
    for nombre in nombres:
        print("  " + f"{nombre:26s}" + "".join(f"{100 * v['probabilidades'][nombre]:8.1f}" for v in r["visitas"]))
    print()
    print("Herramienta de apoyo: no reemplaza el diagnóstico clínico.")


# Cartel grande con el resultado de la última visita y una tarjeta por visita
# (rojo = con demencia, verde = sin demencia), con el diagnóstico real debajo.
def figura_veredicto(r):
    from matplotlib.patches import FancyBboxPatch
    visitas = r["visitas"]
    ultima = visitas[-1]
    color = COLOR_CON if ultima["demencia"] else COLOR_SIN
    fig = plt.figure(figsize=(13, 4.6))
    eje = fig.add_axes([0, 0, 1, 1])
    eje.set_xlim(0, 1)
    eje.set_ylim(0, 1)
    eje.axis("off")

    eje.add_patch(FancyBboxPatch((0.02, 0.56), 0.96, 0.4, boxstyle="round,pad=0.005,rounding_size=0.02",
                                 facecolor=color, edgecolor="none"))
    eje.text(0.5, 0.82, _texto_clasificacion(ultima["demencia"]), ha="center", va="center",
             fontsize=34, fontweight="bold", color="white")
    eje.text(0.5, 0.65, f"{r['paciente']}  ·  última visita procesada (MR{ultima['visita']}, {ultima['edad']:.0f} años)  ·  "
                        f"probabilidad de demencia {100 * ultima['probabilidad']:.0f} % ({r['modelo_principal']})",
             ha="center", va="center", fontsize=12, color="white")

    n = len(visitas)
    ancho = min(0.18, 0.94 / n - 0.015)
    inicio = 0.5 - (n * ancho + (n - 1) * 0.015) / 2
    for k, v in enumerate(visitas):
        x = inicio + k * (ancho + 0.015)
        c = COLOR_CON if v["demencia"] else COLOR_SIN
        eje.add_patch(FancyBboxPatch((x, 0.06), ancho, 0.42, boxstyle="round,pad=0.004,rounding_size=0.015",
                                     facecolor="white", edgecolor=c, linewidth=3))
        eje.text(x + ancho / 2, 0.42, f"MR{v['visita']}  ·  {v['edad']:.0f} años", ha="center", fontsize=10, color="#333")
        eje.text(x + ancho / 2, 0.31, f"{100 * v['probabilidad']:.0f} %", ha="center", fontsize=20,
                 fontweight="bold", color=c)
        eje.text(x + ancho / 2, 0.22, _texto_clasificacion(v["demencia"]).lower(), ha="center", fontsize=10,
                 fontweight="bold", color=c)
        real = f"Real: CDR {v['cdr']:g} ({'con' if v['real_demencia'] else 'sin'} demencia)"
        eje.text(x + ancho / 2, 0.11, real, ha="center", fontsize=8.5, color="#555")
    return fig


# Probabilidad del modelo principal a lo largo del tiempo, con el CDR real
def figura_evolucion_visitas(r):
    visitas = r["visitas"]
    anios = [v["anios"] for v in visitas]
    fig, eje = plt.subplots(figsize=(10, 4.5))
    eje.axhspan(100 * r["umbral"], 100, color=COLOR_CON, alpha=0.07)
    eje.axhspan(0, 100 * r["umbral"], color=COLOR_SIN, alpha=0.07)
    eje.axhline(100 * r["umbral"], color="gray", ls=":", lw=1.5)
    eje.plot(anios, [100 * v["probabilidad"] for v in visitas], "-o", color="black", lw=2,
             label=f"Probabilidad de demencia ({r['modelo_principal']})")
    for v in visitas:
        eje.annotate(f"MR{v['visita']}", (v["anios"], 100 * v["probabilidad"]), xytext=(0, 9),
                     textcoords="offset points", ha="center", fontsize=9)
    eje.set_ylim(0, 108)
    eje.set_xlabel("Años desde la primera visita")
    eje.set_ylabel("Probabilidad de demencia (%)")
    eje.text(0.99, 100 * r["umbral"] + 2, "zona CON demencia", transform=eje.get_yaxis_transform(), ha="right",
             va="bottom", color=COLOR_CON, fontsize=9)
    eje.text(0.99, 100 * r["umbral"] - 2, "zona SIN demencia", transform=eje.get_yaxis_transform(), ha="right",
             va="top", color=COLOR_SIN, fontsize=9)
    eje_cdr = eje.twinx()
    eje_cdr.step(anios, [v["cdr"] for v in visitas], where="post", color="#7d3c98", lw=2, alpha=0.8, label="CDR real")
    eje_cdr.plot(anios, [v["cdr"] for v in visitas], "s", color="#7d3c98")
    eje_cdr.set_ylim(-0.45, 3.2)   # CDR 0 queda algo arriba del eje, para no tapar la probabilidad
    eje_cdr.set_ylabel("CDR real (OASIS)", color="#7d3c98")
    lineas = eje.get_legend_handles_labels()[0] + eje_cdr.get_legend_handles_labels()[0]
    etiquetas = eje.get_legend_handles_labels()[1] + eje_cdr.get_legend_handles_labels()[1]
    eje.legend(lineas, etiquetas, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=9, frameon=False)
    eje.set_title(f"{r['paciente']}: probabilidad de demencia en cada visita", pad=12)
    eje.grid(alpha=0.3)
    fig.tight_layout()
    return fig


# Izquierda: probabilidad según cada modelo. Derecha: el paciente frente a la cohorte en las
# variables más importantes (valores estandarizados respecto de los sujetos sin demencia).
def figura_diagnostico(r):
    fig, (eje_p, eje_v) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1, 1.3]})

    nombres = list(r["probabilidades"])[::-1]
    valores = [100 * r["probabilidades"][n] for n in nombres]
    colores = ["#c0392b" if v >= 100 * r["umbral"] else "#2e86c1" for v in valores]
    barras = eje_p.barh(nombres, valores, color=colores)
    for barra, v, n in zip(barras, valores, nombres):
        eje_p.text(v + 1, barra.get_y() + barra.get_height() / 2, f"{v:.0f} %", va="center",
                   fontweight="bold" if n == r["modelo_principal"] else "normal")
    eje_p.axvline(100 * r["umbral"], color="gray", ls=":", lw=1.5)
    eje_p.set_xlim(0, 110)
    eje_p.set_xlabel("Probabilidad de demencia (%)")
    eje_p.set_title(f"{r['paciente']}: {r['clasificacion'].lower()} "
                    f"({100 * r['probabilidad']:.0f} % según {r['modelo_principal']})")

    tabla = r["caracteristicas"].dropna(subset=["valor"]).head(CANTIDAD_EN_FIGURA)
    cohorte = r["cohorte"]
    if cohorte is None or tabla.empty:
        eje_v.text(0.5, 0.5, "No se encontró la tabla de la cohorte\npara comparar.", ha="center",
                   va="center", transform=eje_v.transAxes)
        eje_v.axis("off")
    else:
        variables = list(tabla["variable"])[::-1]
        for k, v in enumerate(variables):
            sanos = cohorte.loc[cohorte["demencia"] == 0, v].dropna()
            dementes = cohorte.loc[cohorte["demencia"] == 1, v].dropna()
            media, desvio = sanos.mean(), sanos.std() or 1.0
            z_s, z_d = (sanos - media) / desvio, (dementes - media) / desvio
            eje_v.boxplot([z_s], positions=[k + 0.18], vert=False, widths=0.3, showfliers=False,
                          patch_artist=True, boxprops={"facecolor": "#aed6f1"}, medianprops={"color": "#1b4f72"})
            eje_v.boxplot([z_d], positions=[k - 0.18], vert=False, widths=0.3, showfliers=False,
                          patch_artist=True, boxprops={"facecolor": "#f5b7b1"}, medianprops={"color": "#78281f"})
            z_p = (tabla.set_index("variable").loc[v, "valor"] - media) / desvio
            eje_v.plot(z_p, k, marker="*", color="black", markersize=15, zorder=5)
        eje_v.set_yticks(range(len(variables)), variables, fontsize=8)
        eje_v.axvline(0, color="gray", lw=1)
        eje_v.set_xlabel("Desvíos respecto de la media de los sujetos sin demencia")
        eje_v.set_title(f"El paciente (★) frente a la cohorte: {len(variables)} variables más importantes")
        from matplotlib.patches import Patch
        from matplotlib.lines import Line2D
        eje_v.legend([Patch(color="#aed6f1"), Patch(color="#f5b7b1"),
                      Line2D([0], [0], marker="*", color="black", ls="", markersize=12)],
                     ["Sin demencia (CDR 0)", "Con demencia (CDR > 0)", "Paciente"], fontsize=8, loc="best")
    fig.tight_layout()
    return fig


# Elementos (subtítulo / texto / PNG) para la pestaña "Clasificación", leídos de lo que guardó
# clasificador.py. Devuelve [] si todavía no se entrenó.
def elementos_clasificacion(carpeta=clasificador.CARPETA_SALIDA):
    if not os.path.exists(os.path.join(carpeta, "metricas_prueba.csv")):
        return []
    elementos = []
    paquete = cargar_modelo(carpeta)
    if paquete is not None:
        elementos.append(("texto", estado_modelo(carpeta)))

    elementos.append(("subtitulo", "Métricas en el conjunto de prueba"))
    metricas = pd.read_csv(os.path.join(carpeta, "metricas_prueba.csv"))
    columnas = [c for c in ["modelo", "exactitud", "sensibilidad", "especificidad", "auc", "auc_ic95_inf",
                            "auc_ic95_sup", "auc_validacion_cruzada", "auc_vc_desvio"] if c in metricas]
    with pd.option_context("display.width", 250):
        elementos.append(("texto", metricas[columnas].round(3).to_string(index=False)))

    def imagen(nombre):
        ruta = os.path.join(carpeta, nombre)
        if os.path.exists(ruta):
            with open(ruta, "rb") as archivo:
                elementos.append(("figura", archivo.read()))

    imagen("curvas_roc.png")
    imagen("matrices_confusion.png")

    elementos.append(("subtitulo", "Importancia de las variables (Random forest)"))
    ruta = os.path.join(carpeta, "importancia_familias.csv")
    if os.path.exists(ruta):
        elementos.append(("texto", pd.read_csv(ruta, index_col=0).round(3).to_string()))
    imagen("importancia_variables.png")

    elementos.append(("subtitulo", "Componentes principales"))
    imagen("pca_2_componentes.png")

    elementos.append(("subtitulo", "Sujetos converted: probabilidad en la primera visita"))
    ruta = os.path.join(carpeta, "converted_resumen.csv")
    if os.path.exists(ruta):
        with pd.option_context("display.width", 250):
            elementos.append(("texto", pd.read_csv(ruta).round(3).to_string(index=False)))
    imagen("converted_probabilidades.png")

    ruta = os.path.join(carpeta, "robustez_divisiones.csv")
    if os.path.exists(ruta):
        elementos.append(("subtitulo", "Robustez frente a la división entrenamiento / prueba"))
        tabla = pd.read_csv(ruta)
        resumen = tabla.groupby("modelo", sort=False).agg(auc_media=("auc_prueba", "mean"),
                                                         auc_desvio=("auc_prueba", "std"))
        elementos.append(("texto", resumen.round(3).to_string()))
    return elementos