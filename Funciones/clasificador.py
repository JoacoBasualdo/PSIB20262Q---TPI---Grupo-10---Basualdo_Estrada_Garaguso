# =============================================================================
# CLASIFICADOR: SIN DEMENCIA (CDR = 0) CONTRA CON DEMENCIA (CDR > 0)
# =============================================================================
# Usa la tabla de características de la primera visita de los 150 sujetos de OASIS-2
# (Resultados/Cohorte/caracteristicas_cohorte.csv, la que arma procesar_para_clasificar.py
# con MODO = "juntar") y entrena:
#   - Random forest, sin PCA y con PCA
#   - Perceptrón multicapa (MLP), sin PCA y con PCA
#   - Dos modelos de referencia (regresión logística): solo edad, y edad + nWBV de OASIS
#
# Uso (desde la carpeta del repo):
#   python clasificador.py --simulado          # prueba con datos inventados (no hace falta procesar nada)
#   python clasificador.py                     # con Resultados/Cohorte/caracteristicas_cohorte.csv
#   python clasificador.py --csv otra.csv      # con otra tabla
#   python clasificador.py --repetir 10        # además, repite todo con 10 divisiones distintas
#
# Resultados en Resultados/Clasificacion/ (o Resultados/Clasificacion_simulado/).
# Además guarda los modelos entrenados en Resultados/Clasificacion/modelo.joblib: la
# interfaz los usa para dar la probabilidad de demencia de un paciente (Funciones/Diagnostico.py).
#
# Diseño (anteproyecto, sección 4):
#   - 30 sujetos de prueba, separados al principio y estratificados por grupo
#     (Nondemented / Converted / Demented). No se usan hasta la evaluación final.
#   - 120 de entrenamiento: validación cruzada de 5 particiones para elegir hiperparámetros.
#   - Imputación, escalado y PCA están DENTRO del pipeline: se ajustan solo con los datos
#     de entrenamiento de cada partición (nada se filtra desde validación o prueba).
# =============================================================================

import argparse
import os
import warnings
from datetime import datetime

import joblib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

# -----------------------------------------------------------------------------
# Configuración (las decisiones "arbitrarias" están todas acá)
# -----------------------------------------------------------------------------
RUTA_CSV = os.path.join("Resultados", "Cohorte", "caracteristicas_cohorte.csv")
CARPETA_SALIDA = os.path.join("Resultados", "Clasificacion")
NOMBRE_MODELO = "modelo.joblib"

SEMILLA = 42            # define qué sujetos caen en prueba y las particiones
TAMANO_PRUEBA = 30      # sujetos de prueba (20 % de 150)
PARTICIONES = 5         # validación cruzada
UMBRAL = 0.5            # probabilidad desde la que se clasifica como "con demencia"
METRICA = "roc_auc"     # con qué se eligen los hiperparámetros

# Volúmenes en ml: dependen del tamaño de la cabeza (y del sexo). Por defecto no entran;
# en su lugar se usan divididos por la zona intracraneal (ver agregar_derivadas).
USAR_VOLUMENES_ML = False

# Columnas que nunca entran al modelo
NO_ENTRAN = {
    # identificación
    "paciente", "mri_id", "visita", "grupo", "parte", "anios_desde_primera",
    # la respuesta y lo que sería hacer trampa
    "cdr", "demencia", "mmse",
    # medidas de OASIS (queremos evaluar las nuestras)
    "etiv_oasis_ml", "nwbv_oasis", "asf_oasis",
    "nwbv_propio",      # tejido / eTIV de OASIS: usa el eTIV de OASIS
    "zona_sobre_etiv",  # idem
    # otros datos clínicos que no pide la guía
    "educacion", "ses",
    # control de calidad y parámetros internos del procesamiento
    "umbral_tejido", "centro_oscuro", "centro_gris", "centro_blanca",
    "volumen_tejido_umbral_fijo_ml",   # es del análisis de la variación del umbral, no una medida nueva
    "estado_ventricular", "correlacion_registro",
}
PREFIJOS_NO_ENTRAN = ("ruta_",)

# Grillas de hiperparámetros que prueba la validación cruzada
GRILLA_RF = {
    "modelo__max_depth": [None, 3, 5],
    "modelo__min_samples_leaf": [1, 3, 5],
    "modelo__max_features": ["sqrt", 0.5],
}
GRILLA_MLP = {
    "modelo__hidden_layer_sizes": [(8,), (16,), (16, 8)],
    # Regularización: con valores bajos el MLP sobreajusta y da probabilidades de 0 o 1
    # (inútiles para ver si los converted quedan "en el medio")
    "modelo__alpha": [0.1, 1.0, 3.0, 10.0],
}
GRILLA_PCA = {"pca__n_components": [0.80, 0.90, 0.95]}  # fracción de varianza explicada a conservar

# Familias de variables, para la importancia por grupo ("¿pesó más el hipocampo, los
# ventrículos o la textura?"). Se asignan por el nombre de la columna.
FAMILIAS = [
    ("Textura 3D", lambda c: c.startswith("textura3d_") or c.startswith("banda_3d")),
    ("Textura 2D", lambda c: c.startswith("textura_") or c.startswith("banda_")),
    ("Wavelets", lambda c: c.startswith("wavelet_")),
    ("Hipocampo", lambda c: "hipocamp" in c),
    ("Ventrículos", lambda c: "ventric" in c),
    ("Tejido cerebral", lambda c: c.startswith("tejido")),
    ("Edad y sexo", lambda c: c in ("edad", "sexo_femenino")),
]


def familia_de(columna):
    for nombre, pertenece in FAMILIAS:
        if pertenece(columna):
            return nombre
    return "Otras"


NOMBRES_GRUPOS = {"Nondemented": "Sanos estables", "Converted": "Converted", "Demented": "Dementes"}


# -----------------------------------------------------------------------------
# 1. Datos
# -----------------------------------------------------------------------------

def leer_tabla(ruta):
    tabla = pd.read_csv(ruta)
    if "demencia" not in tabla:
        tabla["demencia"] = (tabla["cdr"] > 0).astype(int)
    return agregar_derivadas(tabla)


# Medidas normalizadas: cada volumen en ml dividido por la zona intracraneal (no depende del
# tamaño de la cabeza). Se aplica a cualquier columna "volumen_..._ml", así que el hipocampo
# u otras estructuras que se agreguen después se normalizan solas.
def agregar_derivadas(tabla):
    tabla = tabla.copy()
    if "sexo" in tabla:
        tabla["sexo_femenino"] = (tabla["sexo"].astype(str).str.upper() == "F").astype(int)
    if "volumen_intracraneal_ml" in tabla:
        for col in [c for c in tabla.columns if c.startswith("volumen_") and c.endswith("_ml")]:
            if col in ("volumen_intracraneal_ml", "volumen_tejido_ml", "volumen_ventricular_ml",
                       "volumen_hipocampo_ml", "volumen_tejido_umbral_fijo_ml"):
                continue  # ya están normalizados (tejido_sobre_zona, fracción ventricular y
                          # fracción hipocampal) o no entran al modelo
            if "_izquierdo_" in col or "_derecho_" in col:
                continue  # izquierda + derecha = total: serían redundantes. Del lado se
                          # conserva solo la asimetría (ver abajo)
            nombre = col.replace("volumen_", "").replace("_ml", "") + "_sobre_zona_pct"
            tabla[nombre] = 100 * tabla[col] / tabla["volumen_intracraneal_ml"]
    if "volumen_tejido_ml" in tabla and "volumen_intracraneal_ml" in tabla and "tejido_sobre_zona" not in tabla:
        tabla["tejido_sobre_zona"] = tabla["volumen_tejido_ml"] / tabla["volumen_intracraneal_ml"]
    # Asimetría izquierda/derecha: (I - D) / (I + D)
    for estructura in ("ventriculo", "hipocampo"):
        izq, der = f"volumen_{estructura}_izquierdo_ml", f"volumen_{estructura}_derecho_ml"
        if izq in tabla and der in tabla:
            tabla[f"asimetria_{estructura}"] = (tabla[izq] - tabla[der]) / (tabla[izq] + tabla[der])
    return tabla


def elegir_caracteristicas(tabla):
    columnas = []
    for col in tabla.columns:
        if col in NO_ENTRAN or col.startswith(PREFIJOS_NO_ENTRAN) or col == "sexo":
            continue
        if not USAR_VOLUMENES_ML and col.endswith("_ml"):
            continue
        if pd.api.types.is_numeric_dtype(tabla[col]):
            columnas.append(col)
    return columnas


# Tabla inventada con las mismas columnas que caracteristicas_cohorte.csv, para probar el
# código antes de tener los datos. Los dementes tienen algo menos de tejido y de hipocampo,
# ventrículos más grandes y son algo mayores; los converted, valores intermedios.
# OJO: estas diferencias las inventamos nosotros. Los resultados simulados no sirven para el informe.
def tabla_simulada(semilla=0, n_sanos=72, n_converted=14, n_dementes=64):
    rng = np.random.default_rng(semilla)
    filas = []
    for grupo, n, efecto in [("Nondemented", n_sanos, 0.0), ("Converted", n_converted, 0.4), ("Demented", n_dementes, 1.0)]:
        for _ in range(n):
            k = len(filas) + 1
            edad = rng.normal(75 + 2 * efecto, 7)
            zona = rng.normal(1650, 140)
            tejido = zona * (0.80 - 0.003 * (edad - 75) - 0.025 * efecto + rng.normal(0, 0.02))
            vent = zona * (0.025 + 0.0006 * (edad - 75) + 0.008 * efecto + abs(rng.normal(0, 0.007)))
            hipo = zona * (0.0045 - 0.00002 * (edad - 75) - 0.0005 * efecto + rng.normal(0, 0.0003))
            cdr = 0.0 if efecto < 1 else rng.choice([0.5, 1.0, 2.0], p=[0.6, 0.35, 0.05])
            fila = {
                "paciente": f"SIM_{k:04d}", "grupo": grupo, "visita": 1, "mri_id": f"SIM_{k:04d}_MR1",
                "anios_desde_primera": 0.0, "edad": round(edad), "cdr": cdr, "mmse": 29 - 6 * (cdr > 0),
                "etiv_oasis_ml": zona / 1.1, "nwbv_oasis": tejido / zona * 0.9 + rng.normal(0, 0.01),
                "volumen_tejido_ml": tejido, "volumen_intracraneal_ml": zona, "nwbv_propio": tejido / zona * 1.1,
                "volumen_ventricular_ml": vent, "volumen_ventriculo_izquierdo_ml": vent * rng.normal(0.51, 0.02),
                "volumen_ventriculo_derecho_ml": vent * rng.normal(0.49, 0.02),
                "fraccion_ventricular_pct": 100 * vent / zona, "estado_ventricular": "REVISAR_MASCARA",
                "ruta_mascara_ventricular": "", "umbral_tejido": 0.33, "volumen_tejido_umbral_fijo_ml": tejido,
                "centro_oscuro": 0.18, "centro_gris": 0.49, "centro_blanca": 0.68, "correlacion_registro": 1.0,
                "volumen_hipocampo_izquierdo_ml": hipo * rng.normal(0.5, 0.02), "volumen_hipocampo_derecho_ml": hipo * rng.normal(0.5, 0.02),
                "volumen_hipocampo_ml": hipo, "fraccion_hipocampal_pct": 100 * hipo / zona,
                "ocupacion_hipocampal": rng.normal(0.85 - 0.08 * efecto, 0.05),
                "volumen_banda_ml": rng.normal(60, 8), "volumen_banda_3d_ml": rng.normal(60, 8),
                "sexo": rng.choice(["M", "F"]), "educacion": 14, "ses": 2, "parte": 1,
            }
            for prefijo in ("textura", "textura3d"):
                fila.update({
                    f"{prefijo}_contraste": rng.normal(10 + 1.5 * efecto, 2),
                    f"{prefijo}_homogeneidad": rng.normal(0.47 - 0.02 * efecto, 0.03),
                    f"{prefijo}_energia": rng.normal(0.12, 0.01),
                    f"{prefijo}_correlacion": rng.normal(0.83, 0.03),
                    f"{prefijo}_entropia": rng.normal(7.3 + 0.1 * efecto, 0.15),
                    f"{prefijo}_media": rng.normal(0.70, 0.02),
                    f"{prefijo}_desvio": rng.normal(0.18, 0.01),
                })
            for nivel in (1, 2):
                fila[f"wavelet_detalle_n{nivel}"] = rng.normal(0.004 * nivel, 0.001)
                fila[f"wavelet_relativa_n{nivel}"] = rng.normal(0.05 * nivel + 0.01 * efecto, 0.01)
            filas.append(fila)
    tabla = pd.DataFrame(filas)
    # Un par de valores faltantes, como cuando falla la segmentación ventricular
    tabla.loc[rng.choice(len(tabla), 3, replace=False), "textura_contraste"] = np.nan
    tabla["demencia"] = (tabla["cdr"] > 0).astype(int)
    return agregar_derivadas(tabla)


# -----------------------------------------------------------------------------
# 2. Modelos
# -----------------------------------------------------------------------------

def armar_modelos(semilla):
    imputar = ("imputar", SimpleImputer(strategy="median"))
    escalar = ("escalar", StandardScaler())

    def rf():
        return ("modelo", RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=semilla, n_jobs=-1))

    def mlp():
        return ("modelo", MLPClassifier(solver="lbfgs", max_iter=5000, random_state=semilla))

    def pca():
        return ("pca", PCA(random_state=semilla))

    return {
        # nombre: (pipeline, grilla, columnas: None = todas las características)
        "Random forest":           (Pipeline([imputar, rf()]), GRILLA_RF, None),
        "Random forest + PCA":     (Pipeline([imputar, escalar, pca(), rf()]), {**GRILLA_RF, **GRILLA_PCA}, None),
        "MLP":                     (Pipeline([imputar, escalar, mlp()]), GRILLA_MLP, None),
        "MLP + PCA":               (Pipeline([imputar, escalar, pca(), mlp()]), {**GRILLA_MLP, **GRILLA_PCA}, None),
        "Referencia: edad":        (Pipeline([imputar, escalar, ("modelo", LogisticRegression())]), {}, ["edad"]),
        "Referencia: edad + nWBV": (Pipeline([imputar, escalar, ("modelo", LogisticRegression())]), {}, ["edad", "nwbv_oasis"]),
    }


def metricas(y, probabilidad, umbral=UMBRAL):
    prediccion = (probabilidad >= umbral).astype(int)
    vn, fp, fn, vp = confusion_matrix(y, prediccion, labels=[0, 1]).ravel()
    return {
        "exactitud": accuracy_score(y, prediccion),
        "sensibilidad": vp / (vp + fn) if vp + fn else np.nan,
        "especificidad": vn / (vn + fp) if vn + fp else np.nan,
        "auc": roc_auc_score(y, probabilidad),
    }


# Intervalo de confianza del AUC de prueba: con 30 sujetos el AUC varía bastante según
# quiénes hayan caído en prueba; el bootstrap lo cuantifica.
def ic_auc(y, probabilidad, repeticiones=2000, semilla=0):
    rng = np.random.default_rng(semilla)
    y, probabilidad = np.asarray(y), np.asarray(probabilidad)
    valores = []
    for _ in range(repeticiones):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            valores.append(roc_auc_score(y[i], probabilidad[i]))
    return np.percentile(valores, [2.5, 97.5])


def entrenar_y_evaluar(tabla, columnas, semilla, detalle=True):
    entrenamiento, prueba = train_test_split(
        tabla, test_size=TAMANO_PRUEBA, stratify=tabla["grupo"], random_state=semilla
    )
    y_ent, y_pru = entrenamiento["demencia"].to_numpy(), prueba["demencia"].to_numpy()
    cv = StratifiedKFold(n_splits=PARTICIONES, shuffle=True, random_state=semilla)

    resultados = {}
    for nombre, (pipeline, grilla, cols) in armar_modelos(semilla).items():
        cols = cols or columnas
        busqueda = GridSearchCV(pipeline, grilla, scoring=METRICA, cv=cv, n_jobs=-1)
        busqueda.fit(entrenamiento[cols], y_ent)
        mejor = busqueda.best_estimator_
        prob_pru = mejor.predict_proba(prueba[cols])[:, 1]
        i = busqueda.best_index_
        r = {
            "modelo": mejor, "columnas": cols, "prob_prueba": prob_pru,
            "auc_cv": busqueda.cv_results_["mean_test_score"][i],
            "auc_cv_desvio": busqueda.cv_results_["std_test_score"][i],
            "hiperparametros": busqueda.best_params_,
            **metricas(y_pru, prob_pru),
        }
        if detalle:
            # Probabilidad de cada sujeto de entrenamiento calculada SIN haberlo visto:
            # cada uno se predice con el modelo entrenado en las otras 4 particiones.
            r["prob_entrenamiento"] = cross_val_predict(mejor, entrenamiento[cols], y_ent, cv=cv, method="predict_proba")[:, 1]
            r["ic_auc"] = ic_auc(y_pru, prob_pru)
        resultados[nombre] = r
    return entrenamiento, prueba, resultados


# -----------------------------------------------------------------------------
# 3. Figuras y tablas
# -----------------------------------------------------------------------------

COLORES = {"Random forest": "#1b6ca8", "Random forest + PCA": "#7fb3d5", "MLP": "#c0392b", "MLP + PCA": "#f1948a",
           "Referencia: edad": "#7f7f7f", "Referencia: edad + nWBV": "#2c2c2c"}


def figura_roc(prueba, resultados, ruta):
    fig, eje = plt.subplots(figsize=(6.5, 6))
    for nombre, r in resultados.items():
        fpr, tpr, _ = roc_curve(prueba["demencia"], r["prob_prueba"])
        estilo = "--" if nombre.startswith("Referencia") else "-"
        eje.plot(fpr, tpr, estilo, color=COLORES[nombre], lw=2, label=f"{nombre} (AUC = {r['auc']:.2f})")
    eje.plot([0, 1], [0, 1], ":", color="gray", lw=1)
    eje.set_xlabel("1 - especificidad (falsos positivos)")
    eje.set_ylabel("Sensibilidad (verdaderos positivos)")
    eje.set_title(f"Curvas ROC en el conjunto de prueba (n = {len(prueba)})")
    eje.legend(loc="lower right", fontsize=8)
    eje.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(ruta, dpi=160)
    plt.close(fig)


def figura_confusion(prueba, resultados, ruta):
    fig, ejes = plt.subplots(2, 3, figsize=(11, 7))
    for eje, (nombre, r) in zip(ejes.ravel(), resultados.items()):
        matriz = confusion_matrix(prueba["demencia"], (r["prob_prueba"] >= UMBRAL).astype(int), labels=[0, 1])
        eje.imshow(matriz, cmap="Blues", vmin=0, vmax=len(prueba))
        for (i, j), v in np.ndenumerate(matriz):
            eje.text(j, i, v, ha="center", va="center", fontsize=14, color="white" if v > len(prueba) / 2 else "black")
        eje.set_xticks([0, 1], ["Sin demencia", "Con demencia"])
        eje.set_yticks([0, 1], ["Sin demencia", "Con demencia"])
        eje.set_xlabel("Predicción")
        eje.set_ylabel("Real")
        eje.set_title(nombre, fontsize=10)
    fig.suptitle(f"Matrices de confusión en el conjunto de prueba (umbral = {UMBRAL})")
    fig.tight_layout()
    fig.savefig(ruta, dpi=160)
    plt.close(fig)


# Caída del AUC al mezclar (permutar) un conjunto de columnas entre sujetos: si el modelo
# dependía de esas columnas, el AUC baja. Se permutan juntas las columnas de una misma
# familia, así las variables correlacionadas no se "tapan" entre sí.
def caida_auc(modelo, x, y, columnas, rng, repeticiones):
    base = roc_auc_score(y, modelo.predict_proba(x)[:, 1])
    caidas = []
    for _ in range(repeticiones):
        mezclada = x.copy()
        orden = rng.permutation(len(x))
        mezclada[columnas] = x[columnas].to_numpy()[orden]
        caidas.append(base - roc_auc_score(y, modelo.predict_proba(mezclada)[:, 1]))
    return np.mean(caidas)


def importancia_variables(entrenamiento, prueba, r, semilla, carpeta, repeticiones=20):
    modelo, cols = r["modelo"], r["columnas"]
    x, y = entrenamiento[cols], entrenamiento["demencia"].to_numpy()
    familias = {}
    for c in cols:
        familias.setdefault(familia_de(c), []).append(c)

    # Importancia por permutación con validación cruzada sobre los 120 de entrenamiento:
    # en cada partición se entrena con 4/5 y se mide la caída del AUC en el 1/5 restante.
    # Es más estable que medirla sobre los 30 de prueba.
    rng = np.random.default_rng(semilla)
    cv = StratifiedKFold(n_splits=PARTICIONES, shuffle=True, random_state=semilla)
    por_variable, por_familia = [], []
    for ent, val in cv.split(x, y):
        # Un solo núcleo: con tan pocos sujetos, repartir cada predicción entre núcleos es más lento
        m = clone(modelo).set_params(modelo__n_jobs=1).fit(x.iloc[ent], y[ent])
        xv, yv = x.iloc[val], y[val]
        por_variable.append({c: caida_auc(m, xv, yv, [c], rng, repeticiones) for c in cols})
        por_familia.append({f: caida_auc(m, xv, yv, cs, rng, repeticiones) for f, cs in familias.items()})
    por_variable, por_familia = pd.DataFrame(por_variable), pd.DataFrame(por_familia)

    # Complemento: permutación sobre los 30 de prueba (más ruidosa)
    perm_prueba = permutation_importance(modelo, prueba[cols], prueba["demencia"], scoring="roc_auc",
                                         n_repeats=50, random_state=semilla, n_jobs=-1)

    tabla = pd.DataFrame({
        "familia": [familia_de(c) for c in cols],
        "impureza": modelo.named_steps["modelo"].feature_importances_,
        "permutacion_vc": por_variable.mean().to_numpy(),
        "permutacion_vc_desvio": por_variable.std().to_numpy(),
        "permutacion_prueba": perm_prueba.importances_mean,
    }, index=cols).sort_values("permutacion_vc", ascending=False)
    tabla.round(4).to_csv(os.path.join(carpeta, "importancia_variables.csv"))

    tabla_familias = pd.DataFrame({
        "variables": [len(familias[f]) for f in por_familia.columns],
        "permutacion_vc": por_familia.mean().to_numpy(),
        "permutacion_vc_desvio": por_familia.std().to_numpy(),
        "impureza_suma": [tabla.loc[familias[f], "impureza"].sum() for f in por_familia.columns],
    }, index=por_familia.columns).sort_values("permutacion_vc", ascending=False)
    tabla_familias.round(4).to_csv(os.path.join(carpeta, "importancia_familias.csv"))

    # Figura: impureza | permutación por variable | permutación por familia
    fig, ejes = plt.subplots(1, 3, figsize=(17, max(4.5, 0.3 * len(cols))),
                             gridspec_kw={"width_ratios": [1, 1, 0.8]})
    orden = tabla.sort_values("impureza").index
    ejes[0].barh(orden, tabla.loc[orden, "impureza"], color="#1b6ca8")
    ejes[0].set_title("Impureza (Random forest)")
    orden = tabla.sort_values("permutacion_vc").index
    ejes[1].barh(orden, tabla.loc[orden, "permutacion_vc"], xerr=tabla.loc[orden, "permutacion_vc_desvio"], color="#c0392b")
    ejes[1].axvline(0, color="gray", lw=1)
    ejes[1].set_title("Permutación por variable\n(caída del AUC, validación cruzada)")
    orden = tabla_familias.sort_values("permutacion_vc").index
    ejes[2].barh([f"{f} ({tabla_familias.loc[f, 'variables']})" for f in orden], tabla_familias.loc[orden, "permutacion_vc"],
                 xerr=tabla_familias.loc[orden, "permutacion_vc_desvio"], color="#7d3c98")
    ejes[2].axvline(0, color="gray", lw=1)
    ejes[2].set_title("Permutación por familia\n(entre paréntesis, cantidad de variables)")
    fig.tight_layout()
    fig.savefig(os.path.join(carpeta, "importancia_variables.png"), dpi=160)
    plt.close(fig)
    return tabla, tabla_familias


def figura_pca(entrenamiento, prueba, columnas, ruta):
    # Se ajusta con el entrenamiento (como en los modelos) y se proyecta también la prueba
    preparar = Pipeline([("imputar", SimpleImputer(strategy="median")), ("escalar", StandardScaler()), ("pca", PCA(n_components=2))])
    a = preparar.fit_transform(entrenamiento[columnas])
    b = preparar.transform(prueba[columnas])
    varianza = preparar.named_steps["pca"].explained_variance_ratio_ * 100

    fig, eje = plt.subplots(figsize=(7, 6))
    for datos, puntos, marcador, conjunto in [(entrenamiento, a, "o", "entrenamiento"), (prueba, b, "^", "prueba")]:
        for grupo, color in [("Nondemented", "#2e86c1"), ("Converted", "#f39c12"), ("Demented", "#c0392b")]:
            m = (datos["grupo"] == grupo).to_numpy()
            eje.scatter(puntos[m, 0], puntos[m, 1], c=color, marker=marcador, s=40, alpha=0.75,
                        edgecolor="k" if conjunto == "prueba" else "none",
                        label=f"{NOMBRES_GRUPOS[grupo]} ({conjunto})")
    eje.set_xlabel(f"Componente 1 ({varianza[0]:.0f}% de la varianza)")
    eje.set_ylabel(f"Componente 2 ({varianza[1]:.0f}% de la varianza)")
    eje.set_title("Primeras dos componentes principales")
    eje.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(ruta, dpi=160)
    plt.close(fig)

    cargas = pd.DataFrame(preparar.named_steps["pca"].components_.T, index=columnas, columns=["componente_1", "componente_2"])
    return cargas


# Probabilidad de demencia de cada sujeto, siempre calculada sin haberlo visto:
# entrenamiento -> validación cruzada; prueba -> modelo final.
def probabilidades_sin_ver(entrenamiento, prueba, resultados):
    filas = []
    for conjunto, datos, clave in [("entrenamiento", entrenamiento, "prob_entrenamiento"), ("prueba", prueba, "prob_prueba")]:
        base = datos[["paciente", "mri_id", "grupo", "edad", "cdr", "demencia"]].copy()
        base["conjunto"] = conjunto
        for nombre, r in resultados.items():
            base[nombre] = r[clave]
        filas.append(base)
    return pd.concat(filas, ignore_index=True)


def analisis_converted(probabilidades, modelos, ruta_csv, ruta_png):
    grupos = ["Nondemented", "Converted", "Demented"]
    resumen = []
    fig, ejes = plt.subplots(1, len(modelos), figsize=(4.2 * len(modelos), 4.5), sharey=True)
    for eje, nombre in zip(np.atleast_1d(ejes), modelos):
        valores = [probabilidades.loc[probabilidades["grupo"] == g, nombre].to_numpy() for g in grupos]
        eje.boxplot(valores, widths=0.5, showfliers=False)
        rng = np.random.default_rng(0)
        for i, v in enumerate(valores, start=1):
            eje.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=14, alpha=0.6,
                        color=["#2e86c1", "#f39c12", "#c0392b"][i - 1])
        eje.axhline(UMBRAL, ls=":", color="gray")
        eje.set_xticks([1, 2, 3], [f"{NOMBRES_GRUPOS[g]}\n(n = {len(v)})" for g, v in zip(grupos, valores)], fontsize=8)
        eje.set_title(nombre, fontsize=10)
        fila = {"modelo": nombre}
        for g, v in zip(grupos, valores):
            fila[f"mediana_{g}"] = np.median(v)
        # Pruebas exploratorias (solo 14 converted)
        fila["p_converted_vs_sanos"] = mannwhitneyu(valores[1], valores[0]).pvalue
        fila["p_converted_vs_dementes"] = mannwhitneyu(valores[1], valores[2]).pvalue
        resumen.append(fila)
    np.atleast_1d(ejes)[0].set_ylabel("Probabilidad de demencia (sin haber visto al sujeto)")
    fig.suptitle("Probabilidad asignada en la primera visita, por grupo de evolución")
    fig.tight_layout()
    fig.savefig(ruta_png, dpi=160)
    plt.close(fig)
    resumen = pd.DataFrame(resumen)
    resumen.round(4).to_csv(ruta_csv, index=False)
    return resumen


# -----------------------------------------------------------------------------
# 4. Robustez frente a la división (la decisión arbitraria que más pesa)
# -----------------------------------------------------------------------------

def repetir_divisiones(tabla, columnas, n, ruta_csv):
    filas = []
    for k, semilla in enumerate(range(SEMILLA, SEMILLA + n), start=1):
        print(f"  División {k}/{n} (semilla {semilla}) ...", flush=True)
        _, _, resultados = entrenar_y_evaluar(tabla, columnas, semilla, detalle=False)
        for nombre, r in resultados.items():
            filas.append({"semilla": semilla, "modelo": nombre, "auc_prueba": r["auc"], "exactitud_prueba": r["exactitud"]})
    tabla_rep = pd.DataFrame(filas)
    resumen = tabla_rep.groupby("modelo", sort=False).agg(auc_media=("auc_prueba", "mean"), auc_desvio=("auc_prueba", "std"),
                                                          exactitud_media=("exactitud_prueba", "mean"))
    tabla_rep.round(4).to_csv(ruta_csv, index=False)
    return resumen


# -----------------------------------------------------------------------------
# Programa principal
# -----------------------------------------------------------------------------

# Guarda los modelos ya entrenados (con los 120 de entrenamiento) y lo necesario para
# usarlos con un paciente nuevo: columnas, qué sujetos fueron de entrenamiento y de prueba,
# umbral y métricas. Lo lee Funciones/Diagnostico.py (pestaña "Diagnóstico" de la interfaz).
def guardar_modelos(entrenamiento, prueba, resultados, columnas, tabla_metricas, ruta_csv, carpeta):
    paquete = {
        "fecha": datetime.now().strftime("%d/%m/%Y %H:%M"),
        "ruta_csv": os.path.abspath(ruta_csv) if ruta_csv else None,
        "columnas": columnas,
        "modelos": {nombre: {"modelo": r["modelo"], "columnas": r["columnas"]} for nombre, r in resultados.items()},
        "sujetos_entrenamiento": list(entrenamiento["mri_id"]),
        "sujetos_prueba": list(prueba["mri_id"]),
        "umbral": UMBRAL,
        "metricas": tabla_metricas.drop(columns="hiperparametros").set_index("modelo").to_dict(orient="index"),
    }
    ruta = os.path.join(carpeta, NOMBRE_MODELO)
    joblib.dump(paquete, ruta)
    return ruta


# Todo el análisis. Lo usan main() (terminal) y la interfaz (botón "Re-entrenar").
def ejecutar_clasificacion(ruta_csv=RUTA_CSV, repetir=0, simulado=False, carpeta=None):
    if simulado:
        tabla = tabla_simulada()
        carpeta = carpeta or CARPETA_SALIDA + "_simulado"
        ruta_csv = None
        print("*** DATOS SIMULADOS: solo para probar que el código funciona ***\n")
    else:
        if not os.path.exists(ruta_csv):
            raise FileNotFoundError(f"No existe {ruta_csv}. Juntá las 3 partes (procesar_para_clasificar.py con "
                                    "MODO = \"juntar\") o probá con --simulado.")
        tabla = leer_tabla(ruta_csv)
        carpeta = carpeta or CARPETA_SALIDA
    os.makedirs(carpeta, exist_ok=True)

    columnas = elegir_caracteristicas(tabla)
    print(f"Sujetos: {len(tabla)}  |  sin demencia: {(tabla['demencia'] == 0).sum()}  |  con demencia: {(tabla['demencia'] == 1).sum()}")
    print(f"Grupos: {tabla['grupo'].value_counts().to_dict()}")
    print(f"Características ({len(columnas)}): {', '.join(columnas)}\n")
    with open(os.path.join(carpeta, "caracteristicas_usadas.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(columnas))

    print(f"Entrenando (prueba = {TAMANO_PRUEBA} sujetos, validación cruzada de {PARTICIONES} particiones) ...")
    entrenamiento, prueba, resultados = entrenar_y_evaluar(tabla, columnas, SEMILLA)
    print(f"Prueba: {len(prueba)} sujetos ({prueba['grupo'].value_counts().to_dict()})\n")

    # Tabla de métricas
    filas = []
    for nombre, r in resultados.items():
        filas.append({"modelo": nombre, "exactitud": r["exactitud"], "sensibilidad": r["sensibilidad"],
                      "especificidad": r["especificidad"], "auc": r["auc"],
                      "auc_ic95_inf": r["ic_auc"][0], "auc_ic95_sup": r["ic_auc"][1],
                      "auc_validacion_cruzada": r["auc_cv"], "auc_vc_desvio": r["auc_cv_desvio"],
                      "hiperparametros": r["hiperparametros"]})
    tabla_metricas = pd.DataFrame(filas)
    tabla_metricas.round(3).to_csv(os.path.join(carpeta, "metricas_prueba.csv"), index=False)
    with pd.option_context("display.width", 200, "display.max_colwidth", 60):
        print(tabla_metricas.drop(columns="hiperparametros").round(3).to_string(index=False))
        print("\nHiperparámetros elegidos:")
        for nombre, r in resultados.items():
            if r["hiperparametros"]:
                print(f"  {nombre}: {r['hiperparametros']}")

    figura_roc(prueba, resultados, os.path.join(carpeta, "curvas_roc.png"))
    figura_confusion(prueba, resultados, os.path.join(carpeta, "matrices_confusion.png"))

    print("\nCalculando la importancia de las variables (Random forest) ...")
    importancia, importancia_familias = importancia_variables(entrenamiento, prueba, resultados["Random forest"],
                                                              SEMILLA, carpeta)
    print("Importancia por familia (caída del AUC al mezclar toda la familia, validación cruzada):")
    print(importancia_familias.round(3).to_string())
    print("\nVariables más importantes:")
    print(importancia.head(8).round(3).to_string())

    cargas = figura_pca(entrenamiento, prueba, columnas, os.path.join(carpeta, "pca_2_componentes.png"))
    cargas.round(3).to_csv(os.path.join(carpeta, "pca_cargas.csv"))

    probabilidades = probabilidades_sin_ver(entrenamiento, prueba, resultados)
    probabilidades.round(4).to_csv(os.path.join(carpeta, "probabilidades_por_sujeto.csv"), index=False)
    resumen = analisis_converted(probabilidades, ["Referencia: edad", "Random forest", "MLP"],
                                 os.path.join(carpeta, "converted_resumen.csv"),
                                 os.path.join(carpeta, "converted_probabilidades.png"))
    print("\nProbabilidad mediana de demencia por grupo (sin haber visto al sujeto):")
    print(resumen.round(3).to_string(index=False))

    if repetir:
        print(f"\nRepitiendo con {repetir} divisiones distintas ...")
        robustez = repetir_divisiones(tabla, columnas, repetir, os.path.join(carpeta, "robustez_divisiones.csv"))
        print(robustez.round(3).to_string())

    ruta_modelo = guardar_modelos(entrenamiento, prueba, resultados, columnas, tabla_metricas, ruta_csv, carpeta)
    print(f"\nModelos entrenados guardados en {ruta_modelo}")
    print(f"Resultados en {carpeta}/")
    return carpeta


def main():
    parser = argparse.ArgumentParser(description="Clasificación sin demencia / con demencia (primera visita, OASIS-2).")
    parser.add_argument("--csv", default=RUTA_CSV, help="Tabla de características (por defecto la de procesar_para_clasificar.py)")
    parser.add_argument("--simulado", action="store_true", help="Usar datos inventados para probar el código")
    parser.add_argument("--repetir", type=int, default=0, help="Repetir con N divisiones distintas (robustez)")
    args = parser.parse_args()
    try:
        ejecutar_clasificacion(args.csv, repetir=args.repetir, simulado=args.simulado)
    except FileNotFoundError as error:
        raise SystemExit(str(error))


if __name__ == "__main__":
    main()