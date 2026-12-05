# =============================================================================
# VALIDACIÓN
# =============================================================================
# Tres formas de comprobar que el método mide bien:
#
#   1. Concordancia con OASIS (volumen cerebral): nuestro nWBV contra el nWBV publicado por
#      OASIS, calculado por los autores del dataset con su propio método automático.
#      Se compara la tasa de atrofia (pendiente por año) de cada paciente.
#
#   2. Test-retest (precisión, cerebro y ventrículos): en cada visita OASIS adquirió 3-4
#      resonancias seguidas. En minutos el cerebro no cambia, así que la diferencia entre
#      medir mpr-1 y mpr-2 por separado es el error del método. Se usa el mismo
#      procedimiento que entre visitas (mpr-1 como "primera visita", mpr-2 como "siguiente").
#      Se comparan adquisiciones sueltas (más ruido que el promedio), así que el error que
#      da es una cota superior del error real.
#
#   3. MRBrainS18 (exactitud de los ventrículos): OASIS no publica ventrículos. MRBrainS18 son
#      resonancias de pacientes mayores de 50 años con segmentación MANUAL de expertos. Se
#      corre nuestro procesamiento sobre su T1 de 1 mm y se compara contra la etiqueta manual
#      de ventrículos (volumen y coeficiente Dice = 2|A∩B| / (|A|+|B|), 1 = idénticas).
#      OJO: la etiqueta manual incluye TODOS los ventrículos (laterales con astas temporales,
#      tercero y cuarto); nuestro método mide solo los laterales.

import os
from pathlib import Path
import glob
import numpy as np
from scipy import ndimage
import pandas as pd
import nibabel as nib
import SimpleITK as sitk
from nibabel.processing import resample_from_to

from Funciones.Lectura import (cargar_datos_clinicos, buscar_carpeta_visita, listar_adquisiciones,
                               leer_tamano_voxel, cargar_volumen_nifti, buscar_archivos_mrbrains,
                               cargar_t1_como_oasis)
from Funciones.Procesamiento import (corregir_bias_field, normalizar_intensidad,
                                     promediar_adquisiciones, suavizar_para_ventriculos, ruido_rician)
from Funciones.Features import (mascara_cerebro, mascara_cerebro_seguimiento, segmentar_ventriculos, volumen_ml,
                                banda_periventricular, caracteristicas_textura,
                                banda_periventricular_sin_borde, caracteristicas_textura_3d,
                                caracteristicas_wavelet, CARACTERISTICAS_TEXTURA,
                                CARACTERISTICAS_WAVELET)
from Funciones.Visualizacion import (graficar_validacion_mrbrains, graficar_simulacion_rician,
                                      graficar_comparacion_filtros, graficar_metricas_filtros,
                                      graficar_bland_altman, graficar_residuos_longitudinales,
                                      graficar_test_retest_textura)

ETIQUETA_VENTRICULOS_MRBRAINS = 6


# Pendiente de la recta que mejor ajusta los puntos (cambio por año)
def pendiente(anios, valores):
    return np.polyfit(anios, valores, 1)[0]


# =============================================================================
# 1. CONCORDANCIA CON OASIS
# =============================================================================

# Compara nuestro nWBV con el de OASIS en un paciente
def comparar_paciente_oasis(filas):
    filas = filas.sort_values("anios_desde_primera")
    anios = filas["anios_desde_primera"].values
    propio = filas["nwbv_propio"].values
    oasis = filas["nwbv_oasis"].values

    pendiente_propia = pendiente(anios, propio)
    pendiente_oasis = pendiente(anios, oasis)

    return {
        "paciente": filas["paciente"].iloc[0],
        "grupo": filas["grupo"].iloc[0],
        "visitas": len(filas),
        "anios_seguimiento": round(anios.max(), 2),
        # Tasa de atrofia: cambio de nWBV por año (negativo = pierde cerebro)
        "pendiente_nwbv_propio_anio": round(pendiente_propia, 4),
        "pendiente_nwbv_oasis_anio": round(pendiente_oasis, 4),
        # Cuántas veces la nuestra respecto de la de OASIS (1 = iguales)
        "relacion_pendientes": round(pendiente_propia / pendiente_oasis, 2) if pendiente_oasis != 0 else np.nan,
        # Lo mismo en % del valor inicial por año, para comparar pacientes entre sí
        "tasa_propia_pct_anio": round(100 * pendiente_propia / propio[0], 2),
        "tasa_oasis_pct_anio": round(100 * pendiente_oasis / oasis[0], 2),
        # Corrimiento promedio de nivel (propio - OASIS)
        "diferencia_media_nwbv": round(float(np.mean(propio - oasis)), 4),
        # Con 2 visitas la correlación siempre da ±1, así que no se informa
        "correlacion": round(float(np.corrcoef(propio, oasis)[0, 1]), 3) if len(filas) >= 3 else np.nan,
    }


# Tabla de concordancia de todos los pacientes, a partir de la tabla de volúmenes por visita.
# Se saltean los pacientes con menos de 2 visitas (no se puede calcular una pendiente).
def concordancia_oasis(datos):
    tabla = pd.DataFrame([comparar_paciente_oasis(filas) for _, filas in datos.groupby("paciente", sort=False)
                          if len(filas) >= 2])
    correlacion_global = float(np.corrcoef(datos["nwbv_propio"], datos["nwbv_oasis"])[0, 1])
    return tabla, correlacion_global


def imprimir_concordancia_oasis(tabla, correlacion_global):
    print("\n================ CONCORDANCIA CON OASIS (nWBV) ================")
    print(tabla.to_string(index=False))
    print(f"\nCorrelación con todas las visitas juntas: r = {correlacion_global:.3f}")
    print("(Incluye diferencias entre pacientes; para la tasa de atrofia mirar las pendientes por paciente.)")


# =============================================================================
# 2. TEST-RETEST
# =============================================================================

# Corrección de bias y normalización de UNA adquisición (igual que en main.py)
def preparar_adquisicion(ruta, tamano_voxel):
    volumen = cargar_volumen_nifti(ruta)
    corregida, _, mascara_cabeza = corregir_bias_field(volumen, tamano_voxel)
    normalizada, _, _ = normalizar_intensidad(corregida, mascara_cabeza)
    return normalizada, mascara_cabeza


# Mide cerebro y ventrículos en mpr-1 y en mpr-2 de una misma visita
def medir_test_retest_visita(carpeta_raw, mri_id):
    rutas = listar_adquisiciones(carpeta_raw)
    if len(rutas) < 2:
        print(f"  {mri_id}: tiene una sola adquisición, se saltea")
        return None

    tamano_voxel = leer_tamano_voxel(rutas[0])

    # mpr-1: se trata como si fuera la primera visita (atlas MNI152)
    normalizada_1, cabeza_1 = preparar_adquisicion(rutas[0], tamano_voxel)
    tejido_1, zona_1, umbral_1, _, transformada_atlas_1 = mascara_cerebro(normalizada_1, cabeza_1, tamano_voxel)
    ventriculos_1, info_1 = segmentar_ventriculos(
        normalizada_1, zona_1, tejido_1, umbral_1, tamano_voxel,
        transformada_atlas=transformada_atlas_1
    )

    # mpr-2: se trata como una visita posterior (registro rígido contra mpr-1)
    referencia = {
        "mri_id": f"{mri_id} mpr-1",
        "normalizada": normalizada_1,
        "intracraneal": zona_1,
        "tamano_voxel": tamano_voxel,
        "transformada_atlas": transformada_atlas_1,
    }
    normalizada_2, cabeza_2 = preparar_adquisicion(rutas[1], tamano_voxel)
    tejido_2, zona_2, umbral_2, _, (rot, tras, corr), transformada_2_a_1 = mascara_cerebro_seguimiento(
        normalizada_2, cabeza_2, tamano_voxel, referencia, devolver_transformada=True
    )
    transformada_atlas_2 = sitk.CompositeTransform([transformada_atlas_1, transformada_2_a_1])
    ventriculos_2, info_2 = segmentar_ventriculos(
        normalizada_2, zona_2, tejido_2, umbral_2, tamano_voxel,
        transformada_atlas=transformada_atlas_2
    )

    # Repetir exactamente los extractores de textura del pipeline principal.
    textura_1 = medir_texturas_test_retest(normalizada_1, ventriculos_1, tejido_1,
                                           zona_1, tamano_voxel, info_1)
    textura_2 = medir_texturas_test_retest(normalizada_2, ventriculos_2, tejido_2,
                                           zona_2, tamano_voxel, info_2)

    return {
        "mri_id": mri_id,
        **{f"{nombre}_mpr1": float(textura_1[nombre]) for nombre in CARACTERISTICAS_TEST_RETEST},
        **{f"{nombre}_mpr2": float(textura_2[nombre]) for nombre in CARACTERISTICAS_TEST_RETEST},
        "tejido_mpr1_ml": round(volumen_ml(tejido_1, tamano_voxel), 1),
        "tejido_mpr2_ml": round(volumen_ml(tejido_2, tamano_voxel), 1),
        "ventriculos_mpr1_ml": round(info_1["volumen_ml"], 2),
        "ventriculos_mpr2_ml": round(info_2["volumen_ml"], 2),
        "correlacion_registro": round(corr, 4),
    }


# Características de textura que se comparan en el test-retest
# Conservar los nombres originales de textura 2D en el CSV.
CARACTERISTICAS_TEST_RETEST = (list(CARACTERISTICAS_TEXTURA)
    + [f"textura3d_{n}" for n in CARACTERISTICAS_TEXTURA]
    + [f"wavelet_{n}" for n in CARACTERISTICAS_WAVELET])


def medir_texturas_test_retest(normalizada, ventriculos, tejido, zona, voxel, info):
    # Si la segmentación falló, no usar una banda ventricular incompleta.
    if not np.isfinite(info["volumen_ml"]):
        return dict.fromkeys(CARACTERISTICAS_TEST_RETEST, np.nan)
    banda_2d = banda_periventricular(ventriculos, tejido, voxel)
    banda_3d = banda_periventricular_sin_borde(ventriculos, tejido, zona, voxel)
    textura_2d, _ = caracteristicas_textura(normalizada, banda_2d)
    textura_3d, _ = caracteristicas_textura_3d(normalizada, banda_3d)
    wavelet = caracteristicas_wavelet(normalizada, banda_3d)
    return {**textura_2d, **{f"textura3d_{n}": x for n, x in textura_3d.items()},
            **{f"wavelet_{n}": x for n, x in wavelet.items()}}


def diferencia_relativa_pct(a, b):
    # Denominador absoluto: también funciona para correlaciones negativas.
    # Si mpr-1 vale cero, el porcentaje no está definido.
    return 100 * (b - a) / a.abs().replace(0, np.nan)


# Corre el test-retest sobre las primeras visitas de cada paciente.
# ruta_csv: si se da, guarda la tabla después de cada visita (por si algo falla a mitad de camino).
def test_retest(pacientes, ruta_dataset, ruta_datos_clinicos, visitas_por_paciente=2, ruta_csv=None):
    filas = []
    for paciente_id in pacientes:
        datos = cargar_datos_clinicos(ruta_datos_clinicos, paciente_id)
        for mri_id in datos["MRI ID"].head(visitas_por_paciente):
            carpeta_raw = buscar_carpeta_visita(ruta_dataset, mri_id)
            if carpeta_raw is None:
                print(f"  {mri_id}: no se encontró la carpeta, se saltea")
                continue
            print(f"\n### Test-retest {mri_id}")
            fila = medir_test_retest_visita(carpeta_raw, mri_id)
            if fila is None:
                continue
            fila["paciente"] = paciente_id
            filas.append(fila)
            if ruta_csv:
                pd.DataFrame(filas).to_csv(ruta_csv, index=False)

    if not filas:
        return None

    tabla = pd.DataFrame(filas)
    tabla["dif_tejido_ml"] = (tabla["tejido_mpr2_ml"] - tabla["tejido_mpr1_ml"]).round(1)
    tabla["dif_tejido_pct"] = (100 * tabla["dif_tejido_ml"] / tabla["tejido_mpr1_ml"].abs().replace(0, np.nan)).round(2)
    tabla["dif_ventriculos_ml"] = (tabla["ventriculos_mpr2_ml"] - tabla["ventriculos_mpr1_ml"]).round(2)
    tabla["dif_ventriculos_pct"] = (100 * tabla["dif_ventriculos_ml"] / tabla["ventriculos_mpr1_ml"].abs().replace(0, np.nan)).round(2)
    columnas = ["paciente", "mri_id", "tejido_mpr1_ml", "tejido_mpr2_ml", "dif_tejido_ml", "dif_tejido_pct",
                "ventriculos_mpr1_ml", "ventriculos_mpr2_ml", "dif_ventriculos_ml", "dif_ventriculos_pct",
                "correlacion_registro"]
    for nombre in CARACTERISTICAS_TEST_RETEST:
        a, b = tabla[f"{nombre}_mpr1"], tabla[f"{nombre}_mpr2"]
        tabla[f"dif_{nombre}"] = b - a
        tabla[f"dif_{nombre}_pct"] = diferencia_relativa_pct(a, b)
        columnas += [f"{nombre}_mpr1", f"{nombre}_mpr2", f"dif_{nombre}", f"dif_{nombre}_pct"]
    tabla = tabla[columnas]
    if ruta_csv:
        tabla.to_csv(ruta_csv, index=False)
    return tabla


# Resumen intrasesión: mantenerlo separado del error longitudinal.
def resumir_test_retest_textura(tabla):
    filas = []
    for nombre in CARACTERISTICAS_TEST_RETEST:
        if f"dif_{nombre}" not in tabla:
            continue
        dif = tabla[f"dif_{nombre}"].replace([np.inf, -np.inf], np.nan).dropna()
        pct = tabla[f"dif_{nombre}_pct"].replace([np.inf, -np.inf], np.nan).dropna()
        familia = ("GLCM 3D" if nombre.startswith("textura3d_") else
                   "Wavelet" if nombre.startswith("wavelet_") else "GLCM 2D")
        filas.append({"caracteristica": nombre, "familia": familia,
                      "pares_validos": len(dif), "pares_pct_validos": len(pct),
                      "sesgo_mpr2_menos_mpr1": dif.mean(),
                      "mediana_error_absoluto": dif.abs().median(),
                      "mediana_error_pct": pct.abs().median()})
    return pd.DataFrame(filas)


def imprimir_test_retest(tabla, datos_visitas=None):
    print("\n================ TEST-RETEST (misma sesión) ================")
    for nombre in ("tejido", "ventriculos"):
        dif = tabla[f"dif_{nombre}_ml"].dropna()
        pct = tabla[f"dif_{nombre}_pct"].replace([np.inf, -np.inf], np.nan).dropna()
        print(f"  {nombre}: mediana |diferencia| = {dif.abs().median():.3f} ml; "
              f"{pct.abs().median():.2f}% (n={len(dif)})")
    print(resumir_test_retest_textura(tabla).to_string(index=False))
    print("La variabilidad entre visitas se estima por separado mediante residuos.")


def guardar_test_retest_textura(tabla, carpeta_resultados, al_guardar_grafico=None):
    salida = Path(carpeta_resultados)
    graficos = salida / "Graficos"
    graficos.mkdir(parents=True, exist_ok=True)
    resumen = resumir_test_retest_textura(tabla)
    resumen.to_csv(salida / "resumen_test_retest_textura.csv", index=False)
    if not resumen.empty:
        ruta = graficar_test_retest_textura(resumen, graficos / "test_retest_textura.png")
        if al_guardar_grafico is not None:
            al_guardar_grafico(ruta)
    return resumen


# =============================================================================
# 3. MRBrainS18
# =============================================================================

# Lleva una máscara nuestra (grilla de la T1 de 1 mm) a la grilla de la segmentación manual
def a_grilla_manual(mascara, affine_mascara, imagen_manual):
    origen = nib.Nifti1Image(mascara.astype(np.float32), affine_mascara)
    remuestreada = resample_from_to(origen, imagen_manual, order=1)
    return np.asarray(remuestreada.dataobj) > 0.5


def dice(a, b):
    total = a.sum() + b.sum()
    return 2.0 * (a & b).sum() / total if total > 0 else np.nan


def validar_sujeto_mrbrains(carpeta_sujeto, carpeta_figuras):
    sujeto = os.path.basename(os.path.normpath(carpeta_sujeto))
    ruta_segm, ruta_t1 = buscar_archivos_mrbrains(carpeta_sujeto)
    if ruta_segm is None:
        print(f"  {sujeto}: no se encontraron segm.nii.gz y una T1 de 1 mm, se saltea")
        return None
    print(f"\n### MRBrainS18 sujeto {sujeto}  (T1: {ruta_t1})")

    # ---- Nuestro procesamiento (igual que main.py, con una sola adquisición) ----
    t1, tamano_voxel, affine = cargar_t1_como_oasis(ruta_t1)
    corregida, _, mascara_cabeza = corregir_bias_field(t1, tamano_voxel)
    normalizada, _, _ = normalizar_intensidad(corregida, mascara_cabeza)
    tejido, zona, umbral, _, transformada_atlas = mascara_cerebro(normalizada, mascara_cabeza, tamano_voxel)
    ventriculos, info = segmentar_ventriculos(
        normalizada, zona, tejido, umbral, tamano_voxel, transformada_atlas=transformada_atlas
    )

    # ---- Referencia manual ----
    imagen_manual = nib.load(ruta_segm)
    etiquetas = np.asarray(imagen_manual.dataobj).astype(int)
    voxel_manual = imagen_manual.header.get_zooms()[:3]
    ventriculos_manual = etiquetas == ETIQUETA_VENTRICULOS_MRBRAINS

    # ---- Comparación en la grilla de la segmentación manual ----
    ventriculos_en_manual = a_grilla_manual(ventriculos, affine, imagen_manual)
    zona_en_manual = a_grilla_manual(zona, affine, imagen_manual)
    intracraneal_manual = etiquetas > 0   # todo lo etiquetado: tejido + LCR + ventrículos

    fila = {
        "sujeto": sujeto,
        "ventriculos_manual_ml": round(volumen_ml(ventriculos_manual, voxel_manual), 2),
        "ventriculos_propio_ml": round(volumen_ml(ventriculos_en_manual, voxel_manual), 2),
        "dice_ventriculos": round(dice(ventriculos_en_manual, ventriculos_manual), 3),
        "estado_ventricular": info.get("estado", ""),
        # Control del registro del atlas: la zona del cerebro no debería ser mucho más grande
        # que el interior del cráneo marcado a mano. Si da > 1.3, el atlas quedó agrandado
        # (sobre el cráneo/cuero cabelludo); conviene mirar la figura de ese sujeto.
        "zona_atlas_vs_intracraneal": round(zona_en_manual.sum() / max(intracraneal_manual.sum(), 1), 2),
    }
    fila["error_ventriculos_pct"] = round(100 * (fila["ventriculos_propio_ml"] / fila["ventriculos_manual_ml"] - 1), 1)
    print(f"  Ventrículos: manual {fila['ventriculos_manual_ml']} ml | nuestro {fila['ventriculos_propio_ml']} ml "
          f"| error {fila['error_ventriculos_pct']:+.1f}% | Dice {fila['dice_ventriculos']}")
    if fila["zona_atlas_vs_intracraneal"] > 1.3:
        print(f"  Nota: la zona del atlas mide {fila['zona_atlas_vs_intracraneal']} veces el interior del cráneo "
              "marcado a mano (atlas agrandado). Revisar la figura de control de este sujeto.")

    # Figura de control sobre la T1 registrada a la grilla manual (si está), si no la propia segmentación
    t1_reg = glob.glob(os.path.join(carpeta_sujeto, "**", "reg_T1.nii.gz"), recursive=True)
    fondo = np.asarray(nib.load(t1_reg[0]).dataobj) if t1_reg else etiquetas.astype(float)
    graficar_validacion_mrbrains(fondo, ventriculos_manual, ventriculos_en_manual, sujeto,
                                 os.path.join(carpeta_figuras, f"ventriculos_sujeto_{sujeto}.png"))
    return fila


# Valida todos los sujetos que haya en ruta_mrbrains (cada uno con su segm.nii.gz).
# Devuelve None si no hay datos de MRBrainS18.
def validacion_mrbrains(ruta_mrbrains, carpeta_figuras, ruta_csv=None):
    carpetas = sorted(c for c in glob.glob(os.path.join(ruta_mrbrains, "**", ""), recursive=True)
                      if os.path.isfile(os.path.join(c, "segm.nii.gz")))
    if not carpetas:
        return None

    filas = []
    for carpeta in carpetas:
        fila = validar_sujeto_mrbrains(carpeta, carpeta_figuras)
        if fila is not None:
            filas.append(fila)
            if ruta_csv:
                pd.DataFrame(filas).to_csv(ruta_csv, index=False)
    return pd.DataFrame(filas) if filas else None


def imprimir_validacion_mrbrains(tabla):
    print("\n========== VALIDACIÓN DE VENTRÍCULOS CONTRA SEGMENTACIÓN MANUAL (MRBrainS18) ==========")
    print(tabla.to_string(index=False))
    print(f"\nVentrículos: Dice medio {tabla['dice_ventriculos'].mean():.3f} | "
          f"error de volumen medio {tabla['error_ventriculos_pct'].mean():+.1f}% "
          f"(en valor absoluto {tabla['error_ventriculos_pct'].abs().mean():.1f}%)")
    if len(tabla) >= 3:
        r = np.corrcoef(tabla["ventriculos_manual_ml"], tabla["ventriculos_propio_ml"])[0, 1]
        print(f"Correlación entre volumen manual y nuestro: r = {r:.3f}")

# =============================================================================
# 4. VALIDACIÓN DEL FILTRADO VENTRICULAR Y RUIDO RICIAN
# =============================================================================

FILTROS_VENTRICULARES = {
    "Sin filtro": {"filtro": "sin_filtro"},
    "Gauss 0.3 mm": {"filtro": "gaussiano", "sigma_mm": 0.3},
    "Gauss 0.6 mm": {"filtro": "gaussiano", "sigma_mm": 0.6},
    "Gauss 1.0 mm": {"filtro": "gaussiano", "sigma_mm": 1.0},
    "Mediana 3": {"filtro": "mediana", "tamano_mediana": 3},
}
FILTRO_BASE = "Gauss 0.6 mm"
NIVELES_RUIDO = [0.0, 0.02, 0.05, 0.08]
REPETICIONES = 5


def simular_rician(salida, registrar_figura):

    # Fantoma 3D: LCR oscuro dentro de tejido cerebral más brillante.
    # La máscara geométrica es la verdad conocida, no una segmentación estimada.
    voxel = (1.0, 1.0, 1.25)
    x, y, z = np.ogrid[-24:24, -24:24, -24:24]
    verdad = (x / 8)**2 + (y / 12)**2 + (z / 6)**2 <= 1
    lcr, tejido, umbral = 0.06, 0.34, 0.20
    limpia = np.where(verdad, lcr, tejido).astype(np.float32)
    # Transición parcial de intensidades, modelo simplificado de resolución finita.
    ideal = ndimage.gaussian_filter(limpia, [0.45 / v for v in voxel])
    d_in = ndimage.distance_transform_edt(verdad, sampling=voxel)
    d_out = ndimage.distance_transform_edt(~verdad, sampling=voxel)
    borde = (verdad & (d_in <= 2)) | (~verdad & (d_out <= 2))
    interior = verdad & (d_in > 3)
    rng = np.random.default_rng(42)
    filas = []

    for sigma in NIVELES_RUIDO:
        for repeticion in range(REPETICIONES if sigma else 1):
            ruidosa = ruido_rician(ideal, sigma, rng)
            # Todos los filtros reciben exactamente la misma realización de ruido.
            for nombre, parametros in FILTROS_VENTRICULARES.items():
                suave = suavizar_para_ventriculos(ruidosa, voxel, **parametros)
                mascara = suave <= umbral
                filas.append({
                    "filtro": nombre, "sigma_ruido": sigma,
                    "repeticion": repeticion + 1,
                    "dice": dice(mascara, verdad),
                    "error_volumen_pct": 100 * (mascara.sum() - verdad.sum()) / verdad.sum(),
                    "error_borde_pct": 100 * np.mean(mascara[borde] != verdad[borde]),
                    "sesgo_lcr": float(suave[interior].mean() - lcr),
                    "std_lcr": float(suave[interior].std()),
                })
    tabla = pd.DataFrame(filas)
    tabla.to_csv(salida / "simulacion_rician.csv", index=False)
    registrar_figura(graficar_simulacion_rician(
        tabla, FILTROS_VENTRICULARES, salida / "simulacion_rician.png"))
    return tabla


def _normalizar_para_filtros(volumen, voxel):
    corregida, _, cabeza = corregir_bias_field(volumen, voxel)
    normalizada, _, _ = normalizar_intensidad(corregida, cabeza)
    return normalizada, cabeza


def comparar_segmentaciones(normalizada, voxel, tejido, zona, umbral, atlas, sujeto,
                             salida, registrar_figura):
    mascaras, filas = {}, []
    for nombre, parametros in FILTROS_VENTRICULARES.items():
        mascara, info = segmentar_ventriculos(
            normalizada, zona, tejido, umbral, voxel,
            transformada_atlas=atlas, **parametros)
        mascaras[nombre] = mascara
        filas.append({"sujeto": sujeto, "filtro": nombre,
                      "volumen_ml": info["volumen_ml"],
                      "umbral_lcr": info["umbral_utilizado"],
                      "estado": info["estado"]})
    tabla = pd.DataFrame(filas)
    v_base = tabla.loc[tabla.filtro == FILTRO_BASE, "volumen_ml"].iloc[0]
    tabla["delta_vs_base_pct"] = (100 * (tabla.volumen_ml - v_base) / v_base
                                  if np.isfinite(v_base) and v_base > 0 else np.nan)
    tabla["dice_vs_base"] = [dice(mascaras[n], mascaras[FILTRO_BASE])
                              if np.isfinite(v) and np.isfinite(v_base) else np.nan
                              for n, v in zip(tabla.filtro, tabla.volumen_ml)]
    registrar_figura(graficar_comparacion_filtros(
        normalizada, mascaras, tabla, sujeto, FILTROS_VENTRICULARES,
        FILTRO_BASE, salida / f"comparacion_{sujeto}.png"))
    return tabla, mascaras


def analizar_filtros_oasis(pacientes, ruta_dataset, salida, registrar_figura):
    tablas = []
    for paciente in pacientes:
        mri_id = f"{paciente}_MR1"
        carpeta = buscar_carpeta_visita(str(ruta_dataset), mri_id)
        rutas = listar_adquisiciones(carpeta) if carpeta else []
        if not rutas:
            print(f"AVISO: {mri_id} no está extraído; se omite.")
            continue
        print(f"OASIS: {mri_id} ({len(rutas)} adquisiciones)", flush=True)
        voxel = leer_tamano_voxel(rutas[0])
        volumenes = [cargar_volumen_nifti(r) for r in rutas]
        promedio, _ = promediar_adquisiciones(volumenes, voxel)
        normalizada, cabeza = _normalizar_para_filtros(promedio, voxel)
        norm1, cabeza1 = _normalizar_para_filtros(volumenes[0], voxel)
        tejido, zona, umbral, _, atlas = mascara_cerebro(normalizada, cabeza, voxel, norm1, cabeza1)
        tabla, _ = comparar_segmentaciones(normalizada, voxel, tejido, zona, umbral, atlas, mri_id,
                                           salida, registrar_figura)
        tablas.append(tabla)
        pd.concat(tablas, ignore_index=True).to_csv(salida / "comparacion_oasis.csv", index=False)
    return pd.concat(tablas, ignore_index=True) if tablas else pd.DataFrame()


def analizar_filtros_mrbrains(ruta_dataset, salida, registrar_figura):
    tablas = []
    for ruta_segm in sorted((Path(ruta_dataset) / "MRBrainS18").rglob("segm.nii.gz")):
        carpeta = ruta_segm.parent
        segm, t1 = buscar_archivos_mrbrains(str(carpeta))
        if not segm or not t1:
            print(f"AVISO: no hay T1 de 1 mm en {carpeta}")
            continue
        sujeto = f"MRBrainS_{carpeta.name}"
        print(sujeto, flush=True)
        volumen, voxel, affine = cargar_t1_como_oasis(t1)
        normalizada, cabeza = _normalizar_para_filtros(volumen, voxel)
        tejido, zona, umbral, _, atlas = mascara_cerebro(normalizada, cabeza, voxel)
        tabla, mascaras = comparar_segmentaciones(normalizada, voxel, tejido, zona, umbral, atlas, sujeto,
                                                 salida, registrar_figura)
        manual = nib.load(segm)
        verdad = np.asarray(manual.dataobj) == ETIQUETA_VENTRICULOS_MRBRAINS
        # La etiqueta incluye todos los ventrículos; nuestro método solo los laterales.
        tabla["dice_manual_total"] = [dice(a_grilla_manual(mascaras[n], affine, manual), verdad)
                                       if np.isfinite(v) else np.nan
                                       for n, v in zip(tabla.filtro, tabla.volumen_ml)]
        tablas.append(tabla)
        pd.concat(tablas, ignore_index=True).to_csv(salida / "comparacion_mrbrains.csv", index=False)
    return pd.concat(tablas, ignore_index=True) if tablas else pd.DataFrame()


def validar_filtros_ventriculares(pacientes, ruta_dataset="Dataset",
                                  carpeta_resultados="Resultados",
                                  al_guardar_grafico=None):
    """Compara filtros de forma independiente; no modifica el CSV de la cohorte."""
    salida = Path(carpeta_resultados) / "Analisis_Filtros"
    salida.mkdir(parents=True, exist_ok=True)

    def registrar_figura(ruta):
        if ruta is not None and al_guardar_grafico is not None:
            al_guardar_grafico(ruta)

    print("\n### Validación de filtros ventriculares ###")
    sintetico = simular_rician(salida, registrar_figura)
    oasis = analizar_filtros_oasis(pacientes, ruta_dataset, salida, registrar_figura)
    mrbrains = analizar_filtros_mrbrains(ruta_dataset, salida, registrar_figura)
    registrar_figura(graficar_metricas_filtros(
        oasis, FILTROS_VENTRICULARES, "volumen_ml", "Volumen ventricular (ml)",
        salida / "volumen_oasis.png"))
    registrar_figura(graficar_metricas_filtros(
        mrbrains, FILTROS_VENTRICULARES, "dice_manual_total",
        "Dice vs. ventrículos manuales totales", salida / "dice_mrbrains.png"))
    if oasis.empty:
        print("AVISO: no hay primeras visitas OASIS extraídas para comparar.")
    if mrbrains.empty:
        print("AVISO: MRBrainS18 no disponible; no hay validación manual real.")
    print(f"Resultados guardados en {salida}")
    return {"simulacion": sintetico, "oasis": oasis, "mrbrains": mrbrains}



# =============================================================================
# 5. CONCORDANCIA VISITA A VISITA Y VARIABILIDAD LONGITUDINAL
# =============================================================================

def bland_altman_oasis(datos):
    """Diferencia propio - OASIS, en puntos porcentuales de nWBV.

    Límites descriptivos clásicos; las visitas de un sujeto no son independientes.
    No son intervalos de confianza ni límites ajustados por medidas repetidas.
    """
    columnas = [c for c in ("paciente", "grupo", "mri_id", "visita") if c in datos]
    tabla = datos[columnas + ["nwbv_propio", "nwbv_oasis"]].copy()
    for c in ("nwbv_propio", "nwbv_oasis"):
        tabla[c] = pd.to_numeric(tabla[c], errors="coerce")
    tabla = tabla.replace([np.inf, -np.inf], np.nan).dropna(subset=["nwbv_propio", "nwbv_oasis"])
    if "mri_id" in tabla and tabla["mri_id"].duplicated().any():
        raise ValueError("Hay MRI ID repetidos en el CSV longitudinal; revisar antes de validar.")
    tabla["media_nwbv_pct"] = 50 * (tabla.nwbv_propio + tabla.nwbv_oasis)
    tabla["diferencia_pp"] = 100 * (tabla.nwbv_propio - tabla.nwbv_oasis)
    dif = tabla.diferencia_pp
    sesgo, sd = dif.mean(), dif.std(ddof=1)
    r = (tabla.nwbv_propio.corr(tabla.nwbv_oasis) if len(tabla) >= 2
         and tabla.nwbv_propio.nunique() > 1 and tabla.nwbv_oasis.nunique() > 1 else np.nan)
    resumen = pd.DataFrame([{"visitas_validas": len(tabla),
        "pacientes": tabla.paciente.nunique() if "paciente" in tabla else np.nan,
        "correlacion_pearson": r, "sesgo_pp": sesgo, "sd_diferencias_pp": sd,
        "limite_inferior_pp": sesgo - 1.96 * sd, "limite_superior_pp": sesgo + 1.96 * sd}])
    return tabla, resumen


def error_entre_visitas(datos):
    """Ajuste individual: s = sqrt(SSE/(n-2)); cambio = pendiente * duración.

    Se requieren 3 tiempos distintos para estimar dispersión residual.
    Es variabilidad respecto del modelo lineal, no una medición pura del error.
    """
    detalle, resumen = [], []
    variables = ("volumen_tejido_ml", "volumen_ventricular_ml")
    for paciente, filas in datos.groupby("paciente", sort=False):
        for variable in variables:
            if variable not in filas:
                continue
            cols = ["anios_desde_primera", variable] + (["mri_id"] if "mri_id" in filas else [])
            pares = filas[cols].copy()
            for c in ("anios_desde_primera", variable):
                pares[c] = pd.to_numeric(pares[c], errors="coerce")
            pares = pares.replace([np.inf, -np.inf], np.nan).dropna(subset=["anios_desde_primera", variable])
            pares = pares.sort_values("anios_desde_primera")
            t, y = pares.anios_desde_primera.to_numpy(), pares[variable].to_numpy()
            n = len(t)
            fila = {"paciente": paciente, "variable": variable, "visitas_validas": n,
                    "anios_seguimiento": float(np.ptp(t)) if n else np.nan,
                    "pendiente_ml_anio": np.nan, "cambio_ajustado_ml": np.nan,
                    "error_residual_ml": np.nan, "cambio_sobre_error": np.nan,
                    "estado": "menos de 3 tiempos distintos"}
            if n >= 3 and np.unique(t).size >= 3:
                a, b = np.polyfit(t, y, 1)
                ajuste = a*t + b
                residuo = y - ajuste
                error = np.sqrt(np.sum(residuo**2)/(n-2))
                # No generar cocientes enormes por redondeo numérico de un ajuste perfecto.
                tolerancia = np.finfo(float).eps * max(1., np.max(np.abs(y))) * 100
                cambio = a * np.ptp(t)
                fila.update(pendiente_ml_anio=a, cambio_ajustado_ml=cambio,
                            error_residual_ml=error,
                            cambio_sobre_error=abs(cambio)/error if error > tolerancia else np.nan,
                            estado="ok" if error > tolerancia else "residuo nulo; cociente no definido")
                for i, (ti, yi, ai, ri) in enumerate(zip(t, y, ajuste, residuo)):
                    detalle.append({"paciente": paciente, "variable": variable,
                                    "mri_id": pares.mri_id.iloc[i] if "mri_id" in pares else "",
                                    "anios_desde_primera": ti, "medido_ml": yi,
                                    "ajustado_ml": ai, "residuo_ml": ri})
            resumen.append(fila)
    return pd.DataFrame(detalle, columns=["paciente", "variable", "mri_id", "anios_desde_primera",
                                         "medido_ml", "ajustado_ml", "residuo_ml"]), pd.DataFrame(resumen)


def validar_longitudinal(datos, carpeta_resultados="Resultados", al_guardar_grafico=None):
    salida = Path(carpeta_resultados)
    graficos = salida / "Graficos"
    graficos.mkdir(parents=True, exist_ok=True)
    pares, resumen_ba = bland_altman_oasis(datos)
    residuos, resumen_error = error_entre_visitas(datos)
    pares.to_csv(salida / "bland_altman_visitas.csv", index=False)
    resumen_ba.to_csv(salida / "bland_altman_resumen.csv", index=False)
    residuos.to_csv(salida / "residuos_entre_visitas.csv", index=False)
    resumen_error.to_csv(salida / "error_entre_visitas.csv", index=False)
    rutas = []
    if not pares.empty:
        rutas.append(graficar_bland_altman(pares, resumen_ba, graficos / "bland_altman_oasis.png"))
    if not residuos.empty:
        rutas.append(graficar_residuos_longitudinales(residuos, graficos / "residuos_entre_visitas.png"))
    if al_guardar_grafico is not None:
        for ruta in rutas:
            al_guardar_grafico(ruta)
    print("\nBland-Altman: nWBV propio menos OASIS (puntos porcentuales)")
    print(resumen_ba.to_string(index=False))
    print("\nVariabilidad residual por paciente (ml)")
    print(resumen_error.to_string(index=False))
    return resumen_ba, resumen_error
