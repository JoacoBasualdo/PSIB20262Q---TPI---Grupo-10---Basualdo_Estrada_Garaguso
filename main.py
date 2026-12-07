# ==========================================
# DEL DATASET: EVALUACIÓN CLÍNICA Y MÉTRICAS VOLUMÉTRICAS
# ==========================================
#
# Group: Etiqueta general del paciente durante el estudio.
#   - 'Nondemented' = Sano
#   - 'Demented' = Con Alzheimer/Demencia
#   - 'Converted' = Empezó sano y desarrolló demencia durante el estudio.
#
# MMSE: Puntuación del Mini-Mental State Examination. 
#   - Test estandarizado de evaluación cognitiva (0 a 30). 
#   - Un puntaje menor a 24 suele indicar deterioro cognitivo.
#
# CDR: Calificación Clínica de Demencia (Clinical Dementia Rating). 
#   - Etiqueta médica del nivel de gravedad:
#       0.0 = Sano / Normal
#       0.5 = Demencia muy leve
#       1.0 = Demencia leve
#       2.0 = Demencia moderada
#
# eTIV: Estimated Total Intracranial Volume (Volumen intracraneal total estimado).
#   - Representa el tamaño total del cráneo (medido en mm^3). 
#   - Permanece constante en el tiempo en adultos y sirve para normalizar 
#     las medidas del cerebro de distintas personas.
#
# nWBV: Normalized Whole Brain Volume (Volumen cerebral total normalizado).
#   - Es la proporción del cráneo que efectivamente está ocupada por tejido cerebral. 
#   - Se calcula dividiendo el volumen del cerebro por el eTIV. 
#   - Variable fundamental: una caída en este valor indica atrofia y pérdida de masa encefálica.
#
# ASF: Atlas Scaling Factor (Factor de escalamiento del atlas).
#   - Coeficiente matemático que indica cuánto hay que comprimir o expandir el cráneo 
#     del paciente para que coincida con un molde de cerebro estándar (atlas de Talairach). 
#   - Es inversamente proporcional al eTIV.



# La idea es seleccionar un paciente sano, uno enfermo y uno converted. 
# El paciente 70 tuvo 5 visitias entre los 80 y 86 años y siempre estuvo sano.
# El paciente 48 tuvo 5 visitas entre los 66 y 69. Ingreso y se mantuvo con un nivel de demencia leve (1.0)
# El paciente 127 tuvo 5 visitas a lo largo de 7 años. Ingreso con sano y a partir de la seguna sesion tenia demencia muy leve
# El paciente 87 entro con 1.0 de demencia y aumento a 2.0 en solo 2 años.

# =============================================================================
# ESTRUCTURA DEL CÓDIGO (carpeta Funciones/)
# =============================================================================
#   Lectura.py         carga de imágenes, tamaño de vóxel, Excel clínico (y MRBrainS18)
#   Procesamiento.py   promediado de adquisiciones, corrección de bias (N4), normalización
#   Features.py        extracción del cerebro, registro entre visitas, ventrículos, fracción ventricular
#   Interpretacion.py  evolución en el tiempo de cerebro y ventrículos, relación con CDR/MMSE
#   Validacion.py      concordancia con OASIS, test-retest y comparación con MRBrainS18
#   Visualizacion.py   todas las figuras
#   Reporte.py         PDF por paciente y máscaras ventriculares en NIfTI
#   Descarga.py        descarga/extracción del dataset (se corre aparte: python descargar_dataset.py)

import os
import numpy as np
import pandas as pd
import SimpleITK as sitk
from Funciones.Lectura import cargar_datos_clinicos, buscar_carpeta_visita, listar_adquisiciones, leer_tamano_voxel, cargar_volumen_nifti
from Funciones.Procesamiento import promediar_adquisiciones, filtro_mediana, corregir_bias_field, normalizar_intensidad
from Funciones.Features import (mascara_cerebro, mascara_cerebro_seguimiento, volumen_ml, segmentar_ventriculos, fraccion_ventricular,
                                banda_periventricular, caracteristicas_textura, GROSOR_BANDA_MM,
                                medir_hipocampo, banda_periventricular_sin_borde, caracteristicas_textura_3d,
                                SEPARACION_VOLUMEN_PARCIAL_MM, caracteristicas_wavelet,
                                tejido_con_umbral, mapas_wavelet)
from Funciones.Interpretacion import (calcular_evolucion, resumir_pacientes, calcular_cambios_ventriculares, analizar_evolucion_clinica,
                                      calcular_cambios_textura, analizar_variacion_umbral, calcular_evolucion_hipocampo)
from Funciones.Validacion import (concordancia_oasis, imprimir_concordancia_oasis, test_retest, imprimir_test_retest,
                                  validacion_mrbrains, imprimir_validacion_mrbrains, validar_filtros_ventriculares,
                                  validar_longitudinal, guardar_test_retest_textura)
from Funciones.Visualizacion import (visualizar_planos_ortogonales, graficar_histogramas_visitas, visualizar_mascaras,
                                     graficar_histograma_umbral, visualizar_ventriculos, visualizar_comparacion_ventricular,
                                     guardar_graficos_evolucion, graficar_evolucion_ventricular, graficar_fraccion_ventricular,
                                     graficar_analisis_clinico, graficar_concordancia_oasis,
                                     graficar_histograma_bias, visualizar_banda_textura, graficar_glcm, visualizar_hipocampo,
                                     graficar_evolucion_textura, graficar_tasas_textura, graficar_variacion_umbral,
                                     graficar_centros_kmedias, graficar_evolucion_hipocampo, visualizar_wavelet)
from Funciones import Reporte

RUTA_DATASET = "Dataset"
RUTA_DATOS_CLINICOS = os.path.join(RUTA_DATASET, "oasis_longitudinal_demographics.xlsx")
RUTA_RESULTADOS = "Resultados"
CANTIDAD_VISITAS = 5

# Pacientes a procesar (ver la descripción de cada uno en los comentarios de arriba)
PACIENTES = ["OAS2_0070", "OAS2_0048", "OAS2_0087", "OAS2_0127"]

# Tabla con una fila por visita: es lo que se usa después para la interpretación y la validación
RUTA_CSV = os.path.join(RUTA_RESULTADOS, "volumenes.csv")
RUTA_GRAFICOS = os.path.join(RUTA_RESULTADOS, "Graficos")

# ---- Qué partes correr ----
# PROCESAR_IMAGENES: si es False, no procesa las resonancias y usa el volumenes.csv ya
# generado (sirve para rehacer solo la interpretación y la validación, en segundos).
PROCESAR_IMAGENES = True
# Validaciones (ver Funciones/Validacion.py):
VALIDAR_CONCORDANCIA_OASIS = True   # segundos
VALIDAR_TEST_RETEST = True          # ~2-3 min por visita (VISITAS_TEST_RETEST por paciente)
VALIDAR_MRBRAINS = True             # ~1-2 min por sujeto; se saltea si no está Dataset/MRBrainS18
VALIDAR_FILTROS = False            # experimento opcional, independiente de la cohorte
VISITAS_TEST_RETEST = 2
RUTA_MRBRAINS = os.path.join(RUTA_DATASET, "MRBrainS18")

# Etapas del pipeline (una por archivo de Funciones/). Todo lo que se imprime y cada figura
# queda marcado con su etapa (Reporte.marcar_etapa); la interfaz muestra una pestaña por etapa.
ETAPAS = ["Lectura", "Procesamiento", "Features", "Interpretación", "Validación"]
# Pestaña extra de la interfaz: probabilidad de demencia del paciente según los modelos que
# entrenó clasificador.py (ver Funciones/Diagnostico.py). Se muestra primera.
ETAPA_DIAGNOSTICO = "Diagnóstico"


# Procesa todas las visitas de un paciente: acondicionamiento, extracción del cerebro y
# volúmenes. Genera un PDF con las figuras y devuelve una lista con una fila por visita.
# generar_figuras=False: no arma ninguna figura (modo cohorte, procesar_cohorte.py). Las
# mediciones son exactamente las mismas; solo se ahorra tiempo y memoria.
def procesar_paciente(paciente_id, cantidad_visitas=CANTIDAD_VISITAS, guardar_pdf=True, generar_figuras=True):
    Reporte.iniciar_registro()
    filas = []

    Reporte.marcar_etapa(ETAPAS[0])
    datos = cargar_datos_clinicos(RUTA_DATOS_CLINICOS, paciente_id)
    Reporte.agregar_subtitulo(f"Datos clínicos - {paciente_id}")
    Reporte.imprimir_datos_clinicos(datos)

    falta_mostrar_original = generar_figuras
    referencia = None  # datos de la primera visita (ver más abajo), contra la que se registran las demás
    valores_histograma = []
    nombres_histograma = []

    # Para comparar MR1 con la última visita sobre los mismos cortes anatómicos.
    # Solo se conservan dos imágenes en memoria; el resto del procesamiento no cambia.
    primera_visita_ventricular = None
    ultima_visita_ventricular = None

    for mri_id in datos["MRI ID"].head(cantidad_visitas):
        Reporte.agregar_subtitulo(f"Visita {mri_id}")
        Reporte.marcar_etapa(ETAPAS[0])

        carpeta_raw = buscar_carpeta_visita(RUTA_DATASET, mri_id)
        if carpeta_raw is None:
            print(f"Aviso: No se encontró la carpeta de {mri_id} en {RUTA_DATASET}")
            continue

        rutas = listar_adquisiciones(carpeta_raw)
        if not rutas:
            print(f"Aviso: No hay adquisiciones mpr en {carpeta_raw}")
            continue

        tamano_voxel = leer_tamano_voxel(rutas[0])
        volumenes = [cargar_volumen_nifti(ruta) for ruta in rutas]

        print(f"Carpeta: {carpeta_raw}")
        print(f"Tamaño de vóxel (mm): {tamano_voxel}")
        print(f"Adquisiciones encontradas: {len(rutas)}")
        for ruta, volumen in zip(rutas, volumenes):
            print(f"  {os.path.basename(ruta)}: {volumen.shape}")

        if falta_mostrar_original:
            fig_original = visualizar_planos_ortogonales(
                volumenes[0],
                titulo=f"{mri_id} - {os.path.basename(rutas[0])} sin promediar",
                tamano_voxel=tamano_voxel
            )
            Reporte.agregar_figura(fig_original)

        Reporte.marcar_etapa(ETAPAS[1])
        promedio, movimientos = promediar_adquisiciones(volumenes, tamano_voxel)

        print()
        print(f"Registro rígido contra {os.path.basename(rutas[0])}:")
        for ruta, (rotacion, traslacion) in zip(rutas[1:], movimientos):
            print(f"  {os.path.basename(ruta)}: rotación máx = {rotacion:.2f}°, traslación = {traslacion:.2f} mm")

        if generar_figuras:
            fig = visualizar_planos_ortogonales(
                promedio,
                titulo=f"{mri_id} - Promedio de {len(rutas)} adquisiciones",
                tamano_voxel=tamano_voxel
            )
            Reporte.agregar_figura(fig)

        corregida, bias, mascara = corregir_bias_field(promedio, tamano_voxel)
        bias_min, bias_max = np.percentile(bias[mascara], [1, 99])

        print()
        print("Corrección de bias field (N4):")
        print(f"  El bias varía entre {bias_min:.2f} y {bias_max:.2f} dentro de la cabeza")

        if generar_figuras:
            fig_corregida = visualizar_planos_ortogonales(
                corregida,
                titulo=f"{mri_id} - Promedio corregido por bias field (N4)",
                tamano_voxel=tamano_voxel
            )
            Reporte.agregar_figura(fig_corregida)

            fig_histograma_bias = graficar_histograma_bias(
                promedio[mascara], corregida[mascara],
                titulo=f"{mri_id} - Histograma de la cabeza antes y después de N4"
            )
            Reporte.agregar_figura(fig_histograma_bias)

        normalizada, valor_bajo, valor_alto = normalizar_intensidad(corregida, mascara)

        print()
        print("Normalización de intensidad (percentiles 1 y 99):")
        print(f"  Valor llevado a 0: {valor_bajo:.1f}")
        print(f"  Valor llevado a 1: {valor_alto:.1f}")

        if generar_figuras:
            fig_normalizada = visualizar_planos_ortogonales(
                normalizada,
                titulo=f"{mri_id} - Corregida y normalizada",
                tamano_voxel=tamano_voxel
            )
            Reporte.agregar_figura(fig_normalizada)

        # ---- Extracción del cerebro (skull stripping) ----
        Reporte.marcar_etapa(ETAPAS[2])
        # El atlas se ubica sobre UNA sola adquisición (mpr-1, corregida y normalizada): con el
        # promedio, que tiene menos ruido, la máscara aproximada puede pegarse a la cara y el
        # cuello y el atlas queda mal ubicado. El promedio está en la misma grilla que mpr-1,
        # así que la zona obtenida sirve directamente para medir sobre el promedio.
        corregida_1, _, mascara_1 = corregir_bias_field(volumenes[0], tamano_voxel)
        normalizada_1, _, _ = normalizar_intensidad(corregida_1, mascara_1)

        # Primera visita: se registra el atlas MNI152.
        # Visitas siguientes: se lleva la zona del cerebro de la primera con un registro rígido.
        if referencia is None:
            mascara_tejido, mascara_intracraneal, umbral, centros, transformada_atlas = mascara_cerebro(
                normalizada, mascara, tamano_voxel, normalizada_1, mascara_1
            )
            referencia = {
                "mri_id": mri_id,
                "normalizada": normalizada,
                "intracraneal": mascara_intracraneal,
                "tamano_voxel": tamano_voxel,
                "transformada_atlas": transformada_atlas,
                "umbral": umbral,
            }
            origen_zona = "atlas MNI152 (registro afín)"
            corr = 1.0  # la primera visita es la referencia: no se registra contra nada
        else:
            mascara_tejido, mascara_intracraneal, umbral, centros, (rot, tras, corr), transformada_visitas = mascara_cerebro_seguimiento(
                normalizada, mascara, tamano_voxel, referencia, normalizada_1, mascara_1,
                devolver_transformada=True
            )
            transformada_atlas = sitk.CompositeTransform([
                referencia["transformada_atlas"], transformada_visitas
            ])
            origen_zona = (f"{referencia['mri_id']} (registro rígido: rotación máx = {rot:.2f}°, "
                           f"traslación = {tras:.2f} mm, correlación = {corr:.3f})")

        volumen_tejido = volumen_ml(mascara_tejido, tamano_voxel)
        volumen_intracraneal = volumen_ml(mascara_intracraneal, tamano_voxel)
        fila = datos[datos["MRI ID"] == mri_id].iloc[0]
        etiv_ml = fila["eTIV"]  # en el Excel está en cm^3 = ml
        nwbv_propio = volumen_tejido / etiv_ml

        # Mismo cerebro medido con el umbral de la primera visita ("la misma balanza").
        # Si la atrofia con umbral fijo se parece a la de umbral propio, el cambio de umbral
        # entre visitas no está metiendo error. En la primera visita las dos coinciden.
        if referencia["mri_id"] == mri_id:
            volumen_tejido_umbral_fijo = volumen_tejido
        else:
            mascara_tejido_fijo = tejido_con_umbral(
                normalizada, mascara, mascara_intracraneal, tamano_voxel, referencia["umbral"]
            )
            volumen_tejido_umbral_fijo = volumen_ml(mascara_tejido_fijo, tamano_voxel)

        # ---- Segmentación preliminar de los ventrículos laterales ----
        mascara_ventricular, info_ventricular = segmentar_ventriculos(
            normalizada, mascara_intracraneal, mascara_tejido, umbral, tamano_voxel,
            transformada_atlas=transformada_atlas
        )
        volumen_ventricular = info_ventricular["volumen_ml"]
        # Ventrículos relativizados a la zona intracraneal (misma región en todas las visitas)
        fraccion_vent = fraccion_ventricular(volumen_ventricular, volumen_intracraneal)
        print(f"  Volumen ventricular estimado: {volumen_ventricular:.1f} ml "
              f"({info_ventricular['estado']})")
        print(f"  Fracción ventricular (ventrículos / zona intracraneal): {fraccion_vent:.3f}%")

        # Guardar la máscara binaria de cada visita en formato NIfTI 3D.
        # Se usa la affine de mpr-1: la segmentación tiene la misma grilla.
        ruta_mascara_ventricular = os.path.join(
            RUTA_RESULTADOS, "MascarasVentriculares", paciente_id,
            f"{mri_id}_ventriculos.nii.gz"
        )
        Reporte.guardar_mascara_ventricular(
            mascara_ventricular, rutas[0], ruta_mascara_ventricular
        )
        print(f"  Máscara 3D guardada en: {ruta_mascara_ventricular}")

        # ---- Volumen del hipocampo ----
        # Atlas probabilístico proyectado con la misma transformación que los ventrículos,
        # cruzado con la máscara de tejido (más LCR en la zona -> menos volumen).
        hipocampo = medir_hipocampo(mascara_tejido, mascara_intracraneal, tamano_voxel, transformada_atlas)
        print()
        print("Hipocampo (atlas probabilístico Harvard-Oxford x tejido):")
        print(f"  Izquierdo: {hipocampo['volumen_izquierdo_ml']:.2f} ml    "
              f"Derecho: {hipocampo['volumen_derecho_ml']:.2f} ml    "
              f"Total: {hipocampo['volumen_total_ml']:.2f} ml")
        print(f"  Fracción hipocampal (hipocampo / zona intracraneal): {hipocampo['fraccion_pct']:.3f}%")
        print(f"  Ocupación (parte de la zona del atlas que es tejido): {hipocampo['ocupacion']:.3f}")

        # ---- Textura del tejido periventricular ----
        # La banda sale de las máscaras (dónde medir); la textura, de la imagen normalizada.
        mascara_banda = banda_periventricular(mascara_ventricular, mascara_tejido, tamano_voxel)
        textura, glcm = caracteristicas_textura(normalizada, mascara_banda)
        volumen_banda = volumen_ml(mascara_banda, tamano_voxel)
        print()
        print(f"Textura de la banda periventricular ({GROSOR_BANDA_MM:.0f} mm alrededor de los ventrículos):")
        print(f"  Volumen de la banda: {volumen_banda:.1f} ml")
        for nombre, valor in textura.items():
            print(f"  {nombre.capitalize()}: {valor:.4f}")
        if glcm is None:
            print("  AVISO: la banda tiene muy pocos vóxeles (¿falló la segmentación ventricular?). "
                  "La textura queda sin calcular.")

        # ---- Textura 3D con control de volumen parcial ----
        # Banda separada del LCR (sin vóxeles mezcla) y GLCM con vecinos en las 3 dimensiones.
        mascara_banda_3d = banda_periventricular_sin_borde(
            mascara_ventricular, mascara_tejido, mascara_intracraneal, tamano_voxel
        )
        textura_3d, glcm_3d = caracteristicas_textura_3d(normalizada, mascara_banda_3d)
        volumen_banda_3d = volumen_ml(mascara_banda_3d, tamano_voxel)
        print()
        print(f"Textura 3D sin borde (banda de {SEPARACION_VOLUMEN_PARCIAL_MM:.0f} a "
              f"{SEPARACION_VOLUMEN_PARCIAL_MM + GROSOR_BANDA_MM:.0f} mm, lejos del LCR):")
        print(f"  Volumen de la banda: {volumen_banda_3d:.1f} ml")
        print(f"  {'':14s}{'2D (antes)':>12s}{'3D sin borde':>14s}")
        for nombre in textura:
            print(f"  {nombre.capitalize():14s}{textura[nombre]:12.4f}{textura_3d[nombre]:14.4f}")
        if glcm_3d is None:
            print("  AVISO: la banda 3D tiene muy pocos vóxeles. La textura 3D queda sin calcular.")

        # ---- Textura por wavelets (misma banda 3D sin borde) ----
        # Energía de los cambios de brillo a dos escalas: nivel 1 (1-2 mm) y nivel 2 (2-4 mm).
        wavelet = caracteristicas_wavelet(normalizada, mascara_banda_3d)
        print()
        print("Textura por wavelets (Haar, banda 3D sin borde):")
        for nivel, escala in ((1, "1-2 mm"), (2, "2-4 mm")):
            print(f"  Nivel {nivel} ({escala}): energía de detalle = {wavelet[f'detalle_n{nivel}']:.3e}    "
                  f"relativa = {wavelet[f'relativa_n{nivel}']:.3e}")

        # Para la figura comparativa se guardan MR1 y la última visita procesada.
        # 'transformada_visitas' viene de Features.py y lleva la visita actual a MR1.
        if primera_visita_ventricular is None:
            primera_visita_ventricular = {
                "id": mri_id,
                "imagen": normalizada,
                "mascara": mascara_ventricular,
                "tamano_voxel": tamano_voxel,
            }
        ultima_visita_ventricular = {
            "id": mri_id,
            "imagen": normalizada,
            "mascara": mascara_ventricular,
            "tamano_voxel": tamano_voxel,
            "transformada_visitas": (
                None if mri_id == primera_visita_ventricular["id"]
                else transformada_visitas
            ),
        }

        print()
        print("Extracción del cerebro:")
        print(f"  Zona del cerebro tomada de: {origen_zona}")
        print(f"  Centros de las clases (k-medias): {', '.join(f'{c:.3f}' for c in centros)}")
        print(f"  Umbral tejido / oscuro: {umbral:.3f}")
        print(f"  Volumen de tejido cerebral (gris + blanca): {volumen_tejido:.1f} ml")
        print(f"  Volumen de tejido con el umbral de {referencia['mri_id']} "
              f"({referencia['umbral']:.3f}): {volumen_tejido_umbral_fijo:.1f} ml "
              f"(diferencia: {volumen_tejido - volumen_tejido_umbral_fijo:+.1f} ml)")
        print(f"  Volumen intracraneal segmentado: {volumen_intracraneal:.1f} ml")
        print(f"  nWBV propio (tejido / eTIV de OASIS): {nwbv_propio:.3f}    nWBV de OASIS: {fila['nWBV']:.3f}")

        # Control: la zona del atlas no puede ser mucho más grande que el cráneo. En los casos
        # buenos da 1,05-1,2 veces el eTIV de OASIS; si el atlas quedó sobre la cara o el
        # cuello da 1,5 o más.
        relacion_zona = volumen_intracraneal / etiv_ml
        if relacion_zona > 1.3:
            print(f"  AVISO: la zona del cerebro mide {relacion_zona:.2f} veces el eTIV. "
                  "El atlas pudo haber quedado mal ubicado: revisar la figura.")

        # Fila de la tabla de resultados. Las columnas clínicas se copian del Excel de OASIS
        # para que el análisis no necesite volver a leerlo.
        filas.append({
            "paciente": paciente_id,
            "grupo": fila["Group"],
            "visita": int(fila["Visit"]),
            "mri_id": mri_id,
            "anios_desde_primera": round(fila["MR Delay"] / 365.25, 3),
            "edad": fila["Age"],
            "cdr": fila["CDR"],
            "mmse": fila["MMSE"],
            "etiv_oasis_ml": round(etiv_ml, 1),
            "nwbv_oasis": round(fila["nWBV"], 4),
            "volumen_tejido_ml": round(volumen_tejido, 1),
            "volumen_intracraneal_ml": round(volumen_intracraneal, 1),
            "nwbv_propio": round(nwbv_propio, 4),
            "volumen_ventricular_ml": round(volumen_ventricular, 2),
            "volumen_ventriculo_izquierdo_ml": round(info_ventricular.get("volumen_izquierdo_ml", np.nan), 2),
            "volumen_ventriculo_derecho_ml": round(info_ventricular.get("volumen_derecho_ml", np.nan), 2),
            "fraccion_ventricular_pct": round(fraccion_vent, 3),
            "estado_ventricular": info_ventricular["estado"],
            "ruta_mascara_ventricular": ruta_mascara_ventricular,
            "umbral_tejido": round(float(umbral), 4),
            "volumen_tejido_umbral_fijo_ml": round(volumen_tejido_umbral_fijo, 1),
            # Brillo medio de cada clase del k-medias (el umbral es el punto medio entre
            # oscuro y gris). Sirven para ver POR QUÉ se movió el umbral entre visitas.
            "centro_oscuro": round(float(centros[0]), 4),
            "centro_gris": round(float(centros[1]), 4),
            "centro_blanca": round(float(centros[2]), 4),
            "correlacion_registro": round(corr, 4),
            "volumen_hipocampo_izquierdo_ml": round(hipocampo["volumen_izquierdo_ml"], 2),
            "volumen_hipocampo_derecho_ml": round(hipocampo["volumen_derecho_ml"], 2),
            "volumen_hipocampo_ml": round(hipocampo["volumen_total_ml"], 2),
            "fraccion_hipocampal_pct": round(hipocampo["fraccion_pct"], 4),
            "ocupacion_hipocampal": round(hipocampo["ocupacion"], 4),
            "volumen_banda_ml": round(volumen_banda, 1),
            **{f"textura_{nombre}": round(valor, 4) for nombre, valor in textura.items()},
            "volumen_banda_3d_ml": round(volumen_banda_3d, 1),
            **{f"textura3d_{nombre}": round(valor, 4) for nombre, valor in textura_3d.items()},
            **{f"wavelet_{nombre}": float(f"{valor:.4g}") for nombre, valor in wavelet.items()},
        })

        if generar_figuras:
            fig_cerebro = visualizar_mascaras(
                normalizada,
                [mascara_tejido, mascara_intracraneal],
                titulo=f"{mri_id} - Extracción del cerebro",
                tamano_voxel=tamano_voxel,
                nombres=["Tejido cerebral", "Intracraneal"]
            )
            Reporte.agregar_figura(fig_cerebro)

            fig_ventriculos = visualizar_ventriculos(
                normalizada, mascara_ventricular, mri_id, tamano_voxel
            )
            Reporte.agregar_figura(fig_ventriculos)

            fig_hipocampo = visualizar_hipocampo(
                normalizada, hipocampo["probabilidad_izquierdo"], hipocampo["probabilidad_derecho"],
                mascara_tejido, mri_id, tamano_voxel
            )
            Reporte.agregar_figura(fig_hipocampo)

            fig_banda = visualizar_banda_textura(
                normalizada, mascara_ventricular, mascara_banda, mri_id, tamano_voxel
            )
            Reporte.agregar_figura(fig_banda)

            fig_banda_3d = visualizar_banda_textura(
                normalizada, mascara_ventricular, mascara_banda_3d,
                f"{mri_id} (banda sin borde, textura 3D)", tamano_voxel
            )
            Reporte.agregar_figura(fig_banda_3d)

            # Wavelets: dónde está la energía de detalle de cada nivel dentro de la banda sin borde
            mapas = mapas_wavelet(normalizada, mascara_banda_3d)
            if mapas:
                Reporte.agregar_figura(visualizar_wavelet(normalizada, mascara_banda_3d, mapas, mri_id, tamano_voxel))

            # La GLCM se muestra solo en la primera visita procesada, para explicar qué se mide
            if glcm is not None and falta_mostrar_original:
                Reporte.agregar_figura(graficar_glcm(glcm, titulo=f"{mri_id} - GLCM de la banda periventricular"))
            if glcm_3d is not None and falta_mostrar_original:
                Reporte.agregar_figura(graficar_glcm(glcm_3d, titulo=f"{mri_id} - GLCM 3D de la banda sin borde"))

            fig_umbral = graficar_histograma_umbral(
                normalizada[mascara], umbral, centros,
                titulo=f"{mri_id} - Histograma de la cabeza y umbral de tejido"
            )
            Reporte.agregar_figura(fig_umbral)

        Reporte.marcar_etapa(ETAPAS[1])
        if generar_figuras:
            valores_histograma.append((corregida[mascara], normalizada[mascara]))
            nombres_histograma.append(mri_id)

        if falta_mostrar_original:
            print(f"  Vóxeles dentro de la máscara de la cabeza: {mascara.mean() * 100:.1f}% del volumen")
            fig_mascara = visualizar_planos_ortogonales(
                mascara.astype(float),
                titulo=f"{mri_id} - Máscara de la cabeza",
                tamano_voxel=tamano_voxel
            )
            Reporte.agregar_figura(fig_mascara)

            fig_bias = visualizar_planos_ortogonales(
                bias,
                titulo=f"{mri_id} - Mapa del bias field estimado",
                tamano_voxel=tamano_voxel
            )
            Reporte.agregar_figura(fig_bias)

            promedio_mediana = filtro_mediana(promedio, tamano=3)
            fig_mediana = visualizar_planos_ortogonales(
                promedio_mediana,
                titulo=f"{mri_id} - Promedio + filtro de mediana (3x3x3)",
                tamano_voxel=tamano_voxel
            )
            Reporte.agregar_figura(fig_mediana)

            falta_mostrar_original = False

    if valores_histograma:
        Reporte.marcar_etapa(ETAPAS[1])
        Reporte.agregar_subtitulo("Comparación de intensidades entre visitas")
        fig_histogramas = graficar_histogramas_visitas(
            valores_histograma, nombres_histograma,
            titulo=f"{paciente_id} - Histogramas antes y después de normalizar"
        )
        Reporte.agregar_figura(fig_histogramas)

    # Comparación visual sobre exactamente los mismos cortes anatómicos.
    # La última visita se remuestrea en la grilla de MR1 con el registro ya calculado.
    if (generar_figuras
            and primera_visita_ventricular is not None
            and ultima_visita_ventricular is not None
            and ultima_visita_ventricular["id"] != primera_visita_ventricular["id"]):
        fig_comparacion = visualizar_comparacion_ventricular(
            primera_visita_ventricular["imagen"],
            primera_visita_ventricular["mascara"],
            primera_visita_ventricular["tamano_voxel"],
            ultima_visita_ventricular["imagen"],
            ultima_visita_ventricular["mascara"],
            ultima_visita_ventricular["tamano_voxel"],
            ultima_visita_ventricular["transformada_visitas"],
            paciente_id,
            primera_visita_ventricular["id"],
            ultima_visita_ventricular["id"],
        )
        carpeta_comparacion = os.path.join(
            RUTA_RESULTADOS, "Graficos", "ComparacionAnatomica"
        )
        os.makedirs(carpeta_comparacion, exist_ok=True)
        ruta_comparacion_anatomica = os.path.join(
            carpeta_comparacion, f"comparacion_ventricular_{paciente_id}.png"
        )
        fig_comparacion.savefig(
            ruta_comparacion_anatomica, dpi=170, bbox_inches="tight"
        )
        Reporte.marcar_etapa(ETAPAS[2])
        Reporte.agregar_subtitulo("Comparación anatómica MR1 vs última visita")
        Reporte.agregar_figura(fig_comparacion)
        print(f"Comparación anatómica guardada en: {ruta_comparacion_anatomica}")

    if guardar_pdf:
        os.makedirs(RUTA_RESULTADOS, exist_ok=True)
        ruta_pdf = os.path.join(RUTA_RESULTADOS, f"{paciente_id}_visitas.pdf")
        Reporte.guardar_pdf(ruta_pdf, titulo=f"Paciente {paciente_id}")
    return filas


# Procesa todos los pacientes. El CSV se guarda después de cada paciente, así si algo
# falla a mitad de camino no se pierde lo que ya se calculó.
def procesar_todos():
    todas_las_filas = []
    for paciente_id in PACIENTES:
        print(f"\n########## {paciente_id} ##########")
        todas_las_filas += procesar_paciente(paciente_id)
        pd.DataFrame(todas_las_filas).to_csv(RUTA_CSV, index=False)
        print(f"Tabla actualizada: {RUTA_CSV}")
    return pd.DataFrame(todas_las_filas)


# Interpretación: evolución del cerebro, de los ventrículos y relación con la clínica
# carpeta_resultados: dónde se guardan las tablas y los gráficos.
# al_guardar_grafico: función opcional que recibe la ruta de cada gráfico guardado
# (la interfaz la usa para mostrarlos).
def interpretar(datos, carpeta_resultados=RUTA_RESULTADOS, al_guardar_grafico=None):
    Reporte.marcar_etapa(ETAPAS[3])
    carpeta_graficos = os.path.join(carpeta_resultados, "Graficos")
    rutas_graficos = []
    # Volumen cerebral entre visitas
    evolucion = calcular_evolucion(datos)
    resumen = resumir_pacientes(evolucion)

    ruta_comparacion = os.path.join(carpeta_resultados, "comparacion_volumenes.csv")
    ruta_resumen = os.path.join(carpeta_resultados, "resumen_longitudinal.csv")
    evolucion.to_csv(ruta_comparacion, index=False)
    resumen.to_csv(ruta_resumen, index=False)
    print(f"Comparación longitudinal guardada en: {ruta_comparacion}")
    print(f"Resumen longitudinal guardado en: {ruta_resumen}")

    for ruta in guardar_graficos_evolucion(evolucion, carpeta_graficos):
        print(f"Gráfico guardado en: {ruta}")
        rutas_graficos.append(ruta)

    # Ventrículos entre visitas (en ml, % y fracción ventricular)
    ventriculos = calcular_cambios_ventriculares(datos)
    ruta_ventriculos = os.path.join(carpeta_resultados, "comparacion_ventriculos.csv")
    ventriculos.to_csv(ruta_ventriculos, index=False)
    print(f"Comparación ventricular guardada en: {ruta_ventriculos}")
    for ruta in graficar_evolucion_ventricular(ventriculos, carpeta_graficos):
        print(f"Gráfico ventricular guardado en: {ruta}")
        rutas_graficos.append(ruta)
    if "fraccion_ventricular_pct" in datos.columns:
        ruta = graficar_fraccion_ventricular(datos, os.path.join(carpeta_graficos, "fraccion_ventricular_pacientes.png"))
        print(f"Gráfico de fracción ventricular guardado en: {ruta}")
        rutas_graficos.append(ruta)

    # Textura del tejido periventricular entre visitas
    if "textura_contraste" in datos.columns:
        textura_visitas, textura_resumen = calcular_cambios_textura(datos)
        ruta_textura = os.path.join(carpeta_resultados, "comparacion_textura.csv")
        ruta_resumen_textura = os.path.join(carpeta_resultados, "resumen_textura.csv")
        textura_visitas.to_csv(ruta_textura, index=False)
        textura_resumen.to_csv(ruta_resumen_textura, index=False)
        print("\n========== TEXTURA PERIVENTRICULAR: TASA DE CAMBIO (% por año) ==========")
        print(textura_resumen.to_string(index=False))
        print(f"Tablas guardadas en: {ruta_textura} y {ruta_resumen_textura}")
        for ruta in graficar_evolucion_textura(textura_visitas, carpeta_graficos):
            print(f"Gráfico de textura guardado en: {ruta}")
            rutas_graficos.append(ruta)
        if len(textura_resumen) > 0:
            ruta = graficar_tasas_textura(textura_resumen, os.path.join(carpeta_graficos, "tasas_textura_pacientes.png"))
            print(f"Gráfico de tasas de textura guardado en: {ruta}")
            rutas_graficos.append(ruta)

    # Textura 3D sin borde y wavelets: mismo análisis que la textura 2D
    otras_texturas = [
        ("textura3d_", ("contraste", "homogeneidad", "energia", "entropia"), "textura3d",
         "TEXTURA 3D SIN BORDE", "Textura 3D sin borde"),
        ("wavelet_", ("detalle_n1", "relativa_n1", "detalle_n2", "relativa_n2"), "wavelet",
         "WAVELETS", "Energía wavelet"),
    ]
    for prefijo, caracteristicas, archivo, encabezado, titulo in otras_texturas:
        if f"{prefijo}{caracteristicas[0]}" not in datos.columns:
            continue
        visitas_tex, resumen_tex = calcular_cambios_textura(datos, caracteristicas, prefijo=prefijo)
        resumen_tex.to_csv(os.path.join(carpeta_resultados, f"resumen_{archivo}.csv"), index=False)
        print(f"\n========== {encabezado}: TASA DE CAMBIO (% por año) ==========")
        print(resumen_tex.to_string(index=False))
        for ruta in graficar_evolucion_textura(visitas_tex, carpeta_graficos, caracteristicas,
                                               nombre_archivo=archivo, titulo=titulo):
            print(f"Gráfico guardado en: {ruta}")
            rutas_graficos.append(ruta)
        if len(resumen_tex) > 0:
            ruta = graficar_tasas_textura(resumen_tex, os.path.join(carpeta_graficos, f"tasas_{archivo}_pacientes.png"),
                                          caracteristicas, titulo=f"Tasa de cambio - {titulo}")
            rutas_graficos.append(ruta)

    # Hipocampo entre visitas
    if "volumen_hipocampo_ml" in datos.columns:
        hipocampo_visitas, hipocampo_resumen = calcular_evolucion_hipocampo(datos)
        hipocampo_visitas.to_csv(os.path.join(carpeta_resultados, "evolucion_hipocampo.csv"), index=False)
        hipocampo_resumen.to_csv(os.path.join(carpeta_resultados, "resumen_hipocampo.csv"), index=False)
        print("\n========== HIPOCAMPO: TASA DE CAMBIO (% por año) ==========")
        print(hipocampo_resumen.to_string(index=False))
        for ruta in graficar_evolucion_hipocampo(hipocampo_visitas, carpeta_graficos):
            print(f"Gráfico de hipocampo guardado en: {ruta}")
            rutas_graficos.append(ruta)

    # Variación del umbral de k-medias: ¿cuánto de la atrofia se debe a que cambió el umbral?
    if "volumen_tejido_umbral_fijo_ml" in datos.columns:
        umbral_visitas, umbral_resumen = analizar_variacion_umbral(datos)
        ruta_umbral = os.path.join(carpeta_resultados, "variacion_umbral.csv")
        ruta_resumen_umbral = os.path.join(carpeta_resultados, "resumen_variacion_umbral.csv")
        umbral_visitas.to_csv(ruta_umbral, index=False)
        umbral_resumen.to_csv(ruta_resumen_umbral, index=False)
        print("\n========== VARIACIÓN DEL UMBRAL DE K-MEDIAS ==========")
        columnas = ["paciente", "umbral_inicial", "umbral_rango", "umbral_cv_pct",
                    "tasa_atrofia_umbral_propio_pct_anio", "tasa_atrofia_umbral_fijo_pct_anio",
                    "diferencia_tasas_pp_anio"]
        print(umbral_resumen[columnas].round(4).to_string(index=False))
        print("Si las dos tasas de atrofia son parecidas, el cambio de umbral entre visitas no "
              "está metiendo error en el volumen cerebral.")
        print(f"Tablas guardadas en: {ruta_umbral} y {ruta_resumen_umbral}")
        ruta = graficar_variacion_umbral(umbral_visitas, umbral_resumen,
                                         os.path.join(carpeta_graficos, "variacion_umbral.png"))
        print(f"Gráfico de variación del umbral guardado en: {ruta}")
        rutas_graficos.append(ruta)
        if "centro_gris" in umbral_visitas.columns:
            print("\nCentros del k-medias: cambio desde MR1 (si la blanca acompaña al umbral, "
                  "se aclaró/oscureció toda la imagen y el umbral se movió con razón):")
            columnas = ["paciente", "visita", "cambio_umbral", "cambio_centro_oscuro",
                        "cambio_centro_gris", "cambio_centro_blanca"]
            print(umbral_visitas[columnas].round(4).to_string(index=False))
            for ruta in graficar_centros_kmedias(umbral_visitas, carpeta_graficos):
                print(f"Gráfico de centros del k-medias guardado en: {ruta}")
                rutas_graficos.append(ruta)

    # Análisis morfológico-clínico: compara volúmenes, nWBV, CDR y MMSE.
    detalle_clinico, resumen_clinico = analizar_evolucion_clinica(datos)
    detalle_clinico.to_csv(os.path.join(carpeta_resultados, "analisis_clinico_integrado.csv"), index=False)
    resumen_clinico.to_csv(os.path.join(carpeta_resultados, "resumen_clinico_integrado.csv"), index=False)
    print("\n========== ANÁLISIS MORFOLÓGICO-CLÍNICO ==========")
    columnas = ["paciente", "cambio_cerebral_pct", "cambio_ventricular_pct",
                "fraccion_ventricular_inicial_pct", "fraccion_ventricular_final_pct",
                "cambio_cdr", "cambio_mmse_puntos"]
    print(resumen_clinico[[c for c in columnas if c in resumen_clinico.columns]].to_string(index=False))
    print(f"Tablas guardadas en {carpeta_resultados} (analisis_clinico_integrado.csv y resumen_clinico_integrado.csv)")
    for ruta in graficar_analisis_clinico(detalle_clinico, carpeta_graficos):
        print(f"Gráfico clínico guardado en: {ruta}")
        rutas_graficos.append(ruta)

    if al_guardar_grafico is not None:
        for ruta in rutas_graficos:
            al_guardar_grafico(ruta)


# Validación del método (ver Funciones/Validacion.py)
# Los parámetros tienen por defecto las constantes de arriba (así funciona main.py);
# la interfaz los cambia para validar un solo paciente y guardar en otra carpeta.
def validar(datos, carpeta_resultados=RUTA_RESULTADOS, pacientes=PACIENTES,
            validar_concordancia_oasis=VALIDAR_CONCORDANCIA_OASIS, validar_test_retest=VALIDAR_TEST_RETEST,
            visitas_test_retest=VISITAS_TEST_RETEST, validar_mrbrains=VALIDAR_MRBRAINS,
            al_guardar_grafico=None, validar_filtros=False):
    Reporte.marcar_etapa(ETAPAS[4])
    carpeta_graficos = os.path.join(carpeta_resultados, "Graficos")
    if validar_concordancia_oasis:
        tabla, correlacion_global = concordancia_oasis(datos)
        ruta = os.path.join(carpeta_resultados, "concordancia_oasis.csv")
        tabla.to_csv(ruta, index=False)
        imprimir_concordancia_oasis(tabla, correlacion_global)
        ruta_figura = graficar_concordancia_oasis(datos, os.path.join(carpeta_graficos, "concordancia_oasis.png"))
        if al_guardar_grafico is not None:
            al_guardar_grafico(ruta_figura)
        print(f"Tabla guardada en: {ruta}")
        validar_longitudinal(datos, carpeta_resultados, al_guardar_grafico)

    if validar_test_retest:
        ruta = os.path.join(carpeta_resultados, "test_retest.csv")
        tabla = test_retest(pacientes, RUTA_DATASET, RUTA_DATOS_CLINICOS, visitas_test_retest, ruta_csv=ruta)
        if tabla is None:
            print("\nTest-retest: no se encontraron visitas con 2 o más adquisiciones.")
        else:
            imprimir_test_retest(tabla, datos)
            guardar_test_retest_textura(tabla, carpeta_resultados, al_guardar_grafico)
            print(f"Tabla guardada en: {ruta}")

    if validar_mrbrains:
        ruta = os.path.join(carpeta_resultados, "validacion_mrbrains.csv")
        carpeta_figuras = os.path.join(carpeta_graficos, "ValidacionMRBrainS")
        tabla = validacion_mrbrains(RUTA_MRBRAINS, carpeta_figuras, ruta_csv=ruta)
        if tabla is None:
            print(f"\nMRBrainS18: no se encontraron sujetos en {RUTA_MRBRAINS} (ver README). Se saltea.")
        else:
            imprimir_validacion_mrbrains(tabla)
            print(f"Tabla guardada en: {ruta}")
            print(f"Figuras de control en: {carpeta_figuras}")


    if validar_filtros:
        validar_filtros_ventriculares(pacientes, RUTA_DATASET, carpeta_resultados,
                                     al_guardar_grafico=al_guardar_grafico)

# Procesa UN paciente de punta a punta: lectura, procesamiento, features, interpretación y
# validación. Es lo que corre la interfaz (Interfaz/App.py). A diferencia de main(), no
# genera el PDF (se guarda desde la interfaz) y guarda tablas y gráficos en
# Resultados/Interfaz/<paciente>/ para no pisar los resultados de todos los pacientes.
# al_progreso: función opcional que recibe (paso, total, texto) para mostrar el avance.
def ejecutar_pipeline(paciente_id=PACIENTES[0], cantidad_visitas=CANTIDAD_VISITAS,
                      validar_concordancia_oasis=True, validar_test_retest=False,
                      visitas_test_retest=VISITAS_TEST_RETEST, validar_mrbrains=False,
                      validar_filtros=False, al_progreso=None):
    carpeta = os.path.join(RUTA_RESULTADOS, "Interfaz", paciente_id)
    os.makedirs(carpeta, exist_ok=True)

    clinicos = cargar_datos_clinicos(RUTA_DATOS_CLINICOS, paciente_id)
    visitas = list(clinicos["MRI ID"].head(cantidad_visitas))
    total = 3 * len(visitas) + 3
    avance = {"paso": 0}

    def aviso(etapa, subtitulo):
        if etapa == ETAPA_DIAGNOSTICO:
            paso = 3 * len(visitas) + 2
            texto = etapa
        elif etapa in ETAPAS[3:]:
            paso = 3 * len(visitas) + ETAPAS.index(etapa) - 3
            texto = etapa
        else:
            mri_id = (subtitulo or "").replace("Visita ", "")
            visita = visitas.index(mri_id) if mri_id in visitas else 0
            paso = 3 * visita + ETAPAS.index(etapa)
            texto = f"{mri_id} · {etapa}" if mri_id in visitas else etapa
        avance["paso"] = max(avance["paso"], paso)
        if al_progreso is not None:
            al_progreso(avance["paso"], total, texto)

    Reporte.al_cambiar_etapa(aviso)
    try:
        datos = pd.DataFrame(procesar_paciente(paciente_id, cantidad_visitas, guardar_pdf=False))
        if datos.empty:
            raise ValueError(f"No se pudo procesar ninguna visita de {paciente_id}.")
        datos.to_csv(os.path.join(carpeta, "volumenes.csv"), index=False)

        Reporte.marcar_etapa(ETAPAS[3])
        Reporte.agregar_subtitulo(f"Interpretación - {paciente_id}")
        interpretar(datos, carpeta, al_guardar_grafico=Reporte.agregar_imagen)

        Reporte.marcar_etapa(ETAPAS[4])
        Reporte.agregar_subtitulo(f"Validación - {paciente_id}")
        if len(datos) < 2 and validar_concordancia_oasis:
            print("Concordancia con OASIS: hace falta al menos 2 visitas. Se saltea.")
            validar_concordancia_oasis = False
        validar(datos, carpeta, pacientes=[paciente_id],
                validar_concordancia_oasis=validar_concordancia_oasis,
                validar_test_retest=validar_test_retest,
                visitas_test_retest=visitas_test_retest,
                validar_mrbrains=validar_mrbrains,
                al_guardar_grafico=Reporte.agregar_imagen,
                validar_filtros=validar_filtros)

        Reporte.marcar_etapa(ETAPA_DIAGNOSTICO)
        Reporte.agregar_subtitulo(f"Diagnóstico - {paciente_id}")
        diagnosticar_paciente(datos, clinicos)
    finally:
        Reporte.al_cambiar_etapa(None)

    if al_progreso is not None:
        al_progreso(total, total, "Terminado")

    return {
        "paciente": paciente_id,
        "datos": datos,
        "carpeta": os.path.abspath(carpeta),
        "elementos": Reporte.elementos_por_etapa([ETAPA_DIAGNOSTICO] + ETAPAS),
    }


# Probabilidad de demencia en CADA visita procesada del paciente, con los modelos entrenados
# por clasificador.py: cartel con el resultado, tabla y evolución; después, el detalle de la
# primera visita (todas sus características frente a la cohorte). Si todavía no hay modelo,
# o algo falla, lo avisa sin cortar el resto.
def diagnosticar_paciente(datos, clinicos):
    try:
        from Funciones.Diagnostico import (diagnosticar_visitas, imprimir_visitas, figura_veredicto,
                                           figura_evolucion_visitas, imprimir_diagnostico, figura_diagnostico)
        filas = []
        for fila in datos.sort_values("visita").to_dict(orient="records"):
            fila["sexo"] = clinicos.loc[clinicos["MRI ID"] == fila["mri_id"], "M/F"].iloc[0]
            filas.append(fila)
        if filas[0]["visita"] != 1:
            print("AVISO: no se procesó la primera visita; el modelo se entrenó con primeras visitas.")

        resultado = diagnosticar_visitas(filas)
        if resultado is None:
            print("Todavía no hay un modelo entrenado. Usar «Re-entrenar» en el panel de la izquierda "
                  "(o correr python Funciones/clasificador.py).")
            return None
        Reporte.agregar_figura(figura_veredicto(resultado))
        imprimir_visitas(resultado)
        if len(resultado["visitas"]) > 1:
            Reporte.agregar_figura(figura_evolucion_visitas(resultado))

        Reporte.agregar_subtitulo("Detalle de la primera visita")
        imprimir_diagnostico(resultado["primera"])
        Reporte.agregar_figura(figura_diagnostico(resultado["primera"]))
        return resultado
    except Exception as error:
        print(f"No se pudo calcular el diagnóstico: {type(error).__name__}: {error}")
        return None


def main():
    os.makedirs(RUTA_RESULTADOS, exist_ok=True)

    if PROCESAR_IMAGENES:
        datos = procesar_todos()
    elif os.path.exists(RUTA_CSV):
        print(f"PROCESAR_IMAGENES = False: se usa la tabla existente {RUTA_CSV}")
        datos = pd.read_csv(RUTA_CSV)
    else:
        print(f"PROCESAR_IMAGENES = False pero no existe {RUTA_CSV}. Correr primero con True.")
        return

    if datos.empty:
        print("No se procesó ninguna visita; se omiten la interpretación y la validación.")
        return

    interpretar(datos)
    validar(datos, validar_filtros=VALIDAR_FILTROS)


def ejecutar_validacion_longitudinal_csv():
    if not os.path.isfile(RUTA_CSV):
        print(f"No existe {RUTA_CSV}: se necesitan los resultados longitudinales de los cuatro pacientes.")
        return
    datos = pd.read_csv(RUTA_CSV)
    datos = datos[datos["paciente"].isin(PACIENTES)].copy()
    if datos.empty:
        print("No hay filas de los pacientes longitudinales en el CSV.")
        return
    if datos["paciente"].nunique() < len(PACIENTES) or len(datos) != 17:
        print(f"AVISO: se encontraron {len(datos)} visitas de {datos['paciente'].nunique()} pacientes; "
              "el informe original tenía 17 visitas de cuatro pacientes.")
    validar_longitudinal(datos, RUTA_RESULTADOS)


def ejecutar_test_retest_texturas():
    os.makedirs(RUTA_RESULTADOS, exist_ok=True)
    if not os.path.isfile(RUTA_DATOS_CLINICOS):
        print(f"Falta {RUTA_DATOS_CLINICOS}; se omite test-retest.")
        return
    ruta = os.path.join(RUTA_RESULTADOS, "test_retest.csv")
    tabla = test_retest(PACIENTES, RUTA_DATASET, RUTA_DATOS_CLINICOS,
                       VISITAS_TEST_RETEST, ruta_csv=ruta)
    if tabla is None:
        print("No se encontraron visitas con dos adquisiciones.")
        return
    imprimir_test_retest(tabla)
    guardar_test_retest_textura(tabla, RUTA_RESULTADOS)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Pipeline OASIS y validaciones de fase 4")
    opciones = parser.add_mutually_exclusive_group()
    opciones.add_argument("--fase-4", action="store_true", help="Ejecutar solo las nuevas validaciones")
    opciones.add_argument("--analisis-filtros", action="store_true")
    opciones.add_argument("--validacion-longitudinal", action="store_true")
    opciones.add_argument("--test-retest-texturas", action="store_true")
    args = parser.parse_args()
    if args.fase_4 or args.analisis_filtros or args.validacion_longitudinal or args.test_retest_texturas:
        if args.fase_4 or args.validacion_longitudinal:
            ejecutar_validacion_longitudinal_csv()
        if args.fase_4 or args.test_retest_texturas:
            ejecutar_test_retest_texturas()
        if args.fase_4 or args.analisis_filtros:
            validar_filtros_ventriculares(PACIENTES, RUTA_DATASET, RUTA_RESULTADOS)
    else:
        main()
#Que cada píxel tenga el brillo real de su tejido, sin ruido encima	Píxeles sueltos de materia blanca parecen gris por el ruido, y la segmentación queda “salpicada”	Promediado
#ue el mismo tejido tenga el mismo brillo en toda la cabeza	La materia blanca de abajo, más oscura por el bias, se clasifica como gris	Corrección de bias field
#ue el mismo tejido tenga el mismo brillo en todas las visitas	Un umbral que sirve para MR1 no sirve para MR2, y los volúmenes no son comparables en el tiempo	Normalización
#ue un píxel mida lo mismo en todas las direcciones