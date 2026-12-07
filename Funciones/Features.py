# =============================================================================
# EXTRACCIÓN DE FEATURES
# =============================================================================
# Todo lo que se MIDE en cada visita:
#   1. Cerebro: extracción del cerebro con el atlas MNI152 (primera visita) y registro
#      rígido entre visitas (visitas siguientes) -> tejido cerebral y zona intracraneal.
#   2. Ventrículos laterales: atlas Harvard-Oxford + umbral de LCR + conectividad 3D.
#   3. Fracción ventricular: ventrículos relativizados a la zona intracraneal.
#   4. Hipocampo: atlas probabilístico Harvard-Oxford cruzado con la máscara de tejido.
#   5. Textura del tejido periventricular: matriz de co-ocurrencia de grises (GLCM).
#   6. Textura 3D con control de volumen parcial (banda separada del LCR, GLCM en 13 direcciones).
#   7. Textura por wavelets: energía de los detalles a dos escalas dentro de la misma banda.

import os
import numpy as np
import nibabel as nib
import SimpleITK as sitk
from scipy import ndimage
from functools import lru_cache
from skimage.feature import graycomatrix
from Funciones.Procesamiento import (numpy_a_sitk, rellenar_huecos_por_corte,
                                     suavizar_para_ventriculos)


# =============================================================================
# HERRAMIENTAS GENERALES
# =============================================================================

# Distancia (en mm) de cada vóxel de la máscara al borde más cercano.
# Con esto se hacen erosiones y dilataciones de radio exacto en mm, aunque los
# vóxeles no sean cúbicos (OASIS: 1 x 1 x 1.25 mm):
#   erosión de r mm  -> distancia_al_borde(mascara) > r
#   dilatación de r mm -> distancia_al_borde(~mascara) <= r
def distancia_al_borde(mascara, tamano_voxel):
    return ndimage.distance_transform_edt(mascara, sampling=tamano_voxel)


# Erosión: "achica" la máscara r mm desde el borde. Se queda solo con los vóxeles que
# están a más de r mm del fondo. Sirve para cortar uniones finas entre dos regiones.
def erosionar(mascara, radio_mm, tamano_voxel):
    return distancia_al_borde(mascara, tamano_voxel) > radio_mm


# Dilatación: "agranda" la máscara r mm. Agrega todos los vóxeles que están a menos
# de r mm de la máscara. Es la operación inversa de la erosión.
def dilatar(mascara, radio_mm, tamano_voxel):
    return distancia_al_borde(~mascara, tamano_voxel) <= radio_mm


# Numera cada "isla" de vóxeles conectados entre sí (ndimage.label) y se queda solo con
# la más grande. Sirve para descartar pedazos sueltos que no son cerebro.
def componente_mas_grande(mascara):
    etiquetas, cantidad = ndimage.label(mascara)
    if cantidad <= 1:
        return mascara
    tamanos = ndimage.sum(mascara, etiquetas, range(1, cantidad + 1))
    return etiquetas == (np.argmax(tamanos) + 1)


# Pasa de cantidad de vóxeles a mililitros (1 ml = 1000 mm^3)
def volumen_ml(mascara, tamano_voxel):
    return mascara.sum() * float(np.prod(tamano_voxel)) / 1000


# =============================================================================
# UMBRAL DE TEJIDO
# =============================================================================

# K-medias en 1D: agrupa los brillos de la cabeza en 4 clases
#   oscuro (hueso, LCR, aire) | sustancia gris | sustancia blanca | grasa (muy brillante)
# Arranca con 4 centros repartidos en el histograma y repite:
#   1. Cada vóxel va a la clase cuyo centro tiene el brillo más parecido.
#   2. Cada centro pasa a ser el promedio de los vóxeles de su clase.
# hasta que los centros dejan de moverse. Los límites entre clases quedan a mitad de
# camino entre centros vecinos.
# Se usan 4 clases para que la grasa del cuero cabelludo tenga su propia clase; si no,
# "empuja" los límites y el primero cae en medio de la sustancia gris.
def limites_kmedias(valores, clases=4, iteraciones=100):
    centros = np.quantile(valores, np.linspace(0.1, 0.9, clases))
    for _ in range(iteraciones):
        limites = (centros[:-1] + centros[1:]) / 2
        etiquetas = np.digitize(valores, limites)
        nuevos = np.array([valores[etiquetas == k].mean() if np.any(etiquetas == k) else centros[k]
                           for k in range(clases)])
        if np.allclose(nuevos, centros, atol=1e-5):
            break
        centros = nuevos
    return (centros[:-1] + centros[1:]) / 2, centros


# =============================================================================
# ATLAS MNI152
# =============================================================================
# El atlas MNI152 (ICBM 2009a) es un "cerebro promedio" armado con resonancias T1 de
# 152 adultos. Viene sin cráneo y con mapas de probabilidad de sustancia gris y blanca.
# Se usa la copia que trae la librería nilearn (no hace falta descargar nada).
#
# El atlas está orientado (izq-der, post-ant, inf-sup). Las imágenes de OASIS, tal como
# las carga nibabel, están orientadas (post-ant, inf-sup, izq-der) — es lo que asume
# visualizar_planos_ortogonales. Por eso se reordenan los ejes del atlas.

def cargar_atlas():
    import nilearn
    carpeta = os.path.join(os.path.dirname(nilearn.__file__), "datasets", "data")

    def leer(nombre):
        ruta = os.path.join(carpeta, f"mni_icbm152_{nombre}_tal_nlin_sym_09a_converted.nii.gz")
        volumen = nib.load(ruta).get_fdata().astype(np.float32)
        return np.transpose(volumen, (1, 2, 0))  # (izq-der, post-ant, inf-sup) -> (post-ant, inf-sup, izq-der)

    t1 = leer("t1")
    probabilidad_cerebro = leer("gm") + leer("wm")

    # Máscara del cerebro del atlas: gris + blanca, cerrando surcos y rellenando ventrículos
    cerebro = ndimage.binary_closing(probabilidad_cerebro > 0.5, iterations=3)
    cerebro = rellenar_huecos_por_corte(cerebro)

    return t1 / t1.max(), cerebro, (1.0, 1.0, 1.0)


# Búsqueda inicial de la inclinación de la cabeza. El registro por descenso de gradiente
# solo corrige giros chicos (~10°): si la cabeza está inclinada distinto (mentón más arriba
# o más abajo), se queda trabado en una solución mala. Por eso, antes de registrar, se
# prueban inclinaciones de -45° a +45° cada 5° alrededor del eje izquierda-derecha (el
# movimiento de "asentir"), sobre imágenes reducidas para que sea rápido, y se devuelve
# la que mejor encaja. Se usa tanto para el atlas como entre visitas.
#   inicial: transformada rígida (Euler3D) de partida, ya centrada
#   mascara_fija: si se da, solo se compara esa zona de la imagen fija
def busqueda_inclinacion(fija_sitk, movil_sitk, inicial, mascara_fija=None, paso_grados=5, pasos=9):
    busqueda = sitk.ImageRegistrationMethod()
    busqueda.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    if mascara_fija is not None:
        busqueda.SetMetricFixedMask(mascara_fija)
    busqueda.SetMetricSamplingStrategy(busqueda.RANDOM)
    busqueda.SetMetricSamplingPercentage(0.1, seed=42)
    busqueda.SetInterpolator(sitk.sitkLinear)
    # Ejes de SimpleITK: x = izq-der, y = inf-sup, z = post-ant. Se gira solo alrededor de x.
    busqueda.SetOptimizerAsExhaustive(numberOfSteps=[pasos, 0, 0, 0, 0, 0],
                                      stepLength=np.radians(paso_grados))
    busqueda.SetOptimizerScales([1, 1, 1, 1, 1, 1])
    busqueda.SetShrinkFactorsPerLevel([4])
    busqueda.SetSmoothingSigmasPerLevel([2])
    busqueda.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    busqueda.SetInitialTransform(inicial, inPlace=True)
    busqueda.Execute(fija_sitk, movil_sitk)
    return inicial


# Execute() de SimpleITK puede devolver la transformada "envuelta" en una compuesta.
# Esto la desenvuelve y la devuelve con su tipo (afín o rígida) para poder usarla.
def desenvolver(transformada, tipo):
    if transformada.GetName() == "CompositeTransform":
        transformada = sitk.CompositeTransform(transformada).GetNthTransform(0)
    return tipo(transformada)


# Registro afín: busca la transformación (rotación, traslación, escala y cizallamiento,
# 12 parámetros) que mejor superpone el atlas sobre el cerebro del paciente.
# Es la misma idea que el registro rígido de Procesamiento.py (información mutua,
# descenso por gradiente, 3 resoluciones), pero:
#   - Afín en vez de rígido, porque cada cerebro tiene distinto tamaño y forma.
#   - Solo se mira la zona del cerebro del paciente (máscara aproximada + 20 mm),
#     porque el atlas no tiene cráneo y el cuero cabelludo confundiría al registro.
# Así lo hizo también OASIS: registraron cada cerebro contra un atlas para estimar el eTIV.
# Devuelve la zona del cerebro en el paciente y la transformada (paciente -> atlas).
def registrar_atlas(normalizada, mascara_aproximada, tamano_voxel, atlas_t1, atlas_cerebro, voxel_atlas):
    fija = numpy_a_sitk(normalizada, tamano_voxel)
    movil = numpy_a_sitk(atlas_t1, voxel_atlas)

    zona_cerebro = dilatar(mascara_aproximada, 20.0, tamano_voxel)
    zona_sitk = sitk.Cast(numpy_a_sitk(zona_cerebro.astype(np.float32), tamano_voxel), sitk.sitkUInt8)

    # Punto de partida: hacer coincidir el centro del cerebro del paciente con el del atlas
    # y buscar la inclinación de la cabeza que mejor encaja (ver busqueda_inclinacion)
    centro_fijo = numpy_a_sitk(mascara_aproximada.astype(np.float32), tamano_voxel)
    centro_movil = numpy_a_sitk(atlas_cerebro.astype(np.float32), voxel_atlas)
    rigida = sitk.CenteredTransformInitializer(
        centro_fijo, centro_movil, sitk.Euler3DTransform(),
        sitk.CenteredTransformInitializerFilter.MOMENTS
    )
    rigida = busqueda_inclinacion(fija, movil, rigida, zona_sitk)

    # Se pasa a afín (que además puede escalar) para el registro completo
    inicial = sitk.AffineTransform(3)
    inicial.SetCenter(rigida.GetCenter())
    inicial.SetMatrix(rigida.GetMatrix())
    inicial.SetTranslation(rigida.GetTranslation())

    registro = sitk.ImageRegistrationMethod()
    registro.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    registro.SetMetricFixedMask(zona_sitk)
    registro.SetMetricSamplingStrategy(registro.RANDOM)
    registro.SetMetricSamplingPercentage(0.05, seed=42)
    registro.SetInterpolator(sitk.sitkLinear)
    registro.SetOptimizerAsRegularStepGradientDescent(learningRate=1.0, minStep=1e-4, numberOfIterations=300)
    registro.SetOptimizerScalesFromPhysicalShift()
    registro.SetShrinkFactorsPerLevel([4, 2, 1])
    registro.SetSmoothingSigmasPerLevel([3, 2, 1])
    registro.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    registro.SetInitialTransform(inicial, inPlace=False)

    transformada = desenvolver(registro.Execute(fija, movil), sitk.AffineTransform)

    # Se lleva la máscara de cerebro del atlas al espacio del paciente
    cerebro_atlas_sitk = numpy_a_sitk(atlas_cerebro.astype(np.float32), voxel_atlas)
    cerebro_en_paciente = sitk.Resample(cerebro_atlas_sitk, fija, transformada, sitk.sitkLinear, 0.0)
    return sitk.GetArrayFromImage(cerebro_en_paciente) > 0.5, transformada


# Registra el atlas en una imagen: arma la máscara aproximada (erosión de 4 mm, componente
# más grande) para saber dónde está el cerebro y después llama a registrar_atlas.
def ubicar_atlas(normalizada, mascara_cabeza, tamano_voxel, radio_aproximado_mm=4.0):
    limites, _ = limites_kmedias(normalizada[mascara_cabeza])
    tejido = (normalizada > limites[0]) & mascara_cabeza
    mascara_aproximada = componente_mas_grande(erosionar(tejido, radio_aproximado_mm, tamano_voxel))

    atlas_t1, atlas_cerebro, voxel_atlas = cargar_atlas()
    zona, transformada = registrar_atlas(normalizada, mascara_aproximada, tamano_voxel,
                                         atlas_t1, atlas_cerebro, voxel_atlas)

    # Control: si el registro falló, el atlas casi no se superpone con la máscara aproximada
    superposicion = (zona & mascara_aproximada).sum() / max(mascara_aproximada.sum(), 1)
    if superposicion < 0.8:
        print(f"  AVISO: el atlas cubre solo el {superposicion * 100:.0f}% de la máscara aproximada. "
              "Revisar la figura: el registro pudo haber fallado.")
    return zona, transformada


# Pasos 4 y 5 de la extracción: tejido dentro de la zona del cerebro (+ margen),
# apertura para cortar bordes finos (meninges, senos venosos) y componente más grande.
def tejido_dentro_de_zona(tejido, zona, tamano_voxel, margen_mm=2.0, apertura_mm=1.5):
    mascara = tejido & dilatar(zona, margen_mm, tamano_voxel)
    nucleo = erosionar(mascara, apertura_mm, tamano_voxel)
    mascara &= dilatar(nucleo, apertura_mm + 0.01, tamano_voxel)
    return componente_mas_grande(mascara)


# Tejido cerebral con un umbral dado, con los mismos pasos que la extracción normal
# (umbral -> tejido dentro de la zona -> apertura -> componente más grande).
# Se usa para medir cada visita con el umbral de la PRIMERA visita ("la misma balanza")
# y ver cuánto de la atrofia medida se debe a que el umbral cambió entre visitas.
def tejido_con_umbral(normalizada, mascara_cabeza, mascara_intracraneal, tamano_voxel, umbral,
                      margen_mm=2.0, apertura_mm=1.5):
    tejido = (normalizada > umbral) & mascara_cabeza
    return tejido_dentro_de_zona(tejido, mascara_intracraneal, tamano_voxel, margen_mm, apertura_mm)


# =============================================================================
# EXTRACCIÓN DEL CEREBRO (SKULL STRIPPING) - PRIMERA VISITA
# =============================================================================
#   1. Umbral (k-medias, 4 clases): separa lo oscuro (hueso, LCR, aire) del tejido
#      (sustancia gris, blanca y también grasa/músculo del cuero cabelludo).
#   2. Máscara aproximada: se erosiona el tejido 4 mm y se toma la componente más grande.
#      No es precisa (pierde corteza), solo sirve para saber DÓNDE está el cerebro.
#   3. Registro afín del atlas MNI152 sobre el paciente y se trae su máscara de cerebro
#      -> mascara_intracraneal: la zona donde "debería" estar el cerebro (incluye ventrículos).
#   4. Tejido dentro de esa zona (+ margen de 2 mm por si el registro no es perfecto).
#      Como el umbral deja afuera lo oscuro, los ventrículos y surcos agrandados por
#      la atrofia quedan excluidos solos, aunque el atlas sea de un cerebro sano.
#   5. Apertura de 1.5 mm: corta bordes finos que no son cerebro (meninges, senos venosos).
#      -> mascara_tejido: sustancia gris + blanca.
#
# imagen_atlas: imagen sobre la que se ubica el atlas (pasos 2 y 3). Conviene pasar UNA sola
# adquisición (mpr-1) y no el promedio: en el promedio hay menos ruido y la máscara aproximada
# puede quedar "pegada" a la cara y el cuello, y el atlas termina ubicado ahí. Como el promedio
# se arma sobre la grilla de mpr-1, la zona sirve igual para el promedio.
# Si no se pasa, se usa la misma imagen normalizada.
def mascara_cerebro(normalizada, mascara_cabeza, tamano_voxel,
                    imagen_atlas=None, mascara_cabeza_atlas=None,
                    margen_mm=2.0, apertura_mm=1.5):
    if imagen_atlas is None:
        imagen_atlas, mascara_cabeza_atlas = normalizada, mascara_cabeza

    limites, centros = limites_kmedias(normalizada[mascara_cabeza])
    umbral = limites[0]
    tejido = (normalizada > umbral) & mascara_cabeza

    mascara_intracraneal, transformada_atlas = ubicar_atlas(imagen_atlas, mascara_cabeza_atlas, tamano_voxel)
    mascara_tejido = tejido_dentro_de_zona(tejido, mascara_intracraneal, tamano_voxel, margen_mm, apertura_mm)

    return mascara_tejido, mascara_intracraneal, umbral, centros, transformada_atlas


# =============================================================================
# SEGUIMIENTO: VISITAS POSTERIORES
# =============================================================================
# Registro rígido (6 parámetros: 3 rotaciones + 3 traslaciones) entre dos visitas del
# MISMO paciente. Como es la misma cabeza, no hace falta escalar: solo cambia cómo se
# acostó en el resonador. Arranca alineando los centros de masa de las dos cabezas
# (MOMENTS), por si en una visita la cabeza quedó corrida dentro de la imagen.
#
# Opcionalmente se puede comparar solo una zona (mascara_fija / mascara_movil) y arrancar
# desde una transformada ya calculada (inicial). Ver mascara_cerebro_seguimiento.
def registrar_visitas(fija, tamano_voxel_fija, movil, tamano_voxel_movil,
                      mascara_fija=None, mascara_movil=None, inicial=None):
    fija_sitk = numpy_a_sitk(fija, tamano_voxel_fija)
    movil_sitk = numpy_a_sitk(movil, tamano_voxel_movil)

    if inicial is None:
        inicial = sitk.CenteredTransformInitializer(
            fija_sitk, movil_sitk, sitk.Euler3DTransform(),
            sitk.CenteredTransformInitializerFilter.MOMENTS
        )

    registro = sitk.ImageRegistrationMethod()
    registro.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    if mascara_fija is not None:
        registro.SetMetricFixedMask(sitk.Cast(numpy_a_sitk(mascara_fija.astype(np.float32), tamano_voxel_fija), sitk.sitkUInt8))
    if mascara_movil is not None:
        registro.SetMetricMovingMask(sitk.Cast(numpy_a_sitk(mascara_movil.astype(np.float32), tamano_voxel_movil), sitk.sitkUInt8))
    registro.SetMetricSamplingStrategy(registro.RANDOM)
    registro.SetMetricSamplingPercentage(0.1, seed=42)
    registro.SetInterpolator(sitk.sitkLinear)
    registro.SetOptimizerAsRegularStepGradientDescent(learningRate=1.0, minStep=1e-4, numberOfIterations=300)
    registro.SetOptimizerScalesFromPhysicalShift()
    registro.SetShrinkFactorsPerLevel([4, 2, 1])
    registro.SetSmoothingSigmasPerLevel([2, 1, 0])
    registro.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    registro.SetInitialTransform(inicial, inPlace=False)

    return desenvolver(registro.Execute(fija_sitk, movil_sitk), sitk.Euler3DTransform)


# Usa el atlas como "intermediario" para estimar cuánto se movió la cabeza entre dos visitas.
# Si conocemos cómo encaja el atlas en cada visita (dos transformadas afines visita -> atlas),
# combinándolas se obtiene visita actual -> atlas -> visita de referencia. Esa combinación
# es casi rígida (misma cabeza), así que se le saca la parte de rotación y traslación.
# Sirve como punto de partida cuando la cabeza se movió mucho (ej: 0070 MR2: 14° y 53 mm).
def rigida_desde_atlas(afin_ref, afin_actual, centro):
    combinada = sitk.CompositeTransform([afin_ref.GetInverse(), afin_actual])  # se aplica de derecha a izquierda
    centro = np.array(centro)
    origen = np.array(combinada.TransformPoint(tuple(centro)))
    # Matriz lineal aproximada: cómo se mueven 3 puntos a 20 mm del centro
    matriz = np.column_stack([
        (np.array(combinada.TransformPoint(tuple(centro + paso))) - origen) / 20.0
        for paso in np.eye(3) * 20.0
    ])
    # Rotación más parecida a esa matriz (descomposición SVD: se descarta la escala)
    u, _, vt = np.linalg.svd(matriz)
    rotacion = u @ vt
    if np.linalg.det(rotacion) < 0:
        u[:, -1] *= -1
        rotacion = u @ vt
    rigida = sitk.Euler3DTransform()
    rigida.SetCenter(tuple(centro))
    rigida.SetMatrix(tuple(rotacion.ravel()))
    rigida.SetTranslation(tuple(origen - centro))
    return rigida


# Extracción del cerebro para las visitas 2, 3, ...: en vez de usar el atlas de cada visita,
# se toma la zona del cerebro de la PRIMERA visita y se la lleva a la visita actual con un
# registro rígido. Ventajas:
#   - El cráneo no cambia con la edad, así que la zona intracraneal debe ser la misma
#     en todas las visitas: usar la misma evita que el error del atlas cambie entre visitas.
#   - Los volúmenes de todas las visitas quedan medidos dentro de la misma región,
#     que es lo que hace falta para compararlos en el tiempo.
#
# El registro rígido puede trabarse si la cabeza se movió mucho entre visitas, así que se
# prueban dos puntos de partida y se queda con el que mejor superpone los cerebros:
#   A. Búsqueda de inclinación (busqueda_inclinacion).
#   B. Atlas como intermediario (rigida_desde_atlas).
# Desde cada uno se hace el registro con la cabeza entera y un ajuste fino mirando solo
# cráneo/cerebro (el cuello y la mandíbula cambian de ángulo entre visitas).
#
# referencia: diccionario con la primera visita (ver main.py):
#   "normalizada", "intracraneal", "tamano_voxel", "transformada_atlas"
def mascara_cerebro_seguimiento(normalizada, mascara_cabeza, tamano_voxel, referencia,
                                imagen_atlas=None, mascara_cabeza_atlas=None,
                                margen_mm=2.0, apertura_mm=1.5,
                                devolver_transformada=False):
    if imagen_atlas is None:
        imagen_atlas, mascara_cabeza_atlas = normalizada, mascara_cabeza
    normalizada_ref = referencia["normalizada"]
    intracraneal_ref = referencia["intracraneal"]
    tamano_voxel_ref = referencia["tamano_voxel"]

    limites, centros = limites_kmedias(normalizada[mascara_cabeza])
    umbral = limites[0]
    tejido = (normalizada > umbral) & mascara_cabeza

    fija = numpy_a_sitk(normalizada, tamano_voxel)
    zona_ref = numpy_a_sitk(intracraneal_ref.astype(np.float32), tamano_voxel_ref)
    imagen_ref = numpy_a_sitk(normalizada_ref, tamano_voxel_ref)

    # Lleva la zona de la referencia a la visita actual con una transformada y mide qué tan
    # bien quedó: dentro del cerebro, las dos visitas tienen que parecerse mucho
    # (correlación cercana a 1). Si el registro falló, la correlación cae.
    def aplicar(transformada):
        zona = sitk.GetArrayFromImage(sitk.Resample(zona_ref, fija, transformada, sitk.sitkLinear, 0.0)) > 0.5
        ref_en_actual = sitk.GetArrayFromImage(sitk.Resample(imagen_ref, fija, transformada, sitk.sitkLinear, 0.0))
        correlacion = float(np.corrcoef(normalizada[zona], ref_en_actual[zona])[0, 1]) if zona.sum() > 1000 else 0.0
        return zona, correlacion

    # Zonas de cráneo/cerebro para el ajuste fino
    aproximada = componente_mas_grande(erosionar(tejido, 4.0, tamano_voxel))
    zona_fija = dilatar(aproximada, 15.0, tamano_voxel) & mascara_cabeza
    zona_movil = dilatar(intracraneal_ref, 10.0, tamano_voxel_ref)

    # Puntos de partida
    inicio_a = busqueda_inclinacion(
        fija, imagen_ref,
        sitk.CenteredTransformInitializer(fija, imagen_ref, sitk.Euler3DTransform(),
                                          sitk.CenteredTransformInitializerFilter.MOMENTS)
    )
    _, transformada_atlas = ubicar_atlas(imagen_atlas, mascara_cabeza_atlas, tamano_voxel)
    centro = fija.TransformContinuousIndexToPhysicalPoint([n / 2 for n in fija.GetSize()])
    inicio_b = rigida_desde_atlas(referencia["transformada_atlas"], transformada_atlas, centro)

    # Desde cada punto de partida: cabeza entera y después ajuste fino. Se guarda el mejor.
    candidatos = []
    for nombre, inicio in (("inclinación", inicio_a), ("atlas", inicio_b)):
        cabeza = registrar_visitas(normalizada, tamano_voxel, normalizada_ref, tamano_voxel_ref, inicial=inicio)
        fina = registrar_visitas(normalizada, tamano_voxel, normalizada_ref, tamano_voxel_ref,
                                 zona_fija, zona_movil, inicial=sitk.Euler3DTransform(cabeza))
        for etapa, transformada in (("cabeza entera", cabeza), ("ajuste fino", fina)):
            zona, correlacion = aplicar(transformada)
            candidatos.append((correlacion, f"{nombre} + {etapa}", transformada, zona))

    correlacion, elegido, transformada, mascara_intracraneal = max(candidatos, key=lambda c: c[0])
    print("  Registro entre visitas: " + " | ".join(f"{c[1]} r = {c[0]:.3f}" for c in candidatos))
    print(f"  -> se usa {elegido}")
    if correlacion < 0.85:
        print(f"  AVISO: correlación con la visita de referencia = {correlacion:.3f}. "
              "El registro entre visitas pudo haber fallado.")

    mascara_tejido = tejido_dentro_de_zona(tejido, mascara_intracraneal, tamano_voxel, margen_mm, apertura_mm)

    # Cuánto se movió la cabeza respecto de la primera visita (para reportar)
    parametros = transformada.GetParameters()
    rotacion = float(np.degrees(np.abs(parametros[:3])).max())
    traslacion = float(np.linalg.norm(parametros[3:6]))

    if devolver_transformada:
        return mascara_tejido, mascara_intracraneal, umbral, centros, (rotacion, traslacion, correlacion), transformada
    return mascara_tejido, mascara_intracraneal, umbral, centros, (rotacion, traslacion, correlacion)


# =============================================================================
# VENTRÍCULOS LATERALES
# =============================================================================
# Segmentación exploratoria guiada por atlas anatómico (Harvard-Oxford subcortical,
# izquierda/derecha), proyectado al espacio de cada visita con las transformaciones del
# registro del cerebro; umbral de LCR T1 local; conectividad 3D con semilla por hemisferio.

# Margen (mm) alrededor de la etiqueta del atlas: permite expansión ventricular
# pero evita buscar LCR en toda la cabeza.
MARGEN_ROI_MM = 8.0

# Pequeña tolerancia por volumen parcial en los límites del LCR T1.
MARGEN_UMBRAL = 0.025


@lru_cache(maxsize=1)
def _atlas_ventricular_en_mni():
    """Etiquetas laterales de Harvard-Oxford en la grilla MNI de Features.py.

    El atlas se descarga/cachea una sola vez en Dataset/Atlas si falta.
    Se remuestrea al template exacto que usa cargar_atlas() en Features.py.
    """
    import nibabel as nib
    from nibabel.processing import resample_from_to
    import nilearn
    from nilearn.datasets import fetch_atlas_harvard_oxford

    carpeta_cache = os.path.join("Dataset", "Atlas")

    atlas = fetch_atlas_harvard_oxford(
        "sub-maxprob-thr0-1mm",
        data_dir=carpeta_cache,
        verbose=0
    )

    imagen_atlas = atlas.maps

    if isinstance(imagen_atlas, (str, os.PathLike)):
        imagen_atlas = nib.load(str(imagen_atlas))

    nombres = [
        str(nombre).strip().lower()
        for nombre in atlas.labels
    ]

    # El fichero original puede escribir "ventrical" en lugar de "ventricle".
    ids = [
        i for i, nombre in enumerate(nombres)
        if "lateral ventri" in nombre
    ]

    if len(ids) != 2:
        raise RuntimeError(
            "Harvard-Oxford: no se encontraron exactamente las dos etiquetas "
            f"ventriculares. Etiquetas disponibles: {atlas.labels}"
        )

    carpeta_nilearn = os.path.join(
        os.path.dirname(nilearn.__file__),
        "datasets",
        "data"
    )

    archivo_mni = os.path.join(
        carpeta_nilearn,
        "mni_icbm152_t1_tal_nlin_sym_09a_converted.nii.gz"
    )

    if not os.path.isfile(archivo_mni):
        raise FileNotFoundError(
            f"No se encontró el MNI que utiliza Features.py: {archivo_mni}"
        )

    plantilla = nib.load(archivo_mni)

    # El atlas HO y el template MNI pueden diferir en grilla y affine.
    # Interpolación vecino más cercano para preservar IDs de etiquetas.
    regrillado = resample_from_to(
        imagen_atlas,
        (plantilla.shape, plantilla.affine),
        order=0
    )

    etiquetas = np.asarray(regrillado.dataobj)

    # Mismo orden de ejes que Features.cargar_atlas: (AP, SI, LR).
    return tuple(
        np.transpose(etiquetas == idx, (1, 2, 0)).copy()
        for idx in ids
    )


def _mascaras_atlas_en_paciente(
    volumen,
    tamano_voxel,
    transformada_atlas
):
    """Lleva las dos etiquetas MNI al espacio de la visita actual."""

    if transformada_atlas is None:
        raise ValueError(
            "Falta transformada_atlas: se necesita el registro de Features.py"
        )


    referencia = numpy_a_sitk(
        volumen,
        tamano_voxel
    )

    proyectadas = []

    for etiqueta in _atlas_ventricular_en_mni():

        etiqueta_sitk = numpy_a_sitk(
            etiqueta.astype(np.float32),
            (1., 1., 1.)
        )

        resultado = sitk.Resample(
            etiqueta_sitk,
            referencia,
            transformada_atlas,
            sitk.sitkNearestNeighbor,
            0.0,
            sitk.sitkFloat32
        )

        proyectadas.append(
            sitk.GetArrayFromImage(resultado) > 0.5
        )

    return proyectadas


def _roi_alrededor_de(
    mascara_atlas,
    tamano_voxel,
    margen_mm
):
    """Dilata solo una caja pequeña alrededor de la estructura: ahorra memoria."""

    roi = np.zeros(
        mascara_atlas.shape,
        dtype=bool
    )

    coords = np.where(mascara_atlas)

    if len(coords[0]) == 0:
        return roi

    slices = []

    for eje, indices in enumerate(coords):

        padding = int(
            np.ceil(margen_mm / float(tamano_voxel[eje]))
        ) + 1

        a = max(
            0,
            int(indices.min()) - padding
        )

        b = min(
            roi.shape[eje],
            int(indices.max()) + padding + 1
        )

        slices.append(slice(a, b))

    slices = tuple(slices)

    recorte = mascara_atlas[slices]

    distancias = ndimage.distance_transform_edt(
        ~recorte,
        sampling=tuple(float(v) for v in tamano_voxel)
    )

    roi[slices] = distancias <= margen_mm

    return roi


def _seleccionar_regiones(
    candidatos,
    prior,
    tamano_voxel
):
    """Conserva los componentes oscuros que contienen la semilla del atlas."""

    conectividad = ndimage.generate_binary_structure(
        3, 1
    )  # 6 vecinos

    etiquetas, n = ndimage.label(
        candidatos,
        structure=conectividad
    )

    mascara = np.zeros(
        candidatos.shape,
        dtype=bool
    )

    if n == 0:
        return mascara, 0

    solapamiento = np.bincount(
        etiquetas[prior],
        minlength=n + 1
    )

    solapamiento[0] = 0

    principal = int(np.argmax(solapamiento))

    if solapamiento[principal] < 12:
        return mascara, 0

    mascara = etiquetas == principal
    numero = 1

    # Si el LCR aparece en dos fragmentos relevantes dentro de la etiqueta
    # del atlas, también recuperamos el segundo. No se eligen por tamaño global.
    tamano_min_vox = max(
        12,
        int(np.ceil(0.2 * 1000 / np.prod(tamano_voxel)))
    )

    candidatos_secundarios = np.flatnonzero(
        solapamiento >= max(
            12,
            int(0.25 * solapamiento[principal])
        )
    )

    for idx in candidatos_secundarios:

        if idx == principal or idx == 0:
            continue

        region = etiquetas == idx

        if region.sum() >= tamano_min_vox:
            mascara |= region
            numero += 1

    return mascara, numero


# =============================================================================
# SEGMENTACIÓN VENTRICULAR 3D
# =============================================================================

def segmentar_ventriculos(
    normalizada,
    mascara_intracraneal,
    mascara_tejido,
    umbral,
    tamano_voxel,
    transformada_atlas=None,
    *,
    filtro="gaussiano",
    sigma_mm=0.6,
    tamano_mediana=3
):
    """Segmenta los ventrículos laterales con atlas + umbral + conectividad.

    transformada_atlas debe mapear coordenadas de la visita actual al MNI de
    Features.py. En MR1 es la transformada afín devuelta por mascara_cerebro;
    en visitas posteriores, la composición actual -> MR1 -> MNI.

    Devuelve (máscara bool 3D, diccionario de resultados). La máscara de tejido
    se recibe por compatibilidad pero NO se usa como complemento directo:
    las medidas cerebral y ventricular no deben definirse una a partir de otra.
    """

    imagen = np.asarray(
        normalizada,
        dtype=np.float32
    )

    intracraneal = np.asarray(
        mascara_intracraneal,
        dtype=bool
    )

    tejido = np.asarray(
        mascara_tejido,
        dtype=bool
    )

    spacing = tuple(
        float(v) for v in tamano_voxel
    )

    if (
        imagen.ndim != 3
        or imagen.shape != intracraneal.shape
        or imagen.shape != tejido.shape
    ):
        raise ValueError(
            "La imagen y las máscaras deben ser 3D y tener idéntica forma"
        )

    if len(spacing) != 3 or any(v <= 0 for v in spacing):
        raise ValueError(
            "tamano_voxel debe ser una tupla de tres medidas positivas"
        )

    prior_izq, prior_der = _mascaras_atlas_en_paciente(
        imagen,
        spacing,
        transformada_atlas
    )

    umbral_lcr = min(
        0.30,
        max(
            0.08,
            float(umbral) + MARGEN_UMBRAL
        )
    )

    suave = suavizar_para_ventriculos(
        imagen, spacing, filtro=filtro,
        sigma_mm=sigma_mm, tamano_mediana=tamano_mediana
    )

    mascara_final = np.zeros(
        imagen.shape,
        dtype=bool
    )

    datos = {}
    componentes = 0
    calidad = []

    volumen_voxel = np.prod(spacing) / 1000.0

    # Planos medio-sagitales aproximados: las etiquetas del atlas se mantienen
    # separadas para que un mismo vóxel no sea sumado a ambos ventrículos.
    centro_izq = (
        float(np.mean(np.where(prior_izq)[2]))
        if prior_izq.any()
        else np.nan
    )

    centro_der = (
        float(np.mean(np.where(prior_der)[2]))
        if prior_der.any()
        else np.nan
    )

    corte_medio = (
        centro_izq + centro_der
    ) / 2.0

    posiciones_lr = np.arange(
        imagen.shape[2]
    )[None, None, :]

    for nombre, prior in (
        ("izquierdo", prior_izq),
        ("derecho", prior_der)
    ):

        if not np.any(prior):
            datos[f"volumen_{nombre}_ml"] = np.nan
            calidad.append("ATLAS_SIN_SOLAPAMIENTO")
            continue

        region = _roi_alrededor_de(
            prior,
            spacing,
            MARGEN_ROI_MM
        )

        # Se selecciona LCR dentro del entorno del atlas y del cerebro.
        candidatos = (
            (suave <= umbral_lcr)
            & region
            & intracraneal
        )

        if np.isfinite(corte_medio):

            if nombre == "izquierdo":

                lado = (
                    (posiciones_lr < corte_medio)
                    if centro_izq < centro_der
                    else (posiciones_lr > corte_medio)
                )

            else:

                lado = (
                    (posiciones_lr > corte_medio)
                    if centro_izq < centro_der
                    else (posiciones_lr < corte_medio)
                )

            candidatos &= lado

        seleccion, cantidad = _seleccionar_regiones(
            candidatos,
            prior,
            spacing
        )

        mascara_final |= seleccion
        componentes += cantidad

        datos[f"volumen_{nombre}_ml"] = float(
            seleccion.sum() * volumen_voxel
        )

        if cantidad == 0:
            calidad.append("SIN_SEMILLAS")

        else:
            cobertura = float(
                (seleccion & prior).sum()
                / max(prior.sum(), 1)
            )

            if cobertura < 0.12:
                calidad.append("COBERTURA_BAJA")

    volumen = float(
        mascara_final.sum() * volumen_voxel
    )

    if calidad:
        estado = "REVISAR_REGISTRO_O_SEGMENTACION"

    elif volumen < 2.0 or volumen > 120.0:
        estado = "REVISAR_VOLUMEN"

    else:
        estado = "REVISAR_MASCARA"

    # No reportar como volumen válido si no localizó alguna de las estructuras.
    if any(
        q in ("ATLAS_SIN_SOLAPAMIENTO", "SIN_SEMILLAS")
        for q in calidad
    ):
        volumen = np.nan

    info = {
        "volumen_ml": volumen,
        "estado": estado,
        "componentes": componentes,
        "umbral_utilizado": umbral_lcr,
        "metodo": "Harvard-Oxford + umbral T1 + componentes 3D",
        **datos,
    }

    return mascara_final, info


# =============================================================================
# FRACCIÓN VENTRICULAR (VENTRÍCULOS RELATIVIZADOS AL CRÁNEO)
# =============================================================================
# Volumen ventricular dividido por el volumen de la zona intracraneal, en %.
# La zona intracraneal es la misma región física en todas las visitas de un paciente
# (se lleva desde la primera visita con el registro rígido), así que el denominador es
# constante: dentro de un paciente, la fracción cambia solo si cambian los ventrículos.
# Entre pacientes, quita el efecto del tamaño de la cabeza (una cabeza más grande tiene
# ventrículos más grandes aunque no haya atrofia), igual que el nWBV para el cerebro.
# Al ser un cociente de dos volúmenes, no tiene unidades ni depende del tamaño del vóxel.
def fraccion_ventricular(volumen_ventricular_ml, volumen_intracraneal_ml):
    if not np.isfinite(volumen_ventricular_ml) or volumen_intracraneal_ml <= 0:
        return np.nan
    return 100.0 * volumen_ventricular_ml / volumen_intracraneal_ml


# =============================================================================
# HIPOCAMPO
# =============================================================================
# El hipocampo es de las primeras estructuras que se atrofian en el Alzheimer.
# No se segmenta "a mano" (en T1 casi no tiene borde con la amígdala), sino que se usa
# el atlas PROBABILÍSTICO de Harvard-Oxford: para cada vóxel del MNI152 dice qué tan
# probable es que sea hipocampo (0 a 1). Ese mapa se lleva a cada visita con la MISMA
# transformación que se usa para los ventrículos y se cruza con la máscara de tejido:
#
#   volumen hipocampal = suma de (probabilidad x tejido) x volumen del vóxel
#
# Si el hipocampo se atrofia, en esa zona hay menos tejido (más LCR) y el volumen baja.
# Además se calcula:
#   - fracción hipocampal: hipocampo / zona intracraneal (como la fracción ventricular,
#     quita el efecto del tamaño de la cabeza).
#   - ocupación: qué parte de la zona "esperada" de hipocampo es tejido (0 a 1). No
#     depende del tamaño del atlas proyectado, solo de cuánto tejido queda.

@lru_cache(maxsize=1)
def _atlas_hipocampo_en_mni():
    """Mapas de probabilidad (0-1) del hipocampo izquierdo y derecho en la grilla del MNI152.

    Usa el atlas Harvard-Oxford subcortical probabilístico (sub-prob-1mm), guardado en
    Dataset/Atlas igual que el de los ventrículos. Se remuestrea al mismo template que usa
    cargar_atlas() y se deja con el orden de ejes del código: (AP, SI, LR).
    """
    from nibabel.processing import resample_from_to
    import nilearn
    from nilearn.datasets import fetch_atlas_harvard_oxford

    atlas = fetch_atlas_harvard_oxford(
        "sub-prob-1mm",
        data_dir=os.path.join("Dataset", "Atlas"),
        verbose=0
    )

    imagen_atlas = atlas.maps
    if isinstance(imagen_atlas, (str, os.PathLike)):
        imagen_atlas = nib.load(str(imagen_atlas))

    nombres = [str(nombre).strip().lower() for nombre in atlas.labels]
    cantidad_mapas = imagen_atlas.shape[3]

    # nilearn agrega "Background" como primera etiqueta, pero el archivo 4D no tiene un
    # mapa para el fondo: el mapa de la etiqueta i es el volumen i-1.
    desplazamiento = 1 if len(nombres) == cantidad_mapas + 1 else 0

    plantilla = nib.load(os.path.join(
        os.path.dirname(nilearn.__file__), "datasets", "data",
        "mni_icbm152_t1_tal_nlin_sym_09a_converted.nii.gz"
    ))

    mapas = []
    for lado in ("left hippocampus", "right hippocampus"):
        ids = [i for i, nombre in enumerate(nombres) if nombre == lado]
        if len(ids) != 1:
            raise RuntimeError(
                f"Harvard-Oxford: no se encontró la etiqueta '{lado}'. "
                f"Etiquetas disponibles: {atlas.labels}"
            )
        indice = ids[0] - desplazamiento

        datos = np.asarray(imagen_atlas.dataobj[..., indice], dtype=np.float32)
        mapa = nib.Nifti1Image(datos, imagen_atlas.affine)

        # Interpolación lineal (order=1): es un mapa continuo, no etiquetas.
        regrillado = resample_from_to(mapa, (plantilla.shape, plantilla.affine), order=1)
        probabilidad = np.asarray(regrillado.dataobj, dtype=np.float32)

        # El archivo guarda porcentajes (0-100); se pasa a probabilidad (0-1).
        if probabilidad.max() > 1.0:
            probabilidad = probabilidad / 100.0
        probabilidad = np.clip(probabilidad, 0.0, 1.0)

        mapas.append(np.transpose(probabilidad, (1, 2, 0)).copy())

    return tuple(mapas)


def _probabilidad_hipocampo_en_paciente(volumen, tamano_voxel, transformada_atlas):
    """Lleva los dos mapas de probabilidad del MNI152 a la grilla de la visita actual."""
    if transformada_atlas is None:
        raise ValueError("Falta transformada_atlas: se necesita el registro al atlas")

    referencia = numpy_a_sitk(volumen, tamano_voxel)
    proyectados = []
    for mapa in _atlas_hipocampo_en_mni():
        resultado = sitk.Resample(
            numpy_a_sitk(mapa, (1.0, 1.0, 1.0)),
            referencia,
            transformada_atlas,
            sitk.sitkLinear,      # lineal: se conservan los valores intermedios de probabilidad
            0.0,
            sitk.sitkFloat32
        )
        proyectados.append(np.clip(sitk.GetArrayFromImage(resultado), 0.0, 1.0))
    return proyectados


# Mide el hipocampo de una visita. Devuelve un diccionario con los volúmenes (ml),
# la fracción hipocampal (%), la ocupación (0-1) y los mapas de probabilidad
# proyectados (para la figura de control).
def medir_hipocampo(mascara_tejido, mascara_intracraneal, tamano_voxel, transformada_atlas):
    volumen_voxel_ml = float(np.prod(tamano_voxel)) / 1000.0
    tejido = (mascara_tejido & mascara_intracraneal).astype(np.float32)

    prob_izquierdo, prob_derecho = _probabilidad_hipocampo_en_paciente(
        mascara_tejido.astype(np.float32), tamano_voxel, transformada_atlas
    )

    volumen_izquierdo = float(np.sum(prob_izquierdo * tejido)) * volumen_voxel_ml
    volumen_derecho = float(np.sum(prob_derecho * tejido)) * volumen_voxel_ml
    volumen_total = volumen_izquierdo + volumen_derecho

    # Volumen "esperado" (toda la zona del atlas, sea tejido o no)
    esperado = float(np.sum(prob_izquierdo) + np.sum(prob_derecho)) * volumen_voxel_ml
    volumen_intracraneal = float(np.sum(mascara_intracraneal)) * volumen_voxel_ml

    return {
        "volumen_izquierdo_ml": volumen_izquierdo,
        "volumen_derecho_ml": volumen_derecho,
        "volumen_total_ml": volumen_total,
        "fraccion_pct": 100.0 * volumen_total / volumen_intracraneal if volumen_intracraneal > 0 else np.nan,
        "ocupacion": volumen_total / esperado if esperado > 0 else np.nan,
        "probabilidad_izquierdo": prob_izquierdo,
        "probabilidad_derecho": prob_derecho,
    }


# =============================================================================
# TEXTURA DEL TEJIDO PERIVENTRICULAR
# =============================================================================
# Mide si el tejido que rodea a los ventrículos se vuelve más heterogéneo con el tiempo.
# La segmentación solo define DÓNDE medir (la banda); los valores salen de la imagen
# normalizada (los brillos reales). Por eso la normalización es necesaria: sin ella la
# textura cambiaría por la escala del equipo y no por el tejido.

GROSOR_BANDA_MM = 4.0       # ancho de la banda alrededor de los ventrículos
NIVELES_GRIS = 32           # niveles en los que se cuantiza la imagen normalizada [0, 1]
MIN_VOXELES_CORTE = 30      # cortes con menos vóxeles de banda no se usan (poca información)
CARACTERISTICAS_TEXTURA = ["contraste", "homogeneidad", "energia", "correlacion", "entropia",
                           "media", "desvio"]


# Banda de tejido alrededor de los ventrículos:
#   dilatar los ventrículos 'grosor_mm' -> quitar los ventrículos -> quedarse con lo que es tejido.
# La intersección con la máscara de tejido evita que entre LCR (surcos, ventrículos agrandados).
def banda_periventricular(mascara_ventricular, mascara_tejido, tamano_voxel, grosor_mm=GROSOR_BANDA_MM):
    if mascara_ventricular is None or not np.any(mascara_ventricular):
        return np.zeros(mascara_tejido.shape, dtype=bool)
    alrededor = dilatar(mascara_ventricular, grosor_mm, tamano_voxel)
    return alrededor & ~mascara_ventricular & mascara_tejido


# Pasa la imagen normalizada [0, 1] a enteros 0 ... niveles-1 (la GLCM necesita niveles discretos).
def cuantizar(normalizada, niveles=NIVELES_GRIS):
    return np.clip((normalizada * niveles).astype(np.int32), 0, niveles - 1)


# GLCM de un corte, contando solo pares de vóxeles que están los dos dentro de la banda.
# Truco: los vóxeles de afuera se marcan con un nivel extra ('niveles') y después esa
# fila y columna se descartan. Se usan 4 direcciones (0°, 45°, 90°, 135°) a distancia 1
# y la matriz es simétrica (el par a-b cuenta igual que b-a).
def glcm_corte(corte_cuantizado, mascara_corte, niveles=NIVELES_GRIS):
    imagen = np.where(mascara_corte, corte_cuantizado, niveles).astype(np.uint8)
    glcm = graycomatrix(imagen, distances=[1], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=niveles + 1, symmetric=True, normed=False)
    return glcm[:niveles, :niveles, 0, :].sum(axis=2).astype(float)


# Características de textura de la banda.
# Se recorren los cortes axiales (eje 1 = superoinferior) y se suman las GLCM de todos los
# cortes y direcciones en una sola matriz, que se normaliza para que sume 1 (probabilidades).
# De esa matriz p(i, j) (probabilidad de que un vóxel tenga nivel i y su vecino nivel j):
#   contraste    = suma p * (i - j)^2           -> cuánto difieren los vecinos
#   homogeneidad = suma p / (1 + (i - j)^2)     -> cuánto se parecen los vecinos
#   energía      = raíz(suma p^2)               -> qué tan repetitivo es el patrón
#   correlación  = suma p (i - mi)(j - mj) / (si sj) -> qué tan predecible es el vecino
#   entropía     = -suma p log2 p               -> cuán desordenada es la textura
# Además: media y desvío del brillo de la banda (primer orden).
# Devuelve el diccionario de características y la GLCM normalizada (para graficarla).
def caracteristicas_textura(normalizada, mascara_banda, niveles=NIVELES_GRIS):
    resultado = {nombre: np.nan for nombre in CARACTERISTICAS_TEXTURA}
    if mascara_banda is None or mascara_banda.sum() < MIN_VOXELES_CORTE:
        return resultado, None

    cuantizada = cuantizar(normalizada, niveles)
    glcm = np.zeros((niveles, niveles))
    for indice in range(normalizada.shape[1]):
        mascara_corte = mascara_banda[:, indice, :]
        if mascara_corte.sum() < MIN_VOXELES_CORTE:
            continue
        glcm += glcm_corte(cuantizada[:, indice, :], mascara_corte, niveles)

    return _caracteristicas_desde_glcm(glcm, normalizada, mascara_banda)


# Calcula las características a partir de una GLCM ya armada (sirve para la 2D y la 3D).
def _caracteristicas_desde_glcm(glcm, normalizada, mascara_banda):
    resultado = {nombre: np.nan for nombre in CARACTERISTICAS_TEXTURA}
    if glcm.sum() == 0:
        return resultado, None

    p = glcm / glcm.sum()
    i, j = np.indices(p.shape)
    media_i, media_j = (i * p).sum(), (j * p).sum()
    desvio_i = np.sqrt(((i - media_i) ** 2 * p).sum())
    desvio_j = np.sqrt(((j - media_j) ** 2 * p).sum())
    no_cero = p[p > 0]

    resultado["contraste"] = float((p * (i - j) ** 2).sum())
    resultado["homogeneidad"] = float((p / (1 + (i - j) ** 2)).sum())
    resultado["energia"] = float(np.sqrt((p ** 2).sum()))
    resultado["correlacion"] = float(((i - media_i) * (j - media_j) * p).sum() / (desvio_i * desvio_j)) \
        if desvio_i > 0 and desvio_j > 0 else np.nan
    resultado["entropia"] = float(-(no_cero * np.log2(no_cero)).sum())

    valores = normalizada[mascara_banda]
    resultado["media"] = float(valores.mean())
    resultado["desvio"] = float(valores.std())
    return resultado, p


# =============================================================================
# TEXTURA 3D CON CONTROL DE VOLUMEN PARCIAL
# =============================================================================
# Dos cambios respecto de la textura anterior (que se sigue calculando, para comparar):
#
# 1. GLCM 3D: cada vóxel se compara con sus vecinos en las 3 dimensiones, no solo con los
#    del mismo corte axial. Un vóxel tiene 26 vecinos; como el par a-b cuenta igual que b-a,
#    alcanza con 13 direcciones. Ya no depende de qué cortes axiales caen sobre la banda.
#    (En OASIS los vecinos de arriba/abajo están a 1,25 mm y el resto a 1 mm.)
#
# 2. Control de volumen parcial: los vóxeles pegados al LCR mezclan líquido y tejido y
#    quedan de un gris oscuro "falso", que hace parecer más heterogéneo al tejido. Además,
#    si el ventrículo crece, cambia ese borde y la textura cambiaría por la geometría y no
#    por el tejido. Por eso la banda empieza a 'separacion_mm' del ventrículo (de 1 a 5 mm
#    en vez de 0 a 4) y también se sacan los vóxeles a menos de 'separacion_mm' de otras
#    zonas grandes de LCR (asta temporal, tercer ventrículo, surcos).
#    Los huecos chicos dentro del tejido (lesiones, ruido) NO se tratan como LCR: son parte
#    de lo que la textura tiene que detectar.

SEPARACION_VOLUMEN_PARCIAL_MM = 1.0   # separación entre el LCR y la banda
MIN_VOXELES_LCR = 100                 # zonas oscuras más chicas que esto no se toman como LCR

# 13 direcciones 3D (una de cada par opuesto), en el orden de ejes (AP, SI, LR)
DIRECCIONES_3D = [
    (1, 0, 0), (0, 1, 0), (0, 0, 1),
    (1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1),
    (1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1),
]


# Banda periventricular sin el borde contaminado por volumen parcial.
def banda_periventricular_sin_borde(mascara_ventricular, mascara_tejido, mascara_intracraneal, tamano_voxel,
                                    grosor_mm=GROSOR_BANDA_MM, separacion_mm=SEPARACION_VOLUMEN_PARCIAL_MM):
    if mascara_ventricular is None or not np.any(mascara_ventricular):
        return np.zeros(mascara_tejido.shape, dtype=bool)

    # Cáscara de 'separacion_mm' a 'separacion_mm + grosor_mm' alrededor de los ventrículos
    externa = dilatar(mascara_ventricular, separacion_mm + grosor_mm, tamano_voxel)
    interna = dilatar(mascara_ventricular, separacion_mm, tamano_voxel)

    # LCR: zonas oscuras grandes dentro del cráneo (las chicas se consideran parte del tejido)
    oscuro = mascara_intracraneal & ~mascara_tejido
    etiquetas, _ = ndimage.label(oscuro)
    tamanos = np.bincount(etiquetas.ravel())
    tamanos[0] = 0
    lcr = tamanos[etiquetas] >= MIN_VOXELES_LCR
    cerca_de_lcr = dilatar(lcr, separacion_mm, tamano_voxel)

    return externa & ~interna & mascara_tejido & ~cerca_de_lcr


# Recorta el volumen para comparar cada vóxel con su vecino en la dirección 'direccion':
# devuelve dos "ventanas" del mismo tamaño, una con los vóxeles y otra con sus vecinos.
def _ventanas_vecinos(direccion):
    origen, vecino = [], []
    for paso in direccion:
        if paso == 1:
            origen.append(slice(0, -1))
            vecino.append(slice(1, None))
        elif paso == -1:
            origen.append(slice(1, None))
            vecino.append(slice(0, -1))
        else:
            origen.append(slice(None))
            vecino.append(slice(None))
    return tuple(origen), tuple(vecino)


# GLCM 3D: cuenta, en las 13 direcciones, los pares de vecinos que están los dos dentro de
# la banda. Es simétrica (se suma la transpuesta: el par a-b cuenta igual que b-a).
def glcm_3d(cuantizada, mascara_banda, niveles=NIVELES_GRIS):
    glcm = np.zeros((niveles, niveles))
    for direccion in DIRECCIONES_3D:
        origen, vecino = _ventanas_vecinos(direccion)
        ambos = mascara_banda[origen] & mascara_banda[vecino]
        nivel_a = cuantizada[origen][ambos]
        nivel_b = cuantizada[vecino][ambos]
        glcm += np.bincount(nivel_a * niveles + nivel_b, minlength=niveles * niveles).reshape(niveles, niveles)
    return glcm + glcm.T


# Mismas características que caracteristicas_textura, pero con la GLCM 3D.
def caracteristicas_textura_3d(normalizada, mascara_banda, niveles=NIVELES_GRIS):
    if mascara_banda is None or mascara_banda.sum() < MIN_VOXELES_CORTE:
        return {nombre: np.nan for nombre in CARACTERISTICAS_TEXTURA}, None
    glcm = glcm_3d(cuantizar(normalizada, niveles), mascara_banda, niveles)
    return _caracteristicas_desde_glcm(glcm, normalizada, mascara_banda)


# =============================================================================
# TEXTURA POR WAVELETS
# =============================================================================
# La GLCM compara cada vóxel solo con su vecino inmediato (1 mm): ve el granulado fino,
# pero dentro de una mancha de varios mm los vecinos se parecen y la mancha "parece pareja".
# La transformada wavelet mira el tejido a varias escalas. En cada nivel separa:
#   - aproximación: la imagen suavizada (el brillo general);
#   - detalles: los cambios de brillo a esa escala (7 subbandas en 3D, una por combinación
#     de direcciones).
# Con la wavelet de Haar, la aproximación son promedios y los detalles diferencias entre
# vóxeles vecinos:
#   nivel 1 -> cambios entre vóxeles a 1-2 mm (granulado fino)
#   nivel 2 -> cambios entre bloques de 2-4 mm (manchas medianas, p. ej. lesiones chicas)
# Si el tejido se vuelve más manchado, sube la energía de los detalles.
#
# Se usa la transformada "estacionaria" (sin submuestreo, pywt.swtn): los coeficientes
# quedan en la misma grilla que la imagen, así se mide exactamente dentro de la banda.
# Se aplica en una caja alrededor de la banda 3D sin borde. Afuera de la banda se pone el
# brillo medio de la banda, para que el ventrículo o el LCR no aparezcan como "detalle".
#
# Características por nivel n:
#   detalle_n  = promedio, dentro de la banda, de la suma de los cuadrados de los 7 detalles
#   relativa_n = detalle_n / (detalle_n + energía de la aproximación): qué parte de la
#                energía son cambios de brillo; no depende del brillo general.

WAVELET = "haar"
NIVELES_WAVELET = 2
CARACTERISTICAS_WAVELET = [f"{tipo}_n{nivel}" for nivel in range(1, NIVELES_WAVELET + 1)
                           for tipo in ("detalle", "relativa")]


def caracteristicas_wavelet(normalizada, mascara_banda, niveles=NIVELES_WAVELET, wavelet=WAVELET):
    import pywt

    resultado = {nombre: np.nan for nombre in CARACTERISTICAS_WAVELET}
    if mascara_banda is None or mascara_banda.sum() < MIN_VOXELES_CORTE:
        return resultado

    # Caja que contiene a la banda
    indices = np.argwhere(mascara_banda)
    caja = tuple(slice(a, b) for a, b in zip(indices.min(axis=0), indices.max(axis=0) + 1))
    banda = mascara_banda[caja]
    imagen = normalizada[caja].astype(np.float64)
    imagen = np.where(banda, imagen, imagen[banda].mean())

    # La transformada estacionaria pide que cada lado sea múltiplo de 2^niveles
    multiplo = 2 ** niveles
    relleno = [(0, (-lado) % multiplo) for lado in imagen.shape]
    imagen = np.pad(imagen, relleno, mode="edge")
    banda = np.pad(banda, relleno, mode="constant", constant_values=False)

    # coeficientes[0] es el nivel más grueso y coeficientes[-1] el nivel 1
    coeficientes = pywt.swtn(imagen, wavelet, level=niveles, norm=True)
    for nivel in range(1, niveles + 1):
        subbandas = coeficientes[-nivel]
        aproximacion = subbandas["a" * imagen.ndim]
        detalle = sum(c ** 2 for nombre, c in subbandas.items() if nombre != "a" * imagen.ndim)
        energia_detalle = float(detalle[banda].mean())
        energia_aproximacion = float((aproximacion ** 2)[banda].mean())
        resultado[f"detalle_n{nivel}"] = energia_detalle
        resultado[f"relativa_n{nivel}"] = energia_detalle / (energia_detalle + energia_aproximacion)
    return resultado

def mapas_wavelet(normalizada, mascara_banda, niveles=2, wavelet="haar"):
    import pywt
    if mascara_banda is None or not np.any(mascara_banda):
        return {}
    indices = np.argwhere(mascara_banda)
    caja = tuple(slice(a, b) for a, b in zip(indices.min(axis=0), indices.max(axis=0) + 1))
    banda = mascara_banda[caja]
    imagen = normalizada[caja].astype(np.float64)
    imagen = np.where(banda, imagen, imagen[banda].mean())
    multiplo = 2 ** niveles
    relleno = [(0, (-lado) % multiplo) for lado in imagen.shape]
    imagen = np.pad(imagen, relleno, mode="edge")
    coeficientes = pywt.swtn(imagen, wavelet, level=niveles, norm=True)
    mapas = {}
    for nivel in range(1, niveles + 1):
        subbandas = coeficientes[-nivel]
        detalle = sum(c ** 2 for nombre, c in subbandas.items() if nombre != "a" * imagen.ndim)
        detalle = detalle[tuple(slice(0, n) for n in banda.shape)]
        mapa = np.full(normalizada.shape, np.nan, dtype=np.float32)
        mapa[caja] = np.where(banda, detalle, np.nan)
        mapas[nivel] = mapa
    return mapas
