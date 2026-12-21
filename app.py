import streamlit as st
import tensorflow as tf
import cv2
import numpy as np
import gdown

from PIL import Image
from textwrap import dedent
from skimage.filters import frangi
from skimage.morphology import skeletonize


# =========================================================
# CONFIGURACIÓN
# =========================================================

from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parent
RUTA_MODELO = Path(
    os.getenv(
        "RETINAAI_MODEL_PATH",
        str(BASE_DIR / "models" / "best_convnext_tiny.keras")
    )
)

UMBRAL = 0.5

st.set_page_config(
    page_title="RetinaAI 2.0",
    page_icon="👁️",
    layout="wide"
)


# =========================================================
# FUNCIÓN HTML
# =========================================================

def mostrar_html(contenido):
    contenido = dedent(contenido).strip()
    st.markdown(contenido, unsafe_allow_html=True)


# =========================================================
# CARGA DEL MODELO
# =========================================================

@st.cache_resource
def cargar_modelo():
    # Si el modelo no está disponible localmente, lo descarga desde Google Drive.
    if not RUTA_MODELO.exists():
        RUTA_MODELO.parent.mkdir(parents=True, exist_ok=True)

        ID_MODELO_DRIVE = "1JL-WA4eMQvqWw7a0ANs2IqXC57qhoIv4"

        with st.spinner("Descargando el modelo ConvNeXtTiny. Esto puede tardar unos minutos..."):
            archivo_descargado = gdown.download(
                id=ID_MODELO_DRIVE,
                output=str(RUTA_MODELO),
                quiet=False
            )

        if archivo_descargado is None or not RUTA_MODELO.exists() or RUTA_MODELO.stat().st_size == 0:
            st.error(
                "No fue posible descargar el modelo desde Google Drive. "
                "Verifica que el archivo esté compartido con acceso para "
                "cualquier persona que tenga el enlace."
            )
            st.stop()

    return tf.keras.models.load_model(
        str(RUTA_MODELO),
        compile=False
    )


# =========================================================
# PROCESAMIENTO Y EXTRACCIÓN DE ROI
# =========================================================

def procesar_roi(imagen):

    verde = imagen[:, :, 1]

    respuesta = frangi(
        verde.astype(np.float32) / 255.0,
        sigmas=range(1, 5),
        black_ridges=True
    )

    mascara = (verde > 10).astype(np.uint8)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (25, 25)
    )

    mascara = cv2.erode(
        mascara,
        kernel,
        iterations=1
    ).astype(bool)

    if not np.any(mascara):
        return None, None

    respuesta[~mascara] = 0

    if np.max(respuesta[mascara]) <= 0:
        return None, None

    umbral = np.percentile(
        respuesta[mascara],
        95
    )

    vasos = (respuesta >= umbral) & mascara

    esqueleto = skeletonize(
        vasos
    ).astype(np.uint8)

    vecinos = cv2.filter2D(
        esqueleto,
        -1,
        np.array(
            [
                [1, 1, 1],
                [1, 0, 1],
                [1, 1, 1]
            ],
            dtype=np.uint8
        )
    )

    ramas = (
        (esqueleto == 1) &
        (vecinos >= 3)
    ).astype(np.uint8)

    if np.sum(ramas) < 3:
        return None, None

    densidad = cv2.GaussianBlur(
        ramas.astype(np.float32),
        (0, 0),
        12,
        12
    )

    densidad[~mascara] = 0

    if np.max(densidad) <= 0:
        return None, None

    _, _, _, centro = cv2.minMaxLoc(densidad)

    cx, cy = centro

    radio = 64

    x1 = cx - radio
    y1 = cy - radio
    x2 = x1 + 128
    y2 = y1 + 128

    roi = np.zeros(
        (128, 128, 3),
        dtype=imagen.dtype
    )

    xi1 = max(0, x1)
    yi1 = max(0, y1)

    xi2 = min(imagen.shape[1], x2)
    yi2 = min(imagen.shape[0], y2)

    roi[
        yi1-y1:yi2-y1,
        xi1-x1:xi2-x1
    ] = imagen[
        yi1:yi2,
        xi1:xi2
    ]

    marcada = imagen.copy()

    cv2.rectangle(
        marcada,
        (max(0, x1), max(0, y1)),
        (
            min(imagen.shape[1]-1, x2),
            min(imagen.shape[0]-1, y2)
        ),
        (255, 80, 30),
        2
    )

    roi256 = cv2.resize(
        roi,
        (256, 256)
    )

    etapas = {
        "Canal verde": verde,
        "Realce vascular": respuesta,
        "Segmentación vascular": vasos.astype(np.uint8) * 255,
        "Esqueleto vascular": esqueleto * 255,
        "Ramificaciones": ramas * 255,
        "Localización de ROI": marcada,
        "ROI extraída": roi256
    }

    return roi256, etapas


# =========================================================
# ESTILO VISUAL
# =========================================================

st.markdown("""
<style>

.stApp {
    background-color: #080f1c;
    color: #edf4ff;
}

[data-testid="stSidebar"] {
    background-color: #101a2b;
}

h1, h2, h3, h4, p, label {
    color: #edf4ff;
}

.hero {
    padding: 38px;
    border-radius: 22px;
    background: linear-gradient(
        120deg,
        #123b63,
        #392b70,
        #087e89
    );
    margin-bottom: 28px;
}

.hero-label {
    color: #b8e5ed;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.panel {
    background-color: #14243a;
    border: 1px solid #29415e;
    border-radius: 16px;
    padding: 22px;
    margin-bottom: 16px;
}

.panel h3, .panel h4 {
    color: #ffffff;
}

.panel p {
    color: #c9d8e9;
    line-height: 1.65;
}

.subtitulo {
    color: #8ec9df;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 1px;
    text-transform: uppercase;
}

.texto-secundario {
    color: #b8c9dc;
    line-height: 1.7;
}

[data-testid="stFileUploader"] {
    background-color: #14243a !important;
    border: 1px solid #52718f !important;
    border-radius: 16px !important;
    padding: 20px !important;
}

[data-testid="stFileUploader"] section {
    background-color: transparent !important;
}

[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] p,
[data-testid="stFileUploader"] span,
[data-testid="stFileUploader"] small {
    color: #edf4ff !important;
}

[data-testid="stFileUploader"] button {
    background-color: #087e89 !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
}

[data-testid="stFileUploader"] button span {
    color: #ffffff !important;
}

.stButton button {
    background-color: #087e89;
    color: #ffffff;
    border-radius: 10px;
}

[data-testid="stAlert"] {
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# BARRA LATERAL
# =========================================================

mostrar_html("""
<h2 style="color:#ffffff;">👁️ RetinaAI 2.0</h2>
<p style="color:#a9bfd6;">
Plataforma educativa de análisis retinal
</p>
""")

st.sidebar.divider()

seccion = st.sidebar.radio(
    "NAVEGACIÓN",
    [
        "Inicio",
        "Analizar imagen",
        "Acerca del proyecto"
    ]
)


# =========================================================
# INICIO
# =========================================================

if seccion == "Inicio":


    with st.container(border=True):
        st.caption("INTELIGENCIA ARTIFICIAL APLICADA A LA SALUD VISUAL")
        st.title("RetinaAI 2.0")
        st.markdown(
            "Exploración y clasificación de imágenes de fondo de ojo "
            "mediante procesamiento digital de imágenes y Deep Learning."
        )


    st.markdown("## Bienvenido a RetinaAI")

    mostrar_html("""
    <p class="texto-secundario">
        RetinaAI es un prototipo académico que integra técnicas de
        procesamiento digital de imágenes y aprendizaje profundo
        para explorar la clasificación de imágenes retinales según
        su referibilidad a glaucoma.
    </p>

    <p class="texto-secundario">
        La aplicación permite visualizar las etapas del procesamiento
        vascular, explorar la extracción de una región de interés
        (ROI) y conocer el resultado generado por una red neuronal
        convolucional ConvNeXtTiny.
    </p>
    """)

    st.markdown("### ¿Qué puedes explorar?")

    col1, col2, col3 = st.columns(3)

    with col1:
        mostrar_html("""
        <div class="panel">
            <div class="subtitulo">Etapa 01</div>
            <h3>Procesamiento retinal</h3>
            <p>
                Realce y análisis de estructuras vasculares
                mediante técnicas de procesamiento digital.
            </p>
        </div>
        """)

    with col2:
        mostrar_html("""
        <div class="panel">
            <div class="subtitulo">Etapa 02</div>
            <h3>Extracción de ROI</h3>
            <p>
                Visualización de los filtros y procedimientos
                utilizados para localizar una región de interés.
            </p>
        </div>
        """)

    with col3:
        mostrar_html("""
        <div class="panel">
            <div class="subtitulo">Etapa 03</div>
            <h3>Deep Learning</h3>
            <p>
                Clasificación de la región analizada mediante
                el modelo de inteligencia artificial ConvNeXtTiny.
            </p>
        </div>
        """)

    st.markdown("### Categorías de clasificación")

    col1, col2 = st.columns(2)

    with col1:
        mostrar_html("""
        <div class="panel">
            <h3>RG · Referible a glaucoma</h3>
            <p>
                Categoría asignada cuando el modelo estima que
                la imagen pertenece al grupo de referibilidad
                a glaucoma.
            </p>
        </div>
        """)

    with col2:
        mostrar_html("""
        <div class="panel">
            <h3>NRG · No referible a glaucoma</h3>
            <p>
                Categoría asignada cuando el modelo estima que
                la imagen pertenece al grupo no referible
                a glaucoma.
            </p>
        </div>
        """)

    st.markdown("### ¿Cómo funciona el análisis?")

    mostrar_html("""
    <div class="panel">
        <p><b>01.</b> Carga de una imagen de fondo de ojo.</p>
        <p><b>02.</b> Realce y segmentación de estructuras vasculares.</p>
        <p><b>03.</b> Análisis de ramificaciones y localización de ROI.</p>
        <p><b>04.</b> Extracción y adaptación de la región de interés.</p>
        <p><b>05.</b> Clasificación mediante ConvNeXtTiny.</p>
        <p><b>06.</b> Presentación de la categoría y probabilidades.</p>
    </div>
    """)

    st.info(
        "RetinaAI tiene fines educativos y experimentales. "
        "Sus resultados no constituyen un diagnóstico médico "
        "ni sustituyen la valoración de un profesional "
        "de oftalmología."
    )


# =========================================================
# ANALIZAR IMAGEN
# =========================================================

elif seccion == "Analizar imagen":

    st.markdown("## Análisis de imágenes retinales")


    with st.container(border=True):
        st.caption("INTELIGENCIA ARTIFICIAL APLICADA A LA SALUD VISUAL")
        st.title("RetinaAI 2.0")
        st.markdown(
            "Exploración y clasificación de imágenes de fondo de ojo "
            "mediante procesamiento digital de imágenes y Deep Learning."
        )


    archivo = st.file_uploader(
        "Selecciona una imagen de fondo de ojo",
        type=["jpg", "jpeg", "png"],
        help="Formatos permitidos: JPG, JPEG y PNG."
    )

    if archivo is not None:

        try:

            imagen = np.array(
                Image.open(archivo).convert("RGB")
            )

            if imagen.shape[0] < 128 or imagen.shape[1] < 128:

                st.error(
                    "La imagen es demasiado pequeña. "
                    "Utiliza una imagen de al menos 128 × 128 píxeles."
                )

            else:

                st.markdown("### Imagen de entrada")

                col_img, col_info = st.columns([1.15, 1])

                with col_img:
                    st.image(
                        imagen,
                        caption="Imagen original de fondo de ojo",
                        width=440
                    )

                with col_info:
                    mostrar_html("""
                    <div class="panel">
                        <h3>Imagen cargada correctamente</h3>
                        <p>
                            Esta imagen será utilizada como entrada
                            para el procesamiento digital y el análisis
                            mediante inteligencia artificial.
                        </p>
                        <p class="texto-secundario">
                            A continuación podrás explorar los filtros
                            y las etapas que intervienen en el análisis.
                        </p>
                    </div>
                    """)

                with st.spinner(
                    "Procesando imagen y extrayendo región de interés..."
                ):
                    roi, etapas = procesar_roi(imagen)

                if roi is None:

                    st.error(
                        "No fue posible extraer una ROI válida. "
                        "Prueba con otra imagen de fondo de ojo."
                    )

                else:

                    st.success(
                        "Región de interés extraída correctamente."
                    )

                    st.markdown("### Exploración del procesamiento")

                    mostrar_html("""
                    <p class="texto-secundario">
                        Las siguientes visualizaciones muestran las etapas
                        utilizadas para realzar y analizar las estructuras
                        vasculares de la imagen.
                    </p>
                    """)

                    with st.expander(
                        "Ver filtros y etapas de procesamiento",
                        expanded=True
                    ):

                        columnas = st.columns(3)

                        for i, (nombre, img) in enumerate(etapas.items()):

                            with columnas[i % 3]:
                                st.image(
                                    img,
                                    caption=nombre,
                                    use_container_width=True
                                )

                    with st.spinner(
                        "Clasificando imagen mediante ConvNeXtTiny..."
                    ):

                        modelo = cargar_modelo()

                        entrada = np.expand_dims(
                            roi.astype(np.float32),
                            axis=0
                        )

                        prediccion = modelo.predict(
                            entrada,
                            verbose=0
                        )

                        prob_rg = float(
                            np.asarray(prediccion).reshape(-1)[0]
                        )

                    if not np.isfinite(prob_rg) or not 0 <= prob_rg <= 1:

                        st.error(
                            "El modelo generó una probabilidad no válida."
                        )

                    else:

                        prob_nrg = 1 - prob_rg

                        if prob_rg >= UMBRAL:
                            etiqueta = "Referible a glaucoma"
                            confianza = prob_rg
                        else:
                            etiqueta = "No referible a glaucoma"
                            confianza = prob_nrg

                        st.markdown("### Resultado de clasificación")


                        with st.container(border=True):
                            st.markdown("**CATEGORÍA IDENTIFICADA**")

                            st.subheader(etiqueta)

                            st.markdown(
                                f"**Confianza del modelo:** "
                                f"{confianza * 100:.2f}%"
                            )


                        st.progress(
                            float(np.clip(confianza, 0, 1))
                        )

                        with st.expander("Consultar probabilidades"):

                            st.write(
                                f"RG · Referible: {prob_rg*100:.2f}%"
                            )

                            st.write(
                                f"NRG · No referible: {prob_nrg*100:.2f}%"
                            )

                        st.info(
                            "El resultado corresponde a una clasificación "
                            "computacional experimental y no representa "
                            "un diagnóstico clínico."
                        )

        except Exception as e:

            st.error(
                "Ocurrió un error durante el procesamiento "
                "o la clasificación de la imagen."
            )

            st.exception(e)


# =========================================================
# ACERCA DEL PROYECTO
# =========================================================

elif seccion == "Acerca del proyecto":

    st.markdown("## Acerca de RetinaAI 2.0")

    # Presentación principal
    with st.container(border=True):
        st.caption("PROYECTO ACADÉMICO")
        st.title("Visión artificial para el análisis retinal")
        st.markdown(
            "Integración de procesamiento digital de imágenes, "
            "análisis vascular y aprendizaje profundo para estudiar "
            "la referibilidad a glaucoma."
        )

    # Objetivo
    st.markdown("### Objetivo del proyecto")

    st.write(
        "Desarrollar un prototipo computacional que permita analizar "
        "imágenes de fondo de ojo mediante técnicas de procesamiento "
        "digital y modelos de aprendizaje profundo, ofreciendo una "
        "visualización comprensible de las diferentes etapas "
        "involucradas en el análisis."
    )

    # Metodología
    st.markdown("### Metodología")

    with st.container(border=True):

        st.markdown("#### 1. Procesamiento digital de imágenes")
        st.write(
            "Se utiliza el canal verde de la imagen retinal y filtros "
            "de realce para destacar las estructuras vasculares."
        )

        st.divider()

        st.markdown("#### 2. Segmentación y análisis vascular")
        st.write(
            "Se realiza segmentación de vasos sanguíneos, "
            "esqueletización y análisis de ramificaciones."
        )

        st.divider()

        st.markdown("#### 3. Localización y extracción de ROI")
        st.write(
            "Se estima una región de interés a partir de las "
            "características vasculares y se adapta al tamaño "
            "requerido por el modelo."
        )

        st.divider()

        st.markdown("#### 4. Clasificación mediante Deep Learning")
        st.write(
            "La arquitectura ConvNeXtTiny procesa la región "
            "de interés y genera probabilidades para las categorías "
            "RG y NRG."
        )

    # Arquitectura
    st.markdown("### Arquitectura utilizada")

    with st.container(border=True):

        st.subheader("ConvNeXtTiny")

        st.write(
            "Modelo de red neuronal convolucional utilizado "
            "para la clasificación de las imágenes retinales."
        )

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Tamaño de entrada", "256 × 256 px")

        with col2:
            st.metric("Número de categorías", "2")


    # Categorías
    st.markdown("### Categorías de clasificación")

    st.markdown("""
    <style>
    .category-card {
        background: #14243a;
        border: 1px solid #29415d;
        border-radius: 14px;
        padding: 22px;
        min-height: 110px;
        color: #f1f5f9;
    }
    .category-card h4 {
        color: #7dd3fc;
        margin: 0 0 12px 0;
        font-size: 20px;
    }
    .category-card p {
        color: #e2e8f0;
        margin: 0;
        font-size: 16px;
    }
    .warning-card {
        background: #382d18;
        border: 1px solid #80652b;
        border-radius: 12px;
        padding: 20px;
        color: #fff0c2;
        font-size: 15px;
    }
    </style>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="category-card">
            <h4>RG · Referible</h4>
            <p>Clasificación referible a glaucoma.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="category-card">
            <h4>NRG · No referible</h4>
            <p>Clasificación no referible a glaucoma.</p>
        </div>
        """, unsafe_allow_html=True)

    # Alcance y limitaciones
    st.markdown("### Alcance y limitaciones")

    st.write(
        "RetinaAI es una herramienta académica y experimental. "
        "El procedimiento de localización de ROI se basa en "
        "características vasculares y no constituye una "
        "segmentación clínica validada del disco óptico."
    )

    st.write(
        "La clasificación generada por el modelo depende de "
        "los datos utilizados durante su entrenamiento y no "
        "debe interpretarse como un diagnóstico médico."
    )

    st.markdown("""
    <div class="warning-card">
        <strong>Importante:</strong> La aplicación no sustituye
        una evaluación, valoración ni diagnóstico realizado
        por un profesional de oftalmología.
    </div>
    """, unsafe_allow_html=True)

