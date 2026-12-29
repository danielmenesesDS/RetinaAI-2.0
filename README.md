# RetinaAI 2.0

**Clasificación de imágenes de fondo de ojo mediante aprendizaje profundo y ConvNeXtTiny.**

[**Probar RetinaAI 2.0 – Aplicación en línea**](https://retinaai-20-lpvfn5akor7ra22echzakm.streamlit.app/)
**Descargar Imagenes https://drive.google.com/drive/folders/1d3pkeC6t0oEMNLof-4BSSTHwp0TC9hZm?usp=drive_link**

RetinaAI 2.0 es un proyecto académico que explora la clasificación de imágenes retinianas en dos categorías de referibilidad relacionadas con glaucoma:

- **RG:** referible a glaucoma.
- **NRG:** no referible a glaucoma.

La aplicación permite cargar una imagen de fondo de ojo, visualizar las etapas de procesamiento de la región de interés (ROI) y obtener una predicción mediante el modelo ConvNeXtTiny.

> **Aviso:** esta herramienta es un prototipo académico y experimental. No constituye un dispositivo médico, no ofrece un diagnóstico y no sustituye la valoración de un profesional de salud visual.

## Demo en línea

La aplicación está desplegada en **Streamlit Community Cloud** y puede utilizarse desde el siguiente enlace:

**[Abrir RetinaAI 2.0](https://retinaai-20-lpvfn5akor7ra22echzakm.streamlit.app/)**

## Estructura del repositorio

```text
RetinaAI-2.0/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── notebooks/
│   └── Despliegue_Proyecto_Glaucoma_DM.ipynb
├── imag_test/
│   ├── RG/
│   │   └── (imágenes de ejemplo)
│   └── NRG/
│       └── (imágenes de ejemplo)
└── models/
    └── (modelo descargado automáticamente)
```

La carpeta `imag_test/` contiene imágenes de ejemplo organizadas en las categorías RG y NRG. Estos archivos permiten realizar pruebas de funcionamiento de la aplicación y explorar las predicciones del modelo.

**Cómo utilizar las imágenes de prueba:**

1. Clona o descarga el repositorio.
2. Abre la carpeta `imag_test/`.
3. Selecciona una imagen de cualquiera de las dos categorías.
4. Entra a [RetinaAI 2.0](https://retinaai-20-lpvfn5akor7ra22echzakm.streamlit.app/).
5. Selecciona la sección **Analizar imagen** y carga la imagen elegida.
6. Explora las etapas de procesamiento y consulta el resultado de clasificación.

Las imágenes de prueba son material de demostración y no constituyen una evaluación clínica independiente.

## Datos

El proyecto utiliza el conjunto **EyePACS-AIROGS Light**, disponible en Kaggle:

https://www.kaggle.com/datasets/deathtrooper/eyepacs-airogs-light

El conjunto contiene imágenes de fondo de ojo organizadas en clases de glaucoma referible (RG) y no referible (NRG), con particiones de entrenamiento, validación y prueba descritas en la ficha del conjunto de datos.

Consulta las condiciones de uso y licencia indicadas por el autor en Kaggle antes de redistribuir imágenes o el conjunto de datos.

El repositorio incluye imágenes de ejemplo en `imag_test/`, pero no contiene el conjunto de datos completo.

## Metodología

El desarrollo del proyecto contempla las siguientes etapas:

1. **Preparación y análisis de datos:** revisión de imágenes y exploración de sus características.
2. **Procesamiento digital:** análisis del canal verde y realce de estructuras vasculares.
3. **Segmentación vascular:** aplicación de técnicas de procesamiento para identificar estructuras y ramificaciones.
4. **Extracción de ROI:** localización heurística y extracción de una región de interés.
5. **Aprendizaje profundo:** entrenamiento y evaluación de arquitecturas de redes neuronales convolucionales mediante transferencia de aprendizaje.
6. **Evaluación experimental:** comparación de modelos mediante métricas de clasificación.
7. **Despliegue:** implementación de una aplicación interactiva utilizando Streamlit.

## Modelos evaluados

Durante la experimentación se evaluaron tres arquitecturas de aprendizaje profundo:

- EfficientNetB0
- Xception
- ConvNeXtTiny

### Resultados experimentales

Los resultados obtenidos en la evaluación reportada fueron:

| Modelo | Accuracy | Precision (RG) | Recall (RG) | F1-score (RG) | AUC-ROC |
|---|---:|---:|---:|---:|---:|
| EfficientNetB0 | 75.94% | 71.32% | 87.92% | 78.76% | 87.46% |
| Xception | 74.91% | 75.92% | 74.05% | 74.97% | 83.02% |
| **ConvNeXtTiny** | **95.46%** | **94.14%** | **97.09%** | **95.59%** | **98.77%** |

ConvNeXtTiny obtuvo el mejor desempeño entre los modelos evaluados según las métricas reportadas y fue seleccionado para la aplicación RetinaAI 2.0.

Estos resultados corresponden a la evaluación experimental realizada y no representan una validación clínica externa.

## Modelo implementado

La aplicación utiliza el modelo entrenado `best_convnext_tiny.keras`.

- **Arquitectura:** ConvNeXtTiny.
- **Tamaño de entrada:** 256 × 256 píxeles.
- **Umbral de clasificación:** 0.5.
- **Salida:** probabilidad de la clase RG.
- **Clases:** RG y NRG.

El archivo del modelo se aloja en Google Drive y se descarga automáticamente cuando la aplicación lo necesita. De esta manera, no es necesario incluir el archivo `.keras` dentro del repositorio de GitHub.

## Instalación y ejecución local (Windows / Git Bash)

Se recomienda utilizar Python 3.10 o 3.11 en un entorno virtual.

Clona el repositorio:

```bash
git clone https://github.com/danielmenesesDS/RetinaAI-2.0.git
cd RetinaAI-2.0
```

Crea y activa un entorno virtual:

```bash
python -m venv .venv
source .venv/Scripts/activate
```

En Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Instala las dependencias:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Ejecuta la aplicación:

```bash
streamlit run app.py
```

El modelo se descarga automáticamente desde Google Drive si no se encuentra en la ruta configurada. Para utilizar una ubicación diferente, puedes establecer la variable de entorno `RETINAAI_MODEL_PATH` con la ruta completa al archivo `.keras`.

## Despliegue

La aplicación está desplegada mediante **Streamlit Community Cloud**, conectada al repositorio de GitHub.

- **Repositorio:** `danielmenesesDS/RetinaAI-2.0`
- **Rama:** `main`
- **Archivo principal:** `app.py`
- **Dependencias:** `requirements.txt`
- **Almacenamiento del modelo:** Google Drive.

**Aplicación:** https://retinaai-20-lpvfn5akor7ra22echzakm.streamlit.app/

## Notebook

El notebook incluido documenta el flujo experimental del proyecto: comprensión y preparación de datos, análisis de imágenes, entrenamiento de arquitecturas, evaluación y comparación de modelos, además del despliegue de la aplicación.

Abre `notebooks/Despliegue_Proyecto_Glaucoma_DM.ipynb` en Google Colab para revisar o reproducir el trabajo.

La ejecución requiere configurar las rutas de acceso al dataset y al almacenamiento del modelo.

## Tecnologías

- Python
- TensorFlow / Keras
- ConvNeXtTiny
- EfficientNetB0
- Xception
- Streamlit
- OpenCV
- NumPy
- Pillow
- scikit-image
- Google Colab
- Google Drive
- Git y GitHub

## Referencias

1. Kiefer, R., et al. (2023). *A Catalog of Public Glaucoma Datasets for Machine Learning Applications: A detailed description and analysis of public glaucoma datasets available to machine learning engineers tackling glaucoma-related problems using retinal fundus images and OCT images.* Proceedings of the 2023 7th International Conference on Information System and Data Mining.

2. Kiefer, R., Abid, M., Ardali, M. R., Steen, J., & Amjadian, E. (2023). *Automated Fundus Image Standardization Using a Dynamic Global Foreground Threshold Algorithm.* 2023 8th International Conference on Image, Vision and Computing (ICIVC), 460–465. https://doi.org/10.1109/ICIVC58118.2023.10270429

3. Kiefer, R., Steen, J., Abid, M., Ardali, M. R., & Amjadian, E. (2022). *A Survey of Glaucoma Detection Algorithms using Fundus and OCT Images.* 2022 IEEE 13th Annual Information Technology, Electronics and Mobile Communication Conference (IEMCON), 191–196. https://doi.org/10.1109/IEMCON56893.2022.9946629

## Alcance y limitaciones

La localización de ROI implementada es un procedimiento heurístico de procesamiento de imagen y no debe interpretarse como una segmentación clínica validada del disco óptico.

El rendimiento observado durante la experimentación depende del conjunto de datos, su partición y el procedimiento de evaluación. Los resultados no garantizan el desempeño en imágenes externas o en un entorno clínico.

RetinaAI 2.0 tiene fines exclusivamente académicos y experimentales. No debe utilizarse para tomar decisiones médicas ni sustituir una evaluación profesional.
