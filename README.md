# RetinaAI 2.0

**Clasificación de imágenes de fondo de ojo mediante aprendizaje profundo y ConvNeXtTiny.**

RetinaAI 2.0 es un proyecto académico que explora la clasificación de imágenes retinianas en dos categorías de referibilidad relacionadas con glaucoma:

- **RG:** referible a glaucoma.
- **NRG:** no referible a glaucoma.

La aplicación permite cargar una imagen de fondo de ojo, visualizar el procesamiento de la región de interés (ROI) y obtener una predicción del modelo ConvNeXtTiny.

> **Aviso:** esta herramienta es un prototipo académico y experimental. No constituye un dispositivo médico, no ofrece un diagnóstico y no sustituye la valoración de un profesional de salud visual.

## Estructura del repositorio

```text
RetinaAI-2.0/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── notebooks/
│   └── Despliegue_Proyecto_Glaucoma_DM.ipynb
└── models/
    └── (agregar aquí best_convnext_tiny.keras)
```

## Datos

El proyecto utiliza el conjunto **EyePACS-AIROGS Light**, disponible en Kaggle:

https://www.kaggle.com/datasets/deathtrooper/eyepacs-airogs-light

El conjunto contiene imágenes de fondo de ojo organizadas en clases de glaucoma referible (RG) y no referible (NRG), con particiones de entrenamiento, validación y prueba descritas en la ficha del conjunto de datos.

Consulta las condiciones de uso y licencia indicadas por el autor en Kaggle antes de redistribuir imágenes o el conjunto de datos. **Este repositorio no incluye las imágenes del dataset.**

## Modelo

La aplicación utiliza el modelo entrenado `best_convnext_tiny.keras`.

- Arquitectura: ConvNeXtTiny.
- Tamaño de entrada: 256 × 256 píxeles.
- Umbral de clasificación configurado: 0.5.
- Salida: probabilidad de la clase RG.

El archivo del modelo no se incluye en Git debido a su posible tamaño. Para ejecutar la aplicación, descarga o copia el modelo entrenado y ubícalo en `models/best_convnext_tiny.keras`.

## Instalación y ejecución local (Windows / Git Bash)

Se recomienda utilizar Python 3.10 o 3.11 en un entorno virtual.

```bash
git clone URL_DE_TU_REPOSITORIO
cd RetinaAI-2.0

python -m venv .venv
source .venv/Scripts/activate

python -m pip install --upgrade pip
pip install -r requirements.txt

streamlit run app.py
```

En Windows PowerShell, activa el entorno con:

```powershell
.venv\Scripts\Activate.ps1
```

Si el modelo está en otra ubicación, configura la variable `RETINAAI_MODEL_PATH` con la ruta completa al archivo `.keras`.

## Notebook

El notebook incluido documenta el flujo experimental del proyecto: comprensión y preparación de datos, análisis de imágenes, entrenamiento de arquitecturas, evaluación y comparación de modelos, además del despliegue de la aplicación.

Abre `notebooks/Despliegue_Proyecto_Glaucoma_DM.ipynb` en Google Colab para revisar o reproducir el trabajo. La ejecución requiere configurar las rutas de acceso al dataset y al almacenamiento del modelo.

## Tecnologías

- Python
- TensorFlow / Keras
- ConvNeXtTiny
- Streamlit
- OpenCV
- NumPy
- Pillow
- scikit-image
- Google Colab

## Referencias

1. Kiefer, R., et al. (2023). *A Catalog of Public Glaucoma Datasets for Machine Learning Applications: A detailed description and analysis of public glaucoma datasets available to machine learning engineers tackling glaucoma-related problems using retinal fundus images and OCT images.* Proceedings of the 2023 7th International Conference on Information System and Data Mining.

2. Kiefer, R., Abid, M., Ardali, M. R., Steen, J., & Amjadian, E. (2023). *Automated Fundus Image Standardization Using a Dynamic Global Foreground Threshold Algorithm.* 2023 8th International Conference on Image, Vision and Computing (ICIVC), 460–465. https://doi.org/10.1109/ICIVC58118.2023.10270429

3. Kiefer, R., Steen, J., Abid, M., Ardali, M. R., & Amjadian, E. (2022). *A Survey of Glaucoma Detection Algorithms using Fundus and OCT Images.* 2022 IEEE 13th Annual Information Technology, Electronics and Mobile Communication Conference (IEMCON), 191–196. https://doi.org/10.1109/IEMCON56893.2022.9946629

## Alcance y limitaciones

La localización de ROI implementada es un procedimiento heurístico de procesamiento de imagen y no debe interpretarse como una segmentación clínica validada del disco óptico. El rendimiento observado durante la experimentación depende del conjunto de datos, su partición y el procedimiento de evaluación. Los resultados no garantizan el desempeño en imágenes externas o en un entorno clínico.
