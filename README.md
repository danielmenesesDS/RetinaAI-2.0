# RetinaAI 2.0

**Clasificación de imágenes de fondo de ojo mediante aprendizaje profundo y ConvNeXtTiny.**

< [Probar RetinaAI 2.0](https://retinaai-20-lpvfn5akor7ra22echzakm.streamlit.app/) >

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
└── models/
    └── (modelo descargado automáticamente)
```

El modelo entrenado se aloja externamente en Google Drive para evitar incluir archivos pesados en el repositorio.

## Datos

El proyecto utiliza el conjunto **EyePACS-AIROGS Light**, disponible en Kaggle:

https://www.kaggle.com/datasets/deathtrooper/eyepacs-airogs-light

El conjunto contiene imágenes de fondo de ojo organizadas en clases de glaucoma referible (RG) y no referible (NRG), con particiones de entrenamiento, validación y prueba descritas en la ficha del conjunto de datos.

Consulta las condiciones de uso y licencia indicadas por el autor en Kaggle antes de redistribuir imágenes o el conjunto de datos.

**Este repositorio no incluye las imágenes del dataset.**

## Metodología

El desarrollo del proyecto contempla las siguientes etapas:

1. **Preparación y análisis de datos:** revisión de imágenes y exploración de sus características.
2. **Procesamiento digital:** análisis del canal verde y realce de estructuras vasculares.
3. **Segmentación vascular:** aplicación de técnicas de procesamiento para identificar estructuras y ramificaciones.
4. **Extracción de ROI:** localización heurística y extracción de una región de interés.
5. **Aprendizaje profundo:** entrenamiento y evaluación de arquitecturas de redes neuronales convolucionales mediante transferencia de aprendizaje.
