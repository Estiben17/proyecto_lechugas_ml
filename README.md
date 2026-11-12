# Proyecto Lechugas ML: Monitoreo y Diagnóstico de Estrés Hídrico

Proyecto de Inteligencia Artificial y Visión por Computador para la evaluación del estrés hídrico en cultivos de lechuga (*Lactuca sativa L.*). El proyecto implementa dos metodologías complementarias:

1. **Método 1 (Machine Learning Clásico):** Predicción cuantitativa del índice físico **CWSI** (*Crop Water Stress Index*, rango 0 a 1) usando OpenCV y Random Forest.
2. **Método 2 (Deep Learning):** Clasificación cualitativa directa del estado del cultivo (**Óptima**, **Estrés Leve**, **No Óptima**) mediante Redes Neuronales Convolucionales (CNN) con Transfer Learning (**MobileNetV2**).

---

## 📁 Estructura del Proyecto

```
proyecto_lechugas_ml/
│
├── datos/                                      <- Todos los datos crudos y procesados
│   ├── dataset_lechugas/                       <- 1.165 fotos originales del experimento
│   ├── dataset_clasificacion/                  <- Fotos organizadas en train (80%) y val (20%)
│   ├── CWSI_2_Fotos.xlsx                       <- Mediciones de campo y temperaturas
│   ├── metricas_imagenes_extraidas.csv         <- Características foliares extraídas (ExG, área)
│   └── tabla_maestra_ml.csv                    <- Dataset maestro combinado (216 registros reales)
│
├── modelos/                                    <- Modelos entrenados y vocabularios
│   ├── modelo_clasificador_lechugas.keras      <- Red Neuronal entrenada (MobileNetV2)
│   └── clases_lechugas.txt                     <- Etiquetas de las clases
│
├── resultados/                                 <- Gráficas y paneles de evaluación exportados
│   ├── resultados_modelo_lechugas.png          <- Gráficas de Random Forest (R² = 0.65)
│   └── grafica_entrenamiento_cnn.png           <- Curvas de aprendizaje de la CNN
│
└── codigos/
    ├── 1_machine_learning_cwsi/                <- MÉTODO 1: Regresión de Estrés Hídrico (CWSI)
    │   ├── procesar_imagenes.py                <- 1. Segmentación ExG y extracción fenotípica
    │   ├── fusionar_datos.py                   <- 2. Cruce exacto con mediciones del Excel
    │   ├── modelo_solo_imagenes.py             <- 3. Entrenamiento Random Forest no invasivo
    │   ├── generar_graficas.py                 <- 4. Generación de gráficos de dispersión
    │   └── modelo_ml.py                        <- 5. Comparativa sensor térmico vs. visión
    │
    └── 2_deep_learning_cnn/                    <- MÉTODO 2: Clasificación con Red Neuronal
        ├── preparar_dataset_cnn.py             <- 1. Organización estratificada de imágenes
        ├── entrenar_cnn.py                     <- 2. Entrenamiento CNN con Transfer Learning
        └── predecir_lechuga.py                 <- 3. Diagnóstico de cualquier fotografía
```

---

## 🚀 Guía de Ejecución

### 🔵 Método 1: Machine Learning (Regresión Numérica CWSI)

Ejecuta los scripts en este orden desde la raíz del proyecto:

```bash
# 1. Extraer características visuales (área foliar, índices espectrales)
python codigos/1_machine_learning_cwsi/procesar_imagenes.py

# 2. Fusionar con las mediciones agrometeorológicas del Excel
python codigos/1_machine_learning_cwsi/fusionar_datos.py

# 3. Entrenar y evaluar el modelo Random Forest
python codigos/1_machine_learning_cwsi/modelo_solo_imagenes.py

# 4. Generar y guardar las gráficas de resultados
python codigos/1_machine_learning_cwsi/generar_graficas.py
```

---

### 🟢 Método 2: Deep Learning (Clasificación de Salud / Estrés)

#### 🖥️ Interfaz Gráfica de Usuario (¡La forma más fácil!):
Puedes abrir la aplicación interactiva para cargar fotos o capturar con cámara:
```bash
python iniciar_interfaz.py
```
*(O también: `python codigos/2_deep_learning_cnn/interfaz_diagnostico.py`)*

#### Desde la línea de comandos:
```bash
python codigos/2_deep_learning_cnn/predecir_lechuga.py "ruta/a/tu/foto.jpg"
```

#### Para re-entrenar la Red Neuronal desde cero:
```bash
# 1. Reorganizar el banco de fotos en train/val
python codigos/2_deep_learning_cnn/preparar_dataset_cnn.py

# 2. Entrenar la red MobileNetV2
python codigos/2_deep_learning_cnn/entrenar_cnn.py
```

