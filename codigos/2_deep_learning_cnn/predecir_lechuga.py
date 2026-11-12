import sys
import os
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Rutas del proyecto
BASE_DIR = Path(__file__).resolve().parents[2]
clases_path = os.path.join(BASE_DIR, 'modelos', 'clases_lechugas.txt')
modelo_path = os.path.join(BASE_DIR, 'modelos', 'modelo_clasificador_lechugas.keras')

# 1. Cargar las clases
if os.path.exists(clases_path):
    with open(clases_path, 'r', encoding='utf-8') as f:
        class_names = [line.strip() for line in f if line.strip()]
else:
    class_names = ['Estres_Leve', 'No_Optima', 'Optima']

# 2. Cargar el modelo entrenado
if not os.path.exists(modelo_path):
    print(f"Error: No se encontró el modelo entrenado en '{modelo_path}'.")
    sys.exit(1)

custom_objs = {'preprocess_input': preprocess_input}
try:
    modelo = tf.keras.models.load_model(modelo_path, custom_objects=custom_objs, safe_mode=False)
except Exception:
    modelo = tf.keras.models.load_model(modelo_path, safe_mode=False)

try:
    in_shape = modelo.input_shape
    target_size = (in_shape[1], in_shape[2])
except Exception:
    target_size = (160, 160)

# 3. Determinar la ruta de la imagen a clasificar
if len(sys.argv) > 1:
    ruta_imagen = sys.argv[1]
else:
    val_dir = os.path.join(BASE_DIR, 'datos', 'dataset_clasificacion', 'val')
    muestra = None
    if os.path.exists(val_dir):
        for root, dirs, files in os.walk(val_dir):
            for file in files:
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    muestra = os.path.join(root, file)
                    break
            if muestra:
                break
    ruta_imagen = muestra

if not ruta_imagen or not os.path.exists(ruta_imagen):
    print("Por favor especifica una ruta de imagen válida:")
    print("  python codigos/2_deep_learning_cnn/predecir_lechuga.py <ruta_de_la_imagen>")
    sys.exit(1)

print(f"\nAnalizando imagen: {ruta_imagen}")

# ===============================================================
# 🛡️ FILTRO 1: BOTÁNICO Y RECHAZO DE LOGOS / GRÁFICOS PLANOS
# ===============================================================
img_pil = Image.open(ruta_imagen).convert('RGB')
arr_raw = np.array(img_pil)
r = arr_raw[:, :, 0].astype(float)
g = arr_raw[:, :, 1].astype(float)
b = arr_raw[:, :, 2].astype(float)

hsv = cv2.cvtColor(arr_raw.astype(np.uint8), cv2.COLOR_RGB2HSV)
h = hsv[:, :, 0]
s = hsv[:, :, 1]
v = hsv[:, :, 2]

mask_verde = (g > r * 1.03) & (g > b * 1.08) & (2 * g - r - b > 15) & (h >= 30) & (h <= 88) & (s >= 25) & (v >= 30)
pct_vegetal = (np.sum(mask_verde) / (arr_raw.shape[0] * arr_raw.shape[1])) * 100.0

if pct_vegetal < 3.0:
    print("=" * 65)
    print("  🚫 RESULTADO: IMAGEN RECHAZADA (NO SE DETECTÓ UNA PLANTA)")
    print(f"  Cobertura foliar detectada: {pct_vegetal:.1f}% (< 3.0% requerido)")
    print("=" * 65)
    print("  Motivo: La fotografía no contiene tejido foliar vegetal.")
    print("  Por favor sube una imagen que enfoque una planta de lechuga.")
    print("=" * 65)
    sys.exit(0)

green_pixels = arr_raw[mask_verde]
quant = (green_pixels // 8) * 8
unq, counts = np.unique(quant, axis=0, return_counts=True)
counts_sorted = np.sort(counts)[::-1]
top3_ratio = float(np.sum(counts_sorted[:3]) / len(green_pixels))
top1_ratio = float(counts_sorted[0] / len(green_pixels))

if top1_ratio > 0.30 or top3_ratio > 0.48:
    print("=" * 65)
    print("  🚫 RESULTADO: IMAGEN RECHAZADA (LOGOTIPO / GRÁFICO DIGITAL)")
    print(f"  Uniformidad de color plano: {top3_ratio*100:.1f}%")
    print("=" * 65)
    print("  Motivo: Se detectó un diseño gráfico artificial (como un escudo o logo),")
    print("  en lugar de la textura orgánica de hojas vivas de lechuga.")
    print("  Por favor sube una fotografía real capturada a un cultivo.")
    print("=" * 65)
    sys.exit(0)

# ===============================================================
# 🧠 INFERENCIA DE LA RED NEURONAL
# ===============================================================
img_redim = img_pil.resize(target_size, Image.Resampling.BILINEAR)
img_array = np.array(img_redim, dtype=np.float32)
img_batch = np.expand_dims(img_array, axis=0)

predicciones = modelo.predict(img_batch, verbose=0)[0]
probs_ordenadas = np.sort(predicciones)[::-1]
p_top1 = probs_ordenadas[0] * 100
p_top2 = probs_ordenadas[1] * 100
margen = p_top1 - p_top2

indice_max = int(np.argmax(predicciones))
clase_predicha = class_names[indice_max]

# ===============================================================
# 🛡️ FILTRO 2: DETECCIÓN DE INCERTIDUMBRE / AMBIGÜEDAD
# ===============================================================
es_incierto = (p_top1 < 45.0) or (margen < 6.0 and p_top1 < 50.0)

print("=" * 65)
if es_incierto:
    print("  ❓ RESULTADO: DIAGNÓSTICO INCIERTO (NO CONCLUYENTE)")
    print(f"  Certeza baja ({p_top1:.1f}% vs {p_top2:.1f}% de la 2da opción)")
    print("=" * 65)
    print("  Motivo: El modelo encuentra ambigüedad en la imagen.")
    print("  Se recomienda una foto más cercana, centrada y con mejor luz.")
else:
    print(f"  RESULTADO DEL DIAGNÓSTICO: {clase_predicha.upper()}")
    print(f"  Nivel de Confianza:        {p_top1:.2f}%")
print("=" * 65)
print("Distribución de probabilidades por categoría:")
for clase, prob in zip(class_names, predicciones):
    barra = "█" * int(prob * 30)
    print(f"  * {clase:15s}: {prob * 100:6.2f}% {barra}")
print(f"Cobertura foliar calculada: {pct_vegetal:.1f}%")
print("=" * 65)
