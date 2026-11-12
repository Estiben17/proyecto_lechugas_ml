import os
from pathlib import Path
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import matplotlib.pyplot as plt

# Rutas del proyecto
BASE_DIR = Path(__file__).resolve().parents[2]
DATASET_DIR = os.path.join(BASE_DIR, 'datos', 'dataset_clasificacion')
model_path = os.path.join(BASE_DIR, 'modelos', 'modelo_clasificador_lechugas.keras')
clases_path = os.path.join(BASE_DIR, 'modelos', 'clases_lechugas.txt')
grafica_path = os.path.join(BASE_DIR, 'resultados', 'grafica_entrenamiento_cnn.png')

print("=" * 65)
print("  ENTRENAMIENTO CON TRANSFER LEARNING (MobileNetV2 de Google)")
print("=" * 65)

# 1. Configuración de parámetros
IMG_SIZE = (160, 160)
BATCH_SIZE = 32

# 2. Cargar imágenes de entrenamiento y validación
print("\nCargando conjunto de datos estructurado...")
train_ds = tf.keras.utils.image_dataset_from_directory(
    f'{DATASET_DIR}/train',
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True,
    seed=42
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    f'{DATASET_DIR}/val',
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

class_names = train_ds.class_names
print(f"\nClases detectadas ({len(class_names)}): {class_names}")

os.makedirs(os.path.dirname(clases_path), exist_ok=True)
with open(clases_path, 'w', encoding='utf-8') as f:
    for c in class_names:
        f.write(f"{c}\n")

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.15),
    layers.RandomZoom(0.15),
    layers.RandomContrast(0.1),
], name="data_augmentation")

print("\nDescargando y configurando MobileNetV2 preentrenado en ImageNet...")
base_model = MobileNetV2(
    input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
    include_top=False,
    weights='imagenet'
)

base_model.trainable = False

inputs = layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
x = data_augmentation(inputs)
x = layers.Lambda(preprocess_input, name="mobilenet_preproc")(x)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.BatchNormalization()(x)
x = layers.Dense(128, activation='relu')(x)
x = layers.Dropout(0.4)(x)
outputs = layers.Dense(len(class_names), activation='softmax')(x)

modelo = models.Model(inputs, outputs)

modelo.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor='val_accuracy',
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=2,
        verbose=1
    )
]

EPOCHS = 15
print(f"\nIniciando entrenamiento por {EPOCHS} épocas con Transfer Learning...")
historia = modelo.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

print("\nIniciando Fase 2: Ajuste Fino (Fine-Tuning)...")
base_model.trainable = True

for layer in base_model.layers[:-30]:
    layer.trainable = False

modelo.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

FINE_TUNE_EPOCHS = 10
historia_fine = modelo.fit(
    train_ds,
    validation_data=val_ds,
    epochs=FINE_TUNE_EPOCHS,
    callbacks=callbacks
)

# Guardar el modelo final en modelos/
os.makedirs(os.path.dirname(model_path), exist_ok=True)
modelo.save(model_path)
print(f"\n¡Modelo con Transfer Learning guardado exitosamente en: '{model_path}'!")

# Guardar gráfica en resultados/
acc = historia.history['accuracy'] + historia_fine.history['accuracy']
val_acc = historia.history['val_accuracy'] + historia_fine.history['val_accuracy']
loss = historia.history['loss'] + historia_fine.history['loss']
val_loss = historia.history['val_loss'] + historia_fine.history['val_loss']

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(acc, label='Entrenamiento')
plt.plot(val_acc, label='Validación')
plt.axvline(x=len(historia.history['accuracy']) - 1, color='gray', linestyle='--', label='Inicio Fine-Tuning')
plt.title(f'Precisión (Accuracy) - Final Val: {val_acc[-1]*100:.1f}%', fontsize=12, fontweight='bold')
plt.xlabel('Época')
plt.ylabel('Exactitud')
plt.legend(loc='lower right')
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(loss, label='Pérdida Entrenamiento')
plt.plot(val_loss, label='Pérdida Validación')
plt.axvline(x=len(historia.history['loss']) - 1, color='gray', linestyle='--', label='Inicio Fine-Tuning')
plt.title('Pérdida (Loss)', fontsize=12, fontweight='bold')
plt.xlabel('Época')
plt.ylabel('Pérdida')
plt.legend(loc='upper right')
plt.grid(True, alpha=0.3)

plt.tight_layout()
os.makedirs(os.path.dirname(grafica_path), exist_ok=True)
plt.savefig(grafica_path, dpi=300)
print(f"¡Curvas de aprendizaje guardadas en: '{grafica_path}'!")
plt.close()
