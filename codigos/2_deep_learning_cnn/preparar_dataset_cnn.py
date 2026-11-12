import os
import re
import shutil
from pathlib import Path
from sklearn.model_selection import train_test_split

# Rutas del proyecto
BASE_DIR = Path(__file__).resolve().parents[2]
ORIGEN = os.path.join(BASE_DIR, 'datos', 'dataset_lechugas')
DESTINO = os.path.join(BASE_DIR, 'datos', 'dataset_clasificacion')

# Definimos las clases según el estado fisiológico/tratamiento de riego:
categorias = {
    '100': 'Optima',
    '75': 'Estres_Leve',
    '50': 'No_Optima'
}

for split in ['train', 'val']:
    for cat in categorias.values():
        os.makedirs(os.path.join(DESTINO, split, cat), exist_ok=True)

todas_las_imagenes = []
regex_riego = re.compile(r'_(50|75|100)_', re.IGNORECASE)

for root, dirs, files in os.walk(ORIGEN):
    for file in files:
        if file.lower().endswith(('.jpg', '.jpeg', '.png')):
            ruta_completa = os.path.join(root, file)
            
            m = regex_riego.search(file)
            clase_asignada = None
            if m:
                clase_asignada = categorias[m.group(1)]
            else:
                for clave, nombre_clase in categorias.items():
                    if f'_{clave}_' in file or f'_{clave}dds' in file or f'_{clave}.' in file:
                        clase_asignada = nombre_clase
                        break
            
            if clase_asignada:
                todas_las_imagenes.append((ruta_completa, clase_asignada))

print("=" * 60)
print(f"Total de imágenes identificadas para clasificación: {len(todas_las_imagenes)}")

conteo_clases = {}
for _, cls in todas_las_imagenes:
    conteo_clases[cls] = conteo_clases.get(cls, 0) + 1

for cat, count in sorted(conteo_clases.items()):
    print(f"  * Categoría '{cat}': {count} imágenes")
print("=" * 60)

rutas = [item[0] for item in todas_las_imagenes]
etiquetas = [item[1] for item in todas_las_imagenes]

train_rutas, val_rutas, train_etiquetas, val_etiquetas = train_test_split(
    rutas, etiquetas, test_size=0.2, random_state=42, stratify=etiquetas
)

train_imgs = list(zip(train_rutas, train_etiquetas))
val_imgs = list(zip(val_rutas, val_etiquetas))

print(f"\nMuestras de entrenamiento: {len(train_imgs)} (80%)")
print(f"Muestras de validación:    {len(val_imgs)} (20%)")

def copiar_imagenes(lista, split):
    for ruta_origen, clase in lista:
        nombre_archivo = os.path.basename(ruta_origen)
        carpeta_padre = os.path.basename(os.path.dirname(ruta_origen)).replace(' ', '_')
        nombre_unico = f"{carpeta_padre}_{nombre_archivo}"
        ruta_destino = os.path.join(DESTINO, split, clase, nombre_unico)
        shutil.copy(ruta_origen, ruta_destino)

print("\nCopiando imágenes organizadas...")
copiar_imagenes(train_imgs, 'train')
copiar_imagenes(val_imgs, 'val')

print(f"¡Dataset estructurado con éxito en: '{DESTINO}'!")
print("=" * 60)
