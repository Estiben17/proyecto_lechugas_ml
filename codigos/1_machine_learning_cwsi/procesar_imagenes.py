import os
import re
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

# Rutas del proyecto
BASE_DIR = Path(__file__).resolve().parents[2]
dataset_path = os.path.join(BASE_DIR, 'datos', 'dataset_lechugas')
output_csv = os.path.join(BASE_DIR, 'datos', 'metricas_imagenes_extraidas.csv')

resultados_imagenes = []
regex_archivo = re.compile(r'([A-Za-z]+)_(\d+)_(\d+)_?dds', re.IGNORECASE)

print("Iniciando procesamiento de imágenes...")

for tratamiento in os.listdir(dataset_path):
    trat_path = os.path.join(dataset_path, tratamiento)
    if not os.path.isdir(trat_path):
        continue
        
    for subfolder in os.listdir(trat_path):
        subfolder_path = os.path.join(trat_path, subfolder)
        if not os.path.isdir(subfolder_path):
            continue
            
        m_fecha = re.search(r'(\d+)\s+(?:de\s+)?([a-zA-Z]+)', subfolder)
        fecha_dia = int(m_fecha.group(1)) if m_fecha else None
        mes = m_fecha.group(2).lower() if m_fecha else None
            
        for archivo_imagen in os.listdir(subfolder_path):
            if not archivo_imagen.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue
                
            img_path = os.path.join(subfolder_path, archivo_imagen)
            img = cv2.imread(img_path)
            if img is None:
                continue
                
            m_file = regex_archivo.search(archivo_imagen)
            if m_file:
                trat_raw, riego_raw, dds_raw = m_file.groups()
                riego_valor = int(riego_raw)
                dds_valor = int(dds_raw)
                trat_nombre = trat_raw.strip().title()
            else:
                trat_nombre = tratamiento.strip().title()
                dds_valor = None
                riego_valor = None
                
            if trat_nombre.lower().startswith('test'):
                trat_nombre = 'Testigo'
            elif trat_nombre.lower().startswith('protri'):
                trat_nombre = 'Protri'
            elif trat_nombre.lower().startswith('bpg'):
                trat_nombre = 'Bpg'
                
            b, g, r = cv2.split(img.astype(float))
            exg = 2 * g - r - b
            umbral = 20
            mascara = (exg > umbral).astype(np.uint8) * 255
            area_foliar_pixeles = int(np.sum(mascara == 255))
            
            if area_foliar_pixeles > 0:
                verde_promedio = float(np.mean(g[mascara == 255]))
                rojo_promedio = float(np.mean(r[mascara == 255]))
                azul_promedio = float(np.mean(b[mascara == 255]))
                exg_promedio = float(np.mean(exg[mascara == 255]))
            else:
                verde_promedio = 0.0
                rojo_promedio = 0.0
                azul_promedio = 0.0
                exg_promedio = 0.0
            
            resultados_imagenes.append({
                'Tratamiento': trat_nombre,
                'Riego': riego_valor,
                'dds': dds_valor,
                'Fecha': fecha_dia,
                'Mes': mes,
                'Carpeta': subfolder,
                'Archivo_Imagen': archivo_imagen,
                'Area_Foliar_Pixeles': area_foliar_pixeles,
                'Verde_Promedio': verde_promedio,
                'Rojo_Promedio': rojo_promedio,
                'Azul_Promedio': azul_promedio,
                'ExG_Promedio': exg_promedio
            })

df_imagenes = pd.DataFrame(resultados_imagenes)

print("\n¡Procesamiento de imágenes finalizado con éxito!")
print(f"Total de imágenes procesadas: {len(df_imagenes)}")

df_imagenes.to_csv(output_csv, index=False)
print(f"¡Archivo '{output_csv}' guardado con éxito!\n")
