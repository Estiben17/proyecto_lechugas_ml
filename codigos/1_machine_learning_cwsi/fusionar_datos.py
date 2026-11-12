import os
from pathlib import Path
import pandas as pd

# Rutas del proyecto
BASE_DIR = Path(__file__).resolve().parents[2]
excel_path = os.path.join(BASE_DIR, 'datos', 'CWSI_2_Fotos.xlsx')
metricas_path = os.path.join(BASE_DIR, 'datos', 'metricas_imagenes_extraidas.csv')
output_csv = os.path.join(BASE_DIR, 'datos', 'tabla_maestra_ml.csv')

print("Iniciando fusión de datos entre mediciones de campo y visión por computador...")

# 1. Cargar el Excel con mediciones agrometeorológicas y fisiológicas
df_excel = pd.read_excel(excel_path, sheet_name='Hoja1', usecols="A:K")
df_excel = df_excel.dropna(subset=['Fecha', 'Trat', 'Riego', 'CWSI'])

df_excel['Trat'] = df_excel['Trat'].astype(str).str.strip().str.title()
df_excel['Riego'] = df_excel['Riego'].astype(int)
df_excel['Fecha'] = df_excel['Fecha'].astype(int)

# 2. Cargar el CSV con las métricas fenotípicas extraídas de las imágenes
df_imagenes = pd.read_csv(metricas_path)

if 'Tratamiento' in df_imagenes.columns:
    df_imagenes = df_imagenes.rename(columns={'Tratamiento': 'Trat'})

if 'dds' in df_imagenes.columns:
    df_imagenes = df_imagenes.rename(columns={'dds': 'dds_imagen'})

df_imagenes['Trat'] = df_imagenes['Trat'].astype(str).str.strip().str.title()
df_imagenes = df_imagenes.dropna(subset=['Fecha', 'Riego', 'Trat'])
df_imagenes['Riego'] = df_imagenes['Riego'].astype(int)
df_imagenes['Fecha'] = df_imagenes['Fecha'].astype(int)
df_imagenes_agosto = df_imagenes[df_imagenes['Mes'] == 'agosto'].copy()

# 3. Fusionar usando 'Fecha', 'Trat' y 'Riego' como llaves exactas
df_maestro = pd.merge(df_excel, df_imagenes_agosto, on=['Fecha', 'Trat', 'Riego'], how='inner')

print("\n¡Fusión de datos completada con éxito!")
print(f"Total de registros en la tabla maestra: {len(df_maestro)}")
print(df_maestro.groupby(['Fecha', 'dds']).size().reset_index(name='Num_Fotos'))

# 4. Guardar la tabla maestra final
df_maestro.to_csv(output_csv, index=False)
print(f"\n¡Archivo guardado correctamente en: {output_csv}!")
