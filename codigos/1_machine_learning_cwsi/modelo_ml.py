import os
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# Rutas del proyecto
BASE_DIR = Path(__file__).resolve().parents[2]
tabla_path = os.path.join(BASE_DIR, 'datos', 'tabla_maestra_ml.csv')

# 1. Cargar la tabla maestra
df = pd.read_csv(tabla_path)

target = 'CWSI'

# Caso A: Modelo Multimodal con sensores térmicos directos (Tc - Tw)
features_termico = ['dds', 'Tc-Tw', 'Riego', 'Area_Foliar_Pixeles', 'Verde_Promedio', 'Rojo_Promedio', 'ExG_Promedio']

# Caso B: Modelo No Invasivo Basado Exclusivamente en Visión RGB y Riego
features_vision = ['dds', 'Riego', 'Area_Foliar_Pixeles', 'Verde_Promedio', 'Rojo_Promedio', 'ExG_Promedio']

df_clean = df.dropna(subset=features_termico + [target])

X_train_t, X_test_t, y_train_t, y_test_t = train_test_split(df_clean[features_termico], df_clean[target], test_size=0.2, random_state=42)
X_train_v, X_test_v, y_train_v, y_test_v = train_test_split(df_clean[features_vision], df_clean[target], test_size=0.2, random_state=42)

mod_termico = RandomForestRegressor(n_estimators=150, random_state=42).fit(X_train_t, y_train_t)
mod_vision = RandomForestRegressor(n_estimators=150, random_state=42).fit(X_train_v, y_train_v)

pred_t = mod_termico.predict(X_test_t)
pred_v = mod_vision.predict(X_test_v)

print("=" * 65)
print("  COMPARACIÓN DE MODELOS: SENSOR TÉRMICO vs. VISIÓN POR COMPUTADOR")
print("=" * 65)
print(f"{'Métrica':<30} | {'Con Sensor Térmico (Tc-Tw)':<25} | {'Solo Visión RGB':<15}")
print("-" * 65)
print(f"{'R² (Coef. Determinación)':<30} | {r2_score(y_test_t, pred_t):<25.4f} | {r2_score(y_test_v, pred_v):<15.4f}")
print(f"{'RMSE (Error cuadrático raíz)':<30} | {np.sqrt(mean_squared_error(y_test_t, pred_t)):<25.4f} | {np.sqrt(mean_squared_error(y_test_v, pred_v)):<15.4f}")
print(f"{'MAE (Error absoluto medio)':<30} | {mean_absolute_error(y_test_t, pred_t):<25.4f} | {mean_absolute_error(y_test_v, pred_v):<15.4f}")
print("=" * 65)
