import os
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# Rutas del proyecto
BASE_DIR = Path(__file__).resolve().parents[2]
tabla_path = os.path.join(BASE_DIR, 'datos', 'tabla_maestra_ml.csv')

# 1. Cargar la tabla maestra consolidada
df = pd.read_csv(tabla_path)

# 2. Variables de entrada (Features): visión artificial, tiempo y nivel de riego
features = [
    'dds',                  # Días después de siembra/trasplante (edad del cultivo)
    'Riego',                # Nivel de irrigación aplicado (50%, 75%, 100%)
    'Area_Foliar_Pixeles',  # Área foliar proyectada extraída por segmentación ExG
    'Verde_Promedio',       # Tonalidad media del canal verde en la canopia
    'Rojo_Promedio',        # Tonalidad media del canal rojo en la canopia
    'ExG_Promedio'          # Índice espectral Excess Green promedio de las hojas
]
target = 'CWSI'

df = df.dropna(subset=features + [target])

X = df[features]
y = df[target]

# 3. División de datos (80% entrenamiento, 20% prueba)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Entrenar el modelo Random Forest
modelo = RandomForestRegressor(n_estimators=150, max_depth=10, random_state=42)
modelo.fit(X_train, y_train)

# 5. Evaluación en conjunto de prueba
y_pred = modelo.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("=" * 60)
print("  MODELO DE MACHINE LEARNING BASADO EN VISIÓN POR COMPUTADOR")
print("=" * 60)
print(f"Total de muestras analizadas: {len(df)}")
print(f"Muestras de entrenamiento: {len(X_train)} | Muestras de prueba: {len(X_test)}")
print("-" * 60)
print(f"Coeficiente de Determinación (R²): {r2:.4f}")
print(f"Error Absoluto Medio (MAE):        {mae:.4f}")
print(f"Raíz del Error Cuadrático (RMSE):  {rmse:.4f}")
print(f"Error Cuadrático Medio (MSE):      {mse:.4f}")
print("-" * 60)

# 6. Validación cruzada de 5 pliegues
kf = KFold(n_splits=5, shuffle=True, random_state=42)
scores_cv = cross_val_score(modelo, X, y, cv=kf, scoring='r2')
print(f"Validación Cruzada 5-Fold R² Promedio: {scores_cv.mean():.4f} (± {scores_cv.std():.4f})")
print("=" * 60)

# 7. Importancia de las variables
print("\n--- Importancia de cada variable en la predicción del CWSI ---")
importancias = modelo.feature_importances_
df_imp = pd.DataFrame({
    'Variable': features,
    'Importancia_%': importancias * 100
}).sort_values('Importancia_%', ascending=False)

for _, row in df_imp.iterrows():
    print(f"  {row['Variable']:22s}: {row['Importancia_%']:6.2f}%")
print("=" * 60)
