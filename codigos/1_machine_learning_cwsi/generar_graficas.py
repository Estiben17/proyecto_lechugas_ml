import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

# Rutas del proyecto
BASE_DIR = Path(__file__).resolve().parents[2]
tabla_path = os.path.join(BASE_DIR, 'datos', 'tabla_maestra_ml.csv')
output_png = os.path.join(BASE_DIR, 'resultados', 'resultados_modelo_lechugas.png')

# 1. Cargar la tabla maestra
df = pd.read_csv(tabla_path)
features = ['dds', 'Riego', 'Area_Foliar_Pixeles', 'Verde_Promedio', 'Rojo_Promedio', 'ExG_Promedio']
nombres_legibles = ['Días (DDS)', 'Riego (%)', 'Área Foliar', 'Verde Promedio', 'Rojo Promedio', 'Índice ExG']
target = 'CWSI'

df = df.dropna(subset=features + [target])

X = df[features]
y = df[target]

# 2. Entrenar el modelo
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
modelo = RandomForestRegressor(n_estimators=150, random_state=42)
modelo.fit(X_train, y_train)

y_pred = modelo.predict(X_test)
r2_val = r2_score(y_test, y_pred)
rmse_val = np.sqrt(mean_squared_error(y_test, y_pred))

# 3. Configurar estilo visual
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

# --- GRÁFICA 1: Importancia de Variables ---
importancias = modelo.feature_importances_ * 100
df_imp = pd.DataFrame({'Variable': nombres_legibles, 'Importancia': importancias}).sort_values('Importancia', ascending=True)

ax1 = axes[0]
bars = ax1.barh(df_imp['Variable'], df_imp['Importancia'], color=sns.color_palette("Greens_r", len(df_imp)))
ax1.set_title('A. Importancia de Variables (Visión + Manejo)', fontsize=12, fontweight='bold', pad=10)
ax1.set_xlabel('Influencia en la Predicción (%)', fontsize=10)
ax1.set_xlim(0, max(importancias) * 1.25)

for bar in bars:
    w = bar.get_width()
    ax1.annotate(f'{w:.1f}%',
                 xy=(w, bar.get_y() + bar.get_height() / 2),
                 xytext=(5, 0), textcoords='offset points',
                 ha='left', va='center', fontsize=9, fontweight='bold')

# --- GRÁFICA 2: Valores Reales vs. Predichos (CWSI) ---
ax2 = axes[1]
scatter = ax2.scatter(y_test, y_pred, c=X_test['Riego'], cmap='YlGnBu', edgecolor='black', s=70, alpha=0.85)
min_val, max_val = min(y.min(), 0), max(y.max(), 1)
ax2.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Predicción 1:1 Perfecta')
ax2.set_xlim(-0.05, 1.05)
ax2.set_ylim(-0.05, 1.05)
ax2.set_title(f'B. Rendimiento: Real vs. Predicho (CWSI)\n$R^2 = {r2_val:.3f}$ | $RMSE = {rmse_val:.3f}$', fontsize=12, fontweight='bold', pad=10)
ax2.set_xlabel('CWSI Real (Medición de Campo)', fontsize=10)
ax2.set_ylabel('CWSI Predicho por Visión Artificial', fontsize=10)
ax2.legend(loc='upper left', frameon=True)
cbar = plt.colorbar(scatter, ax=ax2)
cbar.set_label('Nivel de Riego (%)', fontsize=9)

# --- GRÁFICA 3: Relación Área Foliar vs. CWSI por Riego ---
ax3 = axes[2]
sns.scatterplot(data=df, x='Area_Foliar_Pixeles', y='CWSI', hue='Riego', palette='Set1', s=60, alpha=0.8, ax=ax3)
ax3.set_title('C. Respuesta Fisiológica: Área Foliar vs. Estrés (CWSI)', fontsize=12, fontweight='bold', pad=10)
ax3.set_xlabel('Área Foliar (Píxeles)', fontsize=10)
ax3.set_ylabel('Índice de Estrés Hídrico (CWSI)', fontsize=10)
ax3.legend(title='Riego (%)', loc='upper right')

plt.tight_layout()
os.makedirs(os.path.dirname(output_png), exist_ok=True)
plt.savefig(output_png, dpi=300)
print(f"¡Gráficas generadas y guardadas con éxito en: '{output_png}'!")

try:
    plt.show(block=False)
    plt.pause(1)
    plt.close()
except Exception:
    plt.close()
