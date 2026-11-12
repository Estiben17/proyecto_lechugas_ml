"""
Lanzador directo de la interfaz gráfica de usuario (GUI).
Puedes ejecutar simplemente:
    python iniciar_interfaz.py
"""
import subprocess
import sys
import os

script_path = os.path.join('codigos', '2_deep_learning_cnn', 'interfaz_diagnostico.py')
if os.path.exists(script_path):
    subprocess.run([sys.executable, script_path])
else:
    print(f"Error: no se encontró {script_path}")

