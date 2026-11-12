import os
import sys
import time
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# --- 1. CONFIGURACIÓN Y RUTAS ---
BASE_DIR = Path(__file__).resolve().parents[2]
MODELO_PATH = os.path.join(BASE_DIR, 'modelos', 'modelo_clasificador_lechugas.keras')
CLASES_PATH = os.path.join(BASE_DIR, 'modelos', 'clases_lechugas.txt')

# Cargar etiquetas de clases
if os.path.exists(CLASES_PATH):
    with open(CLASES_PATH, 'r', encoding='utf-8') as f:
        CLASS_NAMES = [line.strip() for line in f if line.strip()]
else:
    CLASS_NAMES = ['Estres_Leve', 'No_Optima', 'Optima']

# Mapeo de información agronómica y estilos visuales
INFO_CLASES = {
    'Optima': {
        'titulo': 'ÓPTIMA (SALUDABLE)',
        'riego': 'Nivel de Riego: 100% (Adecuado)',
        'color': '#2e7d32',       # Verde bosque
        'bg_card': '#e8f5e9',     # Verde muy claro
        'icono': '🌱',
        'recomendacion': 'El cultivo presenta un excelente estado de turgencia y verdor foliar. Mantener el régimen de riego actual sin variaciones.'
    },
    'Estres_Leve': {
        'titulo': 'ESTRÉS LEVE',
        'riego': 'Nivel de Riego: 75% (Déficit Moderado)',
        'color': '#ef6c00',       # Naranja oscuro
        'bg_card': '#fff3e0',     # Naranja claro
        'icono': '⚠️',
        'recomendacion': 'Se aprecian ligeros signos de déficit hídrico y pérdida incipiente de turgencia. Se sugiere verificar el sustrato y programar un riego preventivo.'
    },
    'No_Optima': {
        'titulo': 'NO ÓPTIMA (ESTRÉS SEVERO)',
        'riego': 'Nivel de Riego: 50% (Déficit Crítico)',
        'color': '#c62828',       # Rojo intenso
        'bg_card': '#ffebee',     # Rojo muy claro
        'icono': '🚨',
        'recomendacion': '¡Alerta de estrés hídrico severo! La planta exhibe marchitamiento significativo y contracción foliar. Aplicar riego de recuperación inmediato.'
    }
}

# --- 2. CARGA DEL MODELO ---
print("Cargando modelo de Deep Learning...")
try:
    custom_objs = {'preprocess_input': preprocess_input}
    modelo = tf.keras.models.load_model(MODELO_PATH, custom_objects=custom_objs, safe_mode=False)
except Exception:
    try:
        modelo = tf.keras.models.load_model(MODELO_PATH, safe_mode=False)
    except Exception as e:
        print(f"Error cargando el modelo: {e}")
        modelo = None

try:
    in_shape = modelo.input_shape
    TARGET_SIZE = (in_shape[1], in_shape[2])
except Exception:
    TARGET_SIZE = (160, 160)


# --- 3. FILTROS AVANZADOS DE SEGURIDAD (ANTI-LOGOS Y BOTÁNICO) ---
def validar_planta_y_textura_organica(img_pil):
    """
    FILTRO BOTÁNICO Y ANTI-GRÁFICOS:
    1. Verifica presencia de tejido verde foliar real (G > R, G > B, ExG > 15, Hue 30-88).
    2. Detecta y descarta logotipos, banderas o gráficos vectoriales planos (cuantización y uniformidad de color).
    Retorna (es_valida, codigo_resultado, mensaje_detalle).
    """
    arr = np.array(img_pil.convert('RGB'))
    r = arr[:, :, 0].astype(float)
    g = arr[:, :, 1].astype(float)
    b = arr[:, :, 2].astype(float)
    
    hsv = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2HSV)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    
    # 1. Máscara estricta de verde foliar (excluye amarillos/dorados puros con H < 30)
    mask_verde = (g > r * 1.03) & (g > b * 1.08) & (2 * g - r - b > 15) & (h >= 30) & (h <= 88) & (s >= 25) & (v >= 30)
    total_pixeles = arr.shape[0] * arr.shape[1]
    pixeles_verdes = int(np.sum(mask_verde))
    pct_cobertura = (pixeles_verdes / total_pixeles) * 100.0
    
    # Si no tiene al menos 3.0% de tejido foliar, se descarta por falta de planta
    if pct_cobertura < 3.0:
        return False, "NO_PLANTA", f"Cobertura foliar insuficiente ({pct_cobertura:.1f}% < 3.0%)"
        
    green_pixels = arr[mask_verde]
    
    # 2. Test de Naturalidad / Textura Orgánica (Rechazo de Gráficos Planos / Logos / Diseños Vectoriales):
    quant = (green_pixels // 8) * 8
    unq, counts = np.unique(quant, axis=0, return_counts=True)
    counts_sorted = np.sort(counts)[::-1]
    top3_ratio = float(np.sum(counts_sorted[:3]) / len(green_pixels))
    top1_ratio = float(counts_sorted[0] / len(green_pixels))
    
    # En un logotipo o escudo digital, los colores son planos y uniformes (top3_ratio > 48% o top1_ratio > 30%)
    # En una lechuga natural viva, la luz y las células hacen que top3_ratio sea menor al 10-15%
    if top1_ratio > 0.30 or top3_ratio > 0.48:
        return False, "GRAFICO_DIGITAL", f"Logotipo / Diseño gráfico artificial detectado (uniformidad de color plano: {top3_ratio*100:.1f}%)"
        
    return True, "OK", f"Tejido foliar natural validado ({pct_cobertura:.1f}% de cobertura vegetal)"


# --- 4. CLASE PRINCIPAL DE LA INTERFAZ ---
class AppDiagnosticoLechugas:
    def __init__(self, root):
        self.root = root
        self.root.title("🌱 Diagnóstico Inteligente de Estrés Hídrico en Lechuga")
        self.root.geometry("1000x700")
        self.root.minsize(920, 640)
        self.root.configure(bg="#f4f6f9")

        self.imagen_pil_actual = None
        self.cam_capture = None
        self.cam_ventana = None

        self.crear_estilos()
        self.crear_interfaz()

    def crear_estilos(self):
        self.style = ttk.Style()
        self.style.theme_use('clam')
        self.style.configure('.', font=('Segoe UI', 10), background='#f4f6f9')
        self.style.configure('TFrame', background='#f4f6f9')
        self.style.configure('Card.TFrame', background='#ffffff', relief='flat')

    def crear_interfaz(self):
        # 1. ENCABEZADO
        header_frame = tk.Frame(self.root, bg="#1b5e20", height=75)
        header_frame.pack(fill=tk.X, side=tk.TOP)
        header_frame.pack_propagate(False)

        lbl_titulo = tk.Label(
            header_frame,
            text="🌱 Sistema de Diagnóstico de Estrés Hídrico en Lechugas",
            font=('Segoe UI', 15, 'bold'),
            fg="white",
            bg="#1b5e20"
        )
        lbl_titulo.pack(side=tk.LEFT, padx=25, pady=8)

        lbl_sub = tk.Label(
            header_frame,
            text="Filtros: Detección Botánica + Anti-Logos + Anti-Incertidumbre\nRed Neuronal MobileNetV2 (Transfer Learning)",
            font=('Segoe UI', 9),
            fg="#c8e6c9",
            bg="#1b5e20",
            justify=tk.RIGHT
        )
        lbl_sub.pack(side=tk.RIGHT, padx=25, pady=8)

        # 2. CONTENEDOR PRINCIPAL
        main_container = tk.Frame(self.root, bg="#f4f6f9")
        main_container.pack(fill=tk.BOTH, expand=True, padx=20, pady=15)

        # --- COLUMNA IZQUIERDA: IMAGEN Y CONTROLES ---
        col_izq = tk.Frame(main_container, bg="#ffffff", bd=1, relief=tk.SOLID)
        col_izq.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))

        lbl_sec_izq = tk.Label(
            col_izq,
            text="Fotografía de la Planta",
            font=('Segoe UI', 11, 'bold'),
            bg="#ffffff",
            fg="#333333"
        )
        lbl_sec_izq.pack(anchor=tk.W, padx=15, pady=(15, 10))

        self.canvas_img = tk.Canvas(col_izq, bg="#eef2f5", bd=0, highlightthickness=1, highlightbackground="#d0d7de")
        self.canvas_img.pack(fill=tk.BOTH, expand=True, padx=15, pady=5)
        self.texto_canvas = self.canvas_img.create_text(
            220, 190,
            text="Ninguna imagen seleccionada\n\nPresiona 'Cargar Imagen' o 'Tomar Foto'",
            font=('Segoe UI', 10),
            fill="#777777",
            justify=tk.CENTER
        )

        btn_frame = tk.Frame(col_izq, bg="#ffffff")
        btn_frame.pack(fill=tk.X, padx=15, pady=15)

        btn_cargar = tk.Button(
            btn_frame,
            text="📁 Cargar Imagen",
            font=('Segoe UI', 10, 'bold'),
            bg="#2e7d32",
            fg="white",
            activebackground="#1b5e20",
            activeforeground="white",
            relief=tk.FLAT,
            padx=15,
            pady=8,
            cursor="hand2",
            command=self.cargar_imagen_archivo
        )
        btn_cargar.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))

        btn_camara = tk.Button(
            btn_frame,
            text="📷 Tomar Foto",
            font=('Segoe UI', 10, 'bold'),
            bg="#0277bd",
            fg="white",
            activebackground="#01579b",
            activeforeground="white",
            relief=tk.FLAT,
            padx=15,
            pady=8,
            cursor="hand2",
            command=self.abrir_camara
        )
        btn_camara.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(5, 0))

        # --- COLUMNA DERECHA: RESULTADOS DEL DIAGNÓSTICO ---
        col_der = tk.Frame(main_container, bg="#ffffff", bd=1, relief=tk.SOLID, width=470)
        col_der.pack(side=tk.RIGHT, fill=tk.BOTH, padx=(10, 0))
        col_der.pack_propagate(False)

        lbl_sec_der = tk.Label(
            col_der,
            text="Resultado del Diagnóstico",
            font=('Segoe UI', 11, 'bold'),
            bg="#ffffff",
            fg="#333333"
        )
        lbl_sec_der.pack(anchor=tk.W, padx=20, pady=(15, 10))

        # Tarjeta del Veredicto Dinámico
        self.card_veredicto = tk.Frame(col_der, bg="#f5f5f5", bd=0, padx=15, pady=15)
        self.card_veredicto.pack(fill=tk.X, padx=20, pady=5)

        self.lbl_icono = tk.Label(self.card_veredicto, text="⏳", font=('Segoe UI', 24), bg="#f5f5f5")
        self.lbl_icono.pack(anchor=tk.W)

        self.lbl_estado = tk.Label(
            self.card_veredicto,
            text="Esperando imagen...",
            font=('Segoe UI', 13, 'bold'),
            bg="#f5f5f5",
            fg="#555555"
        )
        self.lbl_estado.pack(anchor=tk.W, pady=(2, 2))

        self.lbl_confianza = tk.Label(
            self.card_veredicto,
            text="Certeza: --%",
            font=('Segoe UI', 10),
            bg="#f5f5f5",
            fg="#666666"
        )
        self.lbl_confianza.pack(anchor=tk.W)

        # Desglose de Probabilidades
        lbl_desglose = tk.Label(
            col_der,
            text="Probabilidades por Categoría:",
            font=('Segoe UI', 9, 'bold'),
            bg="#ffffff",
            fg="#555555"
        )
        lbl_desglose.pack(anchor=tk.W, padx=20, pady=(15, 5))

        self.barras_clases = {}
        frame_prob = tk.Frame(col_der, bg="#ffffff")
        frame_prob.pack(fill=tk.X, padx=20, pady=5)

        nombres_mostrar = {
            'Optima': 'Óptima (100% Riego)',
            'Estres_Leve': 'Estrés Leve (75% Riego)',
            'No_Optima': 'No Óptima (50% Riego)'
        }

        for c in ['Optima', 'Estres_Leve', 'No_Optima']:
            fila = tk.Frame(frame_prob, bg="#ffffff")
            fila.pack(fill=tk.X, pady=3)

            lbl_nom = tk.Label(fila, text=nombres_mostrar.get(c, c), width=22, anchor=tk.W, bg="#ffffff", font=('Segoe UI', 9))
            lbl_nom.pack(side=tk.LEFT)

            pbar = ttk.Progressbar(fila, length=140, mode='determinate')
            pbar.pack(side=tk.LEFT, padx=5)

            lbl_val = tk.Label(fila, text="0.0%", width=6, anchor=tk.E, bg="#ffffff", font=('Segoe UI', 9, 'bold'))
            lbl_val.pack(side=tk.RIGHT)

            self.barras_clases[c] = (pbar, lbl_val)

        # Caja de Recomendación Agronómica
        lbl_recom_tit = tk.Label(
            col_der,
            text="Veredicto y Recomendación:",
            font=('Segoe UI', 9, 'bold'),
            bg="#ffffff",
            fg="#555555"
        )
        lbl_recom_tit.pack(anchor=tk.W, padx=20, pady=(15, 3))

        self.lbl_recom_txt = tk.Label(
            col_der,
            text="Carga o captura una fotografía para generar el diagnóstico agronómico y recomendaciones de manejo de riego.",
            font=('Segoe UI', 9),
            bg="#f9fafb",
            fg="#444444",
            wraplength=420,
            justify=tk.LEFT,
            padx=12,
            pady=10,
            relief=tk.SOLID,
            bd=1
        )
        self.lbl_recom_txt.pack(fill=tk.X, padx=20, pady=5)

        # Pie de página
        self.lbl_footer = tk.Label(
            col_der,
            text="Filtros activos: Cobertura foliar natural + Rechazo de logos + Certeza mínima (45%)",
            font=('Segoe UI', 8),
            fg="#888888",
            bg="#ffffff"
        )
        self.lbl_footer.pack(side=tk.BOTTOM, fill=tk.X, padx=20, pady=10)

    # --- 5. LÓGICA DE DIAGNÓSTICO CON FILTROS ---
    def cargar_imagen_archivo(self):
        tipos_archivos = [("Imágenes", "*.jpg *.jpeg *.png *.bmp"), ("Todos los archivos", "*.*")]
        val_path = os.path.join(BASE_DIR, 'datos', 'dataset_clasificacion', 'val')
        init_dir = val_path if os.path.exists(val_path) else str(BASE_DIR)

        ruta = filedialog.askopenfilename(
            title="Seleccionar foto de lechuga",
            initialdir=init_dir,
            filetypes=tipos_archivos
        )
        if ruta:
            try:
                img_pil = Image.open(ruta)
                self.procesar_y_mostrar_imagen(img_pil, os.path.basename(ruta))
            except Exception as e:
                messagebox.showerror("Error", f"No se pudo abrir la imagen:\n{e}")

    def procesar_y_mostrar_imagen(self, img_pil, nombre_archivo=""):
        self.imagen_pil_actual = img_pil.copy()

        canvas_w = self.canvas_img.winfo_width()
        canvas_h = self.canvas_img.winfo_height()
        if canvas_w < 50: canvas_w = 420
        if canvas_h < 50: canvas_h = 420

        img_disp = img_pil.copy()
        img_disp.thumbnail((canvas_w - 20, canvas_h - 20), Image.Resampling.LANCZOS)
        self.tk_img = ImageTk.PhotoImage(img_disp)

        self.canvas_img.delete("all")
        self.canvas_img.create_image(canvas_w // 2, canvas_h // 2, image=self.tk_img, anchor=tk.CENTER)

        self.ejecutar_diagnostico(img_pil, nombre_archivo)

    def ejecutar_diagnostico(self, img_pil, nombre_archivo=""):
        if modelo is None:
            messagebox.showerror("Error", "El modelo de Deep Learning no está disponible.")
            return

        t0 = time.time()

        # ===============================================================
        # 🛡️ FILTRO 1: BOTÁNICO Y RECHAZO DE LOGOS / GRÁFICOS PLANOS
        # ===============================================================
        es_valida, codigo_error, detalle_msg = validar_planta_y_textura_organica(img_pil)

        if not es_valida:
            self.card_veredicto.configure(bg='#ffebee')
            self.lbl_icono.configure(text='🚫', bg='#ffebee')

            if codigo_error == "GRAFICO_DIGITAL":
                self.lbl_estado.configure(text='LOGOTIPO / GRÁFICO DIGITAL', fg='#c62828', bg='#ffebee')
                self.lbl_confianza.configure(
                    text="Filtro anti-logos activado: La imagen es un diseño gráfico vectorial.",
                    fg='#b71c1c',
                    bg='#ffebee'
                )
                self.lbl_recom_txt.configure(
                    text=f"⚠️ {detalle_msg}\n\n"
                         "La imagen ingresada contiene colores planos de diseño digital o institucional (como un escudo o logo), "
                         "en lugar de la textura orgánica de hojas vivas de lechuga. "
                         "Por favor, sube una fotografía real capturada a una planta.",
                    bg='#fff8e1',
                    fg='#bf360c'
                )
            else:
                self.lbl_estado.configure(text='NO SE DETECTÓ UNA PLANTA', fg='#c62828', bg='#ffebee')
                self.lbl_confianza.configure(
                    text=f"{detalle_msg}",
                    fg='#b71c1c',
                    bg='#ffebee'
                )
                self.lbl_recom_txt.configure(
                    text="⚠️ Imagen rechazada por el filtro botánico:\n\n"
                         "La fotografía no contiene tejido vegetal o cobertura foliar verde suficiente. "
                         "El sistema solo analiza cultivos de lechuga. Por favor sube una fotografía enfocando las hojas de la planta.",
                    bg='#fff8e1',
                    fg='#bf360c'
                )

            # Reiniciar barras de probabilidad a cero
            for c in ['Optima', 'Estres_Leve', 'No_Optima']:
                pbar, lbl = self.barras_clases[c]
                pbar['value'] = 0
                lbl.configure(text="0.0%")

            self.lbl_footer.configure(text=f"Archivo: {nombre_archivo} | Imagen rechazada: {detalle_msg}")
            return

        # ===============================================================
        # 🧠 INFERENCIA DE LA RED NEURONAL (MobileNetV2)
        # ===============================================================
        img_redim = img_pil.resize(TARGET_SIZE, Image.Resampling.BILINEAR)
        arr = np.array(img_redim, dtype=np.float32)

        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        elif arr.shape[-1] == 4:
            arr = arr[:, :, :3]

        batch = np.expand_dims(arr, axis=0)
        pred = modelo.predict(batch, verbose=0)[0]
        t_inferencia = (time.time() - t0) * 1000

        # Ordenar probabilidades para evaluar certidumbre
        probs_ordenadas = np.sort(pred)[::-1]
        p_top1 = float(probs_ordenadas[0] * 100)
        p_top2 = float(probs_ordenadas[1] * 100)
        margen = p_top1 - p_top2

        idx_max = int(np.argmax(pred))
        clase_ganadora = CLASS_NAMES[idx_max]

        # ===============================================================
        # 🛡️ FILTRO 2: DETECCIÓN DE INCERTIDUMBRE / AMBIGÜEDAD
        # ===============================================================
        es_incierto = (p_top1 < 45.0) or (margen < 6.0 and p_top1 < 50.0)

        # Actualizar Barras de Probabilidad
        for c in ['Optima', 'Estres_Leve', 'No_Optima']:
            if c in CLASS_NAMES:
                idx_c = CLASS_NAMES.index(c)
                p_val = float(pred[idx_c] * 100)
            else:
                p_val = 0.0
            pbar, lbl = self.barras_clases[c]
            pbar['value'] = p_val
            lbl.configure(text=f"{p_val:4.1f}%")

        if es_incierto:
            self.card_veredicto.configure(bg='#eceff1')
            self.lbl_icono.configure(text='❓', bg='#eceff1')
            self.lbl_estado.configure(text='DIAGNÓSTICO INCIERTO', fg='#455a64', bg='#eceff1')
            self.lbl_confianza.configure(
                text=f"Nivel de Certeza Bajo: {p_top1:.1f}% (Margen ambiguo: {margen:.1f}%)\nIncertidumbre Alta",
                fg='#37474f',
                bg='#eceff1'
            )
            self.lbl_recom_txt.configure(
                text="❓ Diagnóstico no concluyente:\n\n"
                     "La imagen presenta alta ambigüedad y el modelo no reconoce un patrón claro de lechuga. "
                     "Posibles causas: sombras duras, reflejos excesivos o distancia inadecuada. "
                     "Se recomienda capturar una nueva foto con iluminación homogénea y centrada en la canopia.",
                bg='#f5f5f5',
                fg='#37474f'
            )
            self.lbl_footer.configure(text=f"Archivo: {nombre_archivo} | Inferencia: {t_inferencia:.1f} ms | Alerta: Incertidumbre")
            return

        # ===============================================================
        # ✅ CASO EXITOSO: DIAGNÓSTICO VÁLIDO CON ALTA CERTEZA
        # ===============================================================
        info = INFO_CLASES.get(clase_ganadora, {
            'titulo': clase_ganadora.upper(),
            'color': '#333333',
            'bg_card': '#f5f5f5',
            'icono': '🌿',
            'recomendacion': 'Sin información disponible para esta clase.'
        })

        self.card_veredicto.configure(bg=info['bg_card'])
        self.lbl_icono.configure(text=info['icono'], bg=info['bg_card'])
        self.lbl_estado.configure(text=info['titulo'], fg=info['color'], bg=info['bg_card'])
        self.lbl_confianza.configure(
            text=f"Nivel de Confianza: {p_top1:.1f}%\n{info['riego']}",
            fg=info['color'],
            bg=info['bg_card']
        )
        self.lbl_recom_txt.configure(
            text=f"Recomendación Agronómica:\n{info['recomendacion']}",
            bg='#f9fafb',
            fg='#333333'
        )
        self.lbl_footer.configure(text=f"Archivo: {nombre_archivo} | {detalle_msg} | Inferencia: {t_inferencia:.1f} ms | Estado: OK")

    # --- 6. CAPTURA CON CÁMARA WEB ---
    def abrir_camara(self):
        self.cam_capture = cv2.VideoCapture(0)
        if not self.cam_capture.isOpened():
            self.cam_capture = cv2.VideoCapture(1)

        if not self.cam_capture.isOpened():
            messagebox.showwarning(
                "Cámara no disponible",
                "No se detectó ninguna cámara web activa en el equipo.\n\nPuedes utilizar el botón 'Cargar Imagen' para analizar cualquier foto guardada."
            )
            return

        self.cam_ventana = tk.Toplevel(self.root)
        self.cam_ventana.title("📷 Captura en Vivo de Lechuga")
        self.cam_ventana.geometry("660x540")
        self.cam_ventana.resizable(False, False)
        self.cam_ventana.configure(bg="#212121")

        lbl_instruccion = tk.Label(
            self.cam_ventana,
            text="Enfoca la lechuga dentro del cuadro y presiona 'Capturar y Diagnosticar'",
            font=('Segoe UI', 10, 'bold'),
            fg="white",
            bg="#212121"
        )
        lbl_instruccion.pack(pady=10)

        self.canvas_cam = tk.Canvas(self.cam_ventana, width=640, height=420, bg="black", bd=0)
        self.canvas_cam.pack(padx=10, pady=5)

        btn_bar = tk.Frame(self.cam_ventana, bg="#212121")
        btn_bar.pack(fill=tk.X, pady=10)

        btn_capturar = tk.Button(
            btn_bar,
            text="📸 Capturar y Diagnosticar",
            font=('Segoe UI', 11, 'bold'),
            bg="#2e7d32",
            fg="white",
            relief=tk.FLAT,
            padx=20,
            pady=8,
            cursor="hand2",
            command=self.capturar_foto_camara
        )
        btn_capturar.pack(side=tk.LEFT, expand=True, padx=15)

        btn_cerrar = tk.Button(
            btn_bar,
            text="Cancelar",
            font=('Segoe UI', 10),
            bg="#616161",
            fg="white",
            relief=tk.FLAT,
            padx=15,
            pady=8,
            cursor="hand2",
            command=self.cerrar_camara
        )
        btn_cerrar.pack(side=tk.RIGHT, expand=True, padx=15)

        self.cam_ventana.protocol("WM_DELETE_WINDOW", self.cerrar_camara)
        self.actualizar_frame_camara()

    def actualizar_frame_camara(self):
        if self.cam_capture and self.cam_capture.isOpened():
            ret, frame = self.cam_capture.read()
            if ret:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img_pil = Image.fromarray(frame_rgb)
                img_pil = img_pil.resize((640, 420), Image.Resampling.BILINEAR)
                self.tk_cam_img = ImageTk.PhotoImage(img_pil)
                self.canvas_cam.create_image(0, 0, image=self.tk_cam_img, anchor=tk.NW)

            self.cam_loop = self.cam_ventana.after(30, self.actualizar_frame_camara)

    def capturar_foto_camara(self):
        if self.cam_capture and self.cam_capture.isOpened():
            ret, frame = self.cam_capture.read()
            if ret:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img_pil = Image.fromarray(frame_rgb)
                self.cerrar_camara()
                self.procesar_y_mostrar_imagen(img_pil, "Captura_Webcam.jpg")

    def cerrar_camara(self):
        if self.cam_capture:
            self.cam_capture.release()
            self.cam_capture = None
        if self.cam_ventana:
            self.cam_ventana.destroy()
            self.cam_ventana = None


# --- 7. PUNTO DE ENTRADA ---
if __name__ == "__main__":
    root = tk.Tk()
    app = AppDiagnosticoLechugas(root)
    root.mainloop()
