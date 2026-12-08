'use strict';

// Orden exacto de clases (debe coincidir con modelos/clases_lechugas.txt)
const CLASS_NAMES = ['Estres_Leve', 'No_Optima', 'Optima'];
const TARGET_SIZE = 160;
const MAX_FILTER_SIDE = 480;

const INFO_CLASES = {
  Optima: {
    titulo: 'ÓPTIMA (SALUDABLE)',
    riego: 'Nivel de Riego: 100% (Adecuado)',
    cardClass: 'verdict-optima',
    icono: '🌱',
    recomendacion:
      'El cultivo presenta un excelente estado de turgencia y verdor foliar. Mantener el régimen de riego actual sin variaciones.'
  },
  Estres_Leve: {
    titulo: 'ESTRÉS LEVE',
    riego: 'Nivel de Riego: 75% (Déficit Moderado)',
    cardClass: 'verdict-leve',
    icono: '⚠️',
    recomendacion:
      'Se aprecian ligeros signos de déficit hídrico y pérdida incipiente de turgencia. Se sugiere verificar el sustrato y programar un riego preventivo.'
  },
  No_Optima: {
    titulo: 'NO ÓPTIMA (ESTRÉS SEVERO)',
    riego: 'Nivel de Riego: 50% (Déficit Crítico)',
    cardClass: 'verdict-severa',
    icono: '🚨',
    recomendacion:
      '¡Alerta de estrés hídrico severo! La planta exhibe marchitamiento significativo y contracción foliar. Aplicar riego de recuperación inmediato.'
  }
};

// Elementos DOM
const badgeModel = document.getElementById('badge-model');
const badgeOffline = document.getElementById('badge-offline');
const installBanner = document.getElementById('install-banner');
const btnInstall = document.getElementById('btn-install');

const btnCargar = document.getElementById('btn-cargar');
const btnCamara = document.getElementById('btn-camara');
const inputArchivo = document.getElementById('input-archivo');
const inputCamaraMovil = document.getElementById('input-camara-movil');

const previewPlaceholder = document.getElementById('preview-placeholder');
const previewImg = document.getElementById('preview-img');

const verdictCard = document.getElementById('verdict-card');
const verdictIcon = document.getElementById('verdict-icon');
const verdictTitle = document.getElementById('verdict-title');
const verdictConfidence = document.getElementById('verdict-confidence');
const recomBox = document.getElementById('recom-box');
const footerInfo = document.getElementById('footer-info');

const canvasFiltro = document.getElementById('canvas-filtro');
const canvasInfer = document.getElementById('canvas-infer');

const cameraModal = document.getElementById('camera-modal');
const cameraVideo = document.getElementById('camera-video');
const btnCapturarVideo = document.getElementById('btn-capturar-video');
const btnCerrarModal = document.getElementById('btn-cerrar-modal');

let modelo = null;
let deferredInstallPrompt = null;
let activeStream = null;

// --- 1. REGISTRO SERVICE WORKER Y ESTADO OFFLINE ---
function actualizarEstadoRed() {
  if (navigator.onLine) {
    badgeOffline.textContent = '🟢 Offline Listo';
    badgeOffline.className = 'badge badge-offline';
  } else {
    badgeOffline.textContent = '📴 Sin Internet (Offline)';
    badgeOffline.className = 'badge badge-offline';
  }
}

if ('serviceWorker' in navigator) {
  window.addEventListener('load', async () => {
    try {
      const reg = await navigator.serviceWorker.register('./sw.js');
      if (reg.active) {
        actualizarEstadoRed();
      }
      reg.addEventListener('updatefound', () => {
        const sw = reg.installing;
        if (!sw) return;
        sw.addEventListener('statechange', () => {
          if (sw.state === 'activated') {
            actualizarEstadoRed();
          }
        });
      });
    } catch (err) {
      console.warn('No se pudo registrar el Service Worker:', err);
    }
  });
}

window.addEventListener('online', actualizarEstadoRed);
window.addEventListener('offline', actualizarEstadoRed);

window.addEventListener('beforeinstallprompt', (e) => {
  e.preventDefault();
  deferredInstallPrompt = e;
  installBanner.classList.remove('hidden');
});

btnInstall.addEventListener('click', async () => {
  if (!deferredInstallPrompt) return;
  deferredInstallPrompt.prompt();
  await deferredInstallPrompt.userChoice;
  deferredInstallPrompt = null;
  installBanner.classList.add('hidden');
});

// --- 2. CARGA DEL MODELO TENSORFLOW.JS ---
async function inicializarModelo() {
  try {
    badgeModel.textContent = '⏳ Cargando IA...';
    badgeModel.className = 'badge badge-loading';

    modelo = await tf.loadLayersModel('./modelo_tfjs/model.json');

    // Warmup para compilar shaders WebGL en primer arranque
    const warmup = tf.zeros([1, TARGET_SIZE, TARGET_SIZE, 3]);
    const out = modelo.predict(warmup);
    await out.data();
    warmup.dispose();
    out.dispose();

    badgeModel.textContent = '✅ IA Lista';
    badgeModel.className = 'badge badge-ready';
    btnCargar.disabled = false;
    btnCamara.disabled = false;
  } catch (err) {
    console.error('Error cargando el modelo TF.js:', err);
    badgeModel.textContent = '❌ Error IA';
    badgeModel.className = 'badge badge-error';
    footerInfo.textContent = 'Error cargando modelo offline. Asegúrate de abrir la app desde un servidor HTTP/HTTPS.';
  }
}

// --- 3. FILTRO BOTÁNICO Y ANTI-LOGOS (EXACTO A interfaz_diagnostico.py) ---
function rgbToOpenCvHsv(r, g, b) {
  const max = r > g ? (r > b ? r : b) : (g > b ? g : b);
  const min = r < g ? (r < b ? r : b) : (g < b ? g : b);
  const diff = max - min;

  const v = max;
  const s = max === 0 ? 0 : Math.round((diff * 255) / max);

  let hDeg = 0;
  if (diff !== 0) {
    if (max === r) {
      hDeg = 60 * ((g - b) / diff);
    } else if (max === g) {
      hDeg = 120 + 60 * ((b - r) / diff);
    } else {
      hDeg = 240 + 60 * ((r - g) / diff);
    }
    if (hDeg < 0) hDeg += 360;
  }
  let h = Math.round(hDeg / 2);
  if (h >= 180) h -= 180;

  return [h, s, v];
}

function validarPlantaYTexturaOrganica(imgElement) {
  const wOrig = imgElement.naturalWidth || imgElement.videoWidth || imgElement.width;
  const hOrig = imgElement.naturalHeight || imgElement.videoHeight || imgElement.height;
  const scale = Math.min(1, MAX_FILTER_SIDE / Math.max(wOrig, hOrig));
  const w = Math.max(1, Math.round(wOrig * scale));
  const h = Math.max(1, Math.round(hOrig * scale));

  canvasFiltro.width = w;
  canvasFiltro.height = h;
  const ctx = canvasFiltro.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(imgElement, 0, 0, w, h);

  const data = ctx.getImageData(0, 0, w, h).data;
  const totalPixeles = w * h;

  // Tabla de conteo para cuantización de 8 niveles por canal (32^3 = 32768 bins)
  const quantCounts = new Int32Array(32768);
  let pixelesVerdes = 0;

  for (let i = 0; i < data.length; i += 4) {
    const r = data[i];
    const g = data[i + 1];
    const b = data[i + 2];

    const exg = 2 * g - r - b;
    if (g > r * 1.03 && g > b * 1.08 && exg > 15) {
      const [hue, sat, val] = rgbToOpenCvHsv(r, g, b);
      if (hue >= 30 && hue <= 88 && sat >= 25 && val >= 30) {
        pixelesVerdes++;
        const binKey = ((r >> 3) << 10) | ((g >> 3) << 5) | (b >> 3);
        quantCounts[binKey]++;
      }
    }
  }

  const pctCobertura = (pixelesVerdes / totalPixeles) * 100.0;
  if (pctCobertura < 3.0) {
    return {
      valida: false,
      codigo: 'NO_PLANTA',
      detalle: `Cobertura foliar insuficiente (${pctCobertura.toFixed(1)}% < 3.0%)`
    };
  }

  // Obtener los 3 conteos más altos para detectar colores planos de logotipos
  let top1 = 0;
  let top2 = 0;
  let top3 = 0;
  for (let k = 0; k < quantCounts.length; k++) {
    const c = quantCounts[k];
    if (c === 0) continue;
    if (c >= top1) {
      top3 = top2;
      top2 = top1;
      top1 = c;
    } else if (c >= top2) {
      top3 = top2;
      top2 = c;
    } else if (c > top3) {
      top3 = c;
    }
  }

  const top1Ratio = top1 / pixelesVerdes;
  const top3Ratio = (top1 + top2 + top3) / pixelesVerdes;

  if (top1Ratio > 0.30 || top3Ratio > 0.48) {
    return {
      valida: false,
      codigo: 'GRAFICO_DIGITAL',
      detalle: `Logotipo / Diseño gráfico artificial detectado (uniformidad de color plano: ${(top3Ratio * 100).toFixed(1)}%)`
    };
  }

  return {
    valida: true,
    codigo: 'OK',
    detalle: `Tejido foliar natural validado (${pctCobertura.toFixed(1)}% de cobertura vegetal)`
  };
}

// --- 4. ACTUALIZACIÓN VISUAL Y DIAGNÓSTICO ---
function reiniciarBarras() {
  for (const c of ['Optima', 'Estres_Leve', 'No_Optima']) {
    document.getElementById(`bar-${c}`).style.width = '0%';
    document.getElementById(`val-${c}`).textContent = '0.0%';
  }
}

function setVerdictCard(cardClass, icono, titulo, confianzaTexto) {
  verdictCard.className = `verdict-card ${cardClass}`;
  verdictIcon.textContent = icono;
  verdictTitle.textContent = titulo;
  verdictConfidence.textContent = confianzaTexto;
}

async function ejecutarDiagnostico(imgElement, nombreArchivo) {
  if (!modelo) return;

  const t0 = performance.now();

  // Filtro 1: Botánico + Anti-Logos
  const validacion = validarPlantaYTexturaOrganica(imgElement);
  if (!validacion.valida) {
    reiniciarBarras();
    if (validacion.codigo === 'GRAFICO_DIGITAL') {
      setVerdictCard(
        'verdict-severa',
        '🚫',
        'LOGOTIPO / GRÁFICO DIGITAL',
        'Filtro anti-logos activado: La imagen es un diseño gráfico vectorial.'
      );
      recomBox.className = 'recom-box warning';
      recomBox.textContent =
        `⚠️ ${validacion.detalle}\n\n` +
        'La imagen ingresada contiene colores planos de diseño digital o institucional (como un escudo o logo), en lugar de la textura orgánica de hojas vivas de lechuga. Por favor, sube una fotografía real capturada a una planta.';
    } else {
      setVerdictCard('verdict-severa', '🚫', 'NO SE DETECTÓ UNA PLANTA', validacion.detalle);
      recomBox.className = 'recom-box warning';
      recomBox.textContent =
        '⚠️ Imagen rechazada por el filtro botánico:\n\n' +
        'La fotografía no contiene tejido vegetal o cobertura foliar verde suficiente. El sistema solo analiza cultivos de lechuga. Por favor sube una fotografía enfocando las hojas de la planta.';
    }
    footerInfo.textContent = `Archivo: ${nombreArchivo} | Imagen rechazada: ${validacion.detalle}`;
    return;
  }

  // Inferencia CNN MobileNetV2 (160x160, normalizado a [-1, 1])
  const ctxInfer = canvasInfer.getContext('2d');
  ctxInfer.clearRect(0, 0, TARGET_SIZE, TARGET_SIZE);
  ctxInfer.drawImage(imgElement, 0, 0, TARGET_SIZE, TARGET_SIZE);

  const probsTyped = await tf.tidy(() => {
    const imgTensor = tf.browser.fromPixels(canvasInfer).toFloat();
    const normalized = imgTensor.div(127.5).sub(1.0);
    const batched = normalized.expandDims(0);
    return modelo.predict(batched);
  });
  const pred = Array.from(await probsTyped.data());
  probsTyped.dispose();

  const tInfer = performance.now() - t0;

  // Actualizar barras
  CLASS_NAMES.forEach((clase, idx) => {
    const pct = pred[idx] * 100;
    document.getElementById(`bar-${clase}`).style.width = `${pct.toFixed(1)}%`;
    document.getElementById(`val-${clase}`).textContent = `${pct.toFixed(1)}%`;
  });

  // Filtro 2: Incertidumbre / Ambigüedad
  const ordenadas = [...pred].sort((a, b) => b - a);
  const pTop1 = ordenadas[0] * 100;
  const pTop2 = ordenadas[1] * 100;
  const margen = pTop1 - pTop2;
  const esIncierto = pTop1 < 45.0 || (margen < 6.0 && pTop1 < 50.0);

  if (esIncierto) {
    setVerdictCard(
      'verdict-uncertain',
      '❓',
      'DIAGNÓSTICO INCIERTO',
      `Nivel de Certeza Bajo: ${pTop1.toFixed(1)}% (Margen ambiguo: ${margen.toFixed(1)}%)\nIncertidumbre Alta`
    );
    recomBox.className = 'recom-box';
    recomBox.textContent =
      '❓ Diagnóstico no concluyente:\n\n' +
      'La imagen presenta alta ambigüedad y el modelo no reconoce un patrón claro de lechuga. Posibles causas: sombras duras, reflejos excesivos o distancia inadecuada. Se recomienda capturar una nueva foto con iluminación homogénea y centrada en la canopia.';
    footerInfo.textContent = `Archivo: ${nombreArchivo} | Inferencia: ${tInfer.toFixed(1)} ms | Alerta: Incertidumbre`;
    return;
  }

  // Resultado válido
  let idxMax = 0;
  for (let i = 1; i < pred.length; i++) {
    if (pred[i] > pred[idxMax]) idxMax = i;
  }
  const claseGanadora = CLASS_NAMES[idxMax];
  const info = INFO_CLASES[claseGanadora];

  setVerdictCard(
    info.cardClass,
    info.icono,
    info.titulo,
    `Nivel de Confianza: ${pTop1.toFixed(1)}%\n${info.riego}`
  );
  recomBox.className = 'recom-box';
  recomBox.textContent = `Recomendación Agronómica:\n${info.recomendacion}`;
  footerInfo.textContent = `Archivo: ${nombreArchivo} | ${validacion.detalle} | Inferencia: ${tInfer.toFixed(1)} ms | Estado: OK`;
}

// --- 5. MANEJO DE ARCHIVOS Y CÁMARA (MÓVIL + PC) ---
function procesarArchivoSeleccionado(file) {
  if (!file) return;
  const url = URL.createObjectURL(file);
  previewImg.onload = async () => {
    previewPlaceholder.classList.add('hidden');
    previewImg.classList.remove('hidden');
    await ejecutarDiagnostico(previewImg, file.name || 'foto_capturada.jpg');
    URL.revokeObjectURL(url);
  };
  previewImg.src = url;
}

btnCargar.addEventListener('click', () => {
  inputArchivo.value = '';
  inputArchivo.click();
});

inputArchivo.addEventListener('change', (e) => {
  procesarArchivoSeleccionado(e.target.files[0]);
});

function esDispositivoMovil() {
  return /Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
}

btnCamara.addEventListener('click', async () => {
  // En Android / iOS, capture="environment" abre la cámara trasera nativa con autofocus
  if (esDispositivoMovil()) {
    inputCamaraMovil.value = '';
    inputCamaraMovil.click();
    return;
  }

  // En PC/Laptop abrimos la cámara web en vivo si está disponible
  if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
    try {
      activeStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: 'environment' } },
        audio: false
      });
      cameraVideo.srcObject = activeStream;
      cameraModal.classList.remove('hidden');
      return;
    } catch (err) {
      console.warn('Fallback a selector de archivo tras error de cámara:', err);
    }
  }
  inputCamaraMovil.value = '';
  inputCamaraMovil.click();
});

inputCamaraMovil.addEventListener('change', (e) => {
  procesarArchivoSeleccionado(e.target.files[0]);
});

function cerrarModalCamara() {
  if (activeStream) {
    activeStream.getTracks().forEach((t) => t.stop());
    activeStream = null;
  }
  cameraVideo.srcObject = null;
  cameraModal.classList.add('hidden');
}

btnCerrarModal.addEventListener('click', cerrarModalCamara);

btnCapturarVideo.addEventListener('click', async () => {
  if (!cameraVideo.videoWidth) return;
  const tempCanvas = document.createElement('canvas');
  tempCanvas.width = cameraVideo.videoWidth;
  tempCanvas.height = cameraVideo.videoHeight;
  tempCanvas.getContext('2d').drawImage(cameraVideo, 0, 0);

  const dataUrl = tempCanvas.toDataURL('image/jpeg', 0.92);
  cerrarModalCamara();

  previewImg.onload = async () => {
    previewPlaceholder.classList.add('hidden');
    previewImg.classList.remove('hidden');
    await ejecutarDiagnostico(previewImg, 'Captura_Camara.jpg');
  };
  previewImg.src = dataUrl;
});

inicializarModelo();
