import { pipeline, RawImage, env } from '@huggingface/transformers';

// Permitir descarga desde Hugging Face Hub y usar caché del navegador
env.allowLocalModels = false;

const statusEl = document.getElementById('status');
const toggleBtn = document.getElementById('toggle-btn');
const switchCamBtn = document.getElementById('switch-cam-btn');
const thresholdInput = document.getElementById('threshold');
const thresholdVal = document.getElementById('threshold-val');
const fpsCounter = document.getElementById('fps-counter');

const video = document.getElementById('webcam');
const canvas = document.getElementById('overlay');
const ctx = canvas.getContext('2d');

// Resolución reducida para inferencia ágil y menor consumo de memoria en móvil
const INFER_WIDTH = 256;
const INFER_HEIGHT = 192;

// Canvas oculto para capturar fotogramas de vídeo
const captureCanvas = document.createElement('canvas');
captureCanvas.width = INFER_WIDTH;
captureCanvas.height = INFER_HEIGHT;
const captureCtx = captureCanvas.getContext('2d', { willReadFrequently: true });

let detector = null;
let isRunning = false;
let isInferring = false;
let currentStream = null;
let facingMode = 'environment'; // Prioriza cámara trasera en móviles
let confidenceThreshold = parseFloat(thresholdInput.value);
let latestPredictions = [];
let loopTimer = null;

// Colores deterministas por etiqueta
function getColorForLabel(label) {
  let hash = 0;
  for (let i = 0; i < label.length; i++) {
    hash = label.charCodeAt(i) + ((hash << 5) - hash);
  }
  const hue = Math.abs(hash) % 360;
  return `hsl(${hue}, 85%, 55%)`;
}

// 1. Inicializar modelo con WebGPU si está disponible (respaldo a CPU/WASM)
async function initModel() {
  try {
    statusEl.textContent = 'Cargando modelo Xenova/yolos-tiny...';
    statusEl.style.color = '#38bdf8';

    const supportsWebGPU = typeof navigator !== 'undefined' && 'gpu' in navigator;

    detector = await pipeline('object-detection', 'Xenova/yolos-tiny', {
      device: supportsWebGPU ? 'webgpu' : 'wasm',
      dtype: supportsWebGPU ? 'fp32' : 'q8',
    });

    statusEl.textContent = `Modelo listo (${supportsWebGPU ? 'WebGPU' : 'CPU/WASM'}). Pulsa "Iniciar Cámara".`;
    statusEl.style.color = '#4ade80';
    toggleBtn.disabled = false;
  } catch (error) {
    console.error('Error cargando el modelo:', error);
    statusEl.textContent = `Error al cargar el modelo: ${error.message || 'Revisa tu conexión.'}`;
    statusEl.style.color = '#f87171';
  }
}

// 2. Iniciar o detener flujo de cámara
async function startCamera() {
  if (currentStream) {
    currentStream.getTracks().forEach((track) => track.stop());
  }

  try {
    const constraints = {
      video: {
        facingMode: { ideal: facingMode },
        width: { ideal: 640, max: 640 },
        height: { ideal: 480, max: 480 },
      },
      audio: false,
    };

    currentStream = await navigator.mediaDevices.getUserMedia(constraints);
    video.srcObject = currentStream;
    await video.play();

    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 480;
    latestPredictions = [];

    isRunning = true;
    toggleBtn.textContent = 'Detener Cámara';
    switchCamBtn.disabled = false;
    statusEl.textContent = 'Detectando objetos en tiempo real...';
    statusEl.style.color = '#38bdf8';

    detectLoop();
  } catch (err) {
    console.error('Error accediendo a la cámara:', err);
    statusEl.textContent = `Error de cámara: ${err.message || 'Revisa permisos HTTPS.'}`;
    statusEl.style.color = '#f87171';
  }
}

function stopCamera() {
  isRunning = false;

  if (loopTimer) {
    clearTimeout(loopTimer);
    loopTimer = null;
  }

  if (currentStream) {
    currentStream.getTracks().forEach((track) => track.stop());
    currentStream = null;
  }

  latestPredictions = [];
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  toggleBtn.textContent = 'Iniciar Cámara';
  switchCamBtn.disabled = true;
  statusEl.textContent = 'Cámara detenida.';
  statusEl.style.color = '#38bdf8';
  fpsCounter.textContent = 'FPS: 0';
}

// 3. Bucle de inferencia y dibujo sin saturar el dispositivo
async function detectLoop() {
  if (!isRunning) return;

  if (!isInferring && video.readyState >= 2 && video.videoWidth > 0) {
    isInferring = true;

    try {
      captureCtx.drawImage(video, 0, 0, INFER_WIDTH, INFER_HEIGHT);
      const imageData = captureCtx.getImageData(0, 0, INFER_WIDTH, INFER_HEIGHT);
      const rawImage = new RawImage(imageData.data, INFER_WIDTH, INFER_HEIGHT, 4);

      const startTime = performance.now();
      latestPredictions = await detector(rawImage, {
        threshold: confidenceThreshold,
        percentage: true,
      });
      const elapsed = performance.now() - startTime;

      const fps = (1000 / Math.max(elapsed, 1)).toFixed(1);
      fpsCounter.textContent = `FPS: ${fps} (${Math.round(elapsed)} ms)`;
    } catch (err) {
      console.error('Error en inferencia:', err);
    } finally {
      isInferring = false;
    }
  }

  if (video.videoWidth > 0) {
    if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
    }
    drawPredictions(latestPredictions);
  }

  if (isRunning) {
    loopTimer = setTimeout(() => {
      requestAnimationFrame(detectLoop);
    }, 150);
  }
}

// 4. Dibujar cajas delimitadoras y etiquetas
function drawPredictions(predictions) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.font = 'bold 15px system-ui, sans-serif';
  ctx.lineWidth = 3;

  for (const pred of predictions) {
    const { box, label, score } = pred;
    const x = box.xmin * canvas.width;
    const y = box.ymin * canvas.height;
    const width = (box.xmax - box.xmin) * canvas.width;
    const height = (box.ymax - box.ymin) * canvas.height;

    const color = getColorForLabel(label);
    const text = `${label} ${Math.round(score * 100)}%`;

    // Caja
    ctx.strokeStyle = color;
    ctx.strokeRect(x, y, width, height);

    // Fondo de etiqueta
    const textWidth = ctx.measureText(text).width;
    const textHeight = 20;
    const labelY = y - textHeight > 0 ? y - textHeight : y;

    ctx.fillStyle = color;
    ctx.fillRect(x, labelY, textWidth + 10, textHeight);

    // Texto de etiqueta
    ctx.fillStyle = '#000000';
    ctx.fillText(text, x + 5, labelY + 15);
  }
}

// Eventos de UI
toggleBtn.addEventListener('click', () => {
  if (isRunning) {
    stopCamera();
  } else {
    startCamera();
  }
});

switchCamBtn.addEventListener('click', () => {
  facingMode = facingMode === 'environment' ? 'user' : 'environment';
  startCamera();
});

thresholdInput.addEventListener('input', (e) => {
  confidenceThreshold = parseFloat(e.target.value);
  thresholdVal.textContent = confidenceThreshold.toFixed(2);
});

initModel();