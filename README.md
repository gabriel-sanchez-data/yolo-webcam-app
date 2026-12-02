# 🎯 Real-Time Browser Object Detection WebApp

[![Vite](https://img.shields.io/badge/Vite-Bundler-646CFF?logo=vite&logoColor=white)](https://vitejs.dev/)
[![Transformers.js](https://img.shields.io/badge/%40huggingface/transformers-Client--Side%20AI-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/docs/transformers.js)
[![WebGPU](https://img.shields.io/badge/Acceleration-WebGPU%20%2F%20WASM-0984E3)](https://developer.mozilla.org/en-US/docs/Web/API/WebGPU_API)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)

Aplicación web **100 % client-side** para detección de objetos en tiempo real desde **webcam o cámara del móvil**, ejecutando inferencia directamente en el navegador mediante **Transformers.js** y aceleración **WebGPU** (con respaldo automático a CPU/WASM), sin backend ni costes de servidor.

---

## ✨ Características principales

- ⚡ **Inferencia en el navegador:** Sin enviar vídeo a servidores externos; privacidad total y baja latencia.
- 🎮 **Aceleración WebGPU:** Aprovecha la GPU compatible en el navegador para ganar fluidez en tiempo real.
- 📱 **Soporte móvil y escritorio:** Cambio entre cámara trasera (`environment`) y frontal (`user`), adaptable a distintos tamaños de pantalla.
- 🎚️ **Control de umbral de confianza:** Ajusta en vivo qué detecciones se muestran sobre el lienzo (`canvas`).
- 📊 **Monitor de rendimiento:** Contador en tiempo real de **FPS** y tiempo por inferencia (**ms**).
- 🆓 **Arquitectura gratuita:** Desplegable sin coste en plataformas de alojamiento estático con HTTPS.

---

## 🗂️ Estructura del proyecto

```text
yolo-webcam-app/
├── index.html          # Estructura de la interfaz, elemento <video> y <canvas> de cajas
├── style.css           # Estilos responsivos y tema oscuro
├── main.js             # Captura de cámara, carga del modelo, bucle WebGPU y dibujo en canvas
├── package.json        # Dependencias y scripts de Vite
├── .gitignore          # Archivos excluidos del control de versiones
└── README.md           # Documentación del proyecto