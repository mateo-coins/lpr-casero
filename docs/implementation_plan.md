# Arquitectura del Proyecto LPR (License Plate Recognition)

## 1. Visión General
El objetivo es construir un sistema de reconocimiento de placas automatizado, de bajo costo computacional, que se ejecute en el borde (Edge Computing) usando una Raspberry Pi. Se reemplaza la dependencia de licencias comerciales de software neural por modelos *Open Source* entrenados con datos reales.

## 2. Pila Tecnológica (Tech Stack)
*   **Hardware:** Raspberry Pi 4 (recomendado min. 4GB RAM) o Raspberry Pi 5. Cámara de seguridad o Raspberry Pi Camera Module.
*   **Motor LPR (Edge):** Python 3.x, `opencv-python` (extracción/filtros), `ultralytics` (YOLO para detección), `EasyOCR` / `pytesseract` (para lectura).
*   **Backend:** Node.js con Express o Python con FastAPI para gestionar el registro de entradas y salidas, así como almacenar la configuración de la "Zona Caliente" (ROI).
*   **Frontend:** HTML, Vanilla CSS, JS (o un framework como React). Tendrá un Dashboard para el operador y una vista de configuración donde el usuario podrá dibujar/ajustar gráficamente la ROI sobre una imagen en vivo de la cámara.

## 3. Flujo de Procesamiento Algorítmico

### A. Adquisición 
*   El script de Python lee el flujo de video constantemente.
*   Al detectar movimiento o un vehículo en la zona predeterminada (Region of Interest o zona de gatillo), comienza a capturar una ráfaga (ej. 5 a 10 fotogramas).

### B. Detección (Modelo YOLO)
*   Cada imagen pasa por un modelo YOLO optimizado (versión *Nano* o *Small* de YOLOv8/v11).
*   YOLO no lee el texto aún, solo devuelve las coordenadas `(x, y, ancho, alto)` donde se encuentra la placa dentro de toda el encuadre.

### C. Pre-procesamiento y OCR
1.  **Recorte (Cropping):** Se usa OpenCV para cortar exactamente la zona de la placa.
2.  **Limpieza:** Se convierte a escala de grises y se aumenta el contraste / realiza una umbralización binaria.
3.  **Extracción de Texto:** El OCR procesa esa pequeña imagen limpia y devuelve un *string* con su nivel de confianza (confidence score).

### D. Algoritmo de Consenso
*   Se agrupan los resultados de la ráfaga (5-10 imágenes).
*   Se filtran cadenas inverosímiles usando expresiones regulares (ej. en Colombia las placas usualmente son 3 letras y 3 números: `AAA123`).
*   Se escoge la lectura más frecuente dentro del conjunto de detecciones. Esto mitiga dramáticamente el margen de error causado por un reflejo o sombra en un solo fotograma.

### E. Transmisión de Datos (Ahorro de Ancho de Banda)
*   La Raspberry Pi **no enviará el video completo ni imágenes pesadas** al servidor central.
*   Solamente enviará un *payload* JSON ligero con la cadena de texto de la placa leída, datos de tiempo, y opcionalmente las 2 imágenes miniatura resultantes (el recorte puro de la placa).
*   El backend guardará esto y lo mostrará al Frontend. El Frontend adicionalmente podrá pedir un *stream* RTSP de bajo peso a la cámara solo para la vista en vivo del operador, separando la lógica de IA del video humano.

## 4. Estrategia de Entrenamiento Recomendada
Dado que posees acceso al lugar físico y a los bancos de imágenes:
1.  **Recolectar y Etiquetar:** Grabar horas de video de los vehículos reales en el parqueadero, extraer fotogramas variados e ingresar todo en herramientas como Roboflow para *anotar* manualmente las placas en unas cientos de imágenes.
2.  **Entrenar YOLO:** Entrenar el modelo (sugerencia: usar Google Colab para usar GPU) hasta obtener buena precisión.
3.  **Exportación:** Exportar el modelo en un formato veloz y liviano como `TFLite` (TensorFlow Lite) o `ONNX`, fundamentales para que la Raspberry Pi no se ahogue procesando y logre captar varios fotogramas por segundo.
