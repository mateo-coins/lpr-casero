import os
import cv2
import argparse
import easyocr
from ultralytics import YOLO

def preprocess_image(image):
    """
    Aplica filtros de visión artificial para mejorar la lectura del OCR.
    """
    # 1. Escala de grises
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # 2. Aumentar contraste / Binarización (opcional, aplicamos un umbral adaptativo)
    # thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    
    return gray

def detectar_y_leer(image_path, model_path="models/best.pt", output_dir="resultados_lpr"):
    """
    Pipeline completo: Detecta la placa con YOLO y lee el texto con EasyOCR.
    """
    if not os.path.exists(image_path):
        print(f"❌ Error: Foto no encontrada en '{image_path}'")
        return

    # 1. Cargar el lector de OCR (Español e Inglés para placas comunes)
    # Nota: La primera vez descargará los modelos de EasyOCR (~30MB)
    print("🤖 Inicializando motor OCR...")
    reader = easyocr.Reader(['es', 'en'], gpu=False) # Pon gpu=True si tu PC tiene GPU NVidia

    # 2. Cargar modelo YOLO
    print(f"🧠 Cargando modelo de detección: {model_path}")
    model = YOLO(model_path)

    # 3. Leer imagen
    img = cv2.imread(image_path)
    os.makedirs(output_dir, exist_ok=True)
    nombre_base = os.path.basename(image_path)

    # 4. Inferencia YOLO
    res = model(img, verbose=False)[0]
    cajas = res.boxes

    if len(cajas) == 0:
        print("🔍 No se detectaron placas en la imagen.")
        return

    print(f"🎯 Se detectaron {len(cajas)} placas. Procesando texto...")

    for i, caja in enumerate(cajas):
        # Coordenadas
        x1, y1, x2, y2 = map(int, caja.xyxy[0].tolist())
        conf_det = float(caja.conf[0])

        # Recortar placa
        recorte_bgr = img[y1:y2, x1:x2]
        
        # Preprocesar para OCR
        recorte_procesado = preprocess_image(recorte_bgr)
        
        # 5. Leer con EasyOCR
        # allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789' # Opcional: solo letras y num
        resultados_ocr = reader.readtext(recorte_procesado, detail=0)
        
        texto_final = "".join(resultados_ocr).replace(" ", "").upper()

        print(f"--- Placa {i+1} ---")
        print(f"   Detección: {conf_det:.2f}")
        print(f"   LECTURA: {texto_final if texto_final else '??? (No legible)'}")

        # Guardar recorte para verificación
        ruta_recorte = os.path.join(output_dir, f"placa_{i+1}_{nombre_base}")
        cv2.imwrite(ruta_recorte, recorte_bgr)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LPR Pipeline: Detectar y Leer placa.")
    parser.add_argument("--imagen", type=str, required=True, help="Imagen a procesar")
    parser.add_argument("--modelo", type=str, default="models/best.pt", help="Ruta de best.pt")
    
    args = parser.parse_args()
    detectar_y_leer(args.imagen, args.modelo)
