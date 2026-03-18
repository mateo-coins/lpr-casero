import os
import cv2
import argparse
from ultralytics import YOLO

def detectar_y_recortar(image_path, model_path="models/best.pt", output_dir="resultados_deteccion"):
    """
    Toma una imagen, la pasa por el modelo YOLO para detectar placas,
    y guarda la imagen con las cajas dibujadas y recortes individuales de cada placa.
    """
    # 1. Verificar que la imagen y el modelo existan
    if not os.path.exists(image_path):
        print(f"❌ Error: No se encontró la imagen '{image_path}'")
        return
    if not os.path.exists(model_path):
        print(f"❌ Error: No se encontró el modelo '{model_path}'")
        return

    # 2. Crear la carpeta de salida si no existe
    os.makedirs(output_dir, exist_ok=True)
    nombre_base = os.path.basename(image_path)
    nombre_sin_ext, ext = os.path.splitext(nombre_base)

    # 3. Cargar el modelo YOLO
    # (Funciona tanto con best.pt como con best.onnx gracias a la librería ultralytics)
    print(f"Cargando modelo: {model_path} ...")
    model = YOLO(model_path)

    # 4. Leer la imagen original
    img = cv2.imread(image_path)
    if img is None:
        print(f"❌ Error: OpenCV no pudo leer la imagen '{image_path}'")
        return

    # 5. Ejecutar la inferencia (predicción)
    print(f"Analizando la imagen {nombre_base} ...")
    resultados = model(img)

    # El resultado suele ser una lista, tomamos el primero (ya que mandamos 1 imagen)
    resultado = resultados[0]
    
    # 6. Guardar la imagen original con la caja dibujada
    # resultado.plot() devuelve la imagen con los bounding boxes dibujados por YOLO
    img_con_cajas = resultado.plot()
    ruta_cajas = os.path.join(output_dir, f"{nombre_sin_ext}_cajas{ext}")
    cv2.imwrite(ruta_cajas, img_con_cajas)
    print(f"✅ Imagen con detección guardada en: {ruta_cajas}")

    # 7. Recortar (Crop) las placas encontradas
    cajas = resultado.boxes
    if len(cajas) == 0:
        print("⚠️ No se detectó ninguna placa en la imagen.")
        return

    print(f"🎯 ¡Se detectaron {len(cajas)} placa(s)!")
    
    # Iterar por cada placa detectada (por si hay más de un carro en la foto)
    for i, caja in enumerate(cajas):
        # Obtener coordenadas de la caja (xmin, ymin, xmax, ymax)
        x1, y1, x2, y2 = map(int, caja.xyxy[0].tolist())
        confianza = float(caja.conf[0])
        
        # Filtrar por confianza si es necesario (ej. solo mayores al 40%)
        if confianza > 0.4:
            # Recortar la imagen origianl usando las coordenadas
            recorte = img[y1:y2, x1:x2]
            
            # Guardar el recorte
            ruta_recorte = os.path.join(output_dir, f"{nombre_sin_ext}_recorte_{i+1}{ext}")
            cv2.imwrite(ruta_recorte, recorte)
            print(f"✅ Recorte {i+1} guardado en: {ruta_recorte} (Confianza: {confianza:.2f})")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Script para detectar y recortar placas usando YOLO.")
    # Si quieres poner por defecto dataset/extra/foto_prueba.jpg:
    parser.add_argument("--imagen", type=str, required=True, help="Ruta de la imagen a analizar (ej. dataset/extra/foto.jpg)")
    parser.add_argument("--modelo", type=str, default="models/best.pt", help="Ruta del modelo (default: models/best.pt)")
    parser.add_argument("--salida", type=str, default="resultados_deteccion", help="Carpeta de salida (default: resultados_deteccion)")
    
    args = parser.parse_args()
    
    detectar_y_recortar(args.imagen, args.modelo, args.salida)
