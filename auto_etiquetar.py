import os
import cv2
import argparse
from ultralytics import YOLO

def auto_etiquetar(input_dir, model_path="models/best.pt", output_dir="dataset/auto_labeled"):
    """
    Recorre todas las imágenes de un directorio y usa el modelo entrenado
    para generar archivos .txt en formato YOLO (Auto-Etiquetado).
    Ideal para usar Active Learning con miles de fotos sin etiquetar a mano.
    """
    if not os.path.exists(model_path):
        print(f"❌ Error: No se encontró el modelo en '{model_path}'")
        return
        
    if not os.path.exists(input_dir):
        print(f"❌ Error: La carpeta de origen '{input_dir}' no existe.")
        return

    # Crear carpeta de salida que contiene tanto las imágenes copiadas como los txt
    os.makedirs(output_dir, exist_ok=True)
    
    # Crear dos subcarpetas opcionales para organizar mejor el proceso
    dudosas_dir = os.path.join(output_dir, "dudosas_para_revisar")
    os.makedirs(dudosas_dir, exist_ok=True)

    print(f"Cargando modelo maestro: {model_path} ...")
    model = YOLO(model_path)
    
    extensiones_validas = ('.jpg', '.jpeg', '.png')
    
    total_procesadas = 0
    total_autoetiquetadas = 0
    total_dudosas = 0

    print(f"Iniciando auto-etiquetado masivo en la carpeta: {input_dir}")
    print("-" * 50)

    for root, dirs, files in os.walk(input_dir):
        for file in files:
            if file.lower().endswith(extensiones_validas):
                img_path = os.path.join(root, file)
                nombre_base = os.path.splitext(file)[0]
                total_procesadas += 1

                # Ejecutar modelo (predicción) sin imprimir en pantalla todo el log (verbose=False)
                resultados = model(img_path, verbose=False)[0]
                
                # Obtener la imagen original para extraer ancho y alto (necesario para formato YOLO rel)
                img = cv2.imread(img_path)
                if img is None:
                    continue
                    
                alto_img, ancho_img = img.shape[:2]
                cajas = resultados.boxes

                # Si NO detectó nada o detectó con muy baja confianza, la mandamos a "Dudosas"
                es_dudosa = False
                
                if len(cajas) == 0:
                    es_dudosa = True
                else:
                    # Validar si al menos una caja tiene alta confianza (> 70%)
                    mejor_confianza = max([float(c.conf[0]) for c in cajas])
                    if mejor_confianza < 0.70:
                        es_dudosa = True

                if es_dudosa:
                    # Copiamos la imagen a dudosas para revisión manual
                    ruta_img_dudosa = os.path.join(dudosas_dir, file)
                    cv2.imwrite(ruta_img_dudosa, img)
                    total_dudosas += 1
                else:
                    # ✅ Auto-Etiquetado Exitoso (> 70% de confianza)
                    ruta_txt_salida = os.path.join(output_dir, f"{nombre_base}.txt")
                    ruta_img_salida = os.path.join(output_dir, file)
                    
                    # Copiamos la imagen original a la carpeta final de etiquetado
                    cv2.imwrite(ruta_img_salida, img)
                    
                    # Escribimos el archivo .txt en formato YOLO: [clase x_centro y_centro ancho alto]
                    with open(ruta_txt_salida, 'w') as f:
                        for caja in cajas:
                            # Filtrar cajas débiles incluso dentro de fotos exitosas
                            if float(caja.conf[0]) > 0.50: 
                                # Coordenadas normalizadas (de 0 a 1) [xywhn]
                                # idx 0 de cajas es x_centro, 1 es y_centro, 2 es ancho, 3 es alto
                                vals = caja.xywhn[0].tolist()
                                x_c, y_c, w, h = vals
                                
                                # ID de clase (asumimos 0 para "licence-plate")
                                clss = int(caja.cls[0]) 
                                
                                # Formato YOLO
                                f.write(f"{clss} {x_c:.6f} {y_c:.6f} {w:.6f} {h:.6f}\n")
                                
                    total_autoetiquetadas += 1

                # Monitor de progreso cada 50 imágenes
                if total_procesadas % 50 == 0:
                    print(f"Procesadas {total_procesadas} fotos... (Exitosas: {total_autoetiquetadas} | Dudosas: {total_dudosas})")

    print("-" * 50)
    print("🎯 ¡AUTO-ETIQUETADO FINALIZADO!")
    print(f"   Total Procesadas: {total_procesadas}")
    print(f"   ✅ Auto-Etiquetadas Fiables (> 70%): {total_autoetiquetadas}")
    print(f"   ⚠️ Dudosas para revisar a mano (< 70%): {total_dudosas}")
    print(f"\n📁 Las imágenes listas y sus .txt están en: {output_dir}/")
    print(f"📁 Las que requieren tu ayuda manual están en: {dudosas_dir}/")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Script para Auto-etiquetar un dataset gigante con YOLO.")
    parser.add_argument("--carpeta", type=str, required=True, help="Carpeta de origen con las miles de fotos sin etiquetar (ej. dataset/extra)")
    parser.add_argument("--modelo", type=str, default="models/best.pt", help="Ruta del modelo maestro (default: models/best.pt)")
    parser.add_argument("--salida", type=str, default="dataset/auto_labeled", help="Carpeta final para los .txt (default: dataset/auto_labeled)")
    
    args = parser.parse_args()
    
    auto_etiquetar(args.carpeta, args.modelo, args.salida)
