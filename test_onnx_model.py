import onnxruntime as ort
import numpy as np

# Ruta al modelo ONNX
onnx_path = "models/best.onnx"

# Cargar el modelo
try:
    session = ort.InferenceSession(onnx_path)
    print("✅ El modelo ONNX se cargó correctamente.")
except Exception as e:
    print(f"❌ Error al cargar el modelo: {e}")
    exit(1)

# Mostrar información de entrada
inputs = session.get_inputs()
print("Entradas del modelo:")
for inp in inputs:
    print(f" - {inp.name}: shape={inp.shape}, type={inp.type}")

# Crear un array dummy con el tamaño de entrada esperado
input_shape = inputs[0].shape
# Reemplazar None por 1 para el batch size si es necesario
input_shape = [s if s is not None else 1 for s in input_shape]
dummy_input = np.random.rand(*input_shape).astype(np.float32)

# Ejecutar inferencia de prueba
try:
    outputs = session.run(None, {inputs[0].name: dummy_input})
    print("✅ Inferencia de prueba realizada con éxito.")
    print(f"Salidas: {[o.shape for o in outputs]}")
except Exception as e:
    print(f"❌ Error en la inferencia: {e}")
