import cv2
from ultralytics import YOLO
from collections import defaultdict

# --- PASO 1: DEFINE LA IMAGEN A ANALIZAR ---
IMAGE_PATH = 'mi_foto1.jpg' 

# --- PASO 2: CARGAR LOS MODELOS ---
model_preentrenado = YOLO('yolov8n.pt')
try:
    model_personalizado = YOLO('custom_model.pt')
except Exception as e:
    print(f"Error cargando 'custom_model.pt': {e}")
    exit()

# --- PASO 3: DICCIONARIOS DE CLASES (SINCRONIZAR AQUÍ) ---
clases_preentrenadas_interes = {
    0: 'person',
    63: 'laptop',
    66: 'keyboard',
    67: 'mouse'
}


# Basado en tu problema, el orden correcto DEBERÍA SER ESTE:
clases_personalizadas_interes = {
    0: 'taza',
    1: 'cuaderno'
}


# --- PASO 4: CARGAR Y PROCESAR LA IMAGEN ---
frame = cv2.imread(IMAGE_PATH)
if frame is None:
    print(f"Error: No se pudo cargar la imagen desde la ruta: {IMAGE_PATH}")
    exit()

conteo_objetos = defaultdict(int)


# Este bucle está aislado y solo usa su propio diccionario.
results_preentrenado = model_preentrenado(frame, verbose=False)
for res in results_preentrenado:
    for box in res.boxes:
        cls_id = int(box.cls[0])
        # Búsqueda de ID SÓLO en el diccionario pre-entrenado
        if cls_id in clases_preentrenadas_interes:
            clase_nombre = clases_preentrenadas_interes[cls_id]
            conteo_objetos[clase_nombre] += 1
            
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            confianza = float(box.conf[0])
            etiqueta = f'{clase_nombre} {confianza:.2f}'
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(frame, etiqueta, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

# --- PROCESAMIENTO DEL MODELO 2: PERSONALIZADO (Resultados en VERDE) ---

results_personalizado = model_personalizado(frame, verbose=False, conf=0.5)
for res in results_personalizado:
    for box in res.boxes:
        cls_id = int(box.cls[0])
        # Búsqueda de ID SÓLO en el diccionario personalizado
        if cls_id in clases_personalizadas_interes:
            clase_nombre = clases_personalizadas_interes[cls_id]
            conteo_objetos[clase_nombre] += 1
            
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            confianza = float(box.conf[0])
            etiqueta = f'{clase_nombre} {confianza:.2f}'
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, etiqueta, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

# --- Mostrar Conteo y Resultados ---
y_pos = 30
cv2.putText(frame, "Conteo de Objetos:", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
y_pos += 40
for objeto, cantidad in conteo_objetos.items():
    texto_conteo = f'- {objeto}: {cantidad}'
    cv2.putText(frame, texto_conteo, (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    y_pos += 30

cv2.imshow('Resultados de la Deteccion', frame)
cv2.imwrite('resultado_deteccion.jpg', frame)
print("La imagen con los resultados ha sido guardada como 'resultado_deteccion.jpg'")
print("Presiona cualquier tecla en la ventana de la imagen para cerrar.")
cv2.waitKey(0)
cv2.destroyAllWindows()