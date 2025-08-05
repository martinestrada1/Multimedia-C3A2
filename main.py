import cv2
from ultralytics import YOLO
from collections import defaultdict

# --- PASO 1: CARGAR LOS MODELOS ---

# Cargar el modelo YOLOv8 pre-entrenado oficial
model_preentrenado = YOLO('yolov8n.pt')

# Cargar TU modelo personalizado (el que entrenaste y renombraste)
try:
    model_personalizado = YOLO('custom_model.pt')
except Exception as e:
    print(f"Error cargando el modelo personalizado 'custom_model.pt': {e}")
    print("Asegúrate de que el archivo del modelo esté en la misma carpeta que este script.")
    exit()

# --- PASO 2: DEFINIR LAS CLASES QUE TE INTERESAN ---

# Clases del modelo pre-entrenado que queremos detectar
clases_preentrenadas_interes = {
    0: 'person',
    63: 'laptop',
    66: 'keyboard',
    67: 'mouse'
}

clases_personalizadas_interes = {
    1: 'cuaderno',
    0: 'taza'      
}



# Iniciar la captura de video desde la webcam (el 0 indica la cámara por defecto)
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: No se puede abrir la cámara")
    exit()

# --- PASO 4: BUCLE PRINCIPAL DE DETECCIÓN ---

while True:
    # Leer un frame (una imagen) de la cámara
    ret, frame = cap.read()
    if not ret:
        print("Error: No se pudo leer el frame.")
        break

    # Diccionario para almacenar el conteo de objetos en ESTE frame
    conteo_objetos = defaultdict(int)

    # --- Detección con Modelo PRE-ENTRENADO ---
    results_preentrenado = model_preentrenado(frame, stream=True, verbose=False)

    for res in results_preentrenado:
        for box in res.boxes:
            cls_id = int(box.cls[0])
            # Solo procesar las clases que definimos arriba
            if cls_id in clases_preentrenadas_interes:
                clase_nombre = clases_preentrenadas_interes[cls_id]
                conteo_objetos[clase_nombre] += 1
                
                # Dibujar caja y etiqueta (en color AZUL para objetos pre-entrenados)
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                confianza = float(box.conf[0])
                etiqueta = f'{clase_nombre} {confianza:.2f}'
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(frame, etiqueta, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

    # --- Detección con Modelo PERSONALIZADO ---
    results_personalizado = model_personalizado(frame, stream=True, verbose=False, conf=0.5) # 'conf=0.5' para que no detecte cosas con muy baja confianza

    for res in results_personalizado:
        for box in res.boxes:
            cls_id = int(box.cls[0])
            # Solo procesar las clases que definimos arriba
            if cls_id in clases_personalizadas_interes:
                clase_nombre = clases_personalizadas_interes[cls_id]
                conteo_objetos[clase_nombre] += 1
                
                # Dibujar caja y etiqueta (en color VERDE para objetos personalizados)
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                confianza = float(box.conf[0])
                etiqueta = f'{clase_nombre} {confianza:.2f}'
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, etiqueta, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # --- Mostrar el conteo total en la pantalla ---
    y_pos = 30
    texto_titulo = "Conteo de Objetos:"
    cv2.putText(frame, texto_titulo, (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    y_pos += 40 # Espacio extra

    for objeto, cantidad in conteo_objetos.items():
        texto_conteo = f'- {objeto}: {cantidad}'
        cv2.putText(frame, texto_conteo, (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        y_pos += 30


    # Cambiamos el nombre de la ventana para que sea más descriptivo
    cv2.imshow('Proyecto Final - Detector de Objetos', frame)

    # Salir del bucle si se presiona la tecla 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()