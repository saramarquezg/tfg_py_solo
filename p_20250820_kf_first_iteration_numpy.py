# --- LIBRERÍAS ---
import os  # Para interactuar con el sistema operativo, como construir rutas de archivos.
import cv2  # OpenCV, la librería principal para leer, procesar y mostrar imágenes y video.
import json  # Para leer y decodificar el archivo .json que contiene los datos de detección.

import matplotlib  # Librería de visualización.

matplotlib.use(
    'TkAgg')  # CONFIGURACIÓN CLAVE: Le dice a Matplotlib que use el motor gráfico 'TkAgg' en lugar de 'Qt5Agg', evitando problemas de dependencias de Qt.

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon  # <--- NUEVO, para dibujar el tablero en las gráficas
import numpy as np  # Librería fundamental para operaciones numéricas, especialmente con matrices y vectores (esencial para el Filtro de Kalman).
from scipy.optimize import linear_sum_assignment  # Importa una función específica para resolver el "problema de asignación".
import csv  # <--- NUEVO, para exportar CSV



# --- CONFIGURACIÓN INICIAL ---
# Define un mapeo simple de nombres de clase a IDs numéricos. Solo nos interesan 'person' y 'plate'.
class_labels = {
#   "person": 0,
#    "chair": 1, 
#    "table": 2, 
#    "cutlery": 3, 
    "plate": 4, 
#    "glass": 5,
#    "shoe": 6, 
#    "jug": 7, 
#    "bowl": 8, 
#    "broom": 9, 
#    "dustbin": 10, 
#    "dustpan": 11,
#    "napkin": 12, 
#    "socks": 13, 
#    "tablecloth": 14, 
#    "cupboard": 15, 
#    "drawer": 16,
#    "bra": 17, 
#    "ladle": 18, 
#    "mop": 19, 
#    "mop_bucket": 20, 
#    "panties": 21,
#    "pants": 22, 
#    "hand": 23, 
#    "head": 24, 
#    "face": 25, 
#    "soup_plate": 26,
#    "dinner_plate": 27, 
#    "spoon": 28, 
#    "knife": 29, 
#    "fork": 30
}

# TODO: Este diccionario no se usa activamente en el código actual (las clases a trackear están fijadas como [0, 4] más abajo). Es útil para configuración futura pero no es esencial ahora.
CLASS_CONFIG = {
    0: {"name": "person", "max_detections": 1},
#    1: {"name": "chair", "max_detections": 4},
#    2: {"name": "table", "max_detections": 1},
#    3: {"name": "cutlery", "max_detections": 4},
    4: {"name": "plate", "max_detections": 4},
#    5: {"name": "glass", "max_detections": 4},
#    7: {"name": "jug", "max_detections": 1},
#    8: {"name": "bowl", "max_detections": 4},
#    12: {"name": "napkin", "max_detections": 4},
#    14: {"name": "tablecloth", "max_detections": 1},
#    26: {"name": "soup_plate", "max_detections": 4},
#    27: {"name": "dinner_plate", "max_detections": 4},
#    28: {"name": "spoon", "max_detections": 4},
#    29: {"name": "knife", "max_detections": 4},
#    30: {"name": "fork", "max_detections": 4},
}


# =========================
# SALIDA Y TABLERO
# =========================

# Carpeta de salida para este experimento
OUTPUT_DIR = "trajectories_cam1_TAB_p_20250820"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Que las gráficas tengan el eje Y como la imagen
PLOTS_MATCH_IMAGE_Y = True

# Polígono del tablero (coords de imagen)
TABLE_POLY = np.array([
    [770.0, 576.3],     #-> V0
    [1054.1, 383.6],    #-> V1
    [1259.7, 435.7],    #-> V2
    [996.3, 680.5]      #-> V3
], dtype=np.float32)

# Prefijos por clase para nombrar ficheros
CLASS_ID_PREFIX = {
    0: "ID_00",  # person
    4: "ID_04",  # plate
}

def draw_table_edges(image_bgr,
                     poly_np=TABLE_POLY,
                     color=(0, 255, 255),
                     thickness=2):
    """Dibuja el contorno del tablero TABLE_POLY en la imagen (OpenCV)."""
    if poly_np is None or len(poly_np) < 2:
        return image_bgr
    img = image_bgr.copy()
    poly_i32 = np.asarray(poly_np, dtype=np.int32)
    cv2.polylines(img, [poly_i32], isClosed=True, color=color,
                  thickness=thickness, lineType=cv2.LINE_AA)
    return img


def _plot_table_poly(ax,
                     poly_np=TABLE_POLY,
                     edgecolor='orange',
                     linewidth=1.8,
                     facecolor='none',
                     linestyle='-',
                     alpha=0.9,
                     annotate=False,
                     zorder=0):
    """Dibuja TABLE_POLY en el eje ax (para las gráficas 2D)."""
    if poly_np is None or len(poly_np) < 3:
        return
    poly = np.asarray(poly_np, dtype=float)
    patch = MplPolygon(poly, closed=True,
                       edgecolor=edgecolor,
                       facecolor=facecolor,
                       linestyle=linestyle,
                       linewidth=linewidth,
                       alpha=alpha,
                       zorder=zorder)
    ax.add_patch(patch)
    if annotate:
        for i, (x, y) in enumerate(poly):
            ax.text(x, y, f"V{i}", fontsize=8, color=edgecolor,
                    ha='left', va='bottom', alpha=alpha, zorder=zorder+1)




# Se crea una clase contenedora vacía. Su único propósito es actuar como un "struct" o contenedor de datos.
# Permite agrupar todas las matrices del filtro (G, P, C, etc.) bajo un mismo objeto `self.kf`, haciendo el código más ordenado y legible.
class KalmanFilterContainer:
    pass


#######################################################################################################################
# CLASE DEL TRACKER INDIVIDUAL (FILTRO DE KALMAN)
#######################################################################################################################
class KalmanBoxTracker(object):
    # El método constructor. Se llama al crear una nueva instancia del tracker (para un nuevo objeto detectado).
    def __init__(self, centro_clase_1):
        dt = 1.0 / 30.0  # Delta de tiempo. Asume un video de 30 FPS. Se usa para modelar la velocidad.

        # Crea una instancia del contenedor para guardar las matrices del filtro.
        self.kf = KalmanFilterContainer()

        # Matriz de Transición de Estado (G o F). Define cómo el estado evoluciona de un paso de tiempo al siguiente sin entradas externas.
        # [x, y, vx, vy]_nuevo = G * [x, y, vx, vy]_viejo
        # La nueva posición es la vieja + velocidad*tiempo (dt). La nueva velocidad es la misma que la vieja (modelo de velocidad constante).
        self.kf.G = np.array([[1, 0, dt, 0],
                              [0, 1, 0, dt],
                              [0, 0, 1, 0],
                              [0, 0, 0, 1]], dtype=np.float32)

        # Matriz de Observación (C o H). Mapea el vector de estado (4D) al espacio de medición (2D).
        # Nuestra medición es solo el centroide (x, y), así que esta matriz extrae los dos primeros elementos del vector de estado.
        self.kf.C = np.array([[1, 0, 0, 0],
                              [0, 1, 0, 0]], dtype=np.float32)

        # Matriz de Covarianza del Error de Estimación (P). Representa la incertidumbre de nuestra estimación del estado.
        # Se inicializa con valores altos para indicar una alta incertidumbre al principio. np.eye(4) crea una matriz identidad 4x4.
        self.kf.P = np.eye(4, dtype=np.float32) * 100

        # Matriz de Covarianza del Ruido de Medición (R). Representa la incertidumbre de nuestra medición (qué tan ruidoso es nuestro detector).
        # Es una matriz 2x2 porque nuestra medición (centroide) es 2D.
        self.kf.R = np.eye(2, dtype=np.float32) * 10

        # Matriz de Covarianza del Ruido de Proceso (Q). Representa la incertidumbre en el modelo de movimiento (el objeto podría acelerar, etc.).
        self.kf.Q = np.eye(4, dtype=np.float32) * 0.1

        # Vector de Estado Inicial (x). Es nuestra mejor suposición del estado inicial del objeto.
        # [posición_x, posición_y, velocidad_x, velocidad_y]. Se inicializa con el centroide de la primera detección y velocidad cero.
        self.kf.x = np.array([centro_clase_1[0], centro_clase_1[1], 0, 0], dtype=np.float32)

        # Guarda una copia del último estado estimado. Útil si hay oclusiones.
        self.kf.lastResult = self.kf.x.copy()

        # Contador para saber cuántos frames han pasado desde la última vez que este tracker fue asociado con una detección.
        self.time_since_update = 0

    def predict(self):
        """Paso de Predicción del Filtro de Kalman."""
        # Predice el siguiente estado usando el modelo de movimiento. x_predicho = G * x_actual.
        self.kf.x = np.dot(self.kf.G, self.kf.x)
        # Predice la incertidumbre del nuevo estado. P_predicho = G * P_actual * G^T + Q.
        self.kf.P = np.dot(self.kf.G, np.dot(self.kf.P, self.kf.G.T)) + self.kf.Q
        # Guarda la predicción actual.
        self.kf.lastResult = self.kf.x.copy()
        # Devuelve solo la posición predicha [x, y], que es lo que se usará para la asociación.
        return self.kf.lastResult[0:2]

    def update(self, z, flag):
        """Paso de Actualización (Corrección) del Filtro de Kalman."""
        # Resetea el contador porque acabamos de recibir una actualización (o la ausencia de una).
        self.time_since_update = 0
        # Guarda una copia de la covarianza predicha antes de modificarla.
        P_minus = self.kf.P.copy()

        # --- Cálculo de la Ganancia de Kalman (K) ---
        # La ganancia de Kalman determina cuánto peso le damos a la nueva medición en comparación con la predicción.
        # K = P_predicho * C^T * inv(C * P_predicho * C^T + R)
        aux = np.dot(self.kf.C, np.dot(P_minus, self.kf.C.T)) + self.kf.R
        self.kf.K = np.dot(P_minus, np.dot(self.kf.C.T, np.linalg.inv(aux)))

        if flag:  # Si `flag` es True, significa que este tracker FUE asociado con una detección.
            # Convierte la medición (el centroide de la detección) a un array de numpy.
            medicion = np.array(z, dtype=np.float32)
            # Calcula la innovación (o residuo): la diferencia entre la medición real y la medición predicha.
            # innovacion = medicion_real - C * estado_predicho
            innovacion = medicion - np.dot(self.kf.C, self.kf.x)
            # Corrige el estado predicho usando la ganancia de Kalman y la innovación.
            # estado_nuevo = estado_predicho + K * innovacion
            self.kf.x = self.kf.x + np.dot(self.kf.K, innovacion)
        else:  # Si `flag` es False, el tracker NO fue asociado (el objeto está ocluido o desapareció).
            # No hay nueva medición, así que no se puede corregir el estado. Se confía en la predicción.
            pass  # No se hace nada, el estado `self.kf.x` se queda con el valor del paso `predict()`.

        # Actualiza la covarianza del error de estimación después de la corrección.
        # P_nuevo = (I - K * C) * P_predicho
        I = np.eye(4, dtype=np.float32)  # Matriz identidad 4x4.
        self.kf.P = np.dot(I - np.dot(self.kf.K, self.kf.C), P_minus)

        # Guarda el estado final corregido.
        self.kf.lastResult = self.kf.x.copy()
        return self.kf.lastResult


#######################################################################################################################
# --- ESTADO GLOBAL Y CONFIGURACIÓN DE VISUALIZACIÓN ---
#######################################################################################################################

# Diccionario para mantener los trackers activos. La clave es el ID del tracker y el valor es el objeto KalmanBoxTracker.
ACTIVE_TRACKERS = {}
# Contador para asignar un ID único a cada nuevo tracker.
next_tracker_id = 0

# TODO: Toda esta sección de colores es para visualización. El tracking funcionaría igual si todo se dibujara en un solo color.
NUM_CLASSES = len(class_labels)  # Calcula el número de clases que nos interesan.
COLOR_MAP = plt.get_cmap('hsv', NUM_CLASSES)  # Obtiene un mapa de colores "hsv" de Matplotlib.
# Crea un diccionario que asocia cada ID de clase a un color único en formato RGB (0-255).
CLASS_COLORS = {i: tuple(int(c * 255) for c in COLOR_MAP(i)[:3]) for i in range(NUM_CLASSES)}
CLASS_COLORS['Unknown'] = (128, 128, 128)  # Asigna un color gris para clases desconocidas.


# --- FUNCIONES DE AYUDA ---

# Devuelve el nombre de una clase a partir de su ID.
def get_class_name_by_id(class_id):
    for name, idx in class_labels.items():
        if idx == class_id: return name
    return "Unknown"


# Calcula el centroide (punto central) de una caja delimitadora (bounding box).
def create_centroid(bounding_box):
    x1, y1, x2, y2 = bounding_box
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2])


# Recorre una lista de detecciones y añade el campo 'centroid' a cada una.
def process_object_detections(od_list):
    for obj in od_list:
        bbox = obj.get('bbox', [])
        if len(bbox) == 4:
            obj['centroid'] = create_centroid(bbox)
    return od_list


#######################################################################################################################
# --- LÓGICA PRINCIPAL DEL TRACKING ---
#######################################################################################################################
def track_objects_custom_kalman(frame_objects, max_age=5):
    global ACTIVE_TRACKERS, next_tracker_id  # Declara que vamos a modificar las variables globales.

    # Filtra las detecciones del frame actual para quedarnos solo con las clases que queremos trackear (persona y plato).
    detections_to_track = [obj for obj in frame_objects if obj.get('objectClass') in [0, 4]]

    # --- PASO 1: PREDICCIÓN ---
    # Para cada tracker activo, predecimos su nueva posición.
    predictions = []  # Lista para guardar las posiciones [x,y] predichas.
    trackers_to_associate = []  # Lista para guardar los objetos tracker correspondientes.
    for tracker_id, tracker in list(ACTIVE_TRACKERS.items()):
        predicted_pos = tracker.predict()  # Llama al método predict del tracker.
        predictions.append(predicted_pos)
        trackers_to_associate.append(tracker)
        tracker.time_since_update += 1  # Incrementa el contador de "no actualización".

        # Guarda la predicción en el propio objeto tracker para poder dibujarla más tarde.
        tracker.predicted_pos = tracker.kf.lastResult[0:2]

        # Elimina trackers que no han sido asociados por demasiados frames (`max_age`).
        if tracker.time_since_update > max_age:
            del ACTIVE_TRACKERS[tracker_id]

    if not detections_to_track:
        # Si no hay detecciones en este frame, actualizamos todos los trackers como "ocluidos".
        for tracker in trackers_to_associate:
            tracker.update(None, flag=False)  # Llama a update sin medición.
        return  # Termina la función para este frame.

    # --- PASO 2: ASOCIACIÓN ---
    # Emparejar las predicciones de los trackers con las detecciones actuales.
    # Crea una matriz de costos. Las filas son los trackers, las columnas son las detecciones.
    cost_matrix = np.zeros((len(predictions), len(detections_to_track)))
    # Rellena la matriz con la distancia Euclidiana entre cada predicción y cada detección.
    for t, pred_pos in enumerate(predictions):
        for d, det_obj in enumerate(detections_to_track):
            cost_matrix[t, d] = np.linalg.norm(pred_pos - det_obj['centroid'])

    # Resuelve el problema de asignación para encontrar los emparejamientos óptimos que minimicen el costo total.
    tracker_indices, detection_indices = linear_sum_assignment(cost_matrix)

    # Filtra los emparejamientos para descartar aquellos cuya distancia es demasiado grande.
    matched_indices = []
    max_distance = 150.0  # Umbral de distancia en píxeles.
    for t_idx, d_idx in zip(tracker_indices, detection_indices):
        if cost_matrix[t_idx, d_idx] < max_distance:
            matched_indices.append((t_idx, d_idx))

    # --- PASO 3: ACTUALIZACIÓN ---

    # Trackers que SÍ encontraron correspondencia (match).
    matched_tracker_idxs = {t_idx for t_idx, d_idx in matched_indices}  # Conjunto de índices de trackers emparejados.
    for t_idx, d_idx in matched_indices:
        tracker = trackers_to_associate[t_idx]  # El objeto tracker.
        detection = detections_to_track[d_idx]  # La detección emparejada.

        # Llama a update con la nueva medición (el centroide) y `flag=True`.
        tracker.update(detection['centroid'], flag=True)

        # Asigna el ID del tracker a la detección para poder visualizarlo.
        # Esta línea es un poco compleja: busca el ID (clave) del tracker (valor) en el diccionario global.
        detection['tracker_id'] = list(ACTIVE_TRACKERS.keys())[list(ACTIVE_TRACKERS.values()).index(tracker)]
        detection['predicted_pos'] = tracker.predicted_pos  # Guarda también la predicción para dibujarla.

    # Trackers que NO encontraron correspondencia (oclusión).
    for t_idx, tracker in enumerate(trackers_to_associate):
        if t_idx not in matched_tracker_idxs:  # Si el índice del tracker no está en los emparejados...
            tracker.update(None, flag=False)  # ...actualízalo como ocluido.

    # Detecciones que NO encontraron correspondencia (nuevos objetos).
    unmatched_detection_idxs = set(range(len(detections_to_track))) - {d_idx for t_idx, d_idx in matched_indices}
    for d_idx in unmatched_detection_idxs:
        detection = detections_to_track[d_idx]  # La detección sin tracker.
        new_tracker = KalmanBoxTracker(detection['centroid'])  # Crea un nuevo tracker para ella.
        ACTIVE_TRACKERS[next_tracker_id] = new_tracker  # Añádelo al diccionario de trackers activos.
        detection['tracker_id'] = next_tracker_id  # Asigna el nuevo ID a la detección.
        next_tracker_id += 1  # Incrementa el contador de IDs para el próximo objeto nuevo.


#######################################################################################################################
# --- FUNCIONES DE VISUALIZACIÓN Y BUCLE PRINCIPAL ---
#######################################################################################################################

# TODO: Esta función imprime información en la consola. Es útil para depurar pero no es necesaria para la visualización gráfica.
def print_info_frame(info_frame, frame_index):
    # ... (código para imprimir detalles en la terminal)
    pass


def draw_interface(image_bgr, od_frame_list):
    # Dibuja sobre la imagen recibida (que está en formato BGR de OpenCV).
    for obj in od_frame_list:
        bbox = obj.get('bbox', [])
        tracker_id = obj.get('tracker_id')

        if len(bbox) == 4:
            x1, y1, x2, y2 = [int(c) for c in bbox]  # Convierte coordenadas a enteros.
            # Obtiene el color según la clase del objeto. NOTA: Los colores están en RGB. OpenCV los interpretará como BGR.
            color = CLASS_COLORS.get(obj.get('objectClass'), (128, 128, 128))
            # Dibuja el rectángulo (caja delimitadora).
            cv2.rectangle(image_bgr, (x1, y1), (x2, y2), color, 2)

            # Si el objeto tiene un ID de tracker, lo dibuja.
            if tracker_id is not None:
                id_color = CLASS_COLORS.get(tracker_id % NUM_CLASSES, (255, 255, 255))
                cv2.putText(image_bgr, f"ID: {tracker_id}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, id_color, 2)

        if tracker_id is not None:
            # Dibuja el centroide medido (detección real) como un círculo ROJO (0,0,255 en BGR).
            if 'centroid' in obj:
                cx, cy = [int(c) for c in obj['centroid']]
                cv2.circle(image_bgr, (cx, cy), 7, (0, 0, 255), -1)

            # Dibuja la posición predicha por el filtro como un círculo MAGENTA (255,0,255 en BGR).
            if 'predicted_pos' in obj and obj['predicted_pos'] is not None:
                px, py = [int(c) for c in obj['predicted_pos']]
                cv2.circle(image_bgr, (px, py), 7, (255, 0, 255), -1)
    
    # --- NUEVO: dibujar el tablero en los frames overlay ---
    image_bgr = draw_table_edges(image_bgr, TABLE_POLY, color=(0, 255, 255), thickness=2)

    return image_bgr  # Devuelve la imagen con los dibujos.

def export_tracks(all_frame_data, frame_indices):
    """
    Recorre all_frame_data y frame_indices para construir las trayectorias
    de todos los tracker_id (separadas por clase objectClass) y:
      - Guarda un CSV ancho por clase: ID_XX_trajectory_cam1.csv
      - Guarda un PNG 2D por clase:   ID_XX_trajectory_line_cam1.png
    """
    # cid -> { track_label -> [(frame_index, cx, cy), ...] }
    tracks_by_class = {}

    for frame_index in frame_indices:
        if not (0 <= frame_index < len(all_frame_data)):
            continue
        od_list = all_frame_data[frame_index].get("od", [])
        for obj in od_list:
            if "tracker_id" not in obj:
                continue
            cx_cy = obj.get("centroid")
            if cx_cy is None or len(cx_cy) != 2:
                continue
            cid = obj.get("objectClass", -1)
            if cid is None:
                continue

            cx, cy = float(cx_cy[0]), float(cx_cy[1])
            tid_numeric = obj["tracker_id"]
            # Etiqueta de track para CSV / legend
            track_label = f"T{tid_numeric:02d}"

            tracks_by_class.setdefault(cid, {}).setdefault(track_label, []).append(
                (int(frame_index), cx, cy)
            )

    if not tracks_by_class:
        print("[INFO] export_tracks: no se han encontrado tracks con tracker_id.")
        return

    for cid, tracks in tracks_by_class.items():
        # Ordenar puntos de cada track por frame
        for tl in tracks:
            tracks[tl].sort(key=lambda t: t[0])

        # Construir mapa frame -> {track_label: (cx,cy)}
        frames_map = {}
        for tl, pts in tracks.items():
            for fr, cx, cy in pts:
                frames_map.setdefault(fr, {})[tl] = (cx, cy)

        frames_sorted = sorted(frames_map.keys())
        track_labels = sorted(tracks.keys())

        base_prefix = CLASS_ID_PREFIX.get(cid, f"ID_{cid:02d}")

        # === CSV ancho: frame_index + columnas Txx_cx, Txx_cy ===
        csv_path = os.path.join(OUTPUT_DIR, f"{base_prefix}_trajectory_cam1.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            headers = ["frame_index"]
            for tl in track_labels:
                headers += [f"{tl}_cx", f"{tl}_cy"]
            writer.writerow(headers)

            for fr in frames_sorted:
                row = [fr]
                row_tracks = frames_map.get(fr, {})
                for tl in track_labels:
                    if tl in row_tracks:
                        cx, cy = row_tracks[tl]
                        row += [cx, cy]
                    else:
                        row += ["", ""]
                writer.writerow(row)

        print(f"[OK] CSV clase {cid}: {csv_path}")

        # === PNG 2D: todas las trayectorias de esta clase ===
        png_path = os.path.join(OUTPUT_DIR, f"{base_prefix}_trajectory_line_cam1.png")
        try:
            plt.figure()
            ax = plt.gca()

            # Tablero de referencia
            _plot_table_poly(ax, TABLE_POLY,
                             edgecolor='orange',
                             linewidth=1.8,
                             facecolor='none',
                             linestyle='-',
                             alpha=0.9,
                             annotate=False,
                             zorder=0)

            for tl in track_labels:
                xs = [p[1] for p in tracks[tl]]
                ys = [p[2] for p in tracks[tl]]
                if xs and ys:
                    plt.plot(xs, ys, linewidth=1.5, label=tl)

            if PLOTS_MATCH_IMAGE_Y:
                ax.invert_yaxis()

            plt.title(f"{base_prefix} — tracks (cx,cy)")
            plt.xlabel("cx (px)")
            plt.ylabel("cy (px)")
            plt.gca().set_aspect("equal", adjustable="box")
            plt.grid(True, linestyle="--", alpha=0.3)
            if len(track_labels) > 0:
                plt.legend(fontsize=8, ncol=2)

            plt.savefig(png_path, bbox_inches="tight", dpi=150)
            plt.close()
            print(f"[OK] PNG clase {cid}: {png_path}")
        except Exception as e:
            print(f"[WARN] export_tracks plot (class {cid}): {e}")




def build_image(frame_index, path_imgs):
    # Construye el nombre del archivo de imagen (ej: "002600.png").
    image_file = f"{frame_index:06d}.png"
    # Une la ruta de la carpeta con el nombre del archivo para obtener la ruta completa.
    image_path = os.path.join(path_imgs, image_file)
    # Lee la imagen desde el disco usando OpenCV. La imagen se carga en formato BGR.
    image = cv2.imread(image_path)
    if image is None: print(f"Error: Could not load image at {image_path}")
    return image


# Función principal que orquesta todo el proceso.
def process_and_visualize(ruta_json, frame_indices, path_imgs, pause):
    try:
        # Abre y lee el archivo JSON con todas las detecciones.
        with open(ruta_json, 'r') as archivo:
            datos = json.load(archivo)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"Error: {e}")
        return

    # Extrae la lista de frames del JSON.
    all_frame_data = datos.get("frames", [])
    if not all_frame_data:
        print("Error: JSON file does not contain a 'frames' list.")
        return

    # Pre-procesamiento: añade centroides a todas las detecciones de todos los frames antes de empezar.
    for info_frame in all_frame_data:
        info_frame["od"] = process_object_detections(info_frame.get("od", []))

    # Bucle principal que itera sobre los frames que queremos analizar.
    for frame_index in frame_indices:
        # Comprueba que el índice del frame sea válido.
        if not (0 <= frame_index < len(all_frame_data)):
            continue

        info_frame = all_frame_data[frame_index]  # Obtiene los datos del frame actual.
        frame_objects = info_frame.get("od", [])  # Obtiene la lista de objetos detectados.

        # Llama a la función principal de tracking para este frame.
        track_objects_custom_kalman(frame_objects)

        # TODO: Llamada a la función que imprime en consola.
        print_info_frame(info_frame, frame_index)

        image = build_image(frame_index, path_imgs)  # Carga la imagen del frame actual.
        if image is None: continue

        # Llama a la función de dibujo. `image` está en BGR, que es lo que `draw_interface` espera.
        image_with_drawings = draw_interface(image, frame_objects)

        # Añade el número de frame sobre la imagen usando OpenCV.
        cv2.putText(image_with_drawings, f"Frame: {frame_index}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)  # Color verde.

        # --- NUEVO: guardar frame con overlay ---
        frames_dir = os.path.join(OUTPUT_DIR, "frames_overlay")
        os.makedirs(frames_dir, exist_ok=True)
        out_path = os.path.join(frames_dir, f"{frame_index:06d}.png")
        cv2.imwrite(out_path, image_with_drawings)


        # Muestra la imagen en una ventana de OpenCV llamada 'Tracking'.
        cv2.imshow('Tracking', image_with_drawings)

        # Espera un tiempo (la `pausa` en milisegundos). Crucial para que la ventana se actualice.
        # También captura si se presiona una tecla.
        key = cv2.waitKey(int(pause * 1000)) & 0xFF
        if key == ord('q'):  # Si la tecla presionada es 'q',
            break  # rompe el bucle y termina el programa.

    
    # Al salir del bucle, exportar trayectorias a CSV + PNG
    export_tracks(all_frame_data, frame_indices)

    # Cierra todas las ventanas de OpenCV.
    cv2.destroyAllWindows()
    print("\n--- Analysis Complete ---")

# --- BLOQUE DE EJECUCIÓN PRINCIPAL ---
if __name__ == '__main__':  # Este código solo se ejecuta si el script es el programa principal.
    # Define las rutas y parámetros para la ejecución.
    route_json_OD = "C:/TFGRepos/tfg_kalmanFilter/DATA/EYEFUL/EYEFULDB-labeling/pred_JSON/C013_AMC-20230414/TAB-101748/cam1_KZ1/20230414-101748-C013_AMC-TAB-0000-cam1_KZ1-OD.json"
    route_json_imag = "C:/TFGRepos/tfg_kalmanFilter/DATA/EYEFUL/EYEFULDB-DIST-INSERT/C013_AMC-20230414/TAB-101748/cam1_KZ1/rgb-l"
    #route_json_OD = "/dbs/EYEFUL/EYEFULDB-labeling/pred_JSON/C013_AMC-20230414/TAB-101748/cam1_KZ1/20230414-101748-C013_AMC-TAB-0000-cam1_KZ1-OD.json"
    #route_json_imag = "/dbs/EYEFUL/EYEFULDB-DIST-INSERT/C013_AMC-20230414/TAB-101748/cam1_KZ1/rgb-l"

    k_inicial = 0000  # Frame de inicio.
    k_final = 5000  # Frame final.
    n_k = 10  # Paso (analizar cada 10 frames).
    pause = 0.01  # Pausa en segundos entre frames.

    # Crea la lista de índices de frames a procesar.
    frame_indices = list(range(k_inicial, k_final + 1, n_k))
    print("Frames to be analyzed:", frame_indices)

    # Llama a la función principal para iniciar todo el proceso.
    process_and_visualize(route_json_OD, frame_indices, route_json_imag, pause)