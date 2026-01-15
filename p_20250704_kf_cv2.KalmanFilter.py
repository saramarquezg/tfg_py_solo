import os
import cv2
import json
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
import numpy as np
from scipy.optimize import linear_sum_assignment

import csv  # <--- para exportar a Excel/CSV

# Carpeta de salida específica para este experimento
OUTPUT_DIR = "trajectories_cam1_TAB_p_20250704"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Para que las gráficas tengan el eje Y como la imagen
PLOTS_MATCH_IMAGE_Y = True


# --- POLÍGONO TABLERO (en coords de imagen) ---
TABLE_POLY = np.array([
    [770.0, 576.3],     #-> V0
    [1054.1, 383.6],    #-> V1
    [1259.7, 435.7],    #-> V2
    [996.3, 680.5]      #-> V3
], dtype=np.float32)

def draw_table_edges(image_rgb,
                     poly_np=TABLE_POLY,
                     color=(0, 255, 255),
                     thickness=2):
    """
    Dibuja el contorno del tablero TABLE_POLY en la imagen (OpenCV).
    """
    if poly_np is None or len(poly_np) < 2:
        return image_rgb

    img = image_rgb.copy()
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
    """
    Dibuja TABLE_POLY en el eje ax (coordenadas de píxel: cx, cy)
    para las gráficas 2D.
    """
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



# --- Initial Configuration ---
class_labels = {
   "person": 0,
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


# --- KALMAN: Clase envoltorio para el Filtro de Kalman de OpenCV ---
class KalmanTracker:
    """
    Clase simplificada para manejar un Filtro de Kalman por objeto.
    El estado es [x, y, vx, vy] (posición y velocidad).
    La medición es [x, y] (solo posición).
    """

    def __init__(self, initial_pos):
        # Inicializar el filtro de Kalman con 4 estados y 2 mediciones
        self.kf = cv2.KalmanFilter(4, 2)
        # Matriz de medición: solo observamos la posición (x, y)
        self.kf.measurementMatrix = np.array([[1, 0, 0, 0], 
                                              [0, 1, 0, 0]], np.float32)
        # Matriz de transición: define cómo evoluciona el estado
        # x_k = x_{k-1} + dt*vx_{k-1}, y_k = y_{k-1} + dt*vy_{k-1}
        dt = 1.0  # Delta de tiempo (1 frame)
        self.kf.transitionMatrix = np.array([[1, 0, dt, 0], 
                                             [0, 1, 0, dt], 
                                             [0, 0, 1, 0], 
                                             [0, 0, 0, 1]], np.float32)
        # Ruido del proceso y de la medición (ajustables)
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.5

        # Inicializar el estado con la posición inicial y velocidad cero
        self.kf.statePost = np.array([initial_pos[0], initial_pos[1], 0, 0], np.float32)
        self.kf.errorCovPost = np.eye(4, dtype=np.float32)

    def predict(self):
        """Devuelve la posición predicha [x, y]"""
        prediction = self.kf.predict()
        return prediction[0:2].flatten()

    def update(self, measurement):
        """Corrige el filtro con una nueva medición [x, y]"""
        self.kf.correct(np.array(measurement, np.float32).reshape(2, 1))


# --- KALMAN: Diccionario global para almacenar los trackers activos ---
ACTIVE_TRACKERS = {}
next_tracker_id = 0    # contador global

NUM_CLASSES = len(class_labels)
COLOR_MAP = plt.get_cmap('hsv', NUM_CLASSES)
CLASS_COLORS = {
    i: tuple(int(c * 255) for c in COLOR_MAP(i)[:3])
    for i in range(NUM_CLASSES)
}
CLASS_COLORS['Unknown'] = (128, 128, 128)


# --- Helper and Analysis Functions ---

def get_class_name_by_id(class_id):
    for name, idx in class_labels.items():
        if idx == class_id:
            return name
    return "Unknown"


def create_centroid(bounding_box):
    x1, y1, x2, y2 = bounding_box
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    return np.array([cx, cy])


def position_analysis(bbox):
    centroid = create_centroid(bbox)
    module = np.linalg.norm(centroid)
    return centroid, module


def calculate_speed(current_centroid, former_centroid, current_frame, former_frame):
    delta_position = current_centroid - former_centroid
    delta_frames = current_frame - former_frame
    if delta_frames == 0:
        return np.array([0.0, 0.0])
    speed = delta_position / delta_frames
    return speed


def process_object_detections(od_list, frame_index):
    for i, obj in enumerate(od_list):
        bbox = obj.get('bbox', [])
        if len(bbox) == 4:
            centroid, module = position_analysis(bbox)
            obj['centroid'] = centroid
            obj['module'] = module
            obj['id'] = f"{frame_index}-{i}"
    return od_list


# La función de emparejamiento óptimo no necesita cambios, es genérica
def find_optimal_pairings(peers_to_match, candidates, max_distance=150.0):
    if not peers_to_match or not candidates:
        return {}
    num_peers = len(peers_to_match)
    num_candidates = len(candidates)
    cost_matrix = np.zeros((num_peers, num_candidates))
    for i in range(num_peers):
        for j in range(num_candidates):
            dist = np.linalg.norm(peers_to_match[i]['centroid'] - candidates[j]['centroid'])
            cost_matrix[i, j] = dist
    peer_indices, candidate_indices = linear_sum_assignment(cost_matrix)
    pairings = {}
    for peer_idx, candidate_idx in zip(peer_indices, candidate_indices):
        if cost_matrix[peer_idx, candidate_idx] < max_distance:
            peer = peers_to_match[peer_idx]
            candidate = candidates[candidate_idx]
            pairings[peer['id']] = candidate
    return pairings


# MODIFICADO: Esta función ahora calcula el movimiento hacia adelante.
# Su propósito es tomar los objetos del fotograma actual y posterior, y actualizar
# los objetos del fotograma POSTERIOR con los datos de movimiento.

# --- KALMAN: Función de seguimiento modificada para usar Kalman ---
def track_objects_forward(current_frame_objects, posterior_frame_objects, current_frame_idx, posterior_frame_idx):
    """
    Usa el Filtro de Kalman para predecir y el algoritmo Húngaro para asociar.
    Actualiza los objetos del fotograma POSTERIOR con los datos de seguimiento.
    """
    global ACTIVE_TRACKERS

    # --- 1. Predicción ---
    # Para cada tracker activo, predecimos su siguiente posición.
    predictions = {}
    for obj_id, tracker in ACTIVE_TRACKERS.items():
        predictions[obj_id] = tracker.predict()

    # --- 2. Asociación ---
    # Agrupamos por clase para realizar la asociación.
    objects_by_class_current = {cid: [] for cid in class_labels.values()}
    for obj in current_frame_objects: objects_by_class_current.setdefault(obj.get('objectClass'), []).append(obj)

    objects_by_class_posterior = {cid: [] for cid in class_labels.values()}
    for obj in posterior_frame_objects: objects_by_class_posterior.setdefault(obj.get('objectClass'), []).append(obj)

    # --- 3. Corrección e Inicialización de Nuevos Trackers ---
    new_active_trackers = {}  # Para almacenar los trackers que seguirán activos en el siguiente frame.

    for class_id, posterior_peers in objects_by_class_posterior.items():
        current_candidates = objects_by_class_current.get(class_id, [])
        if not posterior_peers:
            continue

        # Encontramos los pares óptimos entre los objetos posteriores y los candidatos actuales
        matched_pairs = find_optimal_pairings(posterior_peers, current_candidates, max_distance=150.0)

        for posterior_obj in posterior_peers:
            matched_current_obj = matched_pairs.get(posterior_obj['id'])

            if matched_current_obj:
                # --- Objeto con correspondencia (continuación de un track) ---
                current_obj_id = matched_current_obj['id']
                if current_obj_id in ACTIVE_TRACKERS:
                    tracker = ACTIVE_TRACKERS[current_obj_id]

                    # Guardamos la predicción en el objeto para poder dibujarla
                    posterior_obj['predicted_pos'] = predictions.get(current_obj_id)

                    # Actualizamos (corregimos) el tracker con la posición real medida
                    tracker.update(posterior_obj['centroid'])

                    # Guardamos la información de movimiento
                    posterior_obj['former_centroid'] = matched_current_obj['centroid']
                    posterior_obj['speed'] = calculate_speed(posterior_obj['centroid'], matched_current_obj['centroid'],
                                                             posterior_frame_idx, current_frame_idx)

                    # Pasamos el tracker al nuevo ID del objeto para el siguiente fotograma
                    new_active_trackers[posterior_obj['id']] = tracker
            else:
                # --- Objeto sin correspondencia (nuevo track) ---
                tracker = KalmanTracker(posterior_obj['centroid'])
                new_active_trackers[posterior_obj['id']] = tracker

    # Actualizamos la lista de trackers activos, eliminando los que se han perdido
    ACTIVE_TRACKERS = new_active_trackers


# --- Visualization and Main Loop ---

def print_info_frame(info_frame, frame_index):
    # ... (Sin cambios en esta función)
    od_frame_index = info_frame.get("od", [])
    print(f"\n🟦 Frame index: {frame_index} — Detected {len(od_frame_index)} object(s):")
    # ... (resto de la función igual)
    class_counts = {}
    for obj in od_frame_index:
        class_name = get_class_name_by_id(obj.get("objectClass"))
        class_counts[class_name] = class_counts.get(class_name, 0) + 1
    print(" Object counts by class:  ")
    for class_name, count in class_counts.items():
        print(f"  - {class_name}: {count}")
    print("\n Object details:")
    for obj in od_frame_index:
        # ... (resto de la función igual)
        obj_class_id = obj.get("objectClass", -1)
        obj_class_name = get_class_name_by_id(obj_class_id)
        bbox = obj.get("bbox", [])
        conf = obj.get("conf", 0)
        centroid = obj.get("centroid", np.array([np.nan, np.nan]))
        module = obj.get("module", np.nan)
        speed = obj.get("speed", np.array([np.nan, np.nan]))
        info_str = (
            f"  🔹 Class: {obj_class_id:>2} ({obj_class_name}) - ID: {obj.get('id', 'N/A')}\n"
            f"     BBox: {bbox}\n"
            f"     Confidence: {conf:.2f}\n"
            f"     Centroid: [{centroid[0]:.1f}, {centroid[1]:.1f}]\n"
            f"     Module: {module:.1f}\n"
            f"     Speed (px/fr): [{speed[0]:.1f}, {speed[1]:.1f}]"
        )
        print(info_str)


# --- KALMAN: Modificada para dibujar la predicción ---
def draw_interface(image_rgb, od_frame_index_sorted):
    """Dibuja bboxes, centroides, trayectorias y predicciones de Kalman."""
    for obj in od_frame_index_sorted:
        # Dibujo de BBox con color de clase
        bbox = obj.get('bbox', [])
        if len(bbox) == 4:
            x1, y1, x2, y2 = [int(coord) for coord in bbox]
            box_color = CLASS_COLORS.get(obj.get('objectClass'), CLASS_COLORS['Unknown'])
            cv2.rectangle(image_rgb, (x1, y1), (x2, y2), box_color, 2)

        # Dibujo de centroide e ID
        if 'centroid' in obj:
            cx, cy = int(obj['centroid'][0]), int(obj['centroid'][1])
            cv2.circle(image_rgb, (cx, cy), 7, (255, 0, 0), -1) # Centroide real (medición) en Rojo
            cv2.putText(image_rgb, obj.get('id', ''), (cx + 10, cy + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Dibujo de trayectoria
        if 'former_centroid' in obj:
            fcx, fcy = int(obj['former_centroid'][0]), int(obj['former_centroid'][1])
            ccx, ccy = int(obj['centroid'][0]), int(obj['centroid'][1])
            cv2.line(image_rgb, (fcx, fcy), (ccx, ccy), (255, 255, 0), 2) # Trayectoria en Cian

        # Dibujo de la predicción de Kalman
        if 'predicted_pos' in obj and obj['predicted_pos'] is not None:
            px, py = int(obj['predicted_pos'][0]), int(obj['predicted_pos'][1])
            cv2.circle(image_rgb, (px, py), 7, (255, 0, 255), -1) # Predicción en Magenta
            # Línea desde predicción a medición para ver el error
            ccx, ccy = int(obj['centroid'][0]), int(obj['centroid'][1])
            cv2.line(image_rgb, (px, py), (ccx, ccy), (255, 165, 0), 1) # Línea de corrección en Naranja
    
    # === NUEVO: dibujar el tablero en cada frame overlay ===
    image_rgb = draw_table_edges(image_rgb, TABLE_POLY, color=(0, 255, 255), thickness=2)
   
    return image_rgb

def export_person_tracks(all_frame_data, frame_indices):
    """
    Reconstruye las trayectorias de la PERSONA (objectClass == 0) usando
    los centroides y former_centroid que ya ha rellenado el tracking,
    y exporta:
      - CSV ancho: ID_00_person_tracks_cam1.csv
      - PNG 2D:    ID_00_person_tracks_line_cam1.png
    en la carpeta OUTPUT_DIR = 'p_20250704'.
    """

    # Mapa: track_id -> lista de (frame_index, cx, cy)
    person_tracks = {}
    # Mapa auxiliar: (frame_index, det_id) -> track_id
    det2track = {}
    next_tid = 1

    if not frame_indices:
        print("[INFO] export_person_tracks: frame_indices vacío.")
        return

    # Recorremos frames en el mismo orden en que hiciste el tracking (frame_indices)
    for idx, frame_idx in enumerate(frame_indices):
        if not (0 <= frame_idx < len(all_frame_data)):
            continue

        od_list = all_frame_data[frame_idx].get("od", [])
        persons = [o for o in od_list if o.get("objectClass") == 0]

        for obj in persons:
            cx_cy = obj.get("centroid")
            if cx_cy is None or len(cx_cy) != 2:
                continue

            cx, cy = float(cx_cy[0]), float(cx_cy[1])
            det_id = obj.get("id")
            key = (frame_idx, det_id)

            # Decidir track_id para esta detección
            if idx == 0 or "former_centroid" not in obj:
                # Primer frame o no hay enlace con frame anterior -> nuevo track
                track_id = f"T{next_tid:02d}"
                next_tid += 1
            else:
                # Intentamos enlazar con el frame anterior de frame_indices
                prev_frame_idx = frame_indices[idx - 1]
                if 0 <= prev_frame_idx < len(all_frame_data):
                    prev_od = all_frame_data[prev_frame_idx].get("od", [])
                    prev_persons = [p for p in prev_od if p.get("objectClass") == 0]
                else:
                    prev_persons = []

                fc = obj.get("former_centroid", None)
                track_id = None
                if fc is not None and len(prev_persons) > 0:
                    fc = np.array(fc, dtype=float)
                    best_prev = None
                    best_dist = None
                    for pobj in prev_persons:
                        pc = pobj.get("centroid")
                        if pc is None:
                            continue
                        pc = np.array(pc, dtype=float)
                        d = float(np.linalg.norm(pc - fc))
                        if best_dist is None or d < best_dist:
                            best_dist = d
                            best_prev = pobj
                    # Si encontramos un padre suficientemente cercano, heredamos su track_id
                    if best_prev is not None and best_dist is not None and best_dist < 1e-3:
                        prev_key = (prev_frame_idx, best_prev.get("id"))
                        track_id = det2track.get(prev_key)

                # Si no hemos conseguido heredar track, creamos uno nuevo
                if track_id is None:
                    track_id = f"T{next_tid:02d}"
                    next_tid += 1

            det2track[key] = track_id
            # Guardamos el punto en la trayectoria de ese track
            person_tracks.setdefault(track_id, []).append((int(frame_idx), cx, cy))
            # Opcional: guardarlo también en el propio objeto para depuración
            obj["track_id"] = track_id

    if not person_tracks:
        print("[INFO] export_person_tracks: no se han encontrado tracks de persona.")
        return

    # Ordenar puntos de cada track por frame_index
    for tid in person_tracks:
        person_tracks[tid].sort(key=lambda t: t[0])

    # Construir mapa frame -> {track_id: (cx,cy)} para CSV ancho
    frames_map = {}
    for tid, pts in person_tracks.items():
        for fr, cx, cy in pts:
            frames_map.setdefault(fr, {})[tid] = (cx, cy)

    # Lista ordenada de frames realmente usados (intersección con frame_indices)
    frames_sorted = [fr for fr in frame_indices if fr in frames_map]
    track_ids = sorted(person_tracks.keys())

    # === CSV ancho: frame_index + columnas Txx_cx, Txx_cy ===
    csv_path = os.path.join(OUTPUT_DIR, "ID_00_person_tracks_cam1.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        headers = ["frame_index"]
        for tid in track_ids:
            headers += [f"{tid}_cx", f"{tid}_cy"]
        writer.writerow(headers)

        for fr in frames_sorted:
            row = [fr]
            row_tracks = frames_map.get(fr, {})
            for tid in track_ids:
                if tid in row_tracks:
                    cx, cy = row_tracks[tid]
                    row += [cx, cy]
                else:
                    row += ["", ""]
            writer.writerow(row)

    print(f"[OK] CSV de persona: {csv_path}")

    # === PNG 2D: todas las trayectorias en colores distintos ===
    png_path = os.path.join(OUTPUT_DIR, "ID_00_person_tracks_line_cam1.png")
    try:
        plt.figure()
        ax = plt.gca()

        # --- NUEVO: dibujar el tablero en la gráfica ---
        _plot_table_poly(ax, TABLE_POLY,
                         edgecolor='orange',
                         linewidth=1.8,
                         facecolor='none',
                         linestyle='-',
                         alpha=0.9,
                         annotate=False,
                         zorder=0)

        for tid in track_ids:
            xs = [p[1] for p in person_tracks[tid]]
            ys = [p[2] for p in person_tracks[tid]]
            if xs and ys:
                plt.plot(xs, ys, linewidth=1.5, label=tid)

        if PLOTS_MATCH_IMAGE_Y:
            ax.invert_yaxis()

        plt.title("ID_00 — person tracks (cx,cy)")
        plt.xlabel("cx (px)")
        plt.ylabel("cy (px)")
        plt.gca().set_aspect("equal", adjustable="box")
        plt.grid(True, linestyle="--", alpha=0.3)
        if len(track_ids) > 0:
            plt.legend(fontsize=8, ncol=2)

        plt.savefig(png_path, bbox_inches="tight", dpi=150)
        plt.close()
        print(f"[OK] PNG de persona: {png_path}")
    except Exception as e:
        print(f"[WARN] export_person_tracks plot: {e}")




def build_image(frame_index, path_imgs):
    # ... (Sin cambios en esta función)
    image_file = f"{frame_index:06d}.png"
    image_path = os.path.join(path_imgs, image_file)
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load image at {image_path}")
    return image


# MODIFICADO: La función principal ahora tiene 3 pasos: pre-proceso, cálculo de tracking, y visualización.
def process_and_visualize(ruta_json, frame_indices, path_imgs, pause):
    try:
        with open(ruta_json, 'r') as archivo:
            datos = json.load(archivo)
    except FileNotFoundError:
        print(f"Error: JSON file not found at {ruta_json}")
        return
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from {ruta_json}")
        return

    all_frame_data = datos.get("frames", [])
    if not all_frame_data:
        print("Error: JSON file does not contain a 'frames' list.")
        return

    # --- PASO 1: Pre-procesamiento (sin cambios) ---
    # Añade centroides e IDs únicos a todos los objetos en todos los fotogramas.
    print("--- PASO 1: Pre-processing all frames ---")
    for i in range(len(all_frame_data)):
        info_frame = all_frame_data[i]
        od_list = info_frame.get("od", [])
        info_frame["od"] = process_object_detections(od_list, i)
    print("--- Pre-processing complete ---")
    # --- KALMAN: Inicialización de trackers para el primer fotograma ---
    global ACTIVE_TRACKERS
    first_frame_idx = frame_indices[0]
    if 0 <= first_frame_idx < len(all_frame_data):
        for obj in all_frame_data[first_frame_idx].get('od', []):
            ACTIVE_TRACKERS[obj['id']] = KalmanTracker(obj['centroid'])

    # --- NUEVO PASO 2: Cálculo de todo el seguimiento hacia adelante ---
    # Iteramos por todos los fotogramas (excepto el último) y calculamos el movimiento hacia el siguiente.
    print("\n--- PASO 2: Calculating forward tracking for all frames ---")
    for i in range(len(frame_indices) - 1):
        current_frame_idx = frame_indices[i]
        posterior_frame_idx = frame_indices[i + 1]

        # Asegurarnos de que los índices son válidos
        if not (0 <= current_frame_idx < len(all_frame_data) and 0 <= posterior_frame_idx < len(all_frame_data)):
            continue

        current_frame_objects = all_frame_data[current_frame_idx].get('od', [])
        posterior_frame_objects = all_frame_data[posterior_frame_idx].get('od', [])

        # Esta función modificará los objetos en 'posterior_frame_objects' directamente
        track_objects_forward(current_frame_objects, posterior_frame_objects, current_frame_idx, posterior_frame_idx)
    print("--- Tracking calculation complete ---")

    # === NUEVO: exportar trayectorias de la persona (CLASS_ID = 0) ===
    export_person_tracks(all_frame_data, frame_indices)

    # --- PASO 3: Visualización (ahora solo lee los datos ya calculados) ---
    print("\n--- PASO 3: Visualizing results ---")
    plt.ion()
    fig = plt.figure(figsize=(12, 8))

    for frame_index in frame_indices:
        if not (0 <= frame_index < len(all_frame_data)):
            print(f"Error: Frame {frame_index} is out of range.")
            continue

        info_frame = all_frame_data[frame_index]
        od_frame_list = info_frame.get("od", [])

        # La información de movimiento (speed, former_centroid) ya ha sido calculada en el PASO 2
        # y está presente en los objetos de 'od_frame_list'.

        print_info_frame(info_frame, frame_index)

        image = build_image(frame_index, path_imgs)
        if image is None:
            continue

        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_with_drawings = draw_interface(image_rgb, od_frame_list)

        plt.clf()
        plt.imshow(image_with_drawings)
        plt.axis('off')
        plt.title(f"Frame number: {frame_index}", fontsize=10, color='black')
        plt.draw()
        plt.pause(pause)

        # === NUEVO: guardar frame con overlay en p_20250704/frames_overlay ===
        frames_dir = os.path.join(OUTPUT_DIR, "frames_overlay")
        os.makedirs(frames_dir, exist_ok=True)
        out_path = os.path.join(frames_dir, f"{frame_index:06d}.png")
        cv2.imwrite(out_path, cv2.cvtColor(image_with_drawings, cv2.COLOR_RGB2BGR))


    plt.ioff()
    print("\n--- Analysis Complete ---")
    plt.show()


# --- Main Execution Block ---
if __name__ == '__main__':
    # --- Parameters ---
    route_json_OD = "C:/TFGRepos/tfg_kalmanFilter/DATA/EYEFUL/EYEFULDB-labeling/pred_JSON/C013_AMC-20230414/TAB-101748/cam1_KZ1/20230414-101748-C013_AMC-TAB-0000-cam1_KZ1-OD.json"
    route_json_imag = "C:/TFGRepos/tfg_kalmanFilter/DATA/EYEFUL/EYEFULDB-DIST-INSERT/C013_AMC-20230414/TAB-101748/cam1_KZ1/rgb-l"
    #route_json_OD = "/dbs/EYEFUL/EYEFULDB-labeling/pred_JSON/C013_AMC-20230414/TAB-101748/cam1_KZ1/20230414-101748-C013_AMC-TAB-0000-cam1_KZ1-OD.json"
    #route_json_imag = "/dbs/EYEFUL/EYEFULDB-DIST-INSERT/C013_AMC-20230414/TAB-101748/cam1_KZ1/rgb-l"
    k_inicial = 2600
    k_final = 5000
    n_k = 10
    pause = 0.000001

    frame_indices = list(range(k_inicial, k_final + 1, n_k))
    print("Frames to be analyzed:", frame_indices)

    process_and_visualize(route_json_OD, frame_indices, route_json_imag, pause)
