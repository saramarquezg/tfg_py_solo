import os
import cv2
import json
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon  # <--- NUEVO
import numpy as np
from scipy.optimize import linear_sum_assignment
import csv  # <--- NUEVO, para exportar CSV

# --- Initial Configuration ---
class_labels = {
   "person": 0,
   "plate": 4,
}

CLASS_CONFIG = {
    0: {"name": "person", "max_detections": 1},
    4: {"name": "plate", "max_detections": 4},
}

# =========================
# SALIDA Y TABLERO
# =========================

# Carpeta de salida para este experimento
OUTPUT_DIR = "trajectories_cam1_TAB_p_20250921"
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





# --- KALMAN: Clase envoltorio para el Filtro de Kalman de OpenCV ---
class KalmanTracker:
    """
    Clase simplificada para manejar un Filtro de Kalman por objeto.
    El estado es [x, y, vx, vy] (posición y velocidad).
    La medición es [x, y] (solo posición).
    """

    def __init__(self, initial_pos):
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.measurementMatrix = np.array([[1, 0, 0, 0],
                                              [0, 1, 0, 0]], np.float32)
        dt = 1.0  # Delta de tiempo (1 frame)
        self.kf.transitionMatrix = np.array([[1, 0, dt, 0],
                                             [0, 1, 0, dt],
                                             [0, 0, 1, 0],
                                             [0, 0, 0, 1]], np.float32)
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.5
        self.kf.statePost = np.array([initial_pos[0], initial_pos[1], 0, 0], np.float32)
        self.kf.errorCovPost = np.eye(4, dtype=np.float32)

    def predict(self):
        """Devuelve la posición predicha [x, y]"""
        prediction = self.kf.predict()
        return prediction[0:2].flatten()

    def update(self, measurement):
        """Corrige el filtro con una nueva medición [x, y]"""
        self.kf.correct(np.array(measurement, np.float32).reshape(2, 1))


# --- KALMAN: Estructuras globales para los trackers activos ---
# Antes: ACTIVE_TRACKERS era { detection_id : KalmanTracker }
# Ahora: guardamos también un ID de pista (tid) persistente
# === NUEVO ===
ACTIVE_TRACKERS = {}  # { detection_id : {'tracker': KalmanTracker, 'tid': int} }
next_tracker_id = 0   # contador global para asignar IDs de pista estables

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


# --- KALMAN: Función de seguimiento modificada para usar Kalman + tracker_id persistente ---
def track_objects_forward(current_frame_objects, posterior_frame_objects, current_frame_idx, posterior_frame_idx):
    """
    Usa el Filtro de Kalman para predecir y el algoritmo Húngaro para asociar.
    Actualiza los objetos del fotograma POSTERIOR con los datos de seguimiento y un tracker_id estable.
    """
    global ACTIVE_TRACKERS, next_tracker_id

    # --- 1. Predicción ---
    # Para cada tracker activo (clave = id de detección del frame actual),
    # predecimos su siguiente posición.
    predictions = {}  # { current_detection_id : predicted_xy }
    for det_id, tr_info in ACTIVE_TRACKERS.items():
        tracker = tr_info['tracker']
        predictions[det_id] = tracker.predict()

    # --- 2. Asociación ---
    # Agrupamos por clase para realizar la asociación.
    objects_by_class_current = {cid: [] for cid in class_labels.values()}
    for obj in current_frame_objects:
        objects_by_class_current.setdefault(obj.get('objectClass'), []).append(obj)

    objects_by_class_posterior = {cid: [] for cid in class_labels.values()}
    for obj in posterior_frame_objects:
        objects_by_class_posterior.setdefault(obj.get('objectClass'), []).append(obj)

    # --- 3. Corrección e Inicialización de Nuevos Trackers ---
    new_active_trackers = {}  # { posterior_detection_id : {'tracker': ..., 'tid': ...} }

    for class_id, posterior_peers in objects_by_class_posterior.items():
        current_candidates = objects_by_class_current.get(class_id, [])
        if not posterior_peers:
            continue

        # Emparejar objetos del frame posterior con candidatos del frame actual
        matched_pairs = find_optimal_pairings(posterior_peers, current_candidates, max_distance=150.0)

        for posterior_obj in posterior_peers:
            matched_current_obj = matched_pairs.get(posterior_obj['id'])

            if matched_current_obj:
                # --- Objeto con correspondencia (continuación de un track) ---
                current_obj_id = matched_current_obj['id']
                if current_obj_id in ACTIVE_TRACKERS:
                    tr_info = ACTIVE_TRACKERS[current_obj_id]
                    tracker = tr_info['tracker']
                    tid = tr_info['tid']

                    # Guardamos la predicción en el objeto para poder dibujarla
                    posterior_obj['predicted_pos'] = predictions.get(current_obj_id)

                    # Actualizamos (corregimos) el tracker con la posición real medida
                    tracker.update(posterior_obj['centroid'])

                    # Guardamos la información de movimiento
                    posterior_obj['former_centroid'] = matched_current_obj['centroid']
                    posterior_obj['speed'] = calculate_speed(
                        posterior_obj['centroid'], matched_current_obj['centroid'],
                        posterior_frame_idx, current_frame_idx
                    )

                    # === NUEVO: asignar el tracker_id estable al objeto del frame posterior
                    posterior_obj['tracker_id'] = tid

                    # === NUEVO: conservar el mismo tid cuando cambiamos la clave al nuevo id de detección
                    new_active_trackers[posterior_obj['id']] = {'tracker': tracker, 'tid': tid}
            else:
                # --- Objeto sin correspondencia (nuevo track) ---
                tracker = KalmanTracker(posterior_obj['centroid'])
                # === NUEVO: asignar un nuevo tracker_id
                posterior_obj['tracker_id'] = next_tracker_id
                new_active_trackers[posterior_obj['id']] = {'tracker': tracker, 'tid': next_tracker_id}
                next_tracker_id += 1

    # Actualizamos la lista de trackers activos
    ACTIVE_TRACKERS = new_active_trackers


# --- Visualization and Main Loop ---

def print_info_frame(info_frame, frame_index):
    od_frame_index = info_frame.get("od", [])
    print(f"\n🟦 Frame index: {frame_index} — Detected {len(od_frame_index)} object(s):")
    class_counts = {}
    for obj in od_frame_index:
        class_name = get_class_name_by_id(obj.get("objectClass"))
        class_counts[class_name] = class_counts.get(class_name, 0) + 1
    print(" Object counts by class:  ")
    for class_name, count in class_counts.items():
        print(f"  - {class_name}: {count}")
    print("\n Object details:")
    for obj in od_frame_index:
        obj_class_id = obj.get("objectClass", -1)
        obj_class_name = get_class_name_by_id(obj_class_id)
        bbox = obj.get("bbox", [])
        conf = obj.get("conf", 0)
        centroid = obj.get("centroid", np.array([np.nan, np.nan]))
        module = obj.get("module", np.nan)
        speed = obj.get("speed", np.array([np.nan, np.nan]))
        tracker_id = obj.get("tracker_id", None)  # === NUEVO ===
        info_str = (
            f"  🔹 Class: {obj_class_id:>2} ({obj_class_name}) - DetID: {obj.get('id', 'N/A')}  "
            f"TrackID: {tracker_id if tracker_id is not None else '—'}\n"
            f"     BBox: {bbox}\n"
            f"     Confidence: {conf:.2f}\n"
            f"     Centroid: [{centroid[0]:.1f}, {centroid[1]:.1f}]\n"
            f"     Module: {module:.1f}\n"
            f"     Speed (px/fr): [{speed[0]:.1f}, {speed[1]:.1f}]"
        )
        print(info_str)


def draw_interface(image_rgb, od_frame_index_sorted):
    """Dibuja bboxes, centroides, trayectorias y predicciones de Kalman, rotulando con tracker_id."""
    for obj in od_frame_index_sorted:
        # Dibujo de BBox con color de clase
        bbox = obj.get('bbox', [])
        if len(bbox) == 4:
            x1, y1, x2, y2 = [int(coord) for coord in bbox]
            box_color = CLASS_COLORS.get(obj.get('objectClass'), CLASS_COLORS['Unknown'])
            cv2.rectangle(image_rgb, (x1, y1), (x2, y2), box_color, 2)

        # Preparar etiqueta: preferimos tracker_id estable; de lo contrario, id efímero
        label = None
        if 'tracker_id' in obj:
            label = f"ID:{obj['tracker_id']}"
        else:
            label = obj.get('id', '')

        # Dibujo de centroide + etiqueta
        if 'centroid' in obj:
            cx, cy = int(obj['centroid'][0]), int(obj['centroid'][1])
            cv2.circle(image_rgb, (cx, cy), 7, (255, 0, 0), -1)  # Centroide real (medición) en Rojo
            if label:
                cv2.putText(image_rgb, label, (cx + 10, cy - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Dibujo de trayectoria
        if 'former_centroid' in obj:
            fcx, fcy = int(obj['former_centroid'][0]), int(obj['former_centroid'][1])
            ccx, ccy = int(obj['centroid'][0]), int(obj['centroid'][1])
            cv2.line(image_rgb, (fcx, fcy), (ccx, ccy), (255, 255, 0), 2)  # Trayectoria en Cian

        # Dibujo de la predicción de Kalman + etiqueta
        if 'predicted_pos' in obj and obj['predicted_pos'] is not None:
            px, py = int(obj['predicted_pos'][0]), int(obj['predicted_pos'][1])
            cv2.circle(image_rgb, (px, py), 7, (255, 0, 255), -1)  # Predicción en Magenta
            # Línea desde predicción a medición para ver el error
            if 'centroid' in obj:
                ccx, ccy = int(obj['centroid'][0]), int(obj['centroid'][1])
                cv2.line(image_rgb, (px, py), (ccx, ccy), (255, 165, 0), 1)  # Línea de corrección en Naranja
            # Etiqueta también en la predicción
            if label:
                cv2.putText(image_rgb, label, (px + 10, py - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # --- NUEVO: dibujar el tablero en los frames overlay ---
    image_rgb = draw_table_edges(image_rgb, TABLE_POLY, color=(0, 255, 255), thickness=2)



    return image_rgb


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
    image_file = f"{frame_index:06d}.png"
    image_path = os.path.join(path_imgs, image_file)
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load image at {image_path}")
    return image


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

    # --- PASO 1: Pre-procesamiento ---
    print("--- PASO 1: Pre-processing all frames ---")
    for i in range(len(all_frame_data)):
        info_frame = all_frame_data[i]
        od_list = info_frame.get("od", [])
        info_frame["od"] = process_object_detections(od_list, i)
    print("--- Pre-processing complete ---")

    # --- KALMAN: Inicialización de trackers para el primer fotograma ---
    global ACTIVE_TRACKERS, next_tracker_id
    ACTIVE_TRACKERS = {}  # reset por seguridad
    first_frame_idx = frame_indices[0]
    if 0 <= first_frame_idx < len(all_frame_data):
        for obj in all_frame_data[first_frame_idx].get('od', []):
            # Crear nuevo tracker + asignar tid estable
            ACTIVE_TRACKERS[obj['id']] = {
                'tracker': KalmanTracker(obj['centroid']),
                'tid': next_tracker_id
            }
            # Guardar también en el objeto del primer frame para poder dibujarlo
            obj['tracker_id'] = next_tracker_id
            next_tracker_id += 1

    # --- PASO 2: Cálculo de todo el seguimiento hacia adelante ---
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

    # --- PASO 3: Visualización ---
    print("\n--- PASO 3: Visualizing results ---")
    plt.ion()
    fig = plt.figure(figsize=(12, 8))

    for frame_index in frame_indices:
        if not (0 <= frame_index < len(all_frame_data)):
            print(f"Error: Frame {frame_index} is out of range.")
            continue

        info_frame = all_frame_data[frame_index]
        od_frame_list = info_frame.get("od", [])

        print_info_frame(info_frame, frame_index)

        image = build_image(frame_index, path_imgs)
        if image is None:
            continue

        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_with_drawings = draw_interface(image_rgb, od_frame_list)

        # --- NUEVO: guardar frame overlay en disco ---
        frames_dir = os.path.join(OUTPUT_DIR, "frames_overlay")
        os.makedirs(frames_dir, exist_ok=True)
        out_path = os.path.join(frames_dir, f"{frame_index:06d}.png")
        # image_with_drawings está en RGB, convertir a BGR para cv2.imwrite
        overlay_bgr = cv2.cvtColor(image_with_drawings, cv2.COLOR_RGB2BGR)
        cv2.imwrite(out_path, overlay_bgr)

        plt.clf()
        plt.imshow(image_with_drawings)
        plt.axis('off')
        plt.title(f"Frame number: {frame_index}", fontsize=10, color='black')
        plt.draw()
        plt.pause(pause)


    # Al terminar la visualización, exportar trayectorias a CSV + PNG
    export_tracks(all_frame_data, frame_indices)

    plt.ioff()
    print("\n--- Analysis Complete ---")
    plt.show()


# --- Main Execution Block ---
if __name__ == '__main__':
    # --- Parameters ---
    route_json_OD = "C:/TFGRepos/tfg_kalmanFilter/DATA/EYEFUL/EYEFULDB-labeling/pred_JSON/C013_AMC-20230414/TAB-101748/cam1_KZ1/20230414-101748-C013_AMC-TAB-0000-cam1_KZ1-OD.json"
    route_json_imag = "C:/TFGRepos/tfg_kalmanFilter/DATA/EYEFUL/EYEFULDB-DIST-INSERT/C013_AMC-20230414/TAB-101748/cam1_KZ1/rgb-l"
    k_inicial = 2600
    k_final = 5000
    n_k = 10
    pause = 0.000001

    frame_indices = list(range(k_inicial, k_final + 1, n_k))
    print("Frames to be analyzed:", frame_indices)

    process_and_visualize(route_json_OD, frame_indices, route_json_imag, pause)
