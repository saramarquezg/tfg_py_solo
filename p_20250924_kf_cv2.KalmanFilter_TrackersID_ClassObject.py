import os
import cv2
import json
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon  # <--- NUEVO
import numpy as np
from scipy.optimize import linear_sum_assignment
import csv  # <--- NUEVO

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
OUTPUT_DIR = "trajectories_cam1_TAB_p_20250924"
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

def draw_table_edges(image_rgb,
                     poly_np=TABLE_POLY,
                     color=(0, 255, 255),
                     thickness=2):
    """Dibuja el contorno del tablero TABLE_POLY en la imagen (OpenCV)."""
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



# ========= NUEVO: contadores por clase para IDs persistentes tipo ID_A_B =========
CLASS_COUNTERS = {cid: 0 for cid in class_labels.values()}

def generate_track_id(class_id: int) -> str:
    """Genera un ID persistente por pista: ID_A_B (A=class_id, B=contador por clase)."""
    CLASS_COUNTERS[class_id] += 1
    return f"ID_{class_id}_{CLASS_COUNTERS[class_id]}"

# --- KALMAN: Clase envoltorio para el Filtro de Kalman de OpenCV ---
class KalmanTracker:
    """
    Un Filtro de Kalman por objeto.
    Estado: [x, y, vx, vy], Medición: [x, y].
    """

    def __init__(self, initial_pos):
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.measurementMatrix = np.array([[1, 0, 0, 0],
                                              [0, 1, 0, 0]], np.float32)
        dt = 1.0  # 1 frame
        self.kf.transitionMatrix = np.array([[1, 0, dt, 0],
                                             [0, 1, 0, dt],
                                             [0, 0, 1, 0],
                                             [0, 0, 0, 1]], np.float32)
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.5
        self.kf.statePost = np.array([initial_pos[0], initial_pos[1], 0, 0], np.float32)
        self.kf.errorCovPost = np.eye(4, dtype=np.float32)

    def predict(self):
        """Devuelve la posición predicha [x, y]."""
        prediction = self.kf.predict()
        return prediction[0:2].flatten()

    def update(self, measurement):
        """Corrige el filtro con una nueva medición [x, y]."""
        self.kf.correct(np.array(measurement, np.float32).reshape(2, 1))


# --- Trackers activos ---
# Mapeo por ID persistente de pista (ID_A_B) -> objeto tracker
ACTIVE_TRACKERS = {}

NUM_CLASSES = len(class_labels)
COLOR_MAP = plt.get_cmap('hsv', NUM_CLASSES)
CLASS_COLORS = {i: tuple(int(c * 255) for c in COLOR_MAP(i)[:3]) for i in range(NUM_CLASSES)}
CLASS_COLORS['Unknown'] = (128, 128, 128)

# --- Helper and Analysis Functions ---

def get_class_name_by_id(class_id):
    for name, idx in class_labels.items():
        if idx == class_id:
            return name
    return "Unknown"

def create_centroid(bounding_box):
    x1, y1, x2, y2 = bounding_box
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2])

def position_analysis(bbox):
    centroid = create_centroid(bbox)
    module = np.linalg.norm(centroid)
    return centroid, module

def calculate_speed(current_centroid, former_centroid, current_frame, former_frame):
    delta_position = current_centroid - former_centroid
    delta_frames = current_frame - former_frame
    if delta_frames == 0:
        return np.array([0.0, 0.0])
    return delta_position / delta_frames

# ========= ACTUALIZADO: no asigna 'id' global, sino 'det_id' por frame =========
def process_object_detections(od_list, frame_index):
    """
    Enriquecimiento por detección:
      - centroid, module
      - det_id: ID temporal por detección y frame (frame-index)
    El ID persistente de tracking (obj['id']) se asigna en la inicialización de pistas
    y se propaga en el emparejamiento.
    """
    for i, obj in enumerate(od_list):
        bbox = obj.get('bbox', [])
        if len(bbox) == 4:
            centroid, module = position_analysis(bbox)
            obj['centroid'] = centroid
            obj['module'] = module
            obj['det_id'] = f"{frame_index}-{i}"  # ID temporal de detección
    return od_list

# ========= ACTUALIZADO: empareja por det_id y devuelve mapping posterior_det_id -> objeto_actual =========
def find_optimal_pairings(peers_to_match, candidates, max_distance=150.0):
    """
    peers_to_match: lista de objetos del frame posterior (cada uno con 'centroid' y 'det_id')
    candidates   : lista de objetos del frame actual   (cada uno con 'centroid' y 'det_id')
    return: dict { posterior_det_id : candidate_obj }
    """
    if not peers_to_match or not candidates:
        return {}

    num_peers = len(peers_to_match)
    num_candidates = len(candidates)
    cost_matrix = np.zeros((num_peers, num_candidates), dtype=np.float32)

    for i in range(num_peers):
        for j in range(num_candidates):
            dist = np.linalg.norm(peers_to_match[i]['centroid'] - candidates[j]['centroid'])
            cost_matrix[i, j] = dist

    peer_indices, candidate_indices = linear_sum_assignment(cost_matrix)
    pairings = {}
    for pi, cj in zip(peer_indices, candidate_indices):
        if cost_matrix[pi, cj] < max_distance:
            posterior_obj = peers_to_match[pi]
            candidate_obj = candidates[cj]
            pairings[posterior_obj['det_id']] = candidate_obj
    return pairings

# --- Tracking con Kalman ---
def track_objects_forward(current_frame_objects, posterior_frame_objects, current_frame_idx, posterior_frame_idx):
    """
    Predice con Kalman, asocia con Húngaro y:
      - hereda ID persistente (obj['id']) si hay match,
      - o crea nueva pista con ID_A_B si no la hay.
    """
    global ACTIVE_TRACKERS

    # 1) Predicción de todas las pistas activas (para poder dibujar si quieres)
    predictions = {}  # track_id -> [x,y] predicho
    for track_id, tracker in ACTIVE_TRACKERS.items():
        predictions[track_id] = tracker.predict()

    # 2) Asociación por clase (evita mezclar 'person' con 'plate', etc.)
    new_active_trackers = {}

    for class_id in class_labels.values():
        # objetos del frame actual y posterior de esa clase
        curr_objs = [o for o in current_frame_objects if o.get('objectClass') == class_id]
        post_objs = [o for o in posterior_frame_objects if o.get('objectClass') == class_id]
        if not post_objs:
            continue

        matched = find_optimal_pairings(post_objs, curr_objs, max_distance=150.0)

        for post_obj in post_objs:
            # ¿Tiene pareja en el frame actual?
            matched_curr = matched.get(post_obj['det_id'])

            if matched_curr and 'id' in matched_curr and matched_curr['id'] in ACTIVE_TRACKERS:
                # === Continuación de una pista existente ===
                track_id = matched_curr['id']  # ID persistente heredado
                tracker = ACTIVE_TRACKERS[track_id]

                # Registrar predicción (si quieres dibujarla)
                post_obj['predicted_pos'] = predictions.get(track_id)

                # Corrección con la medición del frame posterior
                tracker.update(post_obj['centroid'])

                # Info de movimiento
                post_obj['former_centroid'] = matched_curr['centroid']
                post_obj['speed'] = calculate_speed(
                    post_obj['centroid'], matched_curr['centroid'],
                    posterior_frame_idx, current_frame_idx
                )

                # Heredar el ID persistente
                post_obj['id'] = track_id

                # Mantener tracker activo para el siguiente ciclo
                new_active_trackers[track_id] = tracker

            else:
                # === Nueva pista (no hubo pareja) ===
                track_id = generate_track_id(class_id)
                tracker = KalmanTracker(post_obj['centroid'])
                post_obj['id'] = track_id
                # (sin former_centroid ni speed aún)
                new_active_trackers[track_id] = tracker

    # 3) Reemplazamos el conjunto de pistas activas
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
        track_id = obj.get("id", "N/A")
        info_str = (
            f"  🔹 Class: {obj_class_id:>2} ({obj_class_name}) - TrackID: {track_id}\n"
            f"     BBox: {bbox}\n"
            f"     Confidence: {conf:.2f}\n"
            f"     Centroid: [{centroid[0]:.1f}, {centroid[1]:.1f}]\n"
            f"     Module: {module:.1f}\n"
            f"     Speed (px/fr): [{speed[0]:.1f}, {speed[1]:.1f}]"
        )
        print(info_str)

def draw_interface(image_rgb, od_frame_index_sorted):
    """Dibuja bboxes, centroides, trayectorias y predicciones de Kalman."""
    for obj in od_frame_index_sorted:
        bbox = obj.get('bbox', [])
        if len(bbox) == 4:
            x1, y1, x2, y2 = [int(coord) for coord in bbox]
            box_color = CLASS_COLORS.get(obj.get('objectClass'), CLASS_COLORS['Unknown'])
            cv2.rectangle(image_rgb, (x1, y1), (x2, y2), box_color, 2)

        # Centroide + ID persistente
        if 'centroid' in obj:
            cx, cy = int(obj['centroid'][0]), int(obj['centroid'][1])
            cv2.circle(image_rgb, (cx, cy), 7, (255, 0, 0), -1) # Centroide real
            cv2.putText(image_rgb, obj.get('id', ''), (cx + 10, cy - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Trayectoria (anterior->actual)
        if 'former_centroid' in obj:
            fcx, fcy = int(obj['former_centroid'][0]), int(obj['former_centroid'][1])
            ccx, ccy = int(obj['centroid'][0]), int(obj['centroid'][1])
            cv2.line(image_rgb, (fcx, fcy), (ccx, ccy), (255, 255, 0), 2)

        # Predicción de Kalman + etiqueta
        if 'predicted_pos' in obj and obj['predicted_pos'] is not None:
            px, py = int(obj['predicted_pos'][0]), int(obj['predicted_pos'][1])
            cv2.circle(image_rgb, (px, py), 7, (255, 0, 255), -1) # Predicción
            cv2.putText(image_rgb, obj.get('id', ''), (px + 10, py - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            # Línea error predicción-medición
            ccx, ccy = int(obj['centroid'][0]), int(obj['centroid'][1])
            cv2.line(image_rgb, (px, py), (ccx, ccy), (255, 165, 0), 1)

    # --- NUEVO: dibujar el tablero en el overlay ---
    image_rgb = draw_table_edges(image_rgb, TABLE_POLY, color=(0, 255, 255), thickness=2)


    return image_rgb



def export_tracks(all_frame_data, frame_indices):
    """
    Construye trayectorias por clase y TrackID:
      - CSV ancho por clase: ID_XX_trajectory_cam1.csv
      - PNG 2D por clase:   ID_XX_trajectory_line_cam1.png
    """
    # cid -> { track_id(str) -> [(frame_index, cx, cy), ...] }
    tracks_by_class = {}

    for frame_index in frame_indices:
        if not (0 <= frame_index < len(all_frame_data)):
            continue
        od_list = all_frame_data[frame_index].get("od", [])
        for obj in od_list:
            track_id = obj.get("id")
            if not track_id:
                continue
            cx_cy = obj.get("centroid")
            if cx_cy is None or len(cx_cy) != 2:
                continue
            cid = obj.get("objectClass", -1)
            if cid not in class_labels.values():
                continue

            cx, cy = float(cx_cy[0]), float(cx_cy[1])
            tracks_by_class.setdefault(cid, {}).setdefault(track_id, []).append(
                (int(frame_index), cx, cy)
            )

    if not tracks_by_class:
        print("[INFO] export_tracks: no se han encontrado tracks con 'id'.")
        return

    for cid, tracks in tracks_by_class.items():
        # Ordenar puntos de cada track por frame
        for tid in tracks:
            tracks[tid].sort(key=lambda t: t[0])

        # Construir mapa frame -> {track_id: (cx,cy)}
        frames_map = {}
        for tid, pts in tracks.items():
            for fr, cx, cy in pts:
                frames_map.setdefault(fr, {})[tid] = (cx, cy)

        frames_sorted = sorted(frames_map.keys())
        track_ids = sorted(tracks.keys())

        base_prefix = CLASS_ID_PREFIX.get(cid, f"ID_{cid:02d}")

        # === CSV ancho ===
        csv_path = os.path.join(OUTPUT_DIR, f"{base_prefix}_trajectory_cam1.csv")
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

        print(f"[OK] CSV clase {cid}: {csv_path}")

        # === PNG 2D ===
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

            for tid in track_ids:
                xs = [p[1] for p in tracks[tid]]
                ys = [p[2] for p in tracks[tid]]
                if xs and ys:
                    plt.plot(xs, ys, linewidth=1.5, label=tid)

            if PLOTS_MATCH_IMAGE_Y:
                ax.invert_yaxis()

            plt.title(f"{base_prefix} — tracks (cx,cy)")
            plt.xlabel("cx (px)")
            plt.ylabel("cy (px)")
            plt.gca().set_aspect("equal", adjustable="box")
            plt.grid(True, linestyle="--", alpha=0.3)
            if len(track_ids) > 0:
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


# --- Main orchestration ---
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

    # --- PASO 1.5: Inicialización de trackers para el primer fotograma solicitado ---
    global ACTIVE_TRACKERS, CLASS_COUNTERS
    ACTIVE_TRACKERS = {}  # reset por seguridad
    # (Opcional) resetear contadores por clase si quieres IDs empezando en 1 cada ejecución
    CLASS_COUNTERS = {cid: 0 for cid in class_labels.values()}

    first_frame_idx = frame_indices[0]
    if 0 <= first_frame_idx < len(all_frame_data):
        first_od = all_frame_data[first_frame_idx].get('od', [])
        for obj in first_od:
            class_id = obj.get('objectClass', -1)
            if class_id in class_labels.values():
                track_id = generate_track_id(class_id)
                obj['id'] = track_id
                ACTIVE_TRACKERS[track_id] = KalmanTracker(obj['centroid'])

    # --- PASO 2: Cálculo de tracking hacia adelante ---
    print("\n--- PASO 2: Calculating forward tracking for all frames ---")
    for i in range(len(frame_indices) - 1):
        current_frame_idx = frame_indices[i]
        posterior_frame_idx = frame_indices[i + 1]
        if not (0 <= current_frame_idx < len(all_frame_data)
                and 0 <= posterior_frame_idx < len(all_frame_data)):
            continue

        current_frame_objects = all_frame_data[current_frame_idx].get('od', [])
        posterior_frame_objects = all_frame_data[posterior_frame_idx].get('od', [])

        # Propaga IDs persistentes y actualiza trackers
        track_objects_forward(current_frame_objects, posterior_frame_objects,
                              current_frame_idx, posterior_frame_idx)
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
        # image_with_drawings está en RGB; cv2.imwrite espera BGR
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
