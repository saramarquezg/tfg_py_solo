from __future__ import annotations
import os
import cv2
import csv
import json
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon  # <--- NUEVO
import numpy as np
import shutil
from scipy.optimize import linear_sum_assignment        #Algoritmo Húngaro para resolver la asignación óptima



N_FF = 2

TRACK_META = {}  # track_id -> {"class_id": int, "misses": int, "hits": int, "state": "Tentative"|"Confirmed"}







def gating_distance(tracker: 'KalmanTracker', z_xy):
    kf = tracker.kf
    H = kf.measurementMatrix.astype(np.float32)       # 2x4
    R = kf.measurementNoiseCov.astype(np.float32)     # 2x2
    x_pred = kf.statePre.reshape(-1,1).astype(np.float32)
    P_pred = kf.errorCovPre.astype(np.float32)
    z = np.array(z_xy, dtype=np.float32).reshape(2,1)

    y = z - H @ x_pred
    S = H @ P_pred @ H.T + R
    try:
        invS = np.linalg.inv(S)
    except np.linalg.LinAlgError:
        return np.inf
    d2 = float((y.T @ invS @ y).item())
    return d2

def huge_cost():
    return 1e9



# --- Initial Configuration ---
class_labels = {
    "person": 0,
    "chair": 1, 
    "table": 2, 
#    "cutlery": 3, 
    "plate": 4, 
    "glass": 5,
#    "shoe": 6, 
#    "jug": 7, 
#    "bowl": 8, 
#    "broom": 9, 
#    "dustbin": 10, 
#    "dustpan": 11,
    "napkin": 12, 
#    "socks": 13, 
    "tablecloth": 14, 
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

# --- Config especial para sillas (4 esquinas) ---
CHAIR_CLASS_ID = class_labels["chair"]

# IDs fijas que quieres en los CSV de chair
FIXED_CHAIR_IDS = ["ID_1_0", "ID_1_2", "ID_1_3", "ID_1_4"]  # en este orden

# Gate euclídeo adicional en píxeles para la asociación


# Q base más baja para objetos estáticos (más rígido)
Q_BASE_BY_CLASS = {
    CHAIR_CLASS_ID: 5e-4,
}

def order_four_corners(dets):
    """
    Ordena 4 detecciones por esquinas usando (y,x):
      [top-left, top-right, bottom-right, bottom-left]
    """
    arr = [(i, float(d['centroid'][0]), float(d['centroid'][1])) for i, d in enumerate(dets)]
    arr_sorted = sorted(arr, key=lambda t: (t[2], t[1]))  # por y, luego x
    top = sorted(arr_sorted[:2], key=lambda t: t[1])
    bot = sorted(arr_sorted[2:], key=lambda t: t[1])
    # TL, TR, BR, BL
    return [top[0][0], top[1][0], bot[1][0], bot[0][0]]



# ==== Parametrización global (una sola vez arriba del archivo) ====
FPS = 30          # fps reales del vídeo
N_K = 10          # procesas 1 de cada N frames -> frecuencia efectiva = FPS/N_K

def misses(oclus_s: float, fps: int = FPS, n_k: int = N_K) -> int:
    """Convierte segundos de oclusión tolerados a nº de 'misses'."""
    import math
    return max(1, math.ceil(oclus_s * fps / n_k))

# Umbrales chi^2 para df=2 (Mahalanobis)
CHI2 = {
    "strict": 4.605,            # 90%
    "balanced": 5.991,          # 95%  (por defecto)
    "loose": 7.378,             # 97.5%
    "very_loose": 9.210         # 99%
}

# Mapeo de "ruido del detector" -> min_hits
MIN_HITS = {
    "clean": 1,
    "normal": 2,
    "noisy": 3,
    "very_noisy": 4,
}

# Mapeo de "dinámica/movimiento" -> familia de gate
GATE_BY_MOTION = {
    "static": "strict",
    "normal": "balanced",
    "fast": "loose",
    "very_fast": "very_loose",
}

# --- Perfiles por clase (ajusta a tu escena) ---
EXPECTED = {  # max objetos visibles simultáneamente por clase
    0: 1,  # person
    1: 4,  # chair
    2: 1,  # table
    4: 4,  # plate
    5: 4,  # glass
    12: 4, # soup_plate (si usas esa etiqueta)
    14: 4, # dinner_plate (si usas esa etiqueta)
}

OCLUSION_S = {  # segundos de oclusión tolerados por clase
    0: 2.7,     # person
    1: 3.5,     # chair
    2: 3.0,     # table
    4: 2.0,     # plate
    5: 2.0,     # glass
    12: 2.0,    # napkin
    14: 2.0     # tablecloth
}
NOISE = {      # ruido del detector por clase -> MIN_HITS
    0: "normal",    # person
    1: "normal",    # chair
    2: "very_noisy",     # table
    4: "very_noisy",    # plate
    5: "very_noisy",     # glass
    12: "very_noisy",   # napkin
    14: "very_noisy"    # tablecloth
}
MOTION = {     # dinámica por clase -> CHI2 vía GATE_BY_MOTION
    0: "fast",      # person
    1: "static",    # chair
    2: "static",    # table
    4: "static",    # plate
    5: "static",    # glass
    12: "static",   # napkin
    14: "static"    # tablecloth
}
# Límite de salto permitido (px por frame procesado). Multiplicamos por dt_real.

MAX_DIST_PX = {
    0: 120,  # person (puede moverse)
    1: 30,   # chair
    2: 40,   # table
    4: 30,   # plate (estático en esquina)
    5: 30,   # glass (estático en esquina)
    12: 30,  # napkin
    14: 30,  # tablecloth
}

Q_BASE_BY_CLASS = {
    0: 5e-3,  # person
    1: 5e-4,  # chair
    2: 5e-4,  # table
    4: 1e-4,  # plate
    5: 1e-4,  # glass
    12: 1e-4, # napkin
    14: 1e-4, # tablecloth
}


CLASS_PARAMS = {
    #   max_detections: Límite de pistas simultáneas. Máximo nº esperado en la escena de objetos detectados de la misma class_ID
    #   max_missed:     Límite de pasos procesados sin detección antes de matar la pista. 
    #   min_hits:       Nº de aciertos consecutivos para pasar de Tentative a Confirmed
    #   gate_chi2:      Umbral de distancia Mahalanobis (df=2) 
    0:  {"name":"person",
         "max_detections": EXPECTED[0],
         "max_missed":     misses(OCLUSION_S[0]),
         "min_hits":       MIN_HITS[NOISE[0]],
         "gate_chi2":      CHI2[GATE_BY_MOTION[MOTION[0]]]},
    1:  {"name":"chair",
         "max_detections": EXPECTED[1],
         "max_missed":     misses(OCLUSION_S[1]),
         "min_hits":       MIN_HITS[NOISE[1]],
         "gate_chi2":      CHI2[GATE_BY_MOTION[MOTION[1]]]},
    2:  {"name":"table",
         "max_detections": EXPECTED[2],
         "max_missed":     misses(OCLUSION_S[2]),
         "min_hits":       MIN_HITS[NOISE[2]],
         "gate_chi2":      CHI2[GATE_BY_MOTION[MOTION[2]]]},
    4:  {"name":"plate",
         "max_detections": EXPECTED[4],
         "max_missed":     misses(OCLUSION_S[4]),
         "min_hits":       MIN_HITS[NOISE[4]],
         "gate_chi2":      CHI2[GATE_BY_MOTION[MOTION[4]]]},
    5:  {"name":"glass",
         "max_detections": EXPECTED[5],
         "max_missed":     misses(OCLUSION_S[5]),
         "min_hits":       MIN_HITS[NOISE[5]],
         "gate_chi2":      CHI2[GATE_BY_MOTION[MOTION[5]]]},
    12: {"name":"plate",
         "max_detections": EXPECTED[12],
         "max_missed":     misses(OCLUSION_S[12]),
         "min_hits":       MIN_HITS[NOISE[12]],
         "gate_chi2":      CHI2[GATE_BY_MOTION[MOTION[12]]]},
    14: {"name":"plate",
         "max_detections": EXPECTED[14],
         "max_missed":     misses(OCLUSION_S[14]),
         "min_hits":       MIN_HITS[NOISE[14]],
         "gate_chi2":      CHI2[GATE_BY_MOTION[MOTION[14]]]},
}




def active_tracks_of_class(class_id):               #Obsoleto: Devuelve los track_id activos cuya class_id coincide en ACTIVE_TRACKERS y TRACK_META
    return [tid for tid, tr in ACTIVE_TRACKERS.items()
            if TRACK_META.get(tid, {}).get("class_id") == class_id]


# =========================
# SALIDA Y TABLERO
# =========================

# Carpeta de salida para este experimento
OUTPUT_DIR = "trajectories_cam1_TAB_p_20251021"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Que las gráficas tengan el eje Y como la imagen (origen arriba-izquierda)
PLOTS_MATCH_IMAGE_Y = True

# Polígono del tablero (coords de imagen)
TABLE_POLY = np.array([
    [770.0, 576.3],     # V0
    [1054.1, 383.6],    # V1
    [1259.7, 435.7],    # V2
    [996.3, 680.5]      # V3
], dtype=np.float32)

# Prefijos por clase para nombrar ficheros de trayectoria
CLASS_ID_PREFIX = {
    0: "ID_00",  # person
    1: "ID_01",  # chair
    2: "ID_02",  # table
    4: "ID_04",  # plate
    5: "ID_05",  # glass
    12: "ID_12", # napkin
    14: "ID_14", # tablecloth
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




# === NUEVO: logger de trayectorias para 'person' ===
class TrajectoryLogger:
    """
    Logger doble por clase objetivo (target_label):
      - outfile_pred -> predicciones (statePre) en k+1
      - outfile_corr -> correcciones (statePost/FF) en k+1
    Formato CSV: frame_index, track_id, cx, cy, vx, vy
    """
    def __init__(self, class_labels, target_label="person",
                 outfile_pred="fichero_person_pred.csv",
                 outfile_corr="fichero_person_corr.csv",
                 decimals=2, overwrite=False):
        assert target_label in class_labels, f"class_labels debe incluir '{target_label}'"
        self.target_cid = class_labels[target_label]
        self.out_pred = outfile_pred
        self.out_corr = outfile_corr
        self.decimals = int(decimals)
        self.last_corr = {}  # track_id -> último vector [x,y,vx,vy] corregido

        if overwrite:
            for p in (self.out_pred, self.out_corr):
                if os.path.exists(p):
                    os.remove(p)

        for p in (self.out_pred, self.out_corr):
            need_header = not os.path.exists(p) or os.path.getsize(p) == 0
            if need_header:
                with open(p, "w", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow(["frame_index", "track_id", "cx", "cy", "vx", "vy"])

    def _fmt(self, v):
        if v == "" or v is None: return ""
        return round(float(v), self.decimals)

    def _write_row(self, path, frame_index, track_id, state_vec_or_none):
        if state_vec_or_none is None:
            row = [int(frame_index), track_id if track_id else "", "", "", "", ""]
        else:
            x, y = state_vec_or_none[0], state_vec_or_none[1]
            vx = state_vec_or_none[2] if len(state_vec_or_none) >= 4 else ""
            vy = state_vec_or_none[3] if len(state_vec_or_none) >= 4 else ""
            row = [int(frame_index), track_id if track_id else "",
                   self._fmt(x), self._fmt(y), self._fmt(vx), self._fmt(vy)]
        with open(path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)

    # === Predicciones ===
    def log_prediction_if_person(self, frame_index, class_id, state_pred, track_id):
        if class_id == self.target_cid:
            self._write_row(self.out_pred, frame_index, track_id, state_pred)

    # === Correcciones ===
    def log_correction_if_person(self, frame_index, class_id, state_corr, track_id):
        if class_id == self.target_cid:
            self._write_row(self.out_corr, frame_index, track_id, state_corr)
            if track_id:
                self.last_corr[track_id] = np.array(state_corr, dtype=float)

    # === Corrección vacía (FF o predicción) ===
    def log_empty_correction_if_person(self, frame_index, class_id, track_id, state_vec_or_none=None):
        if class_id == self.target_cid:
            self._write_row(self.out_corr, frame_index, track_id, state_vec_or_none)

class MultiClassLogger:
    """Envuelve varios TrajectoryLogger manteniendo la misma interfaz."""
    def __init__(self, *loggers):
        self.loggers = list(loggers)
        self.last_corr = {}

    def _merge_last(self):
        for lg in self.loggers:
            try:
                self.last_corr.update(lg.last_corr)
            except Exception:
                pass

    def log_prediction_if_person(self, frame_index, class_id, state_pred, track_id):
        for lg in self.loggers:
            lg.log_prediction_if_person(frame_index, class_id, state_pred, track_id)
        self._merge_last()

    def log_correction_if_person(self, frame_index, class_id, state_corr, track_id):
        for lg in self.loggers:
            lg.log_correction_if_person(frame_index, class_id, state_corr, track_id)
        self._merge_last()

    def log_empty_correction_if_person(self, frame_index, class_id, track_id, state_vec_or_none=None):
        for lg in self.loggers:
            lg.log_empty_correction_if_person(frame_index, class_id, track_id, state_vec_or_none)
        self._merge_last()


def mirror_corr_to_plain(src_corr: str, dst_plain: str):
    """
    Duplica el CSV de correcciones (que ya contiene medidas + FF/pred en misses)
    a un CSV 'plain' con el mismo formato (frame_index, track_id, cx, cy, vx, vy).
    """
    try:
        if os.path.exists(src_corr):
            shutil.copyfile(src_corr, dst_plain)
            print(f"[OK] Creado {dst_plain} a partir de {src_corr}")
        else:
            print(f"[WARN] No existe {src_corr}; se omite.")
    except Exception as e:
        print(f"[Error] Replicando CSV: {e}")



def smooth_corrections_csv_with_kalman_rts(
    csv_in="fichero_person_corr.csv",
    csv_out="fichero_person_corr_suavizado.csv",        #Suavizado RTS para trayectoria de corrección
    q_proc=5e-4,
    r_meas=4.0,
    show_plot=True,
    save_plot_path="trayectoria_ID0_corr_suavizada_RTS.png",        #Comparativa entre Corrección VS Corrección con suavizado RTS
    equal_aspect=True,
    flip_image_y=False
):
    # Simplemente reusa tu función ya implementada
    return smooth_csv_with_kalman_rts(
        csv_in=csv_in,
        csv_out=csv_out,
        q_proc=q_proc,
        r_meas=r_meas,
        show_plot=show_plot,
        save_plot_path=save_plot_path,
        equal_aspect=equal_aspect,
        flip_image_y=flip_image_y
    )



# ========= NUEVO: contadores por clase para IDs persistentes tipo ID_A_B =========
CLASS_COUNTERS = {cid: 0 for cid in class_labels.values()}             #Inicia a 0 un contador para cada class_id activo

def generate_track_id(class_id: int) -> str:                    #Incrementa el contador de esa clase y devuelve un ID persistente tipo ID_A_B
    """Genera un ID persistente por pista: ID_A_B (A=class_id, B=contador por clase para que un mismo objeto conserve su etiqueta a través de los frames)."""
    if class_id == class_labels["person"]:
        # Único ID fijo para persona
        return "ID_0"
    CLASS_COUNTERS[class_id] += 1
    return f"ID_{class_id}_{CLASS_COUNTERS[class_id]}"


# --- KALMAN: Clase envoltorio para el Filtro de Kalman de OpenCV ---
class KalmanTracker:
    """
    Estado: [x, y, vx, vy], Medición: [x, y].
    """
    def __init__(self, initial_pos):
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.measurementMatrix = np.array([[1,0,0,0],[0,1,0,0]], np.float32)

        # Ruido de medición (ajústalo si tu detector es más/menos ruidoso)
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 3.0     #Antes 1.0

        # Inicialización
        self.kf.statePost = np.array([[initial_pos[0]],
                              [initial_pos[1]],
                              [0],
                              [0]], dtype=np.float32)

        self.kf.errorCovPost = np.eye(4, dtype=np.float32) * 1.0

        # Valores por defecto; se recalculan cada frame con set_dt()
        self.q_base = 5e-3  # poténcialmente sube a 5e-2 o 5e-1 si hay movimientos rápidos
        self.set_dt(1.0)

    def set_dt(self, dt: float):
        # Matriz de transición para CV
        F = np.array([[1,0,dt,0],
                      [0,1,0,dt],
                      [0,0,1, 0],
                      [0,0,0, 1]], np.float32)
        self.kf.transitionMatrix = F

        # Q de modelo CV (discretizado) ~ q * [[dt^4/4, 0, dt^3/2, 0], ...]
        dt2, dt3, dt4 = dt*dt, dt*dt*dt, dt*dt*dt*dt
        q = self.q_base
        Q = np.array([[dt4/4,   0,     dt3/2,  0   ],
                      [   0,  dt4/4,     0,   dt3/2],
                      [dt3/2,   0,     dt2,    0   ],
                      [   0,  dt3/2,     0,   dt2  ]], np.float32) * q
        self.kf.processNoiseCov = Q

    def get_state(self):
        return self.kf.statePost.flatten()

    def predict(self):
        pred = self.kf.predict()
        return pred[0:2].flatten()

    def update(self, measurement):
        self.kf.correct(np.array(measurement, np.float32).reshape(2, 1))


# --- Trackers activos ---
# Mapeo por ID persistente de pista (ID_A_B) -> objeto tracker
ACTIVE_TRACKERS = {}                

NUM_CLASSES = len(class_labels)
COLOR_MAP = plt.get_cmap('hsv', NUM_CLASSES)
CLASS_COLORS = {}
palette = plt.get_cmap('hsv', len(class_labels))
for k, (name, cid) in enumerate(class_labels.items()):
    CLASS_COLORS[cid] = tuple(int(c * 255) for c in palette(k)[:3])
CLASS_COLORS['Unknown'] = (128, 128, 128)


# --- Helper and Analysis Functions ---

def get_class_name_by_id(class_id):                                     #Busca el nombre en class_labels; si no, unkown #FIXME:  Incluir más nombres 
    for name, idx in class_labels.items():
        if idx == class_id:
            return name
    return "Unknown"

def create_centroid(bounding_box):                                      #Crea el centroide 
    x1, y1, x2, y2 = bounding_box
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2])

def position_analysis(bbox):                                            #Devuelve (centroid, módulo) #TODO: Entender módulo = norm(centroid)
    centroid = create_centroid(bbox)
    module = np.linalg.norm(centroid)
    return centroid, module

def calculate_speed(current_centroid, former_centroid, current_frame, former_frame):
    delta_position = current_centroid - former_centroid
    delta_frames = current_frame - former_frame                         #Calcula velocidad
    if delta_frames == 0:
        return np.array([0.0, 0.0])
    return delta_position / delta_frames

# ========= ACTUALIZADO: no asigna 'id' global, sino 'det_id' por frame =========
def process_object_detections(od_list, frame_index):                                    #Enriquecimiento de cada detección:     #TODO: Entenderlo bien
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



def match_detections_to_tracks(detections, track_ids, gate_chi2, class_id):
    """
    Empareja con doble gate:
      - Mahalanobis (chi2)
      - Distancia euclídea en píxeles (MAX_DIST_PX por clase)
    """
    if not detections or not track_ids:
        return {}

    N, M = len(detections), len(track_ids)
    cost = np.full((N, M), huge_cost(), dtype=np.float32)
    max_px = MAX_DIST_PX.get(class_id, float("inf"))

    for i, det in enumerate(detections):
        z = det['centroid'].astype(np.float32)
        for j, tid in enumerate(track_ids):
            tr = ACTIVE_TRACKERS.get(tid)
            if tr is None:
                continue

            # gate duro en píxeles
            pred_xy = tr.kf.statePre[:2].reshape(-1).astype(np.float32)
            if np.linalg.norm(z - pred_xy) > max_px:
                continue

            # gate Mahalanobis
            d2 = gating_distance(tr, z)
            if d2 <= gate_chi2:
                cost[i, j] = d2

    rows, cols = linear_sum_assignment(cost)
    matches = {}
    for r, c in zip(rows, cols):
        if cost[r, c] < huge_cost():
            matches[r] = track_ids[c]
    return matches



def inflate_when_missed(tracker: 'KalmanTracker', factor_Q=1.2, max_mult=50.0):     #Antes Q = 1.4
    """
    Aumenta el ruido de proceso del Kalman cuando la pista falla (miss),
    para que la elipse de gateo crezca y sea más fácil reenganchar.
    """
    # Si tu KalmanTracker tiene q_base, mejor incrementar q_base y rehacer Q con el dt actual.
    if hasattr(tracker, 'q_base'):
        tracker.q_base = min(tracker.q_base * factor_Q, 1e-2 * max_mult)
        # OJO: si usas set_dt(dt) en cada predict, Q se recalculará solo con el q_base nuevo.
        # Si no, vuelve a llamar a set_dt con el último dt usado para recalcular Q ahora.
    else:
        # Fallback: multiplica directamente Q (processNoiseCov)
        kf = tracker.kf
        kf.processNoiseCov[:] = np.minimum(kf.processNoiseCov * factor_Q, kf.processNoiseCov * max_mult)



# --- Tracking con Kalman --
def track_objects_forward(current_frame_objects, posterior_frame_objects, current_frame_idx, posterior_frame_idx, traj_logger: TrajectoryLogger):
    global ACTIVE_TRACKERS, TRACK_META

    # 1) Predicción de todas las pistas activas
    dt_real = max(1, posterior_frame_idx - current_frame_idx)
    predictions = {} 
    for track_id, tracker in ACTIVE_TRACKERS.items():
        tracker.set_dt(float(dt_real))
        predictions[track_id] = tracker.predict()

    new_active = {}

    for class_id in class_labels.values():
        params = CLASS_PARAMS.get(class_id, {"max_detections": 9999, "max_missed": 10, "min_hits": 2, "gate_chi2": 5.991})
        max_det   = params["max_detections"]
        max_missed= params["max_missed"]
        min_hits  = params["min_hits"]
        gate_chi2 = params["gate_chi2"]

        dets_post = [o for o in posterior_frame_objects if o.get('objectClass') == class_id]            ## Lista de detecciones del frame posterior para esta clase
        
        # Pistas activas de esta clase
        track_ids_class = [
            tid for tid, meta in TRACK_META.items()
            if meta["class_id"] == class_id and tid in ACTIVE_TRACKERS
        ]
        # === BLOQUE ESPECIAL SILLAS ===
        if class_id == CHAIR_CLASS_ID:
            # usar siempre los IDs fijos, en ese orden
            track_ids_class = [tid for tid in FIXED_CHAIR_IDS if tid in ACTIVE_TRACKERS]

            # Log de PREDICCIONES (k+1) de sillas confirmadas
            for tid in track_ids_class:
                meta = TRACK_META.get(tid)
                if not meta or meta.get("state") != "Confirmed":
                    continue
                kf = ACTIVE_TRACKERS[tid].kf
                state_pre = kf.statePre.flatten()
                traj_logger.log_prediction_if_person(posterior_frame_idx, class_id, state_pre, tid)

            # Si hay 4 detecciones y 4 pistas -> asociación óptima + corrección
            if len(dets_post) == 4 and len(track_ids_class) == 4:
                det_to_tid = match_detections_to_tracks(
                    dets_post, track_ids_class, gate_chi2=gate_chi2, class_id=class_id
                )
                # Exigimos los 4 emparejamientos; si no, NO corregimos ninguna
                if len(det_to_tid) == 4:
                    for det_idx, tid in det_to_tid.items():
                        det = dets_post[det_idx]
                        tracker = ACTIVE_TRACKERS[tid]
                        det['predicted_pos'] = predictions.get(tid)
                        tracker.update(det['centroid'])
                        state_post = tracker.get_state()
                        det['corrected_pos'] = state_post[:2].copy()

                        meta = TRACK_META[tid]
                        meta["misses"] = 0
                        meta["hits"] = meta.get("hits", 0) + 1
                        meta["state"] = "Confirmed"
                        det['id'] = tid

                        traj_logger.log_correction_if_person(
                            posterior_frame_idx, class_id, tracker.get_state(), tid
                        )
                        new_active[tid] = tracker

            # Si NO hay 4 detecciones (o el gate no permitió 4 matches):
            # -> no corregimos; mantenemos la predicción y en el CSV de corrección
            #    escribimos FF (última corrección) si la hay, si no, la predicción.
            for tid in track_ids_class:
                if tid in new_active:
                    continue
                kf = ACTIVE_TRACKERS[tid].kf
                if kf.statePre.ndim == 1: kf.statePre = kf.statePre.reshape(-1,1)
                if kf.statePost.ndim == 1: kf.statePost = kf.statePost.reshape(-1,1)
                kf.statePost = kf.statePre.copy()  # avanzar con predicción

                new_active[tid] = ACTIVE_TRACKERS[tid]  # nunca matamos sillas

                # Log de "corrección" congelada: FF si existe, si no predicción
                state_pre = kf.statePre.flatten()
                last = traj_logger.last_corr.get(tid, state_pre)
                traj_logger.log_empty_correction_if_person(
                    posterior_frame_idx, class_id, tid, state_vec_or_none=last
                )

            # No crear ni eliminar pistas de sillas jamás
            continue  # <<< MUY IMPORTANTE: saltar la rama genérica

        # Emparejar detecciones (k+1) con PREDICCIONES de pistas activas
        # --- Log de PREDICCIONES para pistas activas y confirmadas de esta clase (en k+1) ---
        for tid in track_ids_class:
            meta = TRACK_META.get(tid)
            if not meta or meta["class_id"] != class_id:
                continue
            tracker = ACTIVE_TRACKERS.get(tid)
            if meta.get("state") == "Confirmed" and tracker is not None:
                kf = tracker.kf
                state_pre = kf.statePre.flatten()  # [x,y,vx,vy]
                traj_logger.log_prediction_if_person(
                    posterior_frame_idx, class_id, state_pre, tid
                )


        det_to_tid = match_detections_to_tracks(
            dets_post, track_ids_class, gate_chi2=params["gate_chi2"], class_id=class_id
        )


        # --- Actualizar matches
        used_tids = set()
        used_det_idx = set()
        for det_idx, tid in det_to_tid.items():
            det = dets_post[det_idx]
            tracker = ACTIVE_TRACKERS[tid]
            det['predicted_pos'] = predictions.get(tid)  # para dibujar
            tracker.update(det['centroid'])
            state_post = tracker.get_state()  # [x,y,vx,vy] tras correct()
            det['corrected_pos'] = state_post[:2].copy()

            meta = TRACK_META[tid]
            
            meta["misses"] = 0
            meta["hits"] = meta.get("hits", 0) + 1
            if meta["state"] == "Tentative" and meta["hits"] >= min_hits:
                meta["state"] = "Confirmed"

            # heredar ID al objeto solo si confirmado (opcional: mostrar igual)
            det['id'] = tid if meta["state"] == "Confirmed" else f"{tid}(tentative)"

            # logging solo para 'person' y pistas confirmadas
            if meta["state"] == "Confirmed":
                traj_logger.log_correction_if_person(posterior_frame_idx, class_id, tracker.get_state(), tid)

            # info movimiento (si tienes obj del frame actual cercano, opcional)
            # aquí puedes calcular speed contra predicted o contra última medición guardada

            new_active[tid] = tracker
            used_tids.add(tid)
            used_det_idx.add(det_idx)

        # --- Detecciones no emparejadas => posibles pistas nuevas (TENTATIVE)
        # Capacidad actual (solo contando activas de la clase)
        if class_id == CHAIR_CLASS_ID:
            continue

        current_ids = [tid for tid in new_active.keys() if TRACK_META.get(tid, {}).get("class_id")==class_id]

        for i, det in enumerate(dets_post):
            if i in used_det_idx:
                continue
            # Política: crear solo si hay hueco o puedes reciclar una "muy perdida"
            if len(current_ids) >= max_det:
                # reciclar la más perdida si está suficientemente perdida
                # reciclar la más perdida si está suficientemente perdida
                candidates = [tid for tid in track_ids_class if (tid not in used_tids and tid in TRACK_META)]
                if candidates:
                    candidates.sort(key=lambda t: TRACK_META.get(t, {}).get("misses", -1), reverse=True)
                    worst = candidates[0]
                else:
                    worst = None

                worst = candidates[0] if candidates else None
                if worst is not None and TRACK_META[worst]["misses"] >= (max_missed // 2):
                    ACTIVE_TRACKERS.pop(worst, None)
                    TRACK_META.pop(worst, None)
                    new_active.pop(worst, None)
                    current_ids = [tid for tid in new_active.keys() if TRACK_META.get(tid, {}).get("class_id")==class_id]
                else:
                    # sin hueco y nadie suficientemente perdido -> no crear
                    continue

            # Crear pista nueva TENTATIVE SOLO si det no cae cerca de alguna predicción (ya gateamos arriba)
            # a estas alturas, si no emparejó es porque no pasó el gate o no convenía
            tid = generate_track_id(class_id)
            # Evitar duplicar el tracker de persona
            if class_id == class_labels["person"] and tid in ACTIVE_TRACKERS:
                continue
            trk = KalmanTracker(det['centroid'])
            # Ajustar Q base por clase (más baja = más rígido = menos drift)
            trk.q_base = Q_BASE_BY_CLASS.get(class_id, trk.q_base)
            trk.set_dt(1.0)  # rehace Q con el nuevo q_base

            TRACK_META[tid] = {"class_id": class_id, "misses": 0, "hits": 1, "state": "Tentative"}
            # Semilla de último corregido: posición inicial y v=0 (evita huecos tempranos)
            try:
                traj_logger.last_corr[tid] = np.array([det['centroid'][0], det['centroid'][1], 0.0, 0.0], dtype=float)
            except Exception:
                pass

            # Asignar id tentativo para dibujar
            det['id'] = f"{tid}(tentative)"
            new_active[tid] = trk
            current_ids.append(tid)

        
        

        
        # --- Pistas no emparejadas => mantener con predicción o eliminar
        for tid in track_ids_class:
            if tid in used_tids:
                continue

            tracker = ACTIVE_TRACKERS.get(tid)
            if tracker is None:
                # si por alguna razón hay meta sin tracker, límpialo
                TRACK_META.pop(tid, None)
                continue

            meta = TRACK_META.get(tid)
            if not meta or meta["class_id"] != class_id:
                continue

            meta["misses"] += 1
            inflate_when_missed(tracker, factor_Q=1.4)

            if meta["misses"] <= max_missed:
                # Avanzar el estado a la predicción para que get_state() refleje la predicción
                kf = tracker.kf
                if kf.statePre.ndim == 1:
                    kf.statePre = kf.statePre.reshape(-1, 1)
                if kf.statePost.ndim == 1:
                    kf.statePost = kf.statePost.reshape(-1, 1)
                kf.statePost = kf.statePre.copy()

                new_active[tid] = tracker   # sigue viva con predicción

                # Log también en frames sin detección (trayectoria continua)
                if meta.get("state") == "Confirmed":
                    state_pre = kf.statePre.flatten()  # [x,y,vx,vy]
                    chosen_state = (
                        traj_logger.last_corr.get(tid, state_pre)
                        if meta["misses"] <= N_FF else state_pre
                    )
                    traj_logger.log_empty_correction_if_person(
                        posterior_frame_idx, class_id, tid, state_vec_or_none=chosen_state
                    )
            else:
                # matar la pista definitivamente (ya superó max_missed)
                TRACK_META.pop(tid, None)
                ACTIVE_TRACKERS.pop(tid, None)
                new_active.pop(tid, None)  # opcional




    # Reemplazar conjunto activo
    ACTIVE_TRACKERS = new_active
    # Saneamiento final: asegúrate de que TRACK_META y ACTIVE_TRACKERS están sincronizados
    for tid in list(TRACK_META.keys()):
        if tid not in ACTIVE_TRACKERS:
            TRACK_META.pop(tid, None)



# --- Visualization and Main Loop ---

def print_info_frame(info_frame, frame_index):                                                               #Imprime resumen por cada frame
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

def draw_interface(image_rgb, od_frame_index_sorted):                                                   #TODO: Entender lo que dibujo 
    """Dibuja bboxes, centroides, trayectorias y predicciones de Kalman."""                             #FIXME: Dibujar otros objetos, no solo persona
    for obj in od_frame_index_sorted:                                                                   #FIXME: Dibujar trayectoria predicha y corregida
        bbox = obj.get('bbox', [])
        if len(bbox) == 4:
            x1, y1, x2, y2 = [int(coord) for coord in bbox]
            box_color = CLASS_COLORS.get(obj.get('objectClass'), CLASS_COLORS['Unknown'])
            cv2.rectangle(image_rgb, (x1, y1), (x2, y2), box_color, 2)

        # Centroide + ID persistente
        if 'centroid' in obj:
            cx, cy = int(obj['centroid'][0]), int(obj['centroid'][1])
            cv2.circle(image_rgb, (cx, cy), 7, (255, 0, 0), -1) # Centroide real
            label = obj.get('id', '')
            if '(tentative)' in label:
                label = ''  # oculta tentativos
            cv2.putText(image_rgb, label, (cx + 10, cy - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)           
        # Trayectoria (anterior->actual)
        if 'former_centroid' in obj:
            fcx, fcy = int(obj['former_centroid'][0]), int(obj['former_centroid'][1])
            ccx, ccy = int(obj['centroid'][0]), int(obj['centroid'][1])
            cv2.line(image_rgb, (fcx, fcy), (ccx, ccy), (255, 255, 0), 2)

        # Predicción de Kalman + etiqueta
        # --- Corrección de Kalman (si existe) ---
        if 'corrected_pos' in obj and obj['corrected_pos'] is not None:
            kx, ky = int(obj['corrected_pos'][0]), int(obj['corrected_pos'][1])
            cv2.circle(image_rgb, (kx, ky), 7, (0, 255, 0), -1)  # Corrección (verde)
            cv2.putText(image_rgb, obj.get('id', ''), (kx + 10, ky - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # (opcional) mostrar predicción si no hubo corrección
        elif 'predicted_pos' in obj and obj['predicted_pos'] is not None:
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

def plot_person_trajectory(csv_path="fichero_person_corr.csv", save_path=None, show=True):
    """
    Dibuja cx y cy (estimados por el Kalman) a lo largo de los frames
    usando los datos del CSV generado por el TrajectoryLogger.

    Parámetros
    ----------
    csv_path : str
        Ruta del CSV (con cabecera: frame_index,track_id,cx,cy,vx,vy).
    save_path : str or None
        Si no es None, guarda la figura en esa ruta (png/jpg/pdf...).
    show : bool
        Si True, muestra la figura con plt.show().
    """
    frames, cx_list, cy_list = [], [], []

    try:
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if not row.get("frame_index"):
                    continue
                try:
                    fi = int(float(row["frame_index"]))
                    cx = float(row["cx"]) if row["cx"] != "" else None
                    cy = float(row["cy"]) if row["cy"] != "" else None
                except (ValueError, KeyError):
                    continue

                if cx is not None and cy is not None:
                    frames.append(fi)
                    cx_list.append(cx)
                    cy_list.append(cy)

    except FileNotFoundError:
        print(f"[Error] No se encuentra el archivo CSV: {csv_path}")
        return
    except Exception as e:
        print(f"[Error] Leyendo CSV: {e}")
        return

    if not frames:
        print("[Aviso] No hay datos válidos para graficar.")
        return

    order = np.argsort(frames)
    frames = np.array(frames, dtype=float)[order]
    cx_arr = np.array(cx_list, dtype=float)[order]
    cy_arr = np.array(cy_list, dtype=float)[order]

    plt.figure()
    plt.plot(frames, cx_arr, label="cx (px)")
    plt.plot(frames, cy_arr, label="cy (px)")
    plt.title("Trayectoria estimada (Kalman) — ID_0")
    plt.xlabel("frame_index")
    plt.ylabel("posición (px)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    import os
    if save_path is None:
        base_dir = os.path.dirname(os.path.abspath(csv_path))
        save_path = os.path.join(base_dir, "trayectoria_ID0.png")   #Cx y Cy de ID_0 a lo largo de los frames. Estado de Predicción 
    if save_path:
        try:
            plt.savefig(save_path, bbox_inches="tight", dpi=150)
            print(f"[OK] Gráfica guardada en: {save_path}")
        except Exception as e:
            print(f"[Error] Guardando la figura: {e}")

    if show:
        plt.show()
    else:
        plt.close()

def plot_points_2d_from_csv(
    csv_path="fichero_person_corr.csv",
    save_path=None,
    show=True,
    color_by_time=True,
    equal_aspect=True,
    flip_image_y=False,   # pon True si quieres invertir el eje Y como en coordenadas de imagen
    sample_every=1        # muestra 1 de cada N puntos si hay muchos
):
    """
    Dibuja una nube de puntos (cx, cy) del CSV (ID_0) en 2D.
    - color_by_time: colorea por frame_index (gradiente) para ver el recorrido.
    - equal_aspect: relación de aspecto 1:1 para no distorsionar.
    - flip_image_y: invierte 'cy' si quieres que crezca hacia arriba (por defecto en imagen crece hacia abajo).
    - sample_every: submuestreo si hay muchísimos puntos.
    """
    frames, cx_list, cy_list, ids = [], [], [], []

    try:
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if not row.get("frame_index"):
                    continue
                try:
                    fi = int(float(row["frame_index"]))
                    cx = float(row["cx"]) if row["cx"] != "" else None
                    cy = float(row["cy"]) if row["cy"] != "" else None
                    tid = row.get("track_id", "")
                except (ValueError, KeyError):
                    continue
                if cx is None or cy is None:
                    continue
                # (opcional) si solo quieres ID_0:
                if tid and tid != "ID_0":
                    continue
                frames.append(fi); cx_list.append(cx); cy_list.append(cy); ids.append(tid)
    except FileNotFoundError:
        print(f"[Error] No se encuentra el CSV: {csv_path}")
        return
    except Exception as e:
        print(f"[Error] Leyendo CSV: {e}")
        return

    if not frames:
        print("[Aviso] No hay datos válidos para graficar.")
        return

    # Orden por frame
    order = np.argsort(frames)
    frames = np.array(frames)[order]
    cx_arr = np.array(cx_list)[order]
    cy_arr = np.array(cy_list)[order]

    # Submuestreo si procede
    if sample_every > 1:
        frames = frames[::sample_every]
        cx_arr = cx_arr[::sample_every]
        cy_arr = cy_arr[::sample_every]

    # Invertir Y si queremos “creciente hacia arriba”
    if flip_image_y:
        cy_arr = -cy_arr

    plt.figure()
    if color_by_time:
        sc = plt.scatter(cx_arr, cy_arr, s=12, c=frames, cmap="viridis")  # puntos
        cbar = plt.colorbar(sc)
        cbar.set_label("frame_index")
    else:
        plt.scatter(cx_arr, cy_arr, s=12)  # todos del mismo color

    plt.title("Nube de puntos (cx, cy) — ID_0")
    plt.xlabel("cx (px)")
    plt.ylabel("cy (px)" + ("  [eje invertido]" if flip_image_y else ""))

    if equal_aspect:
        plt.gca().set_aspect("equal", adjustable="box")

    plt.grid(True, linestyle="--", alpha=0.3)

    if save_path:
        try:
            plt.savefig(save_path, bbox_inches="tight", dpi=150)
            print(f"[OK] Nube de puntos guardada en: {save_path}")
        except Exception as e:
            print(f"[Error] Guardando figura: {e}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_points_2d_with_line_from_csv(
    csv_path="fichero_person_corr.csv",
    save_path=None,
    show=True,
    equal_aspect=True,
    flip_image_y=False,   # True si quieres invertir el eje Y (coordenadas de imagen)
    sample_every=1        # submuestreo: 1 = todos los puntos
):
    """
    Dibuja (cx, cy) como puntos y los une con una línea en orden de frame.
    """
    frames, cx_list, cy_list = [], [], []

    # Leer CSV
    try:
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if not row.get("frame_index"):
                    continue
                try:
                    fi = int(float(row["frame_index"]))
                    cx = float(row["cx"]) if row["cx"] != "" else None
                    cy = float(row["cy"]) if row["cy"] != "" else None
                except (ValueError, KeyError):
                    continue
                if cx is None or cy is None:
                    continue
                frames.append(fi); cx_list.append(cx); cy_list.append(cy)
    except FileNotFoundError:
        print(f"[Error] No se encuentra el CSV: {csv_path}")
        return
    except Exception as e:
        print(f"[Error] Leyendo CSV: {e}")
        return

    if not frames:
        print("[Aviso] No hay datos válidos para graficar.")
        return

    # Orden por frame
    order = np.argsort(frames)
    cx_arr = np.array(cx_list, dtype=float)[order]
    cy_arr = np.array(cy_list, dtype=float)[order]

    # Submuestreo si procede
    if sample_every > 1:
        cx_arr = cx_arr[::sample_every]
        cy_arr = cy_arr[::sample_every]

    # Invertir eje Y si se quiere “arriba positivo”
    if flip_image_y:
        cy_arr = -cy_arr

    # === Gráfica única: puntos + línea ===
    plt.figure()
    # Línea que conecta los puntos consecutivos
    plt.plot(cx_arr, cy_arr, linewidth=1)          # línea
    # Puntitos encima para ver cada muestra
    plt.scatter(cx_arr, cy_arr, s=12)              # puntos

    plt.title("Trayectoria (cx, cy) con puntos y línea — ID_0")
    plt.xlabel("cx (px)")
    plt.ylabel("cy (px)" + ("  [eje invertido]" if flip_image_y else ""))

    if equal_aspect:
        plt.gca().set_aspect("equal", adjustable="box")

    plt.grid(True, linestyle="--", alpha=0.3)

    if save_path:
        try:
            plt.savefig(save_path, bbox_inches="tight", dpi=150)
            print(f"[OK] Figura guardada en: {save_path}")
        except Exception as e:
            print(f"[Error] Guardando figura: {e}")

    if show:
        plt.show()
    else:
        plt.close()



def smooth_csv_with_kalman_rts(
    csv_in="fichero_person_corr.csv",
    csv_out="fichero_person_corr_suavizado.csv",
    q_proc=5e-3,   # potencia de proceso (más bajo = más suave)
    r_meas=4.0,    # ruido de medida en px^2 (más alto = más suave)
    show_plot=True,
    save_plot_path="trayectoria_ID0_corr_suavizada_RTS.png",
    equal_aspect=True,
    flip_image_y=False
):
    """
    Suaviza la trayectoria (cx, cy) del CSV con un Kalman CV 2D + RTS smoother.
    - Estado: [x, y, vx, vy], medida: [x, y]
    - dt se infiere de los frame_index (en frames).

    csv_in  : CSV de entrada con columnas frame_index,cx,cy (y demás).
    csv_out : CSV de salida con columnas frame_index,track_id,cx_s,cy_s,vx_s,vy_s.
    """
    # --- 1) Leer CSV ---
    frames, cx, cy, tids = [], [], [], []
    with open(csv_in, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("cx")=="" or row.get("cy")=="":
                continue
            try:
                fi = int(float(row["frame_index"]))
                x  = float(row["cx"]); y = float(row["cy"])
            except:
                continue
            frames.append(fi); cx.append(x); cy.append(y)
            tids.append(row.get("track_id", "ID_0"))
    if not frames:
        print("[Aviso] No hay datos en", csv_in); return
    order = np.argsort(frames)
    frames = np.array(frames)[order]
    cx = np.array(cx, dtype=float)[order]
    cy = np.array(cy, dtype=float)[order]
    tid0 = tids[order[0]] if tids else "ID_0"

    # dt en frames (permite no uniforme)
    dt_arr = np.diff(frames).astype(float)
    dt_arr[dt_arr <= 0] = 1.0
    # Usaremos dt variable construyendo F/Q en cada paso

    # --- 2) Definir matrices base ---
    H = np.array([[1,0,0,0],
                  [0,1,0,0]], dtype=float)
    R = np.eye(2)*float(r_meas)

    def build_F_Q(dt, q):
        F = np.array([[1,0,dt,0],
                      [0,1,0,dt],
                      [0,0,1, 0],
                      [0,0,0, 1]], dtype=float)
        dt2, dt3, dt4 = dt*dt, dt*dt*dt, dt*dt*dt*dt
        Q = q*np.array([[dt4/4,   0,     dt3/2,  0   ],
                        [   0,  dt4/4,     0,   dt3/2],
                        [dt3/2,   0,     dt2,    0   ],
                        [   0,  dt3/2,     0,   dt2  ]], dtype=float)
        return F, Q

    # --- 3) Forward Kalman ---
    N = len(frames)
    x_pred = np.zeros((N,4)); P_pred = np.zeros((N,4,4))
    x_filt = np.zeros((N,4)); P_filt = np.zeros((N,4,4))
    F_list, Q_list = [], []

    # init del estado con primera observación y v=0, cov grande en v
    x0 = np.array([cx[0], cy[0], 0.0, 0.0], dtype=float)
    P0 = np.diag([1.0, 1.0, 100.0, 100.0])  # poca incertidumbre en pos, grande en vel
    x_filt[0] = x0; P_filt[0] = P0

    for k in range(1, N):
        dt = float(dt_arr[k-1]) if k-1 < len(dt_arr) else 1.0
        F, Q = build_F_Q(dt, q_proc)
        F_list.append(F); Q_list.append(Q)

        # predict
        x_pred[k] = F @ x_filt[k-1]
        P_pred[k] = F @ P_filt[k-1] @ F.T + Q

        # update con z = [cx, cy]
        z = np.array([cx[k], cy[k]], dtype=float)
        y = z - H @ x_pred[k]
        S = H @ P_pred[k] @ H.T + R
        K = P_pred[k] @ H.T @ np.linalg.inv(S)
        x_filt[k] = x_pred[k] + K @ y
        P_filt[k] = (np.eye(4) - K @ H) @ P_pred[k]

    # --- 4) RTS smoother (hacia atrás) ---
    x_smooth = np.zeros_like(x_filt)
    P_smooth = np.zeros_like(P_filt)
    x_smooth[-1] = x_filt[-1]
    P_smooth[-1] = P_filt[-1]

    for k in range(N-2, -1, -1):
        dt = float(dt_arr[k]) if k < len(dt_arr) else 1.0
        F, Q = build_F_Q(dt, q_proc)
        Pk = P_filt[k]
        Pk1_pred = P_pred[k+1]
        C = Pk @ F.T @ np.linalg.inv(Pk1_pred)
        x_smooth[k] = x_filt[k] + C @ (x_smooth[k+1] - x_pred[k+1])
        P_smooth[k] = Pk + C @ (P_smooth[k+1] - Pk1_pred) @ C.T

    # --- 5) Guardar CSV suavizado ---
    out_rows = []
    for i in range(N):
        xs, ys, vxs, vys = x_smooth[i]
        out_rows.append({
            "frame_index": int(frames[i]),
            "track_id": tid0,
            "cx_s": xs, "cy_s": (-ys if flip_image_y else ys),
            "vx_s": vxs, "vy_s": (-vys if flip_image_y else vys)
        })

    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["frame_index","track_id","cx_s","cy_s","vx_s","vy_s"])
        w.writeheader()
        for r in out_rows: w.writerow(r)
    print("[OK] CSV suavizado guardado en:", os.path.abspath(csv_out))

    # --- 6) Plot comparativa ---
    if show_plot:
        ys_plot = -cy if flip_image_y else cy
        ys_s    = np.array([r["cy_s"] for r in out_rows], dtype=float)
        xs_s    = np.array([r["cx_s"] for r in out_rows], dtype=float)

        plt.figure()
        # línea suavizada
        plt.plot(xs_s, ys_s, linewidth=1.5, label="RTS suavizada")
        # puntos originales
        plt.scatter(cx, ys_plot, s=10, alpha=0.5, label="original")
        plt.title("Trayectoria (cx, cy) — Kalman+RTS sobre CSV (ID_0)")
        plt.xlabel("cx (px)"); plt.ylabel("cy (px)" + (" [eje invertido]" if flip_image_y else ""))
        if equal_aspect: plt.gca().set_aspect("equal", adjustable="box")
        plt.grid(True, linestyle="--", alpha=0.3); plt.legend()
        if save_plot_path:
            plt.savefig(save_plot_path, bbox_inches="tight", dpi=150)
            print("[OK] Figura guardada en:", os.path.abspath(save_plot_path))
        plt.show()


# --- Main orchestration ---
def process_and_visualize(ruta_json, frame_indices, path_imgs, pause):                              #Orquestador #TODO: Entender esto
    try:                                                                                            #Valida estructura frames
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

    # --- PASO 1: Pre-procesamiento ---                                                             #Preprocesa todos los frames con process_object_detections
    print("--- PASO 1: Pre-processing all frames ---")
    for i in range(len(all_frame_data)):
        info_frame = all_frame_data[i]
        od_list = info_frame.get("od", [])
        info_frame["od"] = process_object_detections(od_list, i)
    print("--- Pre-processing complete ---")
    # === CREA EL LOGGER AQUÍ ===                                                                   
    traj_logger = MultiClassLogger(
        TrajectoryLogger(
            class_labels,
            target_label="person",
            outfile_pred="fichero_person_pred.csv",
            outfile_corr="fichero_person_corr.csv",
            decimals=2,
            overwrite=True
        ),
        TrajectoryLogger(
            class_labels,
            target_label="chair",
            outfile_pred="fichero_chair_pred.csv",
            outfile_corr="fichero_chair_corr.csv",
            decimals=2,
            overwrite=True
        )
    )


    # --- PASO 1.5: Inicialización de trackers para el primer fotograma solicitado ---
    global ACTIVE_TRACKERS, CLASS_COUNTERS
    ACTIVE_TRACKERS = {}                                                                        # reset de ACTIVE_TRACKERS
    # (Opcional) resetear contadores por clase si quieres IDs empezando en 1 cada ejecución
    CLASS_COUNTERS = {cid: 0 for cid in class_labels.values()}                                  # reset de CLASS_COUNTERS

    first_frame_idx = frame_indices[0]                                                          # inicializa pistas en el primer frame solcitado
    if 0 <= first_frame_idx < len(all_frame_data):
        first_od = all_frame_data[first_frame_idx].get('od', [])
        # --- SILLAS: crear 4 pistas fijas con IDs conocidas ---
        chairs_first = [o for o in first_od if o.get('objectClass') == CHAIR_CLASS_ID]
        if len(chairs_first) >= 4:
            idxs = order_four_corners(chairs_first)[:4]  # TL, TR, BR, BL
            for k, idx in enumerate(idxs):
                tid = FIXED_CHAIR_IDS[k]
                obj = chairs_first[idx]
                if tid in ACTIVE_TRACKERS:
                    continue
                ACTIVE_TRACKERS[tid] = KalmanTracker(obj['centroid'])
                # Q más rígida para sillas
                ACTIVE_TRACKERS[tid].q_base = Q_BASE_BY_CLASS.get(CHAIR_CLASS_ID, ACTIVE_TRACKERS[tid].q_base)
                ACTIVE_TRACKERS[tid].set_dt(1.0)

                TRACK_META[tid] = {"class_id": CHAIR_CLASS_ID, "misses": 0, "hits": 1, "state": "Confirmed"}
                obj['id'] = tid  # por si quieres verlo ya en el primer frame
                # semilla para FF en logger
                try:
                    # MultiClassLogger => el segundo TrajectoryLogger es chair
                    # guardamos última corrección inicial (pos + v=0)
                    cx, cy = obj['centroid']
                    for lg in getattr(traj_logger, 'loggers', []):
                        if isinstance(lg, TrajectoryLogger) and lg.target_cid == CHAIR_CLASS_ID:
                            lg.last_corr[tid] = np.array([cx, cy, 0.0, 0.0], dtype=float)
                except Exception:
                    pass
        else:
            print(f"[WARN] En el frame inicial hay {len(chairs_first)} sillas; "
                f"se corregirán cuando aparezcan las 4 simultáneamente.")

        for obj in first_od:                                                                    # Por cada detección válida
            class_id = obj.get('objectClass', -1)
            if class_id == CHAIR_CLASS_ID:
                continue  # las sillas ya están creadas arriba con IDs fijos
            if class_id in class_labels.values():                                                   # (Si la detección es válida)
                track_id = generate_track_id(class_id)                                                  #Crea track_id
                # Evitar múltiple creación del tracker de persona
                if class_id == class_labels["person"] and track_id in ACTIVE_TRACKERS:
                    continue
                obj['id'] = track_id                                                                            #TODO: Entender la diferencia entre ACTIVE_TRACKERS Y TRACKERS_META
                ACTIVE_TRACKERS[track_id] = KalmanTracker(obj['centroid'])                              #Genera los trackers activos:Reproduce el algoritmo de KalmanTracker
                TRACK_META[track_id] = {"class_id": class_id, "misses": 0, "hits": 1, "state": "Tentative"}                             #Genera TRACK_META
                
    
    
    # --- PASO 2: Cálculo de tracking hacia adelante ---
    print("\n--- PASO 2: Calculating forward tracking for all frames ---")                              
    for i in range(len(frame_indices) - 1):                                                             #Para cada par de k_actual y k_posterior consecutivo de frame_indices
        current_frame_idx = frame_indices[i]                                                             #Llama a track_objects_forward para propagar IDs y actualizar trackers
        posterior_frame_idx = frame_indices[i + 1]                                                             
        if not (0 <= current_frame_idx < len(all_frame_data)
                and 0 <= posterior_frame_idx < len(all_frame_data)):
            continue

        current_frame_objects = all_frame_data[current_frame_idx].get('od', [])
        posterior_frame_objects = all_frame_data[posterior_frame_idx].get('od', [])

        # Propaga IDs persistentes y actualiza trackers
        track_objects_forward(current_frame_objects, posterior_frame_objects,
                              current_frame_idx, posterior_frame_idx, traj_logger)
    print("--- Tracking calculation complete ---")

    # --- PASO 3: Visualización                                                                         #Visualización de cada frame_idx
    print("\n--- PASO 3: Visualizing results ---")
    plt.ion()
    fig = plt.figure(figsize=(12, 8))

    for frame_index in frame_indices:
        if not (0 <= frame_index < len(all_frame_data)):
            print(f"Error: Frame {frame_index} is out of range.")
            continue

        info_frame = all_frame_data[frame_index]
        od_frame_list = info_frame.get("od", [])

        print_info_frame(info_frame, frame_index)                                                       #Imprime info

        image = build_image(frame_index, path_imgs)
        if image is None:
            continue

        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)                                              #Carga imagen 
        image_with_drawings = draw_interface(image_rgb, od_frame_list)

        # --- NUEVO: guardar frame overlay en disco ---
        frames_dir = os.path.join(OUTPUT_DIR, "frames_overlay")
        os.makedirs(frames_dir, exist_ok=True)
        out_path = os.path.join(frames_dir, f"{frame_index:06d}.png")
        overlay_bgr = cv2.cvtColor(image_with_drawings, cv2.COLOR_RGB2BGR)
        cv2.imwrite(out_path, overlay_bgr)

        plt.clf()
        plt.imshow(image_with_drawings)                                                                 #Dibuja Bboxes
        plt.axis('off')
        plt.title(f"Frame number: {frame_index}", fontsize=10, color='black')
        plt.draw()
        plt.pause(pause)                                                                                #Refresca matplotlib con pause
    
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
    k_inicial = 0
    k_final = 4500
    n_k = 10                                   #FIXME: Antes a 10, me salian 9 personas
    pause = 0.0001

    frame_indices = list(range(k_inicial, k_final + 1, n_k))
    print("Frames to be analyzed:", frame_indices)

    process_and_visualize(route_json_OD, frame_indices, route_json_imag, pause)
    # === Crear los CSV 'plain' a partir de las CORRECCIONES ===
    mirror_corr_to_plain("fichero_person_corr.csv", "fichero_person.csv")
    mirror_corr_to_plain("fichero_chair_corr.csv",  "fichero_chair.csv")

    # Graficar la trayectoria leída del CSV de la misma carpeta
    out_png = os.path.join(os.path.dirname(__file__), "trayectoria_ID0.png")
    plot_person_trajectory("fichero_person.csv", save_path=out_png, show=True)
    print("[INFO] Gráfica guardada en:", os.path.abspath(out_png))

    # Nube de (cx, cy) como puntitos
    out_png_2d = os.path.join(os.path.dirname(__file__), "trayectoria_ID0_scatter.png")     #Nube 2-D (cx, cy) de puntos de predicción
    plot_points_2d_from_csv(
        csv_path="fichero_person.csv",
        save_path=out_png_2d,
        show=True,
        color_by_time=True,   # gradiente por frame
        equal_aspect=True,    # aspecto 1:1
        flip_image_y=False,   # pon True si quieres “arriba+”
        sample_every=1
    )
    print("[INFO] Scatter guardado en:", os.path.abspath(out_png_2d))
    out_png_line = os.path.join(os.path.dirname(__file__), "trayectoria_ID0_linea.png")     #Unión de Nube 2-D de predicción
    plot_points_2d_with_line_from_csv(
        csv_path="fichero_person.csv",                      # CSV de trayectoria de predicción --> trayectoria_ID.png & trayectoria_ID0_scatter.png & trayectoria_ID0_linea.png
        save_path=out_png_line,
        show=True,
        equal_aspect=True,
        flip_image_y=False,   # pon True si quieres “arriba positivo”
        sample_every=1
    )
    print("[INFO] Línea+Puntos guardado en:", os.path.abspath(out_png_line))
    csv_in  = os.path.join(os.path.dirname(__file__), "fichero_person.csv")
    csv_out = os.path.join(os.path.dirname(__file__), "fichero_person_suavizado.csv")       # CSV con columnas suavizadas (cx_s, cy_s, vx_s, vy_s) con Kalman Forward +RTS
    png_out = os.path.join(os.path.dirname(__file__), "trayectoria_ID0_suavizada_RTS.png")  # linea suavizada (RTS) sobre trayectoria de predicción

    smooth_csv_with_kalman_rts(
        csv_in=csv_in,
        csv_out=csv_out,
        q_proc=5e-4,     # prueba 1e-3, 5e-4 (más suave) o 5e-3 (menos suave)
        r_meas=4.0,      # 1.0–4.0 según ruido de tus medidas
        show_plot=True,
        save_plot_path=png_out,
        equal_aspect=True,
        flip_image_y=False
    )
    # === Plots/CSV de PREDICCIONES (opcional) ===
    plot_points_2d_with_line_from_csv(
        csv_path="fichero_person_pred.csv",
        save_path=os.path.join(os.path.dirname(__file__), "trayectoria_ID0_pred_linea.png"),    #Trayectoria predicha (estado statePre) del KF, antes de la corrección
        show=True
    )

    # === Plots/CSV de CORRECCIONES ===
    plot_points_2d_with_line_from_csv(
        csv_path="fichero_person_corr.csv",
        save_path=os.path.join(os.path.dirname(__file__), "trayectoria_ID0_corr_linea.png"),    #Trayectoria corregida (statePost) con FF corto + Predicción
        show=True
    )

    # === Suavizado sobre las CORRECCIONES ===
    smooth_corrections_csv_with_kalman_rts(
        csv_in="fichero_person_corr.csv",
        csv_out="fichero_person_corr_suavizado.csv",
        q_proc=5e-4,
        r_meas=4.0,
        show_plot=True,
        save_plot_path=os.path.join(os.path.dirname(__file__), "trayectoria_ID0_corr_suavizada_RTS.png"),
        equal_aspect=True,
        flip_image_y=False
    )
    # === CHAIR: PREDICCIONES ===
    plot_points_2d_with_line_from_csv(
        csv_path="fichero_chair_pred.csv",
        save_path=os.path.join(os.path.dirname(__file__), "trayectoria_chair_pred_linea.png"),
        show=True
    )

    # === CHAIR: CORRECCIONES ===
    plot_points_2d_with_line_from_csv(
        csv_path="fichero_chair_corr.csv",
        save_path=os.path.join(os.path.dirname(__file__), "trayectoria_chair_corr_linea.png"),
        show=True
    )

    # === CHAIR: Suavizado RTS sobre correcciones ===
    smooth_corrections_csv_with_kalman_rts(
        csv_in="fichero_chair_corr.csv",
        csv_out="fichero_chair_corr_suavizado.csv",
        q_proc=5e-4,
        r_meas=4.0,
        show_plot=True,
        save_plot_path=os.path.join(os.path.dirname(__file__), "trayectoria_chair_corr_suavizada_RTS.png"),
        equal_aspect=True,
        flip_image_y=False
    )
