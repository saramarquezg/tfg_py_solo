# p_20251028_objects_export_fixed_integrated_NO_WH.py
from __future__ import annotations
import os, cv2, csv, json, math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon # <--- NUEVO
from collections import defaultdict, OrderedDict
from scipy.optimize import linear_sum_assignment

# =========================
# PARÁMETROS / CONSTANTES
# =========================

OUTPUT_DIR = "trajectories_cam1_TAB_p_20251028"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Carpeta para guardar frames con overlay de tracks
FRAMES_OVERLAY_DIR = os.path.join(OUTPUT_DIR, "frames_overlay")
os.makedirs(FRAMES_OVERLAY_DIR, exist_ok=True)


# Que las gráficas tengan el mismo sentido de Y que la imagen
PLOTS_MATCH_IMAGE_Y = True

# Polígono del tablero en coordenadas de imagen (ajusta si recalibras)
TABLE_POLY = np.array([
    [770.0, 576.3],   # V0
    [1054.1, 383.6],  # V1
    [1259.7, 435.7],  # V2
    [996.3, 680.5]    # V3
], dtype=np.float32)

HUGE_COST = 1e9
N_FF = 2  # forward-fill de corrección para persona en misses cortos

def draw_table_edges(image_rgb,
                     poly_np=TABLE_POLY,
                     color=(0, 255, 255),
                     thickness=2):
    """Dibuja el contorno del tablero TABLE_POLY sobre la imagen (OpenCV)."""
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
    """Dibuja TABLE_POLY en el eje ax (para las gráficas 2D de trayectorias)."""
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


class_labels = {
    "person": 0,
    # Puedes añadir más clases si quieres listarlas
    "cutterly": 3,           # listado informativo
    "glass": 5,
    "napkin": 12,
    "tablecloth": 14,
    "soup_plate": 26,
    "dinner_plate": 27,
}
CLASS_ID_PREFIX = {
    0:"ID_00",
    3:"ID_03",
    5:"ID_05",
    12:"ID_12",
    14:"ID_14",
    26:"ID_26",
    27:"ID_27",
}

# Clases con tracker de caja (8D en esquinas). NADA de (w,h)
OBJECT_CLASS_IDS = [5, 12, 14, 26, 27]

# Parámetros por clase
CLASS_PARAMS = {
    0:  {"name":"person","max_detections":1,"max_missed":30,"min_hits":1,"gate_chi2":5.991},
    5:  {"name":"glass","max_detections":4,"max_missed":12,"min_hits":3,
         "gate_dist_px":80.0,"min_iou":0.05,"tau":0.60,"alpha":0.70,"max_d":200.0,"kx":0.50},
    12: {"name":"napkin","max_detections":4,"max_missed":12,"min_hits":3,
         "gate_dist_px":80.0,"min_iou":0.05,"tau":0.60,"alpha":0.70,"max_d":200.0,"kx":0.50},
    14: {"name":"tablecloth","max_detections":1,"max_missed":5,"min_hits":5,
         "gate_dist_px":60.0,"min_iou":0.10,"tau":0.55,"alpha":0.75,"max_d":150.0,"kx":0.50},
    26: {"name":"soup_plate","max_detections":4,"max_missed":12,"min_hits":3,
         "gate_dist_px":80.0,"min_iou":0.05,"tau":0.60,"alpha":0.70,"max_d":200.0,"kx":0.50},
    27: {"name":"dinner_plate","max_detections":4,"max_missed":12,"min_hits":3,
         "gate_dist_px":80.0,"min_iou":0.05,"tau":0.60,"alpha":0.70,"max_d":200.0,"kx":0.50},
}



# =========================
# UTILIDADES / GEOMETRÍA
# =========================
def ensure_dir(path:str):
    d = os.path.dirname(path)
    if d and not os.path.exists(d):
        os.makedirs(d, exist_ok=True)

def get_class_name_by_id(class_id):
    for name, idx in class_labels.items():
        if idx == class_id:
            return name
    return f"Unknown({class_id})"

def normalize_bbox_xyxy(b, img_w=None, img_h=None):
    """
    Asegura XYXY ordenado. NO convierte desde (x,y,w,h).
    NO usa (w,h) en ningún sitio. Solo reordena y recorta a imagen si se conoce W,H.
    """
    x1,y1,x2,y2 = map(float, b)
    if x2 < x1: x1,x2 = x2,x1
    if y2 < y1: y1,y2 = y2,y1
    if img_w is not None and img_h is not None:
        x1 = max(0, min(x1, img_w-1)); x2 = max(0, min(x2, img_w-1))
        y1 = max(0, min(y1, img_h-1)); y2 = max(0, min(y2, img_h-1))
    return [x1,y1,x2,y2]

def create_centroid(bbox):
    x1,y1,x2,y2 = bbox
    return np.array([(x1+x2)/2.0, (y1+y2)/2.0], dtype=float)

def position_analysis(bbox):
    c = create_centroid(bbox)
    return c, float(np.linalg.norm(c))

def iou_xyxy(a,b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    iw = max(0.0, x2 - x1 + 1); ih = max(0.0, y2 - y1 + 1)
    inter = iw * ih
    ua = (a[2]-a[0]+1)*(a[3]-a[1]+1) + (b[2]-b[0]+1)*(b[3]-b[1]+1) - inter
    return inter/ua if ua > 0 else 0.0

def centroid_xyxy(b):
    return np.array([(b[0]+b[2])/2.0, (b[1]+b[3])/2.0], dtype=float)

def euclid_centroid_dist(a,b,kx=0.50):
    ca, cb = centroid_xyxy(a), centroid_xyxy(b)
    dx = kx*(cb[0]-ca[0]); dy = (cb[1]-ca[1])
    return float(math.hypot(dx,dy))

def cost_iou_dist(box_pred, box_det, max_distance=500.0, alpha=0.5, kx=1.0):
    """
    Coste híbrido IoU + distancia de centroides (normalizada).
    NO usa (w,h) en el estado ni en el cálculo explícito; solo la geometría xyxy.
    """
    i = iou_xyxy(box_pred, box_det)
    d = euclid_centroid_dist(box_pred, box_det, kx=kx)
    d_norm = min(d/max_distance, 1.0)
    return alpha*(1.0 - i) + (1.0-alpha)*d_norm

# =========================
# PRE-PROCESADO DE DETECC.
# =========================
def process_object_detections(od_list, frame_index, img_w=None, img_h=None):
    """
    Asumimos que el JSON YA VIENE en formato [x1,y1,x2,y2].
    NO convertimos desde (x,y,w,h). NO usamos (w,h).
    """
    for i, obj in enumerate(od_list):
        bbox = obj.get("bbox", [])
        if len(bbox) == 4:
            bbox = normalize_bbox_xyxy(bbox, img_w, img_h)
            obj["bbox"] = bbox
            centroid, module = position_analysis(bbox)
            obj["centroid"] = centroid
            obj["module"] = module
            obj["det_id"] = f"{frame_index}-{i}"
    return od_list

# =========================
# KALMAN PERSON (OpenCV)
# =========================
class KalmanTracker:
    """PERSONA: estado [x,y,vx,vy], medida [x,y]. NO hay (w,h)."""
    def __init__(self, initial_pos):
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.measurementMatrix = np.array([[1,0,0,0],[0,1,0,0]], np.float32)
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 3.0
        self.kf.statePost = np.array([[initial_pos[0]],[initial_pos[1]],[0],[0]], dtype=np.float32)
        self.kf.errorCovPost = np.eye(4, dtype=np.float32) * 1.0
        self.q_base = 5e-3
        self.set_dt(1.0)
    def set_dt(self, dt: float):
        F = np.array([[1,0,dt,0],[0,1,0,dt],[0,0,1,0],[0,0,0,1]], np.float32)
        self.kf.transitionMatrix = F
        dt2, dt3, dt4 = dt*dt, dt*dt*dt, dt*dt*dt*dt
        q = self.q_base
        Q = np.array([[dt4/4,0,dt3/2,0],[0,dt4/4,0,dt3/2],[dt3/2,0,dt2,0],[0,dt3/2,0,dt2]], np.float32) * q
        self.kf.processNoiseCov = Q
    def predict(self):
        return self.kf.predict()[0:2].flatten()
    def update(self, measurement):
        self.kf.correct(np.array(measurement, np.float32).reshape(2,1))
    def get_state(self):
        return self.kf.statePost.flatten()

def gating_distance_person(tracker: 'KalmanTracker', z_xy):
    """Mahalanobis 2D en espacio de medida (H,R,P_pred)."""
    kf = tracker.kf
    H = kf.measurementMatrix.astype(np.float32)
    R = kf.measurementNoiseCov.astype(np.float32)
    x_pred = kf.statePre.reshape(-1,1).astype(np.float32)
    P_pred = kf.errorCovPre.astype(np.float32)
    z = np.array(z_xy, np.float32).reshape(2,1)
    y = z - H @ x_pred
    S = H @ P_pred @ H.T + R
    try:
        invS = np.linalg.inv(S)
    except np.linalg.LinAlgError:
        return np.inf
    d2 = float((y.T @ invS @ y).item())
    return d2

def match_detections_to_tracks_person(detections, track_ids, gate_chi2):
    """Emparejamiento PERSON con Hungarian sobre distancia de Mahalanobis."""
    if not detections or not track_ids:
        return {}
    N, M = len(detections), len(track_ids)
    cost = np.full((N, M), HUGE_COST, dtype=np.float32)
    for i, det in enumerate(detections):
        z = det['centroid']
        for j, tid in enumerate(track_ids):
            tr = ACTIVE_TRACKERS[tid]
            d2 = gating_distance_person(tr, z)
            if d2 <= gate_chi2:
                cost[i, j] = d2
    rows, cols = linear_sum_assignment(cost)
    matches = {}
    for r, c in zip(rows, cols):
        if cost[r, c] < HUGE_COST:
            matches[r] = track_ids[c]
    return matches

def inflate_when_missed(tracker: 'KalmanTracker', factor_Q=1.4, max_mult=50.0):
    """Infla Q cuando hay miss para facilitar reenganche posterior."""
    if hasattr(tracker, 'q_base'):
        tracker.q_base = min(tracker.q_base * factor_Q, 1e-2 * max_mult)
    else:
        kf = tracker.kf
        kf.processNoiseCov[:] = np.minimum(kf.processNoiseCov * factor_Q, kf.processNoiseCov * max_mult)

# =========================
# KALMAN OBJETOS (8D ESQUINAS)
# =========================
class BoxKF8:
    """Estado [x1,y1,x2,y2,vx1,vy1,vx2,vy2], medida [x1,y1,x2,y2]. NUNCA (w,h)."""
    def __init__(self, init_bbox, dt=1.0, q_pos=1e-2, q_vel=1e-1, r_meas=3.0):
        self.gamma = 0.85
        self.vmax  = 25.0   # por defecto
        self.x = np.array([init_bbox[0],init_bbox[1],init_bbox[2],init_bbox[3], 0,0,0,0], dtype=float)
        self.P = np.eye(8, dtype=float) * 10.0
        self.Q = np.diag([q_pos,q_pos,q_pos,q_pos, q_vel,q_vel,q_vel,q_vel]).astype(float)
        self.R = np.eye(4, dtype=float) * float(r_meas)
        self.H = np.zeros((4,8), dtype=float); self.H[0,0]=self.H[1,1]=self.H[2,2]=self.H[3,3]=1.0
        self.set_dt(dt)
    def set_dt(self, dt: float):
        F = np.eye(8, dtype=float)
        F[0,4]=dt; F[1,5]=dt; F[2,6]=dt; F[3,7]=dt
        self.F = F
    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        # --- fricción + tope de velocidad ---
        for k in (4,5,6,7):  # vx1,vy1,vx2,vy2
            self.x[k] *= self.gamma
            if   self.x[k] >  self.vmax: self.x[k] =  self.vmax
            elif self.x[k] < -self.vmax: self.x[k] = -self.vmax


        return self.x.copy()
    def correct(self, z4):
        z = np.array(z4, dtype=float).reshape(4,1)
        x = self.x.reshape(8,1)
        H,R,P = self.H, self.R, self.P
        y = z - H@x
        S = H@P@H.T + R
        K = P@H.T@np.linalg.inv(S)
        x_new = x + K@y
        I = np.eye(8, dtype=float)
        P_new = (I - K@H)@P
        self.x = x_new.flatten()
        self.P = P_new
        return self.x.copy()
    def bbox(self):
        x1,y1,x2,y2 = self.x[0], self.x[1], self.x[2], self.x[3]
        if x2 < x1: x1,x2 = x2,x1
        if y2 < y1: y1,y2 = y2,y1
        return np.array([x1,y1,x2,y2], dtype=float)

# =========================
# TRACKER POR CLASE OBJETO
# =========================
class ClassObjectTracker:
    """
    Asociación OBJETOS por clase:
      - Predice KF8 (solo esquinas), coste IoU+distancia centroides (sin w,h),
        gateo previo (dist/IoU), Hungarian, correct, misses/poda.
      - Registra PRED/CORR en matrices anchas:
        frame_index -> {<tid>_cx,<tid>_cy,<tid>_x1,<tid>_y1,<tid>_x2,<tid>_y2}
    """
    def __init__(self, class_id:int, params:dict):
        self.class_id = class_id
        self.params = params
        self.tracks = {}   # tid -> {"kf":BoxKF8, "misses":int, "hits":int, "state":str}
        self.tid2bbox_pred = {}
        self.frames_seen = set()
        self.pred_rows = OrderedDict()  # frame -> dict columnas
        self.corr_rows = OrderedDict()
        self.all_tids = []  # orden de aparición
        self.final_conf_frames = {}  # tid -> frames confirmados acumulados (no se pierde al podar)


    def _new_tid(self) -> str:
        base = CLASS_ID_PREFIX[self.class_id]
        next_num = sum(1 for _ in self.tracks) + 1
        return f"{base}_{next_num}"

    def _write_pred_row(self, frame_index:int, tid:str, bbox):
        cx, cy = centroid_xyxy(bbox)
        row = self.pred_rows.setdefault(frame_index, {})
        row[f"{tid}_cx"] = cx; row[f"{tid}_cy"] = cy
        row[f"{tid}_x1"] = bbox[0]; row[f"{tid}_y1"] = bbox[1]
        row[f"{tid}_x2"] = bbox[2]; row[f"{tid}_y2"] = bbox[3]

    def _write_corr_row(self, frame_index:int, tid:str, bbox):
        cx, cy = centroid_xyxy(bbox)
        row = self.corr_rows.setdefault(frame_index, {})
        row[f"{tid}_cx"] = cx; row[f"{tid}_cy"] = cy
        row[f"{tid}_x1"] = bbox[0]; row[f"{tid}_y1"] = bbox[1]
        row[f"{tid}_x2"] = bbox[2]; row[f"{tid}_y2"] = bbox[3]

    def _predict_all(self, dt:float, frame_index:int):
        """Predice todos y guarda fila ANCHA de predicción (centroide + bbox)."""
        self.tid2bbox_pred.clear()
        for tid, node in self.tracks.items():
            kf: BoxKF8 = node["kf"]
            kf.set_dt(dt); kf.predict()
            b = kf.bbox()
            self.tid2bbox_pred[tid] = b
            self._write_pred_row(frame_index, tid, b)
        self.frames_seen.add(frame_index)

    def _build_cost(self, dets, alpha=0.5, max_d=500.0, kx=1.0):
        tids = list(self.tracks.keys())
        N, M = len(tids), len(dets)
        if N == 0 or M == 0: return tids, None

        cost = np.full((N, M), HUGE_COST, dtype=float)
        gd   = float(self.params.get("gate_dist_px", 120.0))
        miou = float(self.params.get("min_iou", 0.05))
        tau  = float(self.params.get("tau", 0.60))       # <--- nuevo
        alpha = float(self.params.get("alpha", 0.70))     # <--- nuevo
        max_d = float(self.params.get("max_d", 200.0))    # <--- nuevo
        kx    = float(self.params.get("kx", 0.50))        # <--- nuevo
        for i, tid in enumerate(tids):
            pb = self.tid2bbox_pred.get(tid, self.tracks[tid]["kf"].bbox())
            for j, det in enumerate(dets):
                db = det["bbox"]
                if euclid_centroid_dist(pb, db, kx=kx) > gd: 
                    continue
                if miou > 0 and iou_xyxy(pb, db) < miou:
                    continue
                c = cost_iou_dist(pb, db, max_distance=max_d, alpha=alpha, kx=kx)
                if c <= tau:
                    cost[i, j] = c
                # si c > tau, se deja HUGE_COST (rechazado)

        return tids, cost

    def update(self, dets, dt:float, frame_index:int):
        """
        1) Predicción y logging de pred.
        2) Coste + Hungarian -> asignaciones.
        3) Corrección (logging corr), creación de nuevas pistas, misses/poda.
        """
        # 1) Predict
        self._predict_all(dt, frame_index)

        # 2) Asociación
        tids, cost = self._build_cost(dets)
        used_tids, used_dets = set(), set()
        assign = []
        if cost is not None:
            r, c = linear_sum_assignment(cost)
            for i, j in zip(r, c):
                if cost[i, j] < HUGE_COST:
                    assign.append((i, j))
                    used_tids.add(tids[i]); used_dets.add(j)

        # 3) Correct asignados
        for i, j in assign:
            tid = tids[i]
            node = self.tracks[tid]
            kf: BoxKF8 = node["kf"]
            db = dets[j]["bbox"]
            kf.correct(db)
            node["misses"] = 0
            node["hits"] = node.get("hits", 0) + 1
            if node.get("state", "Tentative") == "Tentative" and node["hits"] >= self.params.get("min_hits", 1):
                node["state"] = "Confirmed"
            if node.get("state") == "Confirmed":
                node["conf_frames"] = node.get("conf_frames", 0) + 1
                self.final_conf_frames[tid] = node["conf_frames"]
    
            b = kf.bbox()
            self._write_corr_row(frame_index, tid, b)
            dets[j]["id"] = tid if node["state"] == "Confirmed" else f"{tid}(tentative)"
            if tid not in self.all_tids:
                self.all_tids.append(tid)

        # 4) Crear nuevas pistas para detecciones libres (si hay hueco)
        max_det = int(self.params.get("max_detections", 9999))
        confirmed = sum(1 for n in self.tracks.values() if n.get("state") == "Confirmed")
        for j, det in enumerate(dets):
            if j in used_dets:
                continue
            if confirmed >= max_det:
                continue

            tid = self._new_tid()

            # === KF + tuning por clase ===
            kf = BoxKF8(det["bbox"], dt=dt)
            if self.class_id == 14:          # tablecloth
                kf.Q = np.diag([1e-3]*4 + [1e-3]*4).astype(float)
                kf.vmax = 8.0
            elif self.class_id in (12,):     # napkin
                kf.vmax = 14.0
            else:
                kf.vmax = 25.0
            # ==============================

            self.tracks[tid] = {"kf": kf, "misses": 0, "hits": 1, "state": "Tentative", "conf_frames": 0}
            det["id"] = f"{tid}(tentative)"
            if tid not in self.all_tids:
                self.all_tids.append(tid)
            # Semillas para pred/corr en el frame de creación
            self._write_pred_row(frame_index, tid, kf.bbox())
            self._write_corr_row(frame_index, tid, kf.bbox())






        # 5) Misses y poda (además escribir predicción como "corrección" para continuidad)
        max_missed = int(self.params.get("max_missed", 20))
        for tid in list(self.tracks.keys()):
            if tid in used_tids:
                continue
            self.tracks[tid]["misses"] = self.tracks[tid].get("misses", 0) + 1
            # si el track aún es Tentative y ya falló una vez → eliminar (ruido)
            if self.tracks[tid].get("state", "Tentative") == "Tentative" and self.tracks[tid]["misses"] >= 1:
                self.tracks.pop(tid, None)
                continue

            bpred = self.tid2bbox_pred.get(tid, self.tracks[tid]["kf"].bbox())
            self._write_corr_row(frame_index, tid, bpred)
            if self.tracks[tid]["misses"] > max_missed:
                self.final_conf_frames[tid] = self.tracks[tid].get("conf_frames", 0)
                self.tracks.pop(tid, None)

    # Inyecta labels de tracks no emparejados para que se pinte su ID
    def inject_draw_labels(self, od_list):
        present_ids = {o.get("id") for o in od_list if isinstance(o.get("id"), str)}
        for tid, b in self.tid2bbox_pred.items():
            if tid in present_ids:
                continue
            c = centroid_xyxy(b)
            od_list.append({
                "objectClass": self.class_id,
                "bbox": b.tolist(),
                "centroid": c,
                "id": tid
            })

    # ===== EXPORTACIÓN (8 ficheros por clase) =====
    def export_wide_csvs_and_plots(self, base_prefix:str):
        frames_sorted = sorted(self.frames_seen)
        MIN_CONF_FRAMES = 5
        tids = [tid for tid in self.all_tids
                if self.final_conf_frames.get(tid, 0) >= MIN_CONF_FRAMES]

    

        
        
        def write_wide(rows_dict, csv_path):
            ensure_dir(csv_path)
            headers = ["frame_index"]
            for tid in tids:
                headers += [f"{tid}_cx", f"{tid}_cy", f"{tid}_x1", f"{tid}_y1", f"{tid}_x2", f"{tid}_y2"]
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(headers)
                for fr in frames_sorted:
                    rowd = rows_dict.get(fr, {})
                    row = [fr]
                    for tid in tids:
                        row.append(rowd.get(f"{tid}_cx",""))
                        row.append(rowd.get(f"{tid}_cy",""))
                        row.append(rowd.get(f"{tid}_x1",""))
                        row.append(rowd.get(f"{tid}_y1",""))
                        row.append(rowd.get(f"{tid}_x2",""))
                        row.append(rowd.get(f"{tid}_y2",""))
                    w.writerow(row)

        pred_csv = os.path.join(OUTPUT_DIR, f"{base_prefix}_prediction_trajectory_cam1.csv")
        corr_csv = os.path.join(OUTPUT_DIR, f"{base_prefix}_correction_trajectory_cam1.csv")
        write_wide(self.pred_rows, pred_csv)
        write_wide(self.corr_rows, corr_csv)
        print(f"[OK] {pred_csv}")
        print(f"[OK] {corr_csv}")

        # Plots multi-track (por centroides)
        def plot_wide(csv_in, png_out, title):
            try:
                with open(csv_in, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    cols = reader.fieldnames or []
                    tids_local = [c[:-3] for c in cols if c.endswith("_cx")]
                    series = defaultdict(lambda: {"x": [], "y": []})
                    for row in reader:
                        for tid in tids_local:
                            cx_key, cy_key = f"{tid}_cx", f"{tid}_cy"
                            if row.get(cx_key,"") != "" and row.get(cy_key,"") != "":
                                series[tid]["x"].append(float(row[cx_key]))
                                series[tid]["y"].append(float(row[cy_key]))
                plt.figure()
                ax = plt.gca()

                # Tablero
                _plot_table_poly(ax, TABLE_POLY,
                                 edgecolor='orange',
                                 linewidth=1.8,
                                 facecolor='none',
                                 linestyle='-',
                                 alpha=0.9,
                                 annotate=False,
                                 zorder=0)

                for tid, d in series.items():
                    if d["x"] and d["y"]:
                        ax.plot(d["x"], d["y"], linewidth=1.2, label=tid)
                plt.title(title); plt.xlabel("cx (px)"); plt.ylabel("cy (px)")
                ax.set_aspect("equal", adjustable="box")
                if PLOTS_MATCH_IMAGE_Y:
                    ax.invert_yaxis()
                plt.grid(True, linestyle="--", alpha=0.3)
                if len(series) > 0: plt.legend(fontsize=8, ncol=2)
                ensure_dir(png_out); plt.savefig(png_out, bbox_inches="tight", dpi=150)
                plt.close()
                print(f"[OK] {png_out}")
            except Exception as e:
                print(f"[WARN] plot_wide {csv_in}: {e}")


        plot_wide(pred_csv,
                  os.path.join(OUTPUT_DIR, f"{base_prefix}_prediction_trajectory_line_cam1.png"),
                  f"{base_prefix} — prediction (cx,cy)")
        plot_wide(corr_csv,
                  os.path.join(OUTPUT_DIR, f"{base_prefix}_correction_trajectory_line_cam1.png"),
                  f"{base_prefix} — correction (cx,cy)")

        # RTS por centroide (columna por tid) + plot
        def rts_wide(csv_in, csv_out, png_out, title, q_proc=5e-4, r_meas=4.0):
            try:
                with open(csv_in, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    rows = list(reader)
                    if not rows: return
                    frames = [int(float(r["frame_index"])) for r in rows]
                    cols = reader.fieldnames or []
                    tids_local = [c[:-3] for c in cols if c.endswith("_cx")]
                    headers = ["frame_index"] + [f"{tid}_cx" for tid in tids_local] + [f"{tid}_cy" for tid in tids_local]
                    ensure_dir(csv_out)
                    with open(csv_out, "w", newline="", encoding="utf-8") as fo:
                        w = csv.writer(fo); w.writerow(headers)
                        series = defaultdict(lambda: {"x": [], "y": []})
                        frames_sorted = sorted(frames)
                        out_rows = {fr: [fr] + [""]*len(tids_local) + [""]*len(tids_local) for fr in frames_sorted}

                        for idx, tid in enumerate(tids_local):
                            cx_key = f"{tid}_cx"; cy_key = f"{tid}_cy"
                            f_list, x_list, y_list = [], [], []
                            for r in rows:
                                if r.get(cx_key,"") != "" and r.get(cy_key,"") != "":
                                    f_list.append(int(float(r["frame_index"])))
                                    x_list.append(float(r[cx_key])); y_list.append(float(r[cy_key]))
                            if len(f_list) >= 2:
                                xs_s, ys_s = _rts_xy_series(f_list, x_list, y_list, q_proc=q_proc, r_meas=r_meas)
                                order = np.argsort(f_list)
                                f_sorted = np.array(f_list)[order]
                                xs_sorted = np.array(xs_s)[order]
                                ys_sorted = np.array(ys_s)[order]
                                for fr, x_s, y_s in zip(f_sorted, xs_sorted, ys_sorted):
                                    row = out_rows.get(fr)
                                    if row is not None:
                                        row[1 + idx] = x_s
                                        row[1 + len(tids_local) + idx] = y_s
                                series[tid]["x"] = xs_sorted.tolist()
                                series[tid]["y"] = ys_sorted.tolist()
                        for fr in frames_sorted:
                            w.writerow(out_rows[fr])
                    print(f"[OK] {csv_out}")

                    plt.figure()
                    ax = plt.gca()

                    # Tablero
                    _plot_table_poly(ax, TABLE_POLY,
                                     edgecolor='orange',
                                     linewidth=1.8,
                                     facecolor='none',
                                     linestyle='-',
                                     alpha=0.9,
                                     annotate=False,
                                     zorder=0)

                    for tid, d in series.items():
                        if d["x"] and d["y"]:
                            ax.plot(d["x"], d["y"], linewidth=1.2, label=tid)
                    plt.title(title + " (RTS)"); plt.xlabel("cx (px)"); plt.ylabel("cy (px)")
                    ax.set_aspect("equal", adjustable="box")
                    if PLOTS_MATCH_IMAGE_Y:
                        ax.invert_yaxis()
                    plt.grid(True, linestyle="--", alpha=0.3)
                    if len(series) > 0: plt.legend(fontsize=8, ncol=2)
                    ensure_dir(png_out); plt.savefig(png_out, bbox_inches="tight", dpi=150)
                    plt.close()
                    print(f"[OK] {png_out}")






            except Exception as e:
                print(f"[WARN] rts_wide {csv_in}: {e}")

        rts_wide(pred_csv,
                 os.path.join(OUTPUT_DIR, f"{base_prefix}_prediction_trajectory_RTS_cam1.csv"),
                 os.path.join(OUTPUT_DIR, f"{base_prefix}_prediction_trajectory_RTS_line_cam1.png"),
                 f"{base_prefix} — prediction RTS")
        rts_wide(corr_csv,
                 os.path.join(OUTPUT_DIR, f"{base_prefix}_correction_trajectory_RTS_cam1.csv"),
                 os.path.join(OUTPUT_DIR, f"{base_prefix}_correction_trajectory_RTS_line_cam1.png"),
                 f"{base_prefix} — correction RTS")

# =========================
# RTS 2D (centroides)
# =========================
def _rts_xy_series(frames, xs, ys, q_proc=5e-4, r_meas=4.0):
    """Kalman CV 2D + RTS sobre una serie (frames,xs,ys)."""
    frames = np.array(frames, dtype=int)
    xs = np.array(xs, dtype=float); ys=np.array(ys, dtype=float)
    order = np.argsort(frames); frames=frames[order]; xs=xs[order]; ys=ys[order]
    dt_arr = np.diff(frames).astype(float); dt_arr[dt_arr<=0] = 1.0
    H = np.array([[1,0,0,0],[0,1,0,0]], dtype=float)
    R = np.eye(2, dtype=float)*float(r_meas)
    def build_F_Q(dt,q):
        F = np.array([[1,0,dt,0],[0,1,0,dt],[0,0,1,0],[0,0,0,1]], dtype=float)
        dt2,dt3,dt4 = dt*dt, dt*dt*dt, dt*dt*dt*dt
        Q = q*np.array([[dt4/4,0,dt3/2,0],[0,dt4/4,0,dt3/2],[dt3/2,0,dt2,0],[0,dt3/2,0,dt2]], dtype=float)
        return F,Q
    N=len(frames)
    x_pred=np.zeros((N,4), dtype=float); P_pred=np.zeros((N,4,4), dtype=float)
    x_filt=np.zeros((N,4), dtype=float); P_filt=np.zeros((N,4,4), dtype=float)
    x0=np.array([xs[0],ys[0],0.0,0.0], dtype=float)
    P0=np.diag([1.0,1.0,100.0,100.0]).astype(float)
    x_filt[0]=x0; P_filt[0]=P0
    for k in range(1,N):
        dt=float(dt_arr[k-1]); F,Q=build_F_Q(dt,q_proc)
        x_pred[k]=F@x_filt[k-1]; P_pred[k]=F@P_filt[k-1]@F.T + Q
        z=np.array([xs[k],ys[k]], dtype=float)
        y=z - H@x_pred[k]; S=H@P_pred[k]@H.T + R
        K=P_pred[k]@H.T@np.linalg.inv(S)
        x_filt[k]=x_pred[k] + K@y
        P_filt[k]=(np.eye(4,dtype=float)-K@H)@P_pred[k]
    x_s=np.zeros_like(x_filt); P_s=np.zeros_like(P_filt)
    x_s[-1]=x_filt[-1]; P_s[-1]=P_filt[-1]
    for k in range(N-2,-1,-1):
        dt=float(dt_arr[k]); F,_=build_F_Q(dt,q_proc)
        Pk=P_filt[k]; Pk1=P_pred[k+1]
        C=Pk@F.T@np.linalg.inv(Pk1)
        x_s[k]=x_filt[k] + C@(x_s[k+1]-x_pred[k+1])
        P_s[k]=Pk + C@(P_s[k+1]-Pk1)@C.T
    return x_s[:,0], x_s[:,1]

# =========================
# PERSON LOGGER (8 ficheros)
# =========================
class PersonLoggerExact:
    def __init__(self):
        self.pred = []  # (frame_index, cx, cy)
        self.corr = []  # (frame_index, cx, cy)
    def add_pred(self, frame_index, state_pre):
        self.pred.append((int(frame_index), float(state_pre[0]), float(state_pre[1])))
    def add_corr(self, frame_index, state_post):
        self.corr.append((int(frame_index), float(state_post[0]), float(state_post[1])))
    def _write_csv(self, rows, path):
        ensure_dir(path)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w=csv.writer(f); w.writerow(["frame_index","cx","cy"])
            for fr,cx,cy in rows: w.writerow([fr,cx,cy])


    def _plot_csv(self, csv_in, png_out, title):
        xs,ys=[],[]
        try:
            with open(csv_in,"r",encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    if row.get("cx")=="" or row.get("cy")=="":
                        continue
                    xs.append(float(row["cx"])); ys.append(float(row["cy"]))
        except FileNotFoundError:
            return
        plt.figure()
        ax = plt.gca()

        # Tablero
        _plot_table_poly(ax, TABLE_POLY,
                         edgecolor='orange',
                         linewidth=1.8,
                         facecolor='none',
                         linestyle='-',
                         alpha=0.9,
                         annotate=False,
                         zorder=0)

        if xs and ys:
            ax.plot(xs,ys,linewidth=1.5); ax.scatter(xs,ys,s=10)
        plt.title(title); plt.xlabel("cx (px)"); plt.ylabel("cy (px)")
        ax.set_aspect("equal",adjustable="box")
        if PLOTS_MATCH_IMAGE_Y:
            ax.invert_yaxis()
        plt.grid(True,linestyle="--",alpha=0.3)
        ensure_dir(png_out); plt.savefig(png_out,bbox_inches="tight",dpi=150); plt.close()
        print(f"[OK] {png_out}")



    def _rts_file(self, csv_in, csv_out, png_out, title):
        frames,xs,ys=[],[],[]
        try:
            with open(csv_in,"r",encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    if r.get("cx")=="" or r.get("cy")=="": continue
                    frames.append(int(float(r["frame_index"]))); xs.append(float(r["cx"])); ys.append(float(r["cy"]))
        except FileNotFoundError: return
        if len(frames)<2: return
        xs_s, ys_s = _rts_xy_series(frames, xs, ys, q_proc=5e-4, r_meas=4.0)
        ensure_dir(csv_out)
        with open(csv_out,"w",newline="",encoding="utf-8") as f:
            w=csv.writer(f); w.writerow(["frame_index","cx","cy"])
            for fr,xs_i,ys_i in zip(sorted(frames), xs_s, ys_s): w.writerow([fr,xs_i,ys_i])


        print(f"[OK] {csv_out}")
        plt.figure()
        ax = plt.gca()

        # Tablero
        _plot_table_poly(ax, TABLE_POLY,
                         edgecolor='orange',
                         linewidth=1.8,
                         facecolor='none',
                         linestyle='-',
                         alpha=0.9,
                         annotate=False,
                         zorder=0)

        ax.plot(xs_s,ys_s,linewidth=1.5); ax.scatter(xs_s,ys_s,s=10)
        plt.title(title+" (RTS)"); plt.xlabel("cx (px)"); plt.ylabel("cy (px)")
        ax.set_aspect("equal",adjustable="box")
        if PLOTS_MATCH_IMAGE_Y:
            ax.invert_yaxis()
        plt.grid(True,linestyle="--",alpha=0.3)
        ensure_dir(png_out); plt.savefig(png_out,bbox_inches="tight",dpi=150); plt.close()
        print(f"[OK] {png_out}")



    def export_all(self):
        self.pred.sort(key=lambda t:t[0]); self.corr.sort(key=lambda t:t[0])
        base_pred = os.path.join(OUTPUT_DIR,"ID_00_prediction_trajectory_cam1.csv")
        base_corr = os.path.join(OUTPUT_DIR,"ID_00_correction_trajectory_cam1.csv")
        self._write_csv(self.pred, base_pred); print(f"[OK] {base_pred}")
        self._write_csv(self.corr, base_corr); print(f"[OK] {base_corr}")
        self._plot_csv(base_pred, os.path.join(OUTPUT_DIR,"ID_00_prediction_trajectory_line_cam1.png"),
                       "ID_00 — prediction (cx,cy)")
        self._plot_csv(base_corr, os.path.join(OUTPUT_DIR,"ID_00_correction_trajectory_line_cam1.png"),
                       "ID_00 — correction (cx,cy)")
        self._rts_file(base_pred,
                       os.path.join(OUTPUT_DIR,"ID_00_prediction_trajectory_RTS_cam1.csv"),
                       os.path.join(OUTPUT_DIR,"ID_00_prediction_trajectory_RTS_line_cam1.png"),
                       "ID_00 — prediction RTS")
        self._rts_file(base_corr,
                       os.path.join(OUTPUT_DIR,"ID_00_correction_trajectory_RTS_cam1.csv"),
                       os.path.join(OUTPUT_DIR,"ID_00_correction_trajectory_RTS_line_cam1.png"),
                       "ID_00 — correction RTS")

# =========================
# DIBUJO EN IMAGEN
# =========================
palette = plt.get_cmap('hsv', len(class_labels))
CLASS_COLORS = { cid: tuple(int(c*255) for c in palette(i)[:3]) for i, cid in enumerate(class_labels.values()) }
CLASS_COLORS["Unknown"] = (128,128,128)

def draw_interface(image_rgb, od_sorted):
    """Dibuja bbox, centroide y el ID_XX_YY (para todos los objetos)."""
    for obj in od_sorted:
        bbox = obj.get("bbox", [])
        if len(bbox) == 4:
            x1,y1,x2,y2 = [int(v) for v in bbox]
            color = CLASS_COLORS.get(obj.get("objectClass"), CLASS_COLORS["Unknown"])
            cv2.rectangle(image_rgb, (x1,y1), (x2,y2), color, 2)
        if "centroid" in obj:
            cx, cy = int(obj["centroid"][0]), int(obj["centroid"][1])
            cv2.circle(image_rgb, (cx,cy), 5, (255,0,0), -1)
            label = obj.get("id", "")
            if label:
                label_vis = label.split("(")[0]  # muestra 'ID_05_1' sin '(tentative)'
                cv2.putText(image_rgb, label_vis, (cx+8, cy-8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 2)
    
    # --- NUEVO: dibujar el tablero en el overlay ---
    image_rgb = draw_table_edges(image_rgb, TABLE_POLY, color=(0, 255, 255), thickness=2)

    return image_rgb

def print_info_frame(info_frame, frame_index):
    od = info_frame.get("od", [])
    print(f"\n🟦 Frame {frame_index} — Detected {len(od)} objects")
    counts = {}
    for o in od:
        cid = o.get("objectClass")
        nm = get_class_name_by_id(cid)
        counts[nm] = counts.get(nm, 0) + 1
    print(" Objects by class:")
    for k,v in counts.items():
        print(f"  - {k}: {v}")

    print(" Object details:")
    for o in od:
        cid = o.get("objectClass")
        name = get_class_name_by_id(cid)
        bbox = o.get("bbox", [])
        det_id = o.get("det_id", "")
        tid = o.get("id", "")
        print(f"   • {name} [{cid}] det:{det_id} track:{tid} bbox:{bbox}")

# =========================
# TRACKING k -> k+1
# =========================
TRACK_META = {}       # SOLO PERSON
ACTIVE_TRACKERS = {}  # SOLO PERSON

def track_step(all_k, all_k1, k_idx, k1_idx, person_logger: PersonLoggerExact, class_trackers: dict[int,ClassObjectTracker]):
    """Predicción + asociación + corrección + misses (persona y objetos)."""
    global ACTIVE_TRACKERS, TRACK_META
    dt_real = max(1, k1_idx - k_idx)

    # ---- PERSONA ----
    for tid, tr in ACTIVE_TRACKERS.items():
        tr.set_dt(float(dt_real))
        tr.predict()
    # log pred si confirmado
    for tid, meta in TRACK_META.items():
        if meta["class_id"] != 0: continue
        if meta.get("state") == "Confirmed":
            kf = ACTIVE_TRACKERS[tid].kf
            person_logger.add_pred(k1_idx, kf.statePre.flatten())

    dets_p = [o for o in all_k1 if o.get("objectClass") == 0]
    tids_p = [tid for tid, meta in TRACK_META.items() if meta["class_id"] == 0]
    matches = match_detections_to_tracks_person(dets_p, tids_p, CLASS_PARAMS[0]["gate_chi2"])

    used_tids=set(); used_dets=set(); new_active={}
    # corregir emparejados
    for di, tid in matches.items():
        det = dets_p[di]; tr = ACTIVE_TRACKERS[tid]
        det["predicted_pos"] = tr.kf.statePre.flatten()[0:2]
        tr.update(det["centroid"])
        post = tr.get_state()
        det["corrected_pos"] = post[:2].copy()
        meta = TRACK_META[tid]; meta["misses"]=0; meta["hits"]=meta.get("hits",0)+1
        if meta["state"]=="Tentative" and meta["hits"]>=CLASS_PARAMS[0]["min_hits"]:
            meta["state"] = "Confirmed"
        det["id"] = tid if meta["state"]=="Confirmed" else f"{tid}(tentative)"
        if meta["state"]=="Confirmed":
            person_logger.add_corr(k1_idx, tr.get_state())
        new_active[tid]=tr; used_tids.add(tid); used_dets.add(di)

    # crear si queda libre
    for i, det in enumerate(dets_p):
        if i in used_dets: continue
        tid = "ID_00"
        if tid not in ACTIVE_TRACKERS:
            ACTIVE_TRACKERS[tid] = KalmanTracker(det["centroid"])
            TRACK_META[tid] = {"class_id":0,"misses":0,"hits":1,"state":"Tentative"}
            det["id"] = f"{tid}(tentative)"
            new_active[tid] = ACTIVE_TRACKERS[tid]

    # misses / eliminación
    for tid in [t for t in list(ACTIVE_TRACKERS.keys()) if t not in used_tids]:
        meta = TRACK_META.get(tid)
        if not meta or meta["class_id"]!=0: continue
        meta["misses"] += 1
        inflate_when_missed(ACTIVE_TRACKERS[tid], factor_Q=1.4)
        if meta["misses"] <= CLASS_PARAMS[0]["max_missed"]:
            kf = ACTIVE_TRACKERS[tid].kf
            if kf.statePre.ndim==1: kf.statePre = kf.statePre.reshape(-1,1)
            if kf.statePost.ndim==1: kf.statePost = kf.statePost.reshape(-1,1)
            kf.statePost = kf.statePre.copy()
            new_active[tid] = ACTIVE_TRACKERS[tid]
            if meta.get("state")=="Confirmed":
                person_logger.add_corr(k1_idx, kf.statePre.flatten())
        else:
            TRACK_META.pop(tid, None)
    ACTIVE_TRACKERS = new_active

    # ---- OBJETOS (por clase) ----
    for cid, cot in class_trackers.items():
        dets_c = []
        for d in all_k1:
            if d.get("objectClass") == cid:
                # asegura centroid en el propio dict original
                if "centroid" not in d:
                    d["centroid"] = create_centroid(d["bbox"])
                # pasa la referencia directa (no copia)
                dets_c.append(d)

        cot.update(dets_c, dt=float(dt_real), frame_index=int(k1_idx))
        cot.inject_draw_labels(all_k1)  # mantiene “fantasmas” con ID si no hubo match

# =========================
# VISUALIZACIÓN
# =========================
def visualize_sequence(frames_all, frame_indices, path_imgs, pause):
    plt.ion()
    for frame_index in frame_indices:
        if not (0 <= frame_index < len(frames_all)): continue
        info_frame = frames_all[frame_index]
        od = info_frame.get("od", [])
        print_info_frame(info_frame, frame_index)
        img_path = os.path.join(path_imgs, f"{frame_index:06d}.png")
        image = cv2.imread(img_path)
        if image is None:
            print(f"[WARN] No image: {img_path}")
            continue
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        rgb = draw_interface(rgb, od)

        # --- NUEVO: guardar overlay en disco ---
        frames_dir = os.path.join(OUTPUT_DIR, "frames_overlay")
        os.makedirs(frames_dir, exist_ok=True)
        out_path = os.path.join(frames_dir, f"{frame_index:06d}.png")
        bgr_overlay = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(out_path, bgr_overlay)

        plt.clf(); plt.imshow(rgb); plt.axis('off')
        plt.title(f"Frame {frame_index}", fontsize=10, color='black')
        plt.pause(pause)
    plt.ioff(); plt.show()

# =========================
# MAIN ORQUESTADOR
# =========================
def process_and_visualize(ruta_json, frame_indices, path_imgs, pause):
    # 1) Cargar JSON
    try:
        with open(ruta_json, 'r', encoding='utf-8') as f:
            datos = json.load(f)
    except FileNotFoundError:
        print(f"[ERROR] JSON no encontrado: {ruta_json}"); return
    except json.JSONDecodeError:
        print(f"[ERROR] JSON inválido: {ruta_json}"); return

    frames_all = datos.get("frames", [])
    if not frames_all:
        print("[ERROR] 'frames' vacío en el JSON"); return

    # 2) Imagen de referencia (W,H) para recortar bboxes (no para w,h, solo límites)
    probe_img_path = os.path.join(path_imgs, f"{frame_indices[0]:06d}.png")
    probe = cv2.imread(probe_img_path)
    img_h = img_w = None
    if probe is not None:
        img_h, img_w = probe.shape[:2]
        print(f"[DEBUG] Imagen de referencia: W={img_w}, H={img_h}")
    else:
        print(f"[WARN] No se pudo abrir {probe_img_path}. Se normaliza bbox sin recorte a imagen.")

    # 3) Pre-procesado
    print("--- Pre-procesamiento ---")
    for i in range(len(frames_all)):
        frames_all[i]["od"] = process_object_detections(frames_all[i].get("od", []), i, img_w, img_h)
    print("--- OK ---")

    # 4) Inicializar PERSON en primer frame (si hay)
    global ACTIVE_TRACKERS, TRACK_META
    ACTIVE_TRACKERS = {}
    TRACK_META.clear()
    person_logger = PersonLoggerExact()

    first_idx = frame_indices[0]
    if 0 <= first_idx < len(frames_all):
        for obj in frames_all[first_idx].get("od", []):
            if obj.get("objectClass") == 0:
                tid="ID_00"
                if tid not in ACTIVE_TRACKERS:
                    ACTIVE_TRACKERS[tid] = KalmanTracker(obj["centroid"])
                    TRACK_META[tid] = {"class_id":0,"misses":0,"hits":1,"state":"Tentative"}
                    obj["id"] = f"{tid}(tentative)"

    # 5) Crear gestores por clase (objetos de mesa, sin w,h)
    class_trackers = {cid: ClassObjectTracker(cid, CLASS_PARAMS[cid]) for cid in OBJECT_CLASS_IDS}

    # 6) Tracking hacia adelante
    print("\n--- Tracking ---")
    for i in range(len(frame_indices)-1):
        k_idx  = frame_indices[i]
        k1_idx = frame_indices[i+1]
        if not (0<=k_idx<len(frames_all) and 0<=k1_idx<len(frames_all)): continue
        all_k  = frames_all[k_idx].get("od", [])
        all_k1 = frames_all[k1_idx].get("od", [])

        # etiqueta pred de persona (debug visual)
        for tid,tr in ACTIVE_TRACKERS.items():
            pre = tr.kf.statePre.flatten()[0:2]
            for o in all_k1:
                if o.get("objectClass") == 0:
                    o["predicted_pos"] = pre

        track_step(all_k, all_k1, k_idx, k1_idx, person_logger, class_trackers)
    print("--- OK ---")

    # 7) Visualización
    print("\n--- Visualización ---")
    visualize_sequence(frames_all, frame_indices, path_imgs, pause)

    # 8) Exportaciones exactas
    person_logger.export_all()
    for cid, cot in class_trackers.items():
        base_prefix = CLASS_ID_PREFIX[cid]  # e.g., "ID_05"
        cot.export_wide_csvs_and_plots(base_prefix)

# =========================
# ENTRY POINT
# =========================
if __name__ == '__main__':
    # RUTAS / PARÁMETROS (ajusta si hace falta):
    route_json_OD   = "C:/TFGRepos/tfg_kalmanFilter/DATA/EYEFUL/EYEFULDB-labeling/pred_JSON/C013_AMC-20230414/TAB-101748/cam1_KZ1/20230414-101748-C013_AMC-TAB-0000-cam1_KZ1-OD.json"
    route_json_imag = "C:/TFGRepos/tfg_kalmanFilter/DATA/EYEFUL/EYEFULDB-DIST-INSERT/C013_AMC-20230414/TAB-101748/cam1_KZ1/rgb-l"
    k_inicial = 0
    k_final   = 5000
    n_k       = 10
    pause     = 0.000001

    frame_indices = list(range(k_inicial, k_final+1, n_k))
    print("Frames to be analyzed:", frame_indices)
    process_and_visualize(route_json_OD, frame_indices, route_json_imag, pause)


#TODO: Realizar función de "poner_la_mesa": 
    """#TODO: def function_poner_la_mesa: 
            Progresión:
                    1.  Tablecloth
                    2.  Napkin
                    3.  dinner_plate
                    4.  soup_plate
                    5.  glass
                    6.  cutterly (creo que incluye a spoon, knife, fork)
                    6.  spoon & knife
                    7.  fork
            Acciones: 
                    1. Cuando aparezca por primera vez un track stable (no small) de la siguiente clase de objeto, mantener el otro fijo (considerando que se ha colocado en el entorno de la mesa / encimera). Excepción para spoon y knife, que se moveran libremente durante su etapa.
                    2. Si aparecen small new tracks de nuevos objetos (ya pasados) y fuera del entorno de la mesa (y se mueven solos sin que esté cerca de la bounding box del humano), si se han cubierto todos los huecos, borrar los tracks del excel.
                    3. Si aparecen small new tracks de nuevos objetos (y todavía no les toca) y fuera del entorno de la encimera, si se mueven sin estar cerca del humano, borrar los tracks del excel    
                    """
    
#TODO: Función "measure_table_environment"    
    """def measure_table_environment: 
            1. In frame 0000 until frame 5000: Analyze Bbox detected of class [2]
            2. Calculate the maximum area of the table 
            3. Apply environment of area_table
            4. Do this at the beginning, but do not calculate the trajectory of the table, because it must be steady state in all frames long. 
            """
#TODO:  Ver si puedo en la interfaz poner las coordenadas para hacer una estimación del área de la encimera
# TODO: Con las medidas del excel "limpio" aplicar función analysis_3D que cambie vector u,v en x,y,z .    
