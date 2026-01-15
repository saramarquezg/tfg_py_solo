import os
import shutil
import glob
import csv
import json
import yaml
import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from collections import defaultdict
from scipy.optimize import linear_sum_assignment
import copy

# =============================================================================
# 1. CONFIGURACIÓN
# =============================================================================

# Rutas de Entrada
DIR_INPUT_CAM1 = r"C:\TFGRepos\tfg_kalmanFilter\wcs_trajectories_cam1_TAB_p_20251130\WCS_trajectories_cam1"
DIR_INPUT_CAM2 = r"C:\TFGRepos\tfg_kalmanFilter\wcs_trajectories_cam2_TAB_p_20251130\WCS_trajectories_cam2"

# Directorio de Salida (Iteración 20251219 - Extra Fusion)
MASTER_OUT_DIR = r"C:\TFGRepos\tfg_kalmanFilter\wcs_20251216_master_filter_hull"

# Calibración
YAML_FILE = r"C:\TFGRepos\GEINTRA_cameras_tools\geintra_cameras_tools\calibration_files\calibration_URJC_apartment.yaml"
DEPTH_DIR_CAM1 = r"C:\TFGRepos\tfg_kalmanFilter\DATA\EYEFUL\EYEFULDB-DIST-INSERT\C013_AMC-20230414\TAB-101748\cam1_KZ1\depth"
DEPTH_DIR_CAM2 = r"C:\TFGRepos\tfg_kalmanFilter\DATA\EYEFUL\EYEFULDB-DIST-SPLIT\C013_AMC-20230414\TAB-101748\cam2_KR1\depth"
REF_FRAME_IDX = 3000

# --- PARÁMETROS DE FILTRADO POR HUELLA DE PERSONA ---
PERSON_HULL_MARGIN = 1.20 

# --- PARÁMETROS DE FUSIÓN (KALMAN) ---
GATE_CHI2 = 500.0           
MAX_GAP_INTERPOLATION = 8   
KF_PROCESS_NOISE = 0.2     
VELOCITY_DAMPING = 0.60     
MERGE_DISTANCE_THRESHOLD = 5.50  
MIN_HITS_FOR_CONFIRMATION = 5    
MAX_MASTER_MISSING = 60
MIN_HITS_FOR_EXPORT = 10

# --- PARÁMETROS FUSIÓN EXTRA (POST-PROCESADO) ---
FUSION_EXTRA_DIST = 5.50      # Distancia máxima entre fin de A e inicio de B para unir
FUSION_EXTRA_MAX_TIME = 150   # Máximo gap de frames para considerar unión

VISUAL_ROTATION_X = -90  

# Diccionario de Clases
CLASS_LABELS = {
    0: "Person", 3: "Cutterly", 5: "Glass", 12: "Napkin", 
    14: "Tablecloth", 26: "Soup_Plate", 27: "Dinner_Plate"
}
SINGLETON_CLASSES = [0, 14] 

# =============================================================================
# 2. CLASES MATEMÁTICAS
# =============================================================================

class KalmanFilter6D:
    def __init__(self, init_pos, init_cov, dt=1.0):
        self.x = np.zeros(6); self.x[:3] = init_pos
        self.P = np.eye(6) * 100.0; self.P[:3, :3] = init_cov 
        self.F = np.eye(6)
        self.F[0,3]=dt; self.F[1,4]=dt; self.F[2,5]=dt
        self.F[3,3] = VELOCITY_DAMPING
        self.F[4,4] = VELOCITY_DAMPING
        self.F[5,5] = VELOCITY_DAMPING
        self.H = np.zeros((3, 6))
        self.H[0,0]=1; self.H[1,1]=1; self.H[2,2]=1
        q = KF_PROCESS_NOISE
        self.Q = np.eye(6) * q
        self.Q[3:, 3:] *= 0.05 
        self.misses = 0
        self.hits = 1

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x[:3]

    def update(self, z, R):
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + R
        try: K = self.P @ self.H.T @ np.linalg.inv(S)
        except: return 
        self.x = self.x + K @ y
        self.P = (np.eye(6) - K @ self.H) @ self.P
        self.misses = 0; self.hits += 1

    def get_pos(self): return self.x[:3]
    def get_pos_cov(self): return self.P[:3, :3]
    def fuse_with(self, other_kf):
        self.x = (self.x + other_kf.x) / 2.0
        self.P = (self.P + other_kf.P) / 2.0
        self.hits = max(self.hits, other_kf.hits) + 1

def mahalanobis_distance(x_pred, P_pred, z_meas, R_meas):
    delta = z_meas - x_pred
    S = P_pred + R_meas
    try: return delta.T @ np.linalg.inv(S) @ delta
    except: return float('inf')

# =============================================================================
# 3. UTILS CALIBRACIÓN Y VISUALIZACIÓN
# =============================================================================
class CalibrationProcessing:
    def read_yaml(self, yaml_file, room=None, camera=None, intrinsics=True, extrinsics=True):
        if not os.path.exists(yaml_file): return []
        with open(yaml_file, 'r') as file: data = yaml.load(file, Loader=yaml.FullLoader)
        output = []
        try: cam_node = data[room][camera] if room else data
        except: return [[1000,1000,500,500]]
        if intrinsics:
            d = cam_node.get('intrinsic', {})
            if 'left_cam' in d: d=d['left_cam']
            elif 'color' in d: d=d['color']
            fx, fy, cx, cy = d.get('fx'), d.get('fy'), d.get('cx'), d.get('cy')
            output.append([float(fx or 1000), float(fy or 1000), float(cx or 500), float(cy or 500)])
        if extrinsics:
            output.extend([cam_node.get('rotation', np.eye(3).tolist()), cam_node.get('translation', [0,0,0])])
        return output

class UVToWCS:
    def __init__(self, yaml_file, room, camera):
        cal = CalibrationProcessing()
        self.intr = cal.read_yaml(yaml_file, room, camera, True, False)[0]
        self.extr = cal.read_yaml(yaml_file, room, camera, False, True)
    def get_wcs(self, u, v, depth_map_path):
        if not os.path.exists(depth_map_path): return None
        dm = cv2.imread(depth_map_path, cv2.IMREAD_UNCHANGED)
        if dm is None: return None
        z = dm[int(v), int(u)]
        if z <= 0: return None
        fx, fy, cx, cy = self.intr
        x = (u - cx) * z / fx; y = (v - cy) * z / fy
        xyz = np.array([x, y, z]) / 1000.0
        R, t = np.array(self.extr[0]), np.array(self.extr[1]).reshape(3,1)
        return (np.hstack((R, t)) @ np.append(xyz, 1)) * 1000.0

def get_rigid_transform(A, B):
    cA, cB = np.mean(A, axis=0), np.mean(B, axis=0)
    H = (B - cB).T @ (A - cA)
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0: Vt[-1, :] *= -1; R = Vt.T @ U.T
    return R, cA - R @ cB

def calculate_alignment():
    print("[ALIGN] Calculando transformación Cam1 -> Cam2 (Mesa)...")
    POLY_PX = np.array([[705, 445], [454, 460], [510, 290], [667, 290]], dtype=float)
    V3_CAM1 = (773, 576)
    conv1 = UVToWCS(YAML_FILE, "Kitchen", "cam1")
    conv2 = UVToWCS(YAML_FILE, "Kitchen", "cam2")
    
    pts2 = []
    dpath2 = os.path.join(DEPTH_DIR_CAM2, f"{REF_FRAME_IDX:06d}.png")
    for u, v in POLY_PX:
        p = conv2.get_wcs(u, v, dpath2)
        if p is not None: pts2.append(p)
    if len(pts2) < 4: return np.eye(3), np.zeros(3), None, None
    pts2 = np.array(pts2) 
    
    dpath1 = os.path.join(DEPTH_DIR_CAM1, f"{REF_FRAME_IDX:06d}.png")
    anchor_c1 = conv1.get_wcs(V3_CAM1[0], V3_CAM1[1], dpath1)
    if anchor_c1 is None: return np.eye(3), np.zeros(3), None, None
    
    pts1_hybrid = pts2 + (anchor_c1 - pts2[3]) 
    R, t = get_rigid_transform(pts2, pts1_hybrid)
    return R, t, pts1_hybrid, pts2

def rotate_points_visual(points, angle_deg=VISUAL_ROTATION_X):
    if points is None or len(points) == 0: return points
    points = np.asarray(points)
    theta = np.radians(angle_deg)
    c, s = np.cos(theta), np.sin(theta)
    Rx = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    return np.dot(points, Rx.T)

def load_track_data(csv_path):
    data = {}
    if not os.path.exists(csv_path): return data
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            fr = int(float(row['frame_index']))
            pos = np.array([float(row['Xw']), float(row['Yw']), float(row['Zw'])])
            cov = np.diag([float(row.get('Var_X', 100)), float(row.get('Var_Y', 100)), float(row.get('Var_Z', 225))])
            data[fr] = {'pos': pos, 'cov': cov}
    return data

def apply_alignment_to_track(track_data, R, t):
    aligned_data = {}
    for fr, info in track_data.items():
        aligned_data[fr] = {'pos': R @ info['pos'] + t, 'cov': R @ info['cov'] @ R.T}
    return aligned_data

# =============================================================================
# LOGICA DE PREPROCESADO Y FUSIÓN EXTRA
# =============================================================================

def enforce_table_height(track_data, table_ref_points):
    if table_ref_points is None or len(table_ref_points) < 3: return track_data
    z_table = np.mean(table_ref_points[:, 2])
    poly_2d = np.ascontiguousarray(table_ref_points[:, :2].astype(np.float32))
    processed_data = {}
    for fr, info in track_data.items():
        pos = info['pos'].copy()
        pos_2d = pos[:2].astype(np.float32)
        if cv2.pointPolygonTest(poly_2d, pos_2d, False) >= 0:
            if pos[2] < z_table: pos[2] = z_table
        processed_data[fr] = {'pos': pos, 'cov': info['cov']}
    return processed_data

def load_and_preprocess_track(csv_path, is_cam1, R_align, t_align, table_ref_points):
    data = load_track_data(csv_path)
    if is_cam1 and R_align is not None:
        data = apply_alignment_to_track(data, R_align, t_align)
    if table_ref_points is not None:
        data = enforce_table_height(data, table_ref_points)
    return data

def stitch_broken_tracks(masters_dict):
    print("   [STITCH] Buscando tracks rotos para unir...")
    merged_masters = copy.deepcopy(masters_dict)
    track_ids = sorted(merged_masters.keys())
    absorbed_ids = set()
    
    meta = {}
    for mid in track_ids:
        hist = merged_masters[mid]
        frames = hist['frame']
        if not frames: continue
        f_start, f_end = frames[0], frames[-1]
        p_start = np.array([hist['x'][0], hist['y'][0], hist['z'][0]])
        p_end = np.array([hist['x'][-1], hist['y'][-1], hist['z'][-1]])
        meta[mid] = {'f_start': f_start, 'f_end': f_end, 'p_start': p_start, 'p_end': p_end}

    sorted_ids = sorted(track_ids, key=lambda k: meta[k]['f_start'] if k in meta else 0)
    merges_count = 0
    change_made = True
    
    while change_made:
        change_made = False
        current_ids = [i for i in sorted_ids if i not in absorbed_ids]
        for i in range(len(current_ids)):
            id_a = current_ids[i]
            if id_a in absorbed_ids: continue
            for j in range(len(current_ids)):
                if i == j: continue
                id_b = current_ids[j]
                if id_b in absorbed_ids: continue
                gap = meta[id_b]['f_start'] - meta[id_a]['f_end']
                if 0 < gap < FUSION_EXTRA_MAX_TIME:
                    dist = np.linalg.norm(meta[id_a]['p_end'] - meta[id_b]['p_start'])
                    if dist < FUSION_EXTRA_DIST:
                        merged_masters[id_a]['frame'].extend(merged_masters[id_b]['frame'])
                        merged_masters[id_a]['x'].extend(merged_masters[id_b]['x'])
                        merged_masters[id_a]['y'].extend(merged_masters[id_b]['y'])
                        merged_masters[id_a]['z'].extend(merged_masters[id_b]['z'])
                        meta[id_a]['f_end'] = meta[id_b]['f_end']
                        meta[id_a]['p_end'] = meta[id_b]['p_end']
                        absorbed_ids.add(id_b)
                        merges_count += 1
                        change_made = True
                        break
            if change_made: break

    final_masters = {}
    for mid, data in merged_masters.items():
        if mid not in absorbed_ids:
            frames = np.array(data['frame'])
            if len(frames) > 0:
                idx_sort = np.argsort(frames)
                final_masters[mid] = {
                    'frame': [data['frame'][i] for i in idx_sort],
                    'x': [data['x'][i] for i in idx_sort],
                    'y': [data['y'][i] for i in idx_sort],
                    'z': [data['z'][i] for i in idx_sort]
                }
            else:
                final_masters[mid] = data

    if merges_count > 0:
        print(f"   [STITCH] Total uniones realizadas: {merges_count}")
    return final_masters

# =============================================================================
# EXPORTACIÓN
# =============================================================================

# --- AQUI ESTA LA FUNCION RECUPERADA ---
def save_table_coordinates(data, filename, out_dir):
    data_to_save = {}
    for key, arr in data.items():
        data_to_save[key] = arr.tolist() if arr is not None else None
    with open(os.path.join(out_dir, filename), 'w') as f: json.dump(data_to_save, f, indent=4)

def export_results_to_folder(masters_data, base_output_dir, class_id, class_name, table_vis=None):
    class_dir = os.path.join(base_output_dir, f"ID_{class_id:02d}")
    os.makedirs(class_dir, exist_ok=True)
    
    csv_path = os.path.join(base_output_dir, f"CLASS_{class_id:02d}_FUSED.csv")
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(["master_id", "frame_index", "X", "Y", "Z"])
        for mid, hist in masters_data.items():
            for i in range(len(hist['frame'])):
                w.writerow([mid, hist['frame'][i], f"{hist['x'][i]:.3f}", f"{hist['y'][i]:.3f}", f"{hist['z'][i]:.3f}"])
    
    fig = plt.figure(figsize=(14, 10)) 
    ax = fig.add_subplot(111, projection='3d')
    if table_vis is not None:
        ax.add_collection3d(Poly3DCollection([table_vis], alpha=0.1, facecolor='cyan', edgecolor='gray'))
        loop_t = np.vstack([table_vis, table_vis[0]])
        ax.plot(loop_t[:,0], loop_t[:,1], loop_t[:,2], c='gray', ls='--', lw=0.5)

    color_map = plt.get_cmap("tab20")
    for i_track, (mid, hist) in enumerate(masters_data.items()):
        pts = np.column_stack((hist['x'], hist['y'], hist['z']))
        pts_rot = rotate_points_visual(pts)
        color = color_map(i_track % 20)
        ax.plot(pts_rot[:,0], pts_rot[:,1], pts_rot[:,2], c=color, lw=2, label=f'ID {mid}')
        ax.scatter(pts_rot[0,0], pts_rot[0,1], pts_rot[0,2], c=color, marker='^', s=30) 
        ax.scatter(pts_rot[-1,0], pts_rot[-1,1], pts_rot[-1,2], c=color, marker='o', s=30) 

    ax.set_title(f"FUSION Class {class_id} ({class_name})")
    ax.view_init(elev=30, azim=-45)
    ax.legend(loc='upper left', bbox_to_anchor=(1.05, 1.0), fontsize='small')
    plt.tight_layout()
    plt.savefig(os.path.join(base_output_dir, f"CLASS_{class_id:02d}_FUSED_PLOT.png"), dpi=150, bbox_inches='tight')
    plt.close(fig)

    for mid, hist in masters_data.items():
        fig_ind = plt.figure(figsize=(10,8))
        ax_ind = fig_ind.add_subplot(111, projection='3d')
        if table_vis is not None:
            ax_ind.add_collection3d(Poly3DCollection([table_vis], alpha=0.1, facecolor='cyan', edgecolor='gray'))
        pts = np.column_stack((hist['x'], hist['y'], hist['z']))
        pts_rot = rotate_points_visual(pts)
        ax_ind.plot(pts_rot[:,0], pts_rot[:,1], pts_rot[:,2], c='blue', lw=2)
        ax_ind.set_title(f"Master Track {mid} - Class {class_id}")
        ax_ind.view_init(elev=30, azim=-45)
        plt.savefig(os.path.join(class_dir, f"MasterTrack_{mid:02d}_traj.png"))
        plt.close(fig_ind)

# =============================================================================
# FUNCIONES AUXILIARES (FILTROS)
# =============================================================================
def filter_points_by_polygon(track_data, polygon_2d, margin_threshold):
    if polygon_2d is None: return track_data 
    poly = np.ascontiguousarray(polygon_2d, dtype=np.float32)
    filtered = {}
    for fr, info in track_data.items():
        pos_2d = info['pos'][:2].astype(np.float32) 
        try:
            if cv2.pointPolygonTest(poly, pos_2d, True) >= 0 or abs(cv2.pointPolygonTest(poly, pos_2d, True)) <= margin_threshold:
                filtered[fr] = info 
        except: filtered[fr] = info
    return filtered

def get_interpolated_cam2_impl(frame_target, cam2_data):
    if frame_target in cam2_data: return cam2_data[frame_target]
    sorted_frames = sorted(cam2_data.keys())
    frames_arr = np.array(sorted_frames)
    idx = np.searchsorted(frames_arr, frame_target)
    if idx == 0 or idx == len(frames_arr): return None
    f_prev, f_next = frames_arr[idx-1], frames_arr[idx]
    if (f_next - f_prev) > MAX_GAP_INTERPOLATION * 10: return None
    alpha = (frame_target - f_prev) / (f_next - f_prev)
    d_prev, d_next = cam2_data[f_prev], cam2_data[f_next]
    pos_interp = (1 - alpha) * d_prev['pos'] + alpha * d_next['pos']
    cov_interp = (1 - alpha) * d_prev['cov'] + alpha * d_next['cov']
    return {'pos': pos_interp, 'cov': cov_interp * 1.2}

def merge_histories(hist_A, hist_B):
    dict_A = {hist_A['frame'][i]: np.array([hist_A['x'][i], hist_A['y'][i], hist_A['z'][i]]) for i in range(len(hist_A['frame']))}
    dict_B = {hist_B['frame'][i]: np.array([hist_B['x'][i], hist_B['y'][i], hist_B['z'][i]]) for i in range(len(hist_B['frame']))}
    all_frames = sorted(list(set(dict_A.keys()) | set(dict_B.keys())))
    new_hist = {'frame':[], 'x':[], 'y':[], 'z':[]}
    for fr in all_frames:
        pos_A = dict_A.get(fr); pos_B = dict_B.get(fr)
        final = (pos_A + pos_B)/2.0 if (pos_A is not None and pos_B is not None) else (pos_A if pos_A is not None else pos_B)
        new_hist['frame'].append(fr)
        new_hist['x'].append(final[0]); new_hist['y'].append(final[1]); new_hist['z'].append(final[2])
    return new_hist

# =============================================================================
# MAIN
# =============================================================================

def run_fusion_process():
    if os.path.exists(MASTER_OUT_DIR): shutil.rmtree(MASTER_OUT_DIR)
    
    subdirs = ["wcs_data_inputs/cam1", "wcs_data_inputs/cam2", 
               "wcs_analyse_cam1_cam2", "wcs_trajectories_master_filter", 
               "table_poly", "wcs_convex_hull"]
    for s in subdirs: os.makedirs(os.path.join(MASTER_OUT_DIR, s), exist_ok=True)
    
    # 1. Alineación
    R_align, t_align, table1_hybrid, table2_ref = calculate_alignment()
    save_table_coordinates({"table_master": table2_ref, "R": R_align, "t": t_align}, 
                           "table_coordinates.json", os.path.join(MASTER_OUT_DIR, "table_poly"))

    # 2. Cargar Datos
    files_c1 = glob.glob(os.path.join(DIR_INPUT_CAM1, "*_correction_WCS_cam1.csv"))
    files_c2 = glob.glob(os.path.join(DIR_INPUT_CAM2, "*_correction_WCS_cam2.csv"))
    for f in files_c1: shutil.copy(f, os.path.join(MASTER_OUT_DIR, "wcs_data_inputs/cam1"))
    for f in files_c2: shutil.copy(f, os.path.join(MASTER_OUT_DIR, "wcs_data_inputs/cam2"))

    tracks_c1_by_class = defaultdict(list)
    tracks_c2_by_class = defaultdict(list)
    def parse_fname(path):
        p = os.path.basename(path).split('_')
        return (int(p[1]), os.path.basename(path)) if len(p)>1 and p[0]=='ID' and p[1].isdigit() else (None, None)
    for f in files_c1:
        cid, _ = parse_fname(f)
        if cid is not None: tracks_c1_by_class[cid].append(f)
    for f in files_c2:
        cid, _ = parse_fname(f)
        if cid is not None: tracks_c2_by_class[cid].append(f)

    # 3. Hull Persona
    print("\n[HULL] Generando envolvente...")
    person_points = []
    if 0 in tracks_c1_by_class:
        for p in tracks_c1_by_class[0]:
            d = load_and_preprocess_track(p, True, R_align, t_align, table2_ref)
            for v in d.values(): person_points.append(v['pos'])
    if 0 in tracks_c2_by_class:
        for p in tracks_c2_by_class[0]:
            d = load_and_preprocess_track(p, False, None, None, table2_ref)
            for v in d.values(): person_points.append(v['pos'])
    
    person_hull_2d = None
    if len(person_points) > 3:
        pts2d = np.array(person_points, dtype=np.float32)[:,:2]
        pts2d = pts2d[np.isfinite(pts2d).all(axis=1)]
        if len(pts2d) > 3:
            hull_idx = cv2.convexHull(pts2d, returnPoints=True)
            person_hull_2d = hull_idx.reshape(-1, 2)

    # 4. Fusión
    all_classes = sorted(set(tracks_c1_by_class.keys()) | set(tracks_c2_by_class.keys()))
    t2_vis = rotate_points_visual(table2_ref) if table2_ref is not None else None

    for class_id in all_classes:
        c_name = CLASS_LABELS.get(class_id, f"Class {class_id}")
        is_singleton = class_id in SINGLETON_CLASSES
        print(f"\n[FUSION] Procesando Clase {class_id} ({c_name})...")
        
        c1_pool = []; c2_pool = []
        for p in tracks_c1_by_class[class_id]:
            d = load_and_preprocess_track(p, True, R_align, t_align, table2_ref)
            if d and person_hull_2d is not None and not is_singleton: d = filter_points_by_polygon(d, person_hull_2d, PERSON_HULL_MARGIN)
            if d: c1_pool.append({'data': d})
        for p in tracks_c2_by_class[class_id]:
            d = load_and_preprocess_track(p, False, None, None, table2_ref)
            if d and person_hull_2d is not None and not is_singleton: d = filter_points_by_polygon(d, person_hull_2d, PERSON_HULL_MARGIN)
            if d: c2_pool.append({'data': d})

        all_frames = set()
        for t in c1_pool: all_frames.update(t['data'].keys())
        if is_singleton: 
            for t in c2_pool: all_frames.update(t['data'].keys())
        sorted_frames = sorted(list(all_frames))
        
        active_masters = {}
        master_history = defaultdict(lambda: {'frame':[], 'x':[], 'y':[], 'z':[]})
        next_master_id = 1

        for i_fr, curr_frame in enumerate(sorted_frames):
            dt = float(curr_frame - sorted_frames[i_fr-1]) if i_fr > 0 and (curr_frame - sorted_frames[i_fr-1]) < 30 else 1.0
            
            # Predict & Prune
            dead = []
            for mid, kf in active_masters.items():
                kf.predict()
                kf.misses += 1
                if kf.misses > MAX_MASTER_MISSING: dead.append(mid)
            for mid in dead: del active_masters[mid]

            # Measure
            measurements = []
            for t in c1_pool:
                if curr_frame in t['data']: measurements.append(t['data'][curr_frame])
            for t in c2_pool:
                m = get_interpolated_cam2_impl(curr_frame, t['data'])
                if m: measurements.append(m)

            # Assign
            if is_singleton:
                if measurements:
                    mid = 1
                    if mid not in active_masters: 
                        active_masters[mid] = KalmanFilter6D(measurements[0]['pos'], measurements[0]['cov'])
                        for k in range(1,len(measurements)): active_masters[mid].update(measurements[k]['pos'], measurements[k]['cov'])
                    else:
                        for m in measurements: active_masters[mid].update(m['pos'], m['cov'])
            else:
                m_ids = list(active_masters.keys())
                cost = np.full((len(m_ids), len(measurements)), 1e6)
                for r, mid in enumerate(m_ids):
                    for c, m in enumerate(measurements):
                        d2 = mahalanobis_distance(active_masters[mid].get_pos(), active_masters[mid].get_pos_cov(), m['pos'], m['cov'])
                        if d2 < GATE_CHI2: cost[r,c] = d2
                row_i, col_i = linear_sum_assignment(cost)
                assigned = set()
                for r, c in zip(row_i, col_i):
                    if cost[r,c] < 1e6:
                        active_masters[m_ids[r]].update(measurements[c]['pos'], measurements[c]['cov'])
                        assigned.add(c)
                for c in range(len(measurements)):
                    if c not in assigned:
                        active_masters[next_master_id] = KalmanFilter6D(measurements[c]['pos'], measurements[c]['cov'])
                        next_master_id += 1
            
            # Merge overlaps
            c_ids = sorted(active_masters.keys())
            merged_set = set()
            for i in range(len(c_ids)):
                if c_ids[i] in merged_set: continue
                for j in range(i+1, len(c_ids)):
                    if c_ids[j] in merged_set: continue
                    if np.linalg.norm(active_masters[c_ids[i]].get_pos() - active_masters[c_ids[j]].get_pos()) < MERGE_DISTANCE_THRESHOLD:
                        active_masters[c_ids[i]].fuse_with(active_masters[c_ids[j]])
                        master_history[c_ids[i]] = merge_histories(master_history[c_ids[i]], master_history[c_ids[j]])
                        del active_masters[c_ids[j]]; del master_history[c_ids[j]]
                        merged_set.add(c_ids[j])

            # Store
            for mid, kf in active_masters.items():
                p = kf.get_pos()
                master_history[mid]['frame'].append(curr_frame)
                master_history[mid]['x'].append(p[0]); master_history[mid]['y'].append(p[1]); master_history[mid]['z'].append(p[2])

        # --- A. EXPORTACIÓN NORMAL (KF Puro) ---
        valid_masters = {m: h for m, h in master_history.items() if len(h['frame']) >= MIN_HITS_FOR_EXPORT}
        normal_out_dir = os.path.join(MASTER_OUT_DIR, "wcs_trajectories_master_filter")
        export_results_to_folder(valid_masters, normal_out_dir, class_id, c_name, t2_vis)
        
        # --- B. EXPORTACIÓN EXTRA (Fusión por Distancia) ---
        if not is_singleton:
            stitched_masters = stitch_broken_tracks(valid_masters)
            extra_out_dir = os.path.join(normal_out_dir, "fusion_extra")
            os.makedirs(extra_out_dir, exist_ok=True)
            export_results_to_folder(stitched_masters, extra_out_dir, class_id, c_name, t2_vis)

    print("\n[FIN] Fusión completada (Iteración 20251219 - Extra Fusion Fixed).")

if __name__ == "__main__":
    run_fusion_process()