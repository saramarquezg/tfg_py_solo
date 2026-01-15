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

# =============================================================================
# 1. CONFIGURACIÓN
# =============================================================================

# Rutas de Entrada
DIR_INPUT_CAM1 = r"C:\TFGRepos\tfg_kalmanFilter\wcs_trajectories_cam1_TAB_p_20251130\WCS_trajectories_cam1"
DIR_INPUT_CAM2 = r"C:\TFGRepos\tfg_kalmanFilter\wcs_trajectories_cam2_TAB_p_20251130\WCS_trajectories_cam2"

# Directorio de Salida (Iteración 20251218 - Table Z Fix)
MASTER_OUT_DIR = r"C:\TFGRepos\tfg_kalmanFilter\wcs_20251215_master_filter_hull"

# Calibración
YAML_FILE = r"C:\TFGRepos\GEINTRA_cameras_tools\geintra_cameras_tools\calibration_files\calibration_URJC_apartment.yaml"
DEPTH_DIR_CAM1 = r"C:\TFGRepos\tfg_kalmanFilter\DATA\EYEFUL\EYEFULDB-DIST-INSERT\C013_AMC-20230414\TAB-101748\cam1_KZ1\depth"
DEPTH_DIR_CAM2 = r"C:\TFGRepos\tfg_kalmanFilter\DATA\EYEFUL\EYEFULDB-DIST-SPLIT\C013_AMC-20230414\TAB-101748\cam2_KR1\depth"
REF_FRAME_IDX = 3000

# --- PARÁMETROS DE FILTRADO POR HUELLA DE PERSONA ---
PERSON_HULL_MARGIN = 1.20 

# --- PARÁMETROS DE FUSIÓN ---
GATE_CHI2 = 500.0           
MAX_GAP_INTERPOLATION = 8   
KF_PROCESS_NOISE = 0.2     
VELOCITY_DAMPING = 0.60     

# --- PARÁMETROS DE UNIÓN (MERGE) ---
MERGE_DISTANCE_THRESHOLD = 5.50  
MIN_HITS_FOR_CONFIRMATION = 5    

# GESTIÓN DE VIDA
MAX_MASTER_MISSING = 60
MIN_HITS_FOR_EXPORT = 10

VISUAL_ROTATION_X = -90  

# Diccionario de Clases
CLASS_LABELS = {
    0: "Person", 3: "Cutterly", 5: "Glass", 12: "Napkin", 
    14: "Tablecloth", 26: "Soup_Plate", 27: "Dinner_Plate"
}
SINGLETON_CLASSES = [0, 14] 

# =============================================================================
# 2. CLASES MATEMÁTICAS (KF6D MEJORADO)
# =============================================================================

class KalmanFilter6D:
    def __init__(self, init_pos, init_cov, dt=1.0):
        self.x = np.zeros(6); self.x[:3] = init_pos
        self.P = np.eye(6) * 100.0; self.P[:3, :3] = init_cov 
        
        # Modelo de Transición con Damping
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
        self.age = 1

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x[:3]

    def update(self, z, R):
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + R
        try: 
            K = self.P @ self.H.T @ np.linalg.inv(S)
        except np.linalg.LinAlgError: 
            return 
            
        self.x = self.x + K @ y
        self.P = (np.eye(6) - K @ self.H) @ self.P
        
        self.misses = 0
        self.hits += 1
        self.age += 1

    def get_pos(self): return self.x[:3]
    def get_pos_cov(self): return self.P[:3, :3]
    
    def is_confirmed(self):
        return self.hits >= MIN_HITS_FOR_CONFIRMATION

    def fuse_with(self, other_kf):
        P1 = self.P[:3, :3]
        P2 = other_kf.P[:3, :3]
        try:
            P1_inv = np.linalg.inv(P1)
            P2_inv = np.linalg.inv(P2)
            P_new_inv = P1_inv + P2_inv
            P_new = np.linalg.inv(P_new_inv)
            x1 = self.x[:3]
            x2 = other_kf.x[:3]
            x_fused = P_new @ (P1_inv @ x1 + P2_inv @ x2)
            self.x[:3] = x_fused
            self.P[:3, :3] = P_new
            self.x[3:] = (self.x[3:] + other_kf.x[3:]) / 2.0
            self.hits = max(self.hits, other_kf.hits) + 1
            self.misses = 0 
        except np.linalg.LinAlgError:
            self.x = (self.x + other_kf.x) / 2.0
            self.P = (self.P + other_kf.P) / 2.0

def mahalanobis_distance(x_pred, P_pred, z_meas, R_meas):
    delta = z_meas - x_pred
    S = P_pred + R_meas
    try: 
        return delta.T @ np.linalg.inv(S) @ delta
    except: 
        return float('inf')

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
# NUEVO: PREPROCESADO DE Z (MESA)
# =============================================================================
def enforce_table_height(track_data, table_ref_points):
    """
    Si un punto está dentro del polígono X-Y de la mesa, pero su Z es menor 
    que la Z media de la mesa, se le asigna la Z de la mesa.
    """
    if table_ref_points is None or len(table_ref_points) < 3:
        return track_data
    
    # 1. Definir Geometría de la Mesa
    # Z media
    z_table = np.mean(table_ref_points[:, 2])
    # Polígono 2D
    poly_2d = table_ref_points[:, :2].astype(np.float32)
    poly_2d = np.ascontiguousarray(poly_2d) # Seguridad para OpenCV

    processed_data = {}
    
    for fr, info in track_data.items():
        pos = info['pos'].copy() # Copia para no alterar referencia externa si no queremos
        
        # Check XY dentro de mesa
        pos_2d = pos[:2].astype(np.float32)
        in_table = cv2.pointPolygonTest(poly_2d, pos_2d, False)
        
        if in_table >= 0: # Está dentro o en el borde
            if pos[2] < z_table:
                # CORRECCIÓN: Está debajo, forzamos altura de mesa
                pos[2] = z_table
        
        processed_data[fr] = {'pos': pos, 'cov': info['cov']}
        
    return processed_data

# =============================================================================
# FUNCIONES DE CARGA Y PREPROCESADO CENTRALIZADAS
# =============================================================================
def load_and_preprocess_track(csv_path, is_cam1, R_align, t_align, table_ref_points):
    """
    Carga, Alinea (si es Cam1) y Aplica Corrección de Altura de Mesa.
    """
    # 1. Carga
    data = load_track_data(csv_path)
    
    # 2. Alineación (Solo Cam1)
    if is_cam1 and R_align is not None:
        data = apply_alignment_to_track(data, R_align, t_align)
        
    # 3. Corrección Z Mesa (Nueva Iteración 20251218)
    if table_ref_points is not None:
        data = enforce_table_height(data, table_ref_points)
        
    return data

# === FUNCIÓN DE FILTRADO (HULL 2D - XY) ===
def filter_points_by_polygon(track_data, polygon_2d, margin_threshold):
    if polygon_2d is None: return track_data 
    
    poly = np.ascontiguousarray(polygon_2d, dtype=np.float32)
    filtered = {}
    for fr, info in track_data.items():
        pos_2d = info['pos'][:2].astype(np.float32) 
        try:
            dist_raw = cv2.pointPolygonTest(poly, pos_2d, True)
            if dist_raw >= 0 or abs(dist_raw) <= margin_threshold:
                filtered[fr] = info 
        except:
            filtered[fr] = info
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
    cov_interp *= 1.2
    return {'pos': pos_interp, 'cov': cov_interp}

def save_table_coordinates(data, filename, out_dir):
    data_to_save = {}
    for key, arr in data.items():
        data_to_save[key] = arr.tolist() if arr is not None else None
    with open(os.path.join(out_dir, filename), 'w') as f: json.dump(data_to_save, f, indent=4)

def generate_comparison_plots(tracks_c1, tracks_c2, R_align, t_align, table1_hybrid, table2_ref, out_dir):
    # 1. Plot de Alineación de Mesas
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    t1_corr = (R_align @ table1_hybrid.T).T + t_align
    t1_v = rotate_points_visual(t1_corr)
    t2_v = rotate_points_visual(table2_ref)
    
    verts1 = [t1_v]; loop1 = np.vstack([t1_v, t1_v[0]])
    ax.add_collection3d(Poly3DCollection(verts1, alpha=0.3, facecolor='cyan', edgecolor='blue'))
    ax.plot(loop1[:,0], loop1[:,1], loop1[:,2], c='blue', ls='--', label='Mesa Cam1 (Corregida)')
    
    verts2 = [t2_v]; loop2 = np.vstack([t2_v, t2_v[0]])
    ax.add_collection3d(Poly3DCollection(verts2, alpha=0.3, facecolor='orange', edgecolor='red'))
    ax.plot(loop2[:,0], loop2[:,1], loop2[:,2], c='red', ls='-', label='Mesa Cam2 (Referencia)')
    
    if t2_v is not None:
        for idx, (x, y, z) in enumerate(t2_v):
            ax.text(x, y, z, f"V{idx}", color='red', fontsize=10, fontweight='bold', zorder=10)
    
    ax.set_title("ONLY_TABLES_ALIGNMENT_CHECK_CORRECTED")
    ax.legend(); ax.view_init(elev=30, azim=-45)
    
    all_v = np.vstack([t1_v, t2_v])
    mid = np.mean(all_v, axis=0); r = np.max(np.ptp(all_v, axis=0))/2
    ax.set_xlim(mid[0]-r, mid[0]+r); ax.set_ylim(mid[1]-r, mid[1]+r); ax.set_zlim(mid[2]-r, mid[2]+r)
    plt.savefig(os.path.join(out_dir, "ONLY_TABLES_ALIGNMENT_CHECK_CORRECTED.png"), dpi=100)
    plt.close()

    # 2. Plots Comparativos Por Clase (Nube de puntos sin líneas, CON FIX Z aplicado)
    all_classes = sorted(list(set(tracks_c1.keys()) | set(tracks_c2.keys())))
    for cid in all_classes:
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        all_pts_for_limit = []
        
        # --- CAM 1 (ROJO) ---
        c1_points_3d = []
        for fpath in tracks_c1[cid]:
            # USAR FUNCIÓN DE CARGA + CLAMP
            d = load_and_preprocess_track(fpath, True, R_align, t_align, table2_ref)
            for v in d.values():
                c1_points_3d.append(v['pos'])
        
        if len(c1_points_3d) > 0:
            c1_vis = rotate_points_visual(np.array(c1_points_3d))
            ax.scatter(c1_vis[:,0], c1_vis[:,1], c1_vis[:,2], c='red', s=2, alpha=0.5, label='Cam1 Points')
            all_pts_for_limit.extend(c1_vis)

        # --- CAM 2 (AZUL) ---
        c2_points_3d = []
        for fpath in tracks_c2[cid]:
            # USAR FUNCIÓN DE CARGA + CLAMP (Sin alinear R,t, pero con clamp Z)
            d = load_and_preprocess_track(fpath, False, None, None, table2_ref)
            for v in d.values():
                c2_points_3d.append(v['pos'])
        
        if len(c2_points_3d) > 0:
            c2_vis = rotate_points_visual(np.array(c2_points_3d))
            ax.scatter(c2_vis[:,0], c2_vis[:,1], c2_vis[:,2], c='blue', s=2, alpha=0.5, label='Cam2 Points')
            all_pts_for_limit.extend(c2_vis)
        
        # --- DIBUJAR MESAS ---
        ax.plot(loop1[:,0], loop1[:,1], loop1[:,2], c='cyan', ls='--', lw=1, label='Table Cam1')
        ax.scatter(loop1[:,0], loop1[:,1], loop1[:,2], c='cyan', s=20, marker='o') 
        ax.plot(loop2[:,0], loop2[:,1], loop2[:,2], c='orange', ls='-', lw=1, label='Table Cam2')
        ax.scatter(loop2[:,0], loop2[:,1], loop2[:,2], c='orange', s=20, marker='o') 

        c_name = CLASS_LABELS.get(cid, f"Class {cid}")
        ax.set_title(f"COMPARE_CLASS_{cid:02d}_{c_name}_Z_CLAMPED\n(Scatter: Cam1=Red, Cam2=Blue)")
        ax.view_init(elev=30, azim=-45)
        
        if len(all_pts_for_limit) > 0:
            all_pts_arr = np.array(all_pts_for_limit)
            mid = np.mean(all_pts_arr, axis=0); r = np.max(np.ptp(all_pts_arr, axis=0))/2
            ax.set_xlim(mid[0]-r, mid[0]+r); ax.set_ylim(mid[1]-r, mid[1]+r); ax.set_zlim(mid[2]-r, mid[2]+r)
        else:
             ax.set_xlim(mid[0]-r, mid[0]+r); ax.set_ylim(mid[1]-r, mid[1]+r); ax.set_zlim(mid[2]-r, mid[2]+r)
            
        plt.savefig(os.path.join(out_dir, f"COMPARE_CLASS_{cid:02d}_CORRECTED.png"), dpi=100)
        plt.close()

# === GENERAR PLOTS INDIVIDUALES EN INPUTS (CON Z CLAMP) ===
def generate_input_debug_plots(class_id, tracks_list, output_folder, table_poly, is_cam1, R_align=None, t_align=None, table_ref_for_z=None):
    if not tracks_list: return
    
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    c_name = CLASS_LABELS.get(class_id, f"Class {class_id}")
    cam_name = "Cam1 (Aligned)" if is_cam1 else "Cam2"
    
    # 1. Dibujar Mesa
    if table_poly is not None:
        table_vis = rotate_points_visual(table_poly)
        verts = [table_vis]
        loop = np.vstack([table_vis, table_vis[0]])
        
        poly_col = 'cyan' if is_cam1 else 'orange'
        edge_col = 'blue' if is_cam1 else 'red'
        
        ax.add_collection3d(Poly3DCollection(verts, alpha=0.2, facecolor=poly_col, edgecolor=edge_col))
        ax.plot(loop[:,0], loop[:,1], loop[:,2], c=edge_col, ls='--', lw=1.5, label='Calibrated Table')
    
    # 2. Dibujar Tracks (Preprocesados)
    color_map = plt.get_cmap("tab20")
    all_points = []
    
    for idx, fpath in enumerate(tracks_list):
        fname = os.path.basename(fpath)
        parts = fname.split('_')
        track_label = f"T{parts[1]}" if (len(parts) > 1 and parts[1].isdigit()) else f"T{idx}"
        
        # AQUÍ ESTÁ EL CAMBIO CLAVE: Cargar usando la función con el FIX
        data_to_plot = load_and_preprocess_track(fpath, is_cam1, R_align, t_align, table_ref_for_z)
            
        pts = np.array([v['pos'] for v in data_to_plot.values()])
        if len(pts) > 0:
            pts_vis = rotate_points_visual(pts)
            color = color_map(idx % 20)
            ax.plot(pts_vis[:,0], pts_vis[:,1], pts_vis[:,2], c=color, lw=1.5, label=track_label)
            all_points.extend(pts_vis)

    # 3. Configuración
    ax.set_title(f"INPUTS {cam_name} - CLASS {class_id:02d} ({c_name}) [Z Clamped]")
    ax.legend(bbox_to_anchor=(1.05, 1.0), loc='upper left', fontsize='small')
    ax.view_init(elev=30, azim=-45)
    
    if len(all_points) > 0:
        all_pts_arr = np.array(all_points)
        mid = np.mean(all_pts_arr, axis=0); r = np.max(np.ptp(all_pts_arr, axis=0))/2
        if table_poly is not None:
             t_vis = rotate_points_visual(table_poly)
             all_pts_arr = np.vstack([all_pts_arr, t_vis])
             mid = np.mean(all_pts_arr, axis=0); r = np.max(np.ptp(all_pts_arr, axis=0))/2
        ax.set_xlim(mid[0]-r, mid[0]+r); ax.set_ylim(mid[1]-r, mid[1]+r); ax.set_zlim(mid[2]-r, mid[2]+r)

    plt.tight_layout()
    outfile = os.path.join(output_folder, f"INPUT_VIS_CLASS_{class_id:02d}.png")
    plt.savefig(outfile, dpi=100)
    plt.close()

# =============================================================================
# 4. FUNCIONES DE FUSIÓN DE HISTORIAL
# =============================================================================

def merge_histories(hist_A, hist_B):
    dict_A = {}
    for i in range(len(hist_A['frame'])):
        fr = hist_A['frame'][i]
        dict_A[fr] = np.array([hist_A['x'][i], hist_A['y'][i], hist_A['z'][i]])
    dict_B = {}
    for i in range(len(hist_B['frame'])):
        fr = hist_B['frame'][i]
        dict_B[fr] = np.array([hist_B['x'][i], hist_B['y'][i], hist_B['z'][i]])

    all_frames = sorted(list(set(dict_A.keys()) | set(dict_B.keys())))
    new_hist = {'frame':[], 'x':[], 'y':[], 'z':[]}
    
    for fr in all_frames:
        pos_A = dict_A.get(fr)
        pos_B = dict_B.get(fr)
        final_pos = None
        if pos_A is not None and pos_B is not None:
            final_pos = (pos_A + pos_B) / 2.0
        elif pos_A is not None:
            final_pos = pos_A
        elif pos_B is not None:
            final_pos = pos_B
        new_hist['frame'].append(fr)
        new_hist['x'].append(final_pos[0])
        new_hist['y'].append(final_pos[1])
        new_hist['z'].append(final_pos[2])
    return new_hist

# =============================================================================
# 5. CORE DE FUSIÓN Y SALIDA FINAL
# =============================================================================

def run_fusion_process():
    if os.path.exists(MASTER_OUT_DIR): shutil.rmtree(MASTER_OUT_DIR)
    
    subdirs = ["wcs_data_inputs/cam1", "wcs_data_inputs/cam2", 
               "wcs_analyse_cam1_cam2", "wcs_trajectories_master_filter", 
               "table_poly", "wcs_convex_hull"]
               
    for s in subdirs: os.makedirs(os.path.join(MASTER_OUT_DIR, s), exist_ok=True)

    # 1. Alineación
    R_align, t_align, table1_hybrid, table2_ref = calculate_alignment()
    table_poly_dir = os.path.join(MASTER_OUT_DIR, "table_poly")
    table1_aligned = (R_align @ table1_hybrid.T).T + t_align if table1_hybrid is not None else None
    table_data = {"table_master": table2_ref, "table_cam1_aligned": table1_aligned, "R": R_align, "t": t_align}
    save_table_coordinates(table_data, "table_coordinates.json", table_poly_dir)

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

    # 3. Analisis Previo (SCATTER PLOTS CON Z CORREGIDA)
    generate_comparison_plots(tracks_c1_by_class, tracks_c2_by_class, R_align, t_align, 
                              table1_hybrid, table2_ref, os.path.join(MASTER_OUT_DIR, "wcs_analyse_cam1_cam2"))

    # === 3.1 GENERAR PLOTS DE INPUTS ===
    print("[INPUTS] Generando gráficas de inputs para Cam1 y Cam2 con corrección Z...")
    all_input_classes = sorted(list(set(tracks_c1_by_class.keys()) | set(tracks_c2_by_class.keys())))
    
    dir_in_c1 = os.path.join(MASTER_OUT_DIR, "wcs_data_inputs/cam1")
    dir_in_c2 = os.path.join(MASTER_OUT_DIR, "wcs_data_inputs/cam2")
    
    for cid in all_input_classes:
        # Cam1 Inputs (Usar table2_ref para la Z, pero pintar table1_aligned)
        if cid in tracks_c1_by_class:
            generate_input_debug_plots(cid, tracks_c1_by_class[cid], dir_in_c1, 
                                       table1_aligned, True, R_align, t_align, table_ref_for_z=table2_ref)
        # Cam2 Inputs
        if cid in tracks_c2_by_class:
            generate_input_debug_plots(cid, tracks_c2_by_class[cid], dir_in_c2, 
                                       table2_ref, False, table_ref_for_z=table2_ref)

    # =========================================================================
    # 3.5 ANÁLISIS DE TRAYECTORIA GLOBAL DE LA PERSONA (HULL)
    # =========================================================================
    print("\n[HULL] Generando envolvente (Hull) de la Persona (Class 0)...")
    person_points_3d = [] 
    
    # Recolectar puntos Cam 1 (Persona) - CON PREPROCESADO
    if 0 in tracks_c1_by_class:
        for p_file in tracks_c1_by_class[0]:
            data = load_and_preprocess_track(p_file, True, R_align, t_align, table2_ref)
            for info in data.values():
                person_points_3d.append(info['pos'])

    # Recolectar puntos Cam 2 (Persona) - CON PREPROCESADO
    if 0 in tracks_c2_by_class:
        for p_file in tracks_c2_by_class[0]:
            data = load_and_preprocess_track(p_file, False, None, None, table2_ref)
            for info in data.values():
                person_points_3d.append(info['pos'])

    person_hull_2d = None
    if len(person_points_3d) > 3:
        pts_arr_3d = np.array(person_points_3d, dtype=np.float32)
        pts_arr_2d = pts_arr_3d[:, :2].astype(np.float32).copy()
        valid_idx = np.isfinite(pts_arr_2d).all(axis=1)
        pts_arr_2d = pts_arr_2d[valid_idx]

        if len(pts_arr_2d) > 3:
            hull_idx = cv2.convexHull(pts_arr_2d, returnPoints=True)
            person_hull_2d = hull_idx.reshape(-1, 2) 
            
            z_vis = 0.0
            if table2_ref is not None: z_vis = np.mean(table2_ref[:, 2])
            hull_3d = []
            for (hx, hy) in person_hull_2d: hull_3d.append([hx, hy, z_vis])
            person_hull_3d_visual = np.array(hull_3d)
            
            print(f"[HULL] Hull de persona generado con {len(person_hull_2d)} vértices.")
            
            # Plot Hull
            fig_hull = plt.figure(figsize=(12, 10))
            ax_h = fig_hull.add_subplot(111, projection='3d')
            t2_rot_vis = rotate_points_visual(table2_ref) if table2_ref is not None else None
            if t2_rot_vis is not None:
                 loop_t = np.vstack([t2_rot_vis, t2_rot_vis[0]])
                 ax_h.plot(loop_t[:,0], loop_t[:,1], loop_t[:,2], c='red', ls='-', lw=2)
            
            pp_rot_vis = rotate_points_visual(pts_arr_3d)
            ax_h.scatter(pp_rot_vis[:,0], pp_rot_vis[:,1], pp_rot_vis[:,2], c='blue', s=2, alpha=0.3)
            
            hull_rot_vis = rotate_points_visual(person_hull_3d_visual)
            loop_h = np.vstack([hull_rot_vis, hull_rot_vis[0]])
            ax_h.plot(loop_h[:,0], loop_h[:,1], loop_h[:,2], c='green', ls='--', lw=3)
            
            ax_h.set_title("Analysis: Person Trajectory (Z Corrected) & Hull")
            ax_h.view_init(elev=30, azim=-45)
            plt.savefig(os.path.join(MASTER_OUT_DIR, "wcs_convex_hull", "Person_Convex_Hull_Analysis.png"), dpi=150)
            plt.close(fig_hull)

    # =========================================================================
    # 4. FUSIÓN
    # =========================================================================
    all_classes = sorted(set(tracks_c1_by_class.keys()) | set(tracks_c2_by_class.keys()))
    t2_rot_visual = rotate_points_visual(table2_ref) if table2_ref is not None else None

    for class_id in all_classes:
        c_name = CLASS_LABELS.get(class_id, f"Class {class_id}")
        is_singleton = class_id in SINGLETON_CLASSES
        print(f"\n[FUSION] Procesando Clase {class_id} ({c_name})... Singleton={is_singleton}")
        
        c1_pool = []; c2_pool = []
        
        # PROCESAMIENTO CAM1 (USANDO LOAD_AND_PREPROCESS)
        for p in tracks_c1_by_class[class_id]:
            # Aquí aplicamos alineación + clamp Z
            aligned = load_and_preprocess_track(p, True, R_align, t_align, table2_ref)
            
            if aligned and person_hull_2d is not None and not is_singleton:
                aligned = filter_points_by_polygon(aligned, person_hull_2d, PERSON_HULL_MARGIN)
            
            if aligned: c1_pool.append({'data': aligned})
            
        # PROCESAMIENTO CAM2 (USANDO LOAD_AND_PREPROCESS)
        for p in tracks_c2_by_class[class_id]:
            # Aquí aplicamos clamp Z (sin alineación R,t)
            raw = load_and_preprocess_track(p, False, None, None, table2_ref)
            
            if raw and person_hull_2d is not None and not is_singleton:
                raw = filter_points_by_polygon(raw, person_hull_2d, PERSON_HULL_MARGIN)
                
            if raw: c2_pool.append({'data': raw})

        # (Fusión KF Standard - resto igual)
        all_frames = set()
        for t in c1_pool: all_frames.update(t['data'].keys())
        if class_id in SINGLETON_CLASSES: 
            for t in c2_pool: all_frames.update(t['data'].keys())
        sorted_frames = sorted(list(all_frames))
        
        active_masters = {}
        master_history = defaultdict(lambda: {'frame':[], 'x':[], 'y':[], 'z':[]})
        next_master_id = 1

        for i_fr, curr_frame in enumerate(sorted_frames):
            dt = 1.0
            if i_fr > 0 and (curr_frame - sorted_frames[i_fr-1]) < 30:
                dt = float(curr_frame - sorted_frames[i_fr-1])

            dead_masters = []
            for mid, kf in active_masters.items():
                kf.predict()
                kf.misses += 1
                if kf.misses > MAX_MASTER_MISSING: dead_masters.append(mid)
            for mid in dead_masters: del active_masters[mid]

            measurements = []
            for t_idx, track in enumerate(c1_pool):
                if curr_frame in track['data']:
                    m = track['data'][curr_frame]
                    measurements.append({'pos': m['pos'], 'cov': m['cov']})
            for t_idx, track in enumerate(c2_pool):
                m = get_interpolated_cam2_impl(curr_frame, track['data'])
                if m: measurements.append({'pos': m['pos'], 'cov': m['cov']})

            if class_id in SINGLETON_CLASSES:
                if len(measurements) > 0:
                    mid = 1
                    if mid not in active_masters:
                        active_masters[mid] = KalmanFilter6D(measurements[0]['pos'], measurements[0]['cov'])
                        for k in range(1, len(measurements)):
                             active_masters[mid].update(measurements[k]['pos'], measurements[k]['cov'])
                    else:
                        for m in measurements: active_masters[mid].update(m['pos'], m['cov'])
            else:
                m_ids = list(active_masters.keys())
                cost_matrix = np.full((len(m_ids), len(measurements)), 1e6)
                for r, mid in enumerate(m_ids):
                    kf = active_masters[mid]
                    for c, meas in enumerate(measurements):
                        d2 = mahalanobis_distance(kf.get_pos(), kf.get_pos_cov(), meas['pos'], meas['cov'])
                        if d2 < GATE_CHI2: cost_matrix[r, c] = d2 
                row_ind, col_ind = linear_sum_assignment(cost_matrix)
                assigned_meas = set()
                for r, c in zip(row_ind, col_ind):
                    if cost_matrix[r, c] < 1e6:
                        active_masters[m_ids[r]].update(measurements[c]['pos'], measurements[c]['cov'])
                        assigned_meas.add(c)
                for c, meas in enumerate(measurements):
                    if c not in assigned_meas:
                        active_masters[next_master_id] = KalmanFilter6D(meas['pos'], meas['cov'])
                        next_master_id += 1

            current_ids = sorted(active_masters.keys())
            merged_ids = set()
            for i in range(len(current_ids)):
                id_a = current_ids[i]
                if id_a in merged_ids: continue
                kf_a = active_masters[id_a]
                pos_a = kf_a.get_pos()
                for j in range(i + 1, len(current_ids)):
                    id_b = current_ids[j]
                    if id_b in merged_ids: continue
                    kf_b = active_masters[id_b]
                    pos_b = kf_b.get_pos()
                    dist = np.linalg.norm(pos_a - pos_b)
                    if dist < MERGE_DISTANCE_THRESHOLD:
                        kf_a.fuse_with(kf_b)
                        hist_a = master_history[id_a]
                        hist_b = master_history[id_b]
                        merged_hist = merge_histories(hist_a, hist_b)
                        master_history[id_a] = merged_hist
                        del active_masters[id_b]
                        if id_b in master_history: del master_history[id_b]
                        merged_ids.add(id_b)
                        pos_a = kf_a.get_pos()

            for mid, kf in active_masters.items():
                p = kf.get_pos()
                master_history[mid]['frame'].append(curr_frame)
                master_history[mid]['x'].append(p[0])
                master_history[mid]['y'].append(p[1])
                master_history[mid]['z'].append(p[2])

        class_dir = os.path.join(MASTER_OUT_DIR, "wcs_trajectories_master_filter", f"ID_{class_id:02d}")
        os.makedirs(class_dir, exist_ok=True)
        valid_masters = {}
        for mid, hist in master_history.items():
            if len(hist['frame']) >= MIN_HITS_FOR_EXPORT:
                valid_masters[mid] = hist

        csv_path = os.path.join(MASTER_OUT_DIR, "wcs_trajectories_master_filter", f"CLASS_{class_id:02d}_FUSED.csv")
        with open(csv_path, 'w', newline='') as f:
            w = csv.writer(f); w.writerow(["master_id", "frame_index", "X", "Y", "Z"])
            for mid, hist in valid_masters.items():
                for i in range(len(hist['frame'])):
                    w.writerow([mid, hist['frame'][i], f"{hist['x'][i]:.3f}", f"{hist['y'][i]:.3f}", f"{hist['z'][i]:.3f}"])

        fig = plt.figure(figsize=(14, 10)) 
        ax = fig.add_subplot(111, projection='3d')
        if t2_rot_visual is not None:
            ax.add_collection3d(Poly3DCollection([t2_rot_visual], alpha=0.1, facecolor='cyan', edgecolor='gray'))
            loop_t = np.vstack([t2_rot_visual, t2_rot_visual[0]])
            ax.plot(loop_t[:,0], loop_t[:,1], loop_t[:,2], c='gray', ls='--', lw=0.5)

        color_map = plt.get_cmap("tab20")
        for i_track, (mid, hist) in enumerate(valid_masters.items()):
            pts = np.column_stack((hist['x'], hist['y'], hist['z']))
            pts_rot = rotate_points_visual(pts)
            color = color_map(i_track % 20)
            ax.plot(pts_rot[:,0], pts_rot[:,1], pts_rot[:,2], c=color, lw=2, label=f'ID {mid}')
            ax.scatter(pts_rot[0,0], pts_rot[0,1], pts_rot[0,2], c=color, marker='^', s=30) 
            ax.scatter(pts_rot[-1,0], pts_rot[-1,1], pts_rot[-1,2], c=color, marker='o', s=30) 

        ax.set_title(f"FUSION Class {class_id} ({c_name})")
        ax.view_init(elev=30, azim=-45)
        ax.legend(loc='upper left', bbox_to_anchor=(1.05, 1.0), fontsize='small')
        plt.tight_layout()
        plt.savefig(os.path.join(MASTER_OUT_DIR, "wcs_trajectories_master_filter", f"CLASS_{class_id:02d}_FUSED_PLOT.png"), dpi=150, bbox_inches='tight')
        plt.close(fig)

        for mid, hist in valid_masters.items():
            fig_ind = plt.figure(figsize=(10,8))
            ax_ind = fig_ind.add_subplot(111, projection='3d')
            if t2_rot_visual is not None:
                ax_ind.add_collection3d(Poly3DCollection([t2_rot_visual], alpha=0.1, facecolor='cyan', edgecolor='gray'))
            pts = np.column_stack((hist['x'], hist['y'], hist['z']))
            pts_rot = rotate_points_visual(pts)
            ax_ind.plot(pts_rot[:,0], pts_rot[:,1], pts_rot[:,2], c='blue', lw=2)
            ax_ind.set_title(f"Master Track {mid} - Class {class_id}")
            ax_ind.view_init(elev=30, azim=-45)
            plt.savefig(os.path.join(class_dir, f"MasterTrack_{mid:02d}_traj.png"))
            plt.close(fig_ind)

    print("\n[FIN] Fusión completada (Iteración 20251218 - Table Height Enforced).")

if __name__ == "__main__":
    run_fusion_process()