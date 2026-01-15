import os
import shutil
import glob
import csv
import json
import yaml
import numpy as np
import cv2
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from collections import defaultdict
from scipy.optimize import linear_sum_assignment

# =============================================================================
# 1. CONFIGURACIÓN
# =============================================================================

# Rutas EXACTAS solicitadas
DIR_INPUT_CAM1 = r"C:\TFGRepos\tfg_kalmanFilter\wcs_trajectories_cam1_TAB_p_20251130\WCS_trajectories_cam1"
DIR_INPUT_CAM2 = r"C:\TFGRepos\tfg_kalmanFilter\wcs_trajectories_cam2_TAB_p_20251130\WCS_trajectories_cam2"

# Directorio de salida
MASTER_OUT_DIR = r"C:\TFGRepos\tfg_kalmanFilter\wcs_20251204_master_filter"

# Configuración de Calibración
YAML_FILE = r"C:\TFGRepos\GEINTRA_cameras_tools\geintra_cameras_tools\calibration_files\calibration_URJC_apartment.yaml"
DEPTH_DIR_CAM1 = r"C:\TFGRepos\tfg_kalmanFilter\DATA\EYEFUL\EYEFULDB-DIST-INSERT\C013_AMC-20230414\TAB-101748\cam1_KZ1\depth"
DEPTH_DIR_CAM2 = r"C:\TFGRepos\tfg_kalmanFilter\DATA\EYEFUL\EYEFULDB-DIST-SPLIT\C013_AMC-20230414\TAB-101748\cam2_KR1\depth"
REF_FRAME_IDX = 3000

# Parámetros de Fusión
GATE_CHI2 = 7.81            # 95% confianza para 3 DOF (Solo para objetos múltiples)
MAX_GAP_INTERPOLATION = 5   
KF_PROCESS_NOISE = 0.5      

# CLASES ESPECIALES (Asociación Forzada)
# 0: Persona, 14: Mantel
SINGLETON_CLASSES = [0, 14]

# =============================================================================
# 2. CLASES MATEMÁTICAS (KF6D)
# =============================================================================

class KalmanFilter6D:
    """Filtro Maestro: [x, y, z, vx, vy, vz]. Modelo Velocidad Constante."""
    def __init__(self, init_pos, init_cov, dt=1.0):
        self.x = np.zeros(6)
        self.x[:3] = init_pos
        self.P = np.eye(6) * 100.0
        self.P[:3, :3] = init_cov 

        # Transición
        self.F = np.eye(6)
        self.F[0, 3] = dt; self.F[1, 4] = dt; self.F[2, 5] = dt

        # Medición (Solo Posición)
        self.H = np.zeros((3, 6))
        self.H[0, 0] = 1; self.H[1, 1] = 1; self.H[2, 2] = 1

        # Ruido Proceso
        q = KF_PROCESS_NOISE
        self.Q = np.eye(6) * q 
        self.Q[3:, 3:] *= 2.0 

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
        I = np.eye(6)
        self.P = (I - K @ self.H) @ self.P

    def get_pos(self): return self.x[:3]
    def get_pos_cov(self): return self.P[:3, :3]

def mahalanobis_distance(x_pred, P_pred, z_meas, R_meas):
    delta = z_meas - x_pred
    S = P_pred + R_meas
    try:
        d2 = delta.T @ np.linalg.inv(S) @ delta
        return d2
    except: return float('inf')

# =============================================================================
# 3. HERRAMIENTAS DE CALIBRACIÓN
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
        x = (u - cx) * z / fx
        y = (v - cy) * z / fy
        xyz = np.array([x, y, z]) / 1000.0
        R, t = np.array(self.extr[0]), np.array(self.extr[1]).reshape(3,1)
        wcs = (np.hstack((R, t)) @ np.append(xyz, 1)) * 1000.0
        return wcs

def get_rigid_transform(A, B):
    centroid_A = np.mean(A, axis=0)
    centroid_B = np.mean(B, axis=0)
    H = (B - centroid_B).T @ (A - centroid_A)
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = centroid_A - R @ centroid_B
    return R, t

def calculate_alignment():
    print("[ALIGN] Calculando transformación Cam1 -> Cam2 (Mesa)...")
    POLY_PX = np.array([[705, 445], [454, 460], [510, 290], [667, 290]], dtype=float)
    V3_CAM1 = (773, 576)
    
    conv1 = UVToWCS(YAML_FILE, "Kitchen", "cam1")
    conv2 = UVToWCS(YAML_FILE, "Kitchen", "cam2")
    
    # 1. Mesa Cam2 (Ref)
    pts2 = []
    dpath2 = os.path.join(DEPTH_DIR_CAM2, f"{REF_FRAME_IDX:06d}.png")
    for u, v in POLY_PX:
        p = conv2.get_wcs(u, v, dpath2)
        if p is not None: pts2.append(p)
    if len(pts2) < 4: return np.eye(3), np.zeros(3), None, None
    pts2 = np.array(pts2)
    
    # 2. Mesa Cam1 (Origen)
    dpath1 = os.path.join(DEPTH_DIR_CAM1, f"{REF_FRAME_IDX:06d}.png")
    anchor_c1 = conv1.get_wcs(V3_CAM1[0], V3_CAM1[1], dpath1)
    if anchor_c1 is None: return np.eye(3), np.zeros(3), None, None
    
    # Mesa Híbrida
    v3_c2 = pts2[3]
    pts1_hybrid = pts2 + (anchor_c1 - v3_c2)
    
    R, t = get_rigid_transform(pts2, pts1_hybrid)
    return R, t, pts1_hybrid, pts2

# =============================================================================
# 4. GESTIÓN DE DATOS
# =============================================================================

def load_track_data(csv_path):
    data = {}
    if not os.path.exists(csv_path): return data
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            fr = int(float(row['frame_index']))
            pos = np.array([float(row['Xw']), float(row['Yw']), float(row['Zw'])])
            var_x = float(row.get('Var_X', 100.0))
            var_y = float(row.get('Var_Y', 100.0))
            var_z = float(row.get('Var_Z', 225.0))
            cov = np.diag([var_x, var_y, var_z])
            data[fr] = {'pos': pos, 'cov': cov}
    return data

def apply_alignment_to_track(track_data, R, t):
    aligned_data = {}
    for fr, info in track_data.items():
        pos_new = R @ info['pos'] + t
        cov_new = R @ info['cov'] @ R.T
        aligned_data[fr] = {'pos': pos_new, 'cov': cov_new}
    return aligned_data

def get_interpolated_cam2(frame_target, cam2_data):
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
    cov_interp *= 1.2 # Penalización por interpolación
    return {'pos': pos_interp, 'cov': cov_interp}

# =============================================================================
# 5. CORE DE FUSIÓN
# =============================================================================

def run_fusion_process():
    if os.path.exists(MASTER_OUT_DIR): shutil.rmtree(MASTER_OUT_DIR)
    
    subdirs = ["wcs_data_inputs/cam1", "wcs_data_inputs/cam2", 
               "wcs_analyse_cam1_cam2", "wcs_trajectories_master_filter", "table_poly"]
    for s in subdirs: os.makedirs(os.path.join(MASTER_OUT_DIR, s), exist_ok=True)

    # ALINEACIÓN ESPACIAL
    R_align, t_align, table1, table2 = calculate_alignment()
    
    # Save & Plot Alignment
    with open(os.path.join(MASTER_OUT_DIR, "table_poly", "alignment_info.txt"), "w") as f:
        f.write(f"Rotation:\n{R_align}\nTranslation:\n{t_align}\n")
    
    fig = plt.figure(figsize=(10,8))
    ax = fig.add_subplot(111, projection='3d')
    def rot_viz(p): return (np.array([[1,0,0],[0,0,1],[0,-1,0]]) @ p.T).T
    if table1 is not None and table2 is not None:
        t1_v = rot_viz(table1); t2_v = rot_viz(table2)
        t1_corr_v = rot_viz((R_align @ table1.T).T + t_align)
        ax.plot(t2_v[:,0], t2_v[:,1], t2_v[:,2], c='red', label='Cam2 (Master)')
        ax.plot(t1_v[:,0], t1_v[:,1], t1_v[:,2], c='blue', ls='--', label='Cam1 Raw')
        ax.plot(t1_corr_v[:,0], t1_corr_v[:,1], t1_corr_v[:,2], c='green', lw=2, label='Cam1 Aligned')
        ax.legend()
    plt.savefig(os.path.join(MASTER_OUT_DIR, "wcs_analyse_cam1_cam2", "ALIGNMENT_CHECK.png"))
    plt.close()

    # Copiar Inputs
    files_c1 = glob.glob(os.path.join(DIR_INPUT_CAM1, "*_correction_WCS_cam1.csv"))
    files_c2 = glob.glob(os.path.join(DIR_INPUT_CAM2, "*_correction_WCS_cam2.csv"))
    for f in files_c1: shutil.copy(f, os.path.join(MASTER_OUT_DIR, "wcs_data_inputs/cam1"))
    for f in files_c2: shutil.copy(f, os.path.join(MASTER_OUT_DIR, "wcs_data_inputs/cam2"))

    # Agrupar por Clase
    tracks_c1_by_class = defaultdict(list)
    tracks_c2_by_class = defaultdict(list)
    def parse_fname(path):
        p = os.path.basename(path).split('_')
        return (int(p[1]), os.path.basename(path)) if len(p)>1 and p[0]=='ID' else (None, None)

    for f in files_c1:
        cid, _ = parse_fname(f)
        if cid is not None: tracks_c1_by_class[cid].append(f)
    for f in files_c2:
        cid, _ = parse_fname(f)
        if cid is not None: tracks_c2_by_class[cid].append(f)

    all_classes = sorted(set(tracks_c1_by_class.keys()) | set(tracks_c2_by_class.keys()))

    # --- BUCLE DE CLASES ---
    for class_id in all_classes:
        print(f"\n[FUSION] Procesando Clase {class_id}...")
        is_singleton = class_id in SINGLETON_CLASSES
        if is_singleton: print(f"   -> Modo SINGLETON (Asociación Forzada)")

        # Cargar Datos
        c1_pool = []
        for p in tracks_c1_by_class[class_id]:
            raw = load_track_data(p)
            aligned = apply_alignment_to_track(raw, R_align, t_align)
            if aligned: c1_pool.append({'data': aligned, 'id': os.path.basename(p)})
        
        c2_pool = []
        for p in tracks_c2_by_class[class_id]:
            raw = load_track_data(p)
            if raw: c2_pool.append({'data': raw, 'id': os.path.basename(p)})

        # Frames (Master Clock = Cam1 frames)
        all_frames = set()
        for t in c1_pool: all_frames.update(t['data'].keys())
        # Si es singleton, también queremos frames donde SOLO Cam2 ve al objeto
        if is_singleton:
            for t in c2_pool: all_frames.update(t['data'].keys())
            
        sorted_frames = sorted(list(all_frames))
        
        active_masters = {}
        master_history = defaultdict(lambda: {'frame':[], 'x':[], 'y':[], 'z':[]})
        next_master_id = 1

        # Bucle Temporal
        for i_fr, curr_frame in enumerate(sorted_frames):
            dt = 1.0
            if i_fr > 0 and (curr_frame - sorted_frames[i_fr-1]) < 30:
                dt = float(curr_frame - sorted_frames[i_fr-1])

            # 1. Predicción
            for kf in active_masters.values(): kf.predict()

            # 2. Mediciones
            measurements = []
            for t_idx, track in enumerate(c1_pool):
                if curr_frame in track['data']:
                    m = track['data'][curr_frame]
                    measurements.append({'pos': m['pos'], 'cov': m['cov'], 'src': 'c1', 'oid': t_idx})
            
            for t_idx, track in enumerate(c2_pool):
                m = get_interpolated_cam2(curr_frame, track['data'])
                if m:
                    measurements.append({'pos': m['pos'], 'cov': m['cov'], 'src': 'c2', 'oid': t_idx})

            # 3. Asociación y Update
            if is_singleton:
                # --- MODO SINGLETON (Person/Tablecloth) ---
                # Asumimos que TODAS las mediciones de esta clase pertenecen al mismo objeto.
                # Si no hay master, lo creamos. Si hay, lo actualizamos con todo.
                if len(measurements) > 0:
                    mid = 1 # ID fijo para singleton
                    if mid not in active_masters:
                        # Inicializar
                        active_masters[mid] = KalmanFilter6D(measurements[0]['pos'], measurements[0]['cov'])
                        # Si hay más de una medida en el frame 0, actualizar con las siguientes
                        for k in range(1, len(measurements)):
                             active_masters[mid].update(measurements[k]['pos'], measurements[k]['cov'])
                    else:
                        # Actualizar Secuencialmente con TODAS las medidas
                        for m in measurements:
                            active_masters[mid].update(m['pos'], m['cov'])
            else:
                # --- MODO MULTI-OBJETO (Standard GNN) ---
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

            # 4. Guardar Historia
            for mid, kf in active_masters.items():
                p = kf.get_pos()
                master_history[mid]['frame'].append(curr_frame)
                master_history[mid]['x'].append(p[0])
                master_history[mid]['y'].append(p[1])
                master_history[mid]['z'].append(p[2])

        # Exportación
        class_dir = os.path.join(MASTER_OUT_DIR, "wcs_trajectories_master_filter", f"ID_{class_id:02d}")
        os.makedirs(class_dir, exist_ok=True)
        
        # CSV
        fused_csv = os.path.join(MASTER_OUT_DIR, "wcs_trajectories_master_filter", f"CLASS_{class_id:02d}_FUSED.csv")
        with open(fused_csv, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(["master_id", "frame_index", "X", "Y", "Z"])
            for mid, hist in master_history.items():
                for i in range(len(hist['frame'])):
                    w.writerow([mid, hist['frame'][i], f"{hist['x'][i]:.3f}", f"{hist['y'][i]:.3f}", f"{hist['z'][i]:.3f}"])
        
        # Plots
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        if table2 is not None:
            t2_rot = np.array([(np.array([[1,0,0],[0,0,1],[0,-1,0]]) @ p.T).T for p in table2])
            ax.add_collection3d(Poly3DCollection([t2_rot], alpha=0.1, facecolor='cyan', edgecolor='gray'))
        
        for mid, hist in master_history.items():
            if len(hist['frame']) < 5: continue
            pts = np.column_stack((hist['x'], hist['y'], hist['z']))
            pts_rot = np.array([(np.array([[1,0,0],[0,0,1],[0,-1,0]]) @ p.T).T for p in pts])
            ax.scatter(pts_rot[:,0], pts_rot[:,1], pts_rot[:,2], c=hist['frame'], cmap='plasma', s=2, label=f'M{mid}')
            
            # Individual Plot
            fig_ind = plt.figure()
            ax_ind = fig_ind.add_subplot(111, projection='3d')
            ax_ind.plot(pts_rot[:,0], pts_rot[:,1], pts_rot[:,2], c='blue')
            ax_ind.set_title(f"Master {mid} - Class {class_id}")
            ax_ind.view_init(elev=30, azim=-45)
            plt.savefig(os.path.join(class_dir, f"MasterTrack_{mid:02d}.png"))
            plt.close(fig_ind)

        ax.set_title(f"FUSION Class {class_id}")
        ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
        ax.view_init(elev=30, azim=-45)
        plt.savefig(os.path.join(MASTER_OUT_DIR, "wcs_trajectories_master_filter", f"CLASS_{class_id:02d}_PLOT.png"))
        plt.close(fig)

    print("\n[FIN] Proceso completado.")

if __name__ == "__main__":
    run_fusion_process()