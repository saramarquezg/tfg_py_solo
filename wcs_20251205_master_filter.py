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

# Directorio de Salida ACTUALIZADO
MASTER_OUT_DIR = r"C:\TFGRepos\tfg_kalmanFilter\wcs_20251205_master_filter"

# Calibración
YAML_FILE = r"C:\TFGRepos\GEINTRA_cameras_tools\geintra_cameras_tools\calibration_files\calibration_URJC_apartment.yaml"
DEPTH_DIR_CAM1 = r"C:\TFGRepos\tfg_kalmanFilter\DATA\EYEFUL\EYEFULDB-DIST-INSERT\C013_AMC-20230414\TAB-101748\cam1_KZ1\depth"
DEPTH_DIR_CAM2 = r"C:\TFGRepos\tfg_kalmanFilter\DATA\EYEFUL\EYEFULDB-DIST-SPLIT\C013_AMC-20230414\TAB-101748\cam2_KR1\depth"
REF_FRAME_IDX = 3000

# Parámetros Fusión
GATE_CHI2 = 7.81            
MAX_GAP_INTERPOLATION = 5   
KF_PROCESS_NOISE = 0.5      
VISUAL_ROTATION_X = -90  # Para pintar las gráficas "tumbadas"

# Diccionario de Clases (Referencia)
CLASS_LABELS = {
    0: "Person", 3: "Cutterly", 5: "Glass", 12: "Napkin", 
    14: "Tablecloth", 26: "Soup_Plate", 27: "Dinner_Plate"
}
SINGLETON_CLASSES = [0, 14] # Persona y Mantel: Asociación Forzada

# =============================================================================
# 2. CLASES MATEMÁTICAS (KF6D)
# =============================================================================

class KalmanFilter6D:
    def __init__(self, init_pos, init_cov, dt=1.0):
        self.x = np.zeros(6); self.x[:3] = init_pos
        self.P = np.eye(6) * 100.0; self.P[:3, :3] = init_cov 
        self.F = np.eye(6); self.F[0,3]=dt; self.F[1,4]=dt; self.F[2,5]=dt
        self.H = np.zeros((3, 6)); self.H[0,0]=1; self.H[1,1]=1; self.H[2,2]=1
        q = KF_PROCESS_NOISE
        self.Q = np.eye(6) * q; self.Q[3:, 3:] *= 2.0 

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

    def get_pos(self): return self.x[:3]
    def get_pos_cov(self): return self.P[:3, :3]

def mahalanobis_distance(x_pred, P_pred, z_meas, R_meas):
    delta = z_meas - x_pred
    S = P_pred + R_meas
    try: return delta.T @ np.linalg.inv(S) @ delta
    except: return float('inf')

# =============================================================================
# 3. HERRAMIENTAS DE CALIBRACIÓN Y GEOMETRÍA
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
    # Puntos 2D de la mesa usados para la calibración
    POLY_PX = np.array([[705, 445], [454, 460], [510, 290], [667, 290]], dtype=float)
    # Punto de referencia en Cam1
    V3_CAM1 = (773, 576)
    
    conv1 = UVToWCS(YAML_FILE, "Kitchen", "cam1")
    conv2 = UVToWCS(YAML_FILE, "Kitchen", "cam2")
    
    # Puntos WCS de la mesa según Cam2 (Referencia)
    pts2 = []
    dpath2 = os.path.join(DEPTH_DIR_CAM2, f"{REF_FRAME_IDX:06d}.png")
    for u, v in POLY_PX:
        p = conv2.get_wcs(u, v, dpath2)
        if p is not None: pts2.append(p)
    if len(pts2) < 4: return np.eye(3), np.zeros(3), None, None
    pts2 = np.array(pts2) # TABLE2_REF (Referencia/Master)
    
    # Punto de referencia de anclaje de Cam1
    dpath1 = os.path.join(DEPTH_DIR_CAM1, f"{REF_FRAME_IDX:06d}.png")
    anchor_c1 = conv1.get_wcs(V3_CAM1[0], V3_CAM1[1], dpath1)
    if anchor_c1 is None: return np.eye(3), np.zeros(3), None, None
    
    # Puntos híbridos/proxy de Cam1 (usados para calcular R y t)
    # Esto simula dónde estaría la mesa de Cam1 si estuviera en el WCS de Cam2 pero con la altura ajustada
    pts1_hybrid = pts2 + (anchor_c1 - pts2[3]) # TABLE1_HYBRID
    
    # Cálculo de la transformación R, t tal que R @ pts2 + t ~= pts1_hybrid
    # Pero el uso final es: Traj_Cam1_Aligned = R @ Traj_Cam1 + t
    R, t = get_rigid_transform(pts2, pts1_hybrid)
    
    # Devolvemos la transformación, los puntos intermedios (híbridos) de Cam1 y los de Cam2 (referencia)
    return R, t, pts1_hybrid, pts2

# =============================================================================
# 4. FUNCIONES DE CARGA Y VISUALIZACIÓN
# =============================================================================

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

def get_interpolated_cam2_impl(frame_target, cam2_data):
    """Interpolación de Cam2 (Movido aquí para evitar errores de importación)"""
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

# --- NUEVA FUNCIÓN DE EXPORTACIÓN ---
def save_table_coordinates(data, filename, out_dir):
    data_to_save = {}
    for key, arr in data.items():
        if arr is not None:
            # Convertir arrays de numpy (incluyendo matrices R y vectores t) a listas
            data_to_save[key] = arr.tolist() 
        else:
            data_to_save[key] = None
    
    out_path = os.path.join(out_dir, filename)
    with open(out_path, 'w') as f:
        json.dump(data_to_save, f, indent=4)
# --------------------------------------

def generate_comparison_plots(tracks_c1, tracks_c2, R_align, t_align, table1_hybrid, table2_ref, out_dir):
    """Genera las gráficas de comparación (Cam1 Aligned vs Cam2) en wcs_analyse."""
    
    # 1. Plot Only Tables
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Mesa Cam1 (Alineada para el plot)
    t1_corr = (R_align @ table1_hybrid.T).T + t_align
    
    t1_v = rotate_points_visual(t1_corr)
    t2_v = rotate_points_visual(table2_ref)
    
    # Cam1 (Azul/Cyan)
    verts1 = [t1_v]; loop1 = np.vstack([t1_v, t1_v[0]])
    ax.add_collection3d(Poly3DCollection(verts1, alpha=0.3, facecolor='cyan', edgecolor='blue'))
    ax.plot(loop1[:,0], loop1[:,1], loop1[:,2], c='blue', ls='--', label='Mesa Cam1 (Corregida)')
    
    # Cam2 (Rojo/Orange)
    verts2 = [t2_v]; loop2 = np.vstack([t2_v, t2_v[0]])
    ax.add_collection3d(Poly3DCollection(verts2, alpha=0.3, facecolor='orange', edgecolor='red'))
    ax.plot(loop2[:,0], loop2[:,1], loop2[:,2], c='red', ls='-', label='Mesa Cam2 (Referencia)')
    
    ax.set_title("ONLY_TABLES_ALIGNMENT_CHECK_CORRECTED")
    ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
    ax.legend(); ax.view_init(elev=30, azim=-45)
    
    # Escalar
    all_v = np.vstack([t1_v, t2_v])
    mid = np.mean(all_v, axis=0); r = np.max(np.ptp(all_v, axis=0))/2
    ax.set_xlim(mid[0]-r, mid[0]+r); ax.set_ylim(mid[1]-r, mid[1]+r); ax.set_zlim(mid[2]-r, mid[2]+r)
    
    plt.savefig(os.path.join(out_dir, "ONLY_TABLES_ALIGNMENT_CHECK_CORRECTED.png"), dpi=100)
    plt.close()

    # 2. Plot Per Class (Compare Trajectories)
    all_classes = sorted(list(set(tracks_c1.keys()) | set(tracks_c2.keys())))
    
    for cid in all_classes:
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        all_pts = []
        
        # Plot Cam1 (Aligned)
        for fpath in tracks_c1[cid]:
            raw = load_track_data(fpath)
            aligned = apply_alignment_to_track(raw, R_align, t_align)
            pts = np.array([v['pos'] for v in aligned.values()])
            if len(pts) > 0:
                pts_v = rotate_points_visual(pts)
                ax.plot(pts_v[:,0], pts_v[:,1], pts_v[:,2], c='blue', alpha=0.5, lw=1)
                all_pts.extend(pts_v)

        # Plot Cam2
        for fpath in tracks_c2[cid]:
            raw = load_track_data(fpath)
            pts = np.array([v['pos'] for v in raw.values()])
            if len(pts) > 0:
                pts_v = rotate_points_visual(pts)
                ax.plot(pts_v[:,0], pts_v[:,1], pts_v[:,2], c='red', alpha=0.5, lw=1)
                all_pts.extend(pts_v)
        
        # Plot Tables (Cam1 aligned vs Cam2 ref)
        ax.plot(loop1[:,0], loop1[:,1], loop1[:,2], c='blue', ls='--')
        ax.plot(loop2[:,0], loop2[:,1], loop2[:,2], c='red', ls='-')
        
        c_name = CLASS_LABELS.get(cid, f"Class {cid}")
        ax.set_title(f"COMPARE_CLASS_{cid:02d}_{c_name}_CORRECTED")
        
        # Labels dummy for legend
        ax.plot([],[],[], c='blue', label='Cam1 Aligned')
        ax.plot([],[],[], c='red', label='Cam2 Ref')
        ax.legend()
        ax.view_init(elev=30, azim=-45)
        
        if all_pts:
            all_pts = np.array(all_pts)
            mid = np.mean(all_pts, axis=0); r = np.max(np.ptp(all_pts, axis=0))/2
            ax.set_xlim(mid[0]-r, mid[0]+r); ax.set_ylim(mid[1]-r, mid[1]+r); ax.set_zlim(mid[2]-r, mid[2]+r)

        plt.savefig(os.path.join(out_dir, f"COMPARE_CLASS_{cid:02d}_CORRECTED.png"), dpi=100)
        plt.close()

# =============================================================================
# 5. CORE DE FUSIÓN Y SALIDA FINAL
# =============================================================================

def run_fusion_process():
    if os.path.exists(MASTER_OUT_DIR): shutil.rmtree(MASTER_OUT_DIR)
    
    subdirs = ["wcs_data_inputs/cam1", "wcs_data_inputs/cam2", 
               "wcs_analyse_cam1_cam2", "wcs_trajectories_master_filter", "table_poly"]
    for s in subdirs: os.makedirs(os.path.join(MASTER_OUT_DIR, s), exist_ok=True)

    # 1. Alineación y Diagnóstico
    R_align, t_align, table1_hybrid, table2_ref = calculate_alignment()
    
    # ---------------------------------------------------------------
    # EXPORTACIÓN DE COORDENADAS DE LA MESA A table_poly
    # ---------------------------------------------------------------
    table_poly_dir = os.path.join(MASTER_OUT_DIR, "table_poly")
    
    # 1. Mesa Cam2 (Referencia/Master) - Coordenadas WCS
    # Esta es la referencia, y por lo tanto el 'table_master'
    
    # 2. Mesa Cam1 (Alineada para Plot)
    # Se calcula la versión alineada de la mesa Cam1 para visualización
    if table1_hybrid is not None and R_align is not None and t_align is not None:
        table1_aligned_for_plot = (R_align @ table1_hybrid.T).T + t_align
    else:
        table1_aligned_for_plot = None

    print(f"\n[EXPORT] Exportando coordenadas de la mesa a {table_poly_dir}...")
    table_data = {
        "table_master_WCS_cam2_ref": table2_ref, # Coordenadas de la mesa en el sistema Master (Cam2)
        "table_cam1_aligned_WCS_plot": table1_aligned_for_plot, # Coordenadas de la mesa Cam1 transformadas al sistema Master (para comparación visual)
        "R_align": R_align, # Matriz de Rotación
        "t_align": t_align  # Vector de Traslación
    }
    save_table_coordinates(table_data, "table_coordinates.json", table_poly_dir)
    # ---------------------------------------------------------------

    # 2. Agrupar Archivos
    files_c1 = glob.glob(os.path.join(DIR_INPUT_CAM1, "*_correction_WCS_cam1.csv"))
    files_c2 = glob.glob(os.path.join(DIR_INPUT_CAM2, "*_correction_WCS_cam2.csv"))
    
    # Copia de seguridad
    for f in files_c1: shutil.copy(f, os.path.join(MASTER_OUT_DIR, "wcs_data_inputs/cam1"))
    for f in files_c2: shutil.copy(f, os.path.join(MASTER_OUT_DIR, "wcs_data_inputs/cam2"))

    tracks_c1_by_class = defaultdict(list)
    tracks_c2_by_class = defaultdict(list)
    
    def parse_fname(path):
        fname = os.path.basename(path)
        parts = fname.split('_')
        if len(parts) > 1 and parts[0] == 'ID' and parts[1].isdigit():
            return int(parts[1]), fname
        return None, None

    for f in files_c1:
        cid, _ = parse_fname(f)
        if cid is not None: tracks_c1_by_class[cid].append(f)
    for f in files_c2:
        cid, _ = parse_fname(f)
        if cid is not None: tracks_c2_by_class[cid].append(f)

    # 3. Generar Gráficas de Comparación (Req 1)
    print("\n[ANALYSE] Generando gráficas de alineación y comparación...")
    generate_comparison_plots(tracks_c1_by_class, tracks_c2_by_class, R_align, t_align, 
                              table1_hybrid, table2_ref, # <-- Variables de mesa actualizadas
                              os.path.join(MASTER_OUT_DIR, "wcs_analyse_cam1_cam2"))

    # 4. Bucle Fusión
    all_classes = sorted(set(tracks_c1_by_class.keys()) | set(tracks_c2_by_class.keys()))
    
    # Se obtienen los puntos de la mesa para el plot, ya rotados visualmente
    if table2_ref is not None:
        t2_rot_visual = rotate_points_visual(table2_ref)
        loop2_visual = np.vstack([t2_rot_visual, t2_rot_visual[0]])
    else:
        t2_rot_visual, loop2_visual = None, None
    
    for class_id in all_classes:
        c_name = CLASS_LABELS.get(class_id, f"Class {class_id}")
        print(f"\n[FUSION] Procesando Clase {class_id} ({c_name})...")
        
        # ... (Lógica de carga y pool de datos) ...

        c1_pool = []
        for p in tracks_c1_by_class[class_id]:
            raw = load_track_data(p)
            aligned = apply_alignment_to_track(raw, R_align, t_align)
            if aligned: c1_pool.append({'data': aligned})
        
        c2_pool = []
        for p in tracks_c2_by_class[class_id]:
            raw = load_track_data(p)
            if raw: c2_pool.append({'data': raw})

        # Master Clock
        all_frames = set()
        for t in c1_pool: all_frames.update(t['data'].keys())
        is_singleton = class_id in SINGLETON_CLASSES
        if is_singleton: 
            for t in c2_pool: all_frames.update(t['data'].keys())
        sorted_frames = sorted(list(all_frames))
        
        active_masters = {}
        master_history = defaultdict(lambda: {'frame':[], 'x':[], 'y':[], 'z':[]})
        next_master_id = 1

        for i_fr, curr_frame in enumerate(sorted_frames):
            dt = 1.0
            if i_fr > 0 and (curr_frame - sorted_frames[i_fr-1]) < 30:
                dt = float(curr_frame - sorted_frames[i_fr-1])

            # Predict
            for kf in active_masters.values(): kf.predict()

            # Measurements
            measurements = []
            for t_idx, track in enumerate(c1_pool):
                if curr_frame in track['data']:
                    m = track['data'][curr_frame]
                    measurements.append({'pos': m['pos'], 'cov': m['cov']})
            
            # Interpolate Cam2
            for t_idx, track in enumerate(c2_pool):
                m = get_interpolated_cam2_impl(curr_frame, track['data'])
                if m: measurements.append({'pos': m['pos'], 'cov': m['cov']})

            # Update
            if is_singleton:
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

            # Save
            for mid, kf in active_masters.items():
                p = kf.get_pos()
                master_history[mid]['frame'].append(curr_frame)
                master_history[mid]['x'].append(p[0])
                master_history[mid]['y'].append(p[1])
                master_history[mid]['z'].append(p[2])

        # 5. Exportaciones
        class_dir = os.path.join(MASTER_OUT_DIR, "wcs_trajectories_master_filter", f"ID_{class_id:02d}")
        os.makedirs(class_dir, exist_ok=True)
        
        # CSV
        with open(os.path.join(MASTER_OUT_DIR, "wcs_trajectories_master_filter", f"CLASS_{class_id:02d}_FUSED.csv"), 'w', newline='') as f:
            w = csv.writer(f); w.writerow(["master_id", "frame_index", "X", "Y", "Z"])
            for mid, hist in master_history.items():
                for i in range(len(hist['frame'])):
                    w.writerow([mid, hist['frame'][i], f"{hist['x'][i]:.3f}", f"{hist['y'][i]:.3f}", f"{hist['z'][i]:.3f}"])

        # Plots Globales
        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        if t2_rot_visual is not None:
            ax.add_collection3d(Poly3DCollection([t2_rot_visual], alpha=0.1, facecolor='cyan', edgecolor='gray'))
            ax.plot(loop2_visual[:,0], loop2_visual[:,1], loop2_visual[:,2], c='gray', ls='--', lw=0.5)

        # Paleta de colores discretos (tab20)
        color_map = plt.get_cmap("tab20")
        
        tracker_count = 0
        for i_track, (mid, hist) in enumerate(master_history.items()):
            if len(hist['frame']) < 5: continue
            tracker_count += 1
            
            pts = np.column_stack((hist['x'], hist['y'], hist['z']))
            pts_rot = rotate_points_visual(pts)
            
            color = color_map(i_track % 20)
            
            ax.plot(pts_rot[:,0], pts_rot[:,1], pts_rot[:,2], c=color, lw=2, label=f'Track {mid}')
            ax.scatter(pts_rot[0,0], pts_rot[0,0], pts_rot[0,2], c=color, marker='o', s=15) # Inicio

        ax.set_title(f"FUSION Class {class_id} ({c_name}) - Total Trackers: {tracker_count}")
        ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
        ax.view_init(elev=30, azim=-45)
        ax.legend(loc='upper right', title="Master Tracks")
        
        plt.savefig(os.path.join(MASTER_OUT_DIR, "wcs_trajectories_master_filter", f"CLASS_{class_id:02d}_FUSED_PLOT.png"), dpi=150)
        plt.close(fig)

        # Plots Individuales
        for mid, hist in master_history.items():
            if len(hist['frame']) < 5: continue
            fig_ind = plt.figure(figsize=(10,8))
            ax_ind = fig_ind.add_subplot(111, projection='3d')
            
            # Pintar mesa en el individual
            if t2_rot_visual is not None:
                ax_ind.add_collection3d(Poly3DCollection([t2_rot_visual], alpha=0.1, facecolor='cyan', edgecolor='gray'))
                ax_ind.plot(loop2_visual[:,0], loop2_visual[:,1], loop2_visual[:,2], c='gray', ls='--', lw=0.5)

            pts = np.column_stack((hist['x'], hist['y'], hist['z']))
            pts_rot = rotate_points_visual(pts)
            ax_ind.plot(pts_rot[:,0], pts_rot[:,1], pts_rot[:,2], c='blue', lw=2)
            
            ax_ind.set_title(f"Master Track {mid} - Class {class_id}")
            ax_ind.set_xlabel("X"); ax_ind.set_ylabel("Y"); ax_ind.set_zlabel("Z")
            ax_ind.view_init(elev=30, azim=-45)
            
            plt.savefig(os.path.join(class_dir, f"MasterTrack_{mid:02d}_traj.png"))
            plt.close(fig_ind)

    print("\n[FIN] Fusión completada.")

if __name__ == "__main__":
    run_fusion_process()