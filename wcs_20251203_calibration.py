import os
import glob
import csv
import numpy as np
import cv2
import yaml
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection # <--- CORREGIDO
from collections import defaultdict
from typing import Tuple

# =============================================================================
# 1. CONFIGURACIÓN
# =============================================================================

# Rutas de los CSVs de trayectorias
DIR_TRAJ_CAM1 = r"C:\TFGRepos\tfg_kalmanFilter\wcs_trajectories_cam1_TAB_p_20251130\WCS_trajectories_cam1"
DIR_TRAJ_CAM2 = r"C:\TFGRepos\tfg_kalmanFilter\wcs_trajectories_cam2_TAB_p_20251130\WCS_trajectories_cam2"
OUTPUT_DIR = r"C:\TFGRepos\tfg_kalmanFilter\wcs_20251203_analyse_cam1_cam2\WCS_trajectories_cam1_cam2"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Rutas de Calibración y Depth
YAML_FILE = r"C:\TFGRepos\GEINTRA_cameras_tools\geintra_cameras_tools\calibration_files\calibration_URJC_apartment.yaml"
DEPTH_DIR_CAM1 = r"C:\TFGRepos\tfg_kalmanFilter\DATA\EYEFUL\EYEFULDB-DIST-INSERT\C013_AMC-20230414\TAB-101748\cam1_KZ1\depth"
DEPTH_DIR_CAM2 = r"C:\TFGRepos\tfg_kalmanFilter\DATA\EYEFUL\EYEFULDB-DIST-SPLIT\C013_AMC-20230414\TAB-101748\cam2_KR1\depth"

REF_FRAME_IDX = 3000

# Pixels de la mesa (Cam2) y V3 (Cam1)
TABLE_POLY_PIXELS_CAM2 = np.array([
    [705.0, 445.0], [454.0, 460.0], [510.0, 290.0], [667.0, 290.0]
], dtype=np.float32)
V3_PIXEL_CAM1 = (773, 576)

VISUAL_ROTATION_X = -90
TRAJ_KIND = "correction" 

# =============================================================================
# 2. CLASES DE CALIBRACIÓN
# =============================================================================

class CalibrationProcessing:
    def read_yaml(self, yaml_file, room=None, camera=None, intrinsics=True, extrinsics=True):
        if not os.path.exists(yaml_file):
            print(f"[ERROR] No existe YAML: {yaml_file}")
            return []
        with open(yaml_file, 'r') as file:
            data = yaml.load(file, Loader=yaml.FullLoader)
        output = []
        if room and camera:
            try: cam_node = data[room][camera]
            except KeyError: return [[1000.0, 1000.0, 500.0, 500.0]] if intrinsics else []
        else: cam_node = data
        if intrinsics:
            intr_dict = cam_node.get('intrinsic', {})
            if 'left_cam' in intr_dict: intr_dict = intr_dict['left_cam']
            elif 'color' in intr_dict: intr_dict = intr_dict['color']
            elif 'rgb' in intr_dict: intr_dict = intr_dict['rgb']
            fx = intr_dict.get('fx'); fy = intr_dict.get('fy'); cx = intr_dict.get('cx'); cy = intr_dict.get('cy')
            if None in [fx, fy, cx, cy]: vals = [1000.0, 1000.0, 500.0, 500.0]
            else: vals = [float(fx), float(fy), float(cx), float(cy)]
            output.append(vals)
        if extrinsics:
            try:
                R = cam_node.get('rotation', np.eye(3).tolist())
                t = cam_node.get('translation', [0,0,0])
                output.extend([R, t])
            except Exception: output.extend([np.eye(3).tolist(), [0,0,0]])
        return output

class UVToXYZ:
    def __init__(self, yaml_file, room, camera):
        self.calib = CalibrationProcessing()
        self.yaml, self.room, self.cam = yaml_file, room, camera
        self.fx, self.fy, self.cx, self.cy = 0,0,0,0
    def load(self):
        res = self.calib.read_yaml(self.yaml, self.room, self.cam, True, False)
        if res and len(res) > 0: self.fx, self.fy, self.cx, self.cy = res[0]
    def uv_to_xyz(self, pixels, depth_map):
        if self.fx == 0: self.load()
        if self.fx is None or self.fx == 0: return np.zeros((len(pixels), 3))
        pixels = np.array(pixels); pts = []
        h, w = depth_map.shape
        for u, v in pixels:
            ui, vi = int(u), int(v)
            if 0 <= vi < h and 0 <= ui < w:
                z = depth_map[vi, ui]
                if z > 0:
                    x = (ui - self.cx) * z / self.fx
                    y = (vi - self.cy) * z / self.fy
                    pts.append([x, y, z])
                else: pts.append([0.0, 0.0, 0.0])
            else: pts.append([0.0, 0.0, 0.0])
        return np.array(pts)

class DefCoordSystem:
    def __init__(self, yaml_file, room, camera):
        self.calib = CalibrationProcessing()
        self.extr = self.calib.read_yaml(yaml_file, room, camera, False, True)
    def convert(self, points):
        if len(points) == 0: return np.array([])
        pts_m = points / 1000.0
        R, t = self.extr[0], self.extr[1]
        Rm = np.vstack((R, [0,0,0])); tm = np.array(t).reshape(3,1)
        T = np.append(tm, [[1]], axis=0); H = np.hstack((Rm, T))
        pts_hom = np.hstack((pts_m, np.ones((pts_m.shape[0], 1))))
        pts_wcs = pts_hom @ H.T
        return pts_wcs[:, :-1] * 1000.0

class UVToWCS:
    def __init__(self, yaml_file, room, camera):
        self.uv2xyz = UVToXYZ(yaml_file, room, camera)
        self.coord = DefCoordSystem(yaml_file, room, camera)
    def get_wcs(self, pixels, depth_map_path):
        if not os.path.exists(depth_map_path): return None
        dm = cv2.imread(depth_map_path, cv2.IMREAD_UNCHANGED)
        if dm is None: return None
        xyz = self.uv2xyz.uv_to_xyz(pixels, dm)
        wcs = self.coord.convert(xyz)
        return wcs

# =============================================================================
# 3. LÓGICA DE ALINEACIÓN (PROCRUSTES / SVD)
# =============================================================================

def rectify_polygon_geometry(raw_wcs):
    raw_wcs = np.array(raw_wcs, dtype=np.float32)
    if len(raw_wcs) < 4: return raw_wcs
    p0, p1, p2, p3 = raw_wcs
    target_y = (p2[1] + p3[1]) / 2.0
    p2_xz, p3_xz, p0_xz, p1_xz = [np.array([p[0], p[2]]) for p in [p2, p3, p0, p1]]
    vec_base = p2_xz - p3_xz; width = np.linalg.norm(vec_base)
    if width == 0: return raw_wcs
    unit_base = vec_base / width
    unit_depth = np.array([-unit_base[1], unit_base[0]])
    if np.dot(p0_xz - p3_xz, unit_depth) < 0: unit_depth = -unit_depth
    dist_0 = np.dot(p0_xz - p3_xz, unit_depth); dist_1 = np.dot(p1_xz - p2_xz, unit_depth)
    max_depth = max(dist_0, dist_1, 100.0)
    
    new_v3 = np.array([p3_xz[0], target_y, p3_xz[1]])
    new_v2 = np.array([p3_xz[0] + unit_base[0] * width, target_y, p3_xz[1] + unit_base[1] * width])
    new_v0 = np.array([p3_xz[0] + unit_depth[0] * max_depth, target_y, p3_xz[1] + unit_depth[1] * max_depth])
    new_v1 = np.array([new_v2[0] + unit_depth[0] * max_depth, target_y, new_v2[2] + unit_depth[1] * max_depth])
    
    return np.array([new_v0, new_v1, new_v2, new_v3], dtype=np.float32)

def find_rigid_transformation(A: np.ndarray, B: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calcula R, t tal que A approx R @ B + t
    A: Target (Cam2), B: Source (Cam1)
    """
    if A.shape != B.shape: raise ValueError("Formas distintas")
    
    centroid_A = np.mean(A, axis=0)
    centroid_B = np.mean(B, axis=0)
    
    A_c = A - centroid_A
    B_c = B - centroid_B
    
    # H = Sum( Source_i * Target_i.T )  -> B_c.T @ A_c
    H = B_c.T @ A_c
    
    U, S, Vt = np.linalg.svd(H)
    
    # R = V @ U.T
    R = Vt.T @ U.T
    
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
        
    t = centroid_A - R @ centroid_B
    return R, t

def calculate_tables():
    print(f"[INIT] Calculando mesas usando Frame {REF_FRAME_IDX}...")
    
    dpath1 = os.path.join(DEPTH_DIR_CAM1, f"{REF_FRAME_IDX:06d}.png")
    dpath2 = os.path.join(DEPTH_DIR_CAM2, f"{REF_FRAME_IDX:06d}.png")
    if not os.path.exists(dpath1) or not os.path.exists(dpath2):
        print("[ERROR] No se encuentran mapas de profundidad.")
        return None, None, np.eye(3), np.zeros(3)

    conv_cam1 = UVToWCS(YAML_FILE, "Kitchen", "cam1")
    conv_cam2 = UVToWCS(YAML_FILE, "Kitchen", "cam2")

    # 1. Mesa Cam2 (Referencia)
    raw_cam2 = conv_cam2.get_wcs(TABLE_POLY_PIXELS_CAM2, dpath2)
    table_cam2_ref = rectify_polygon_geometry(raw_cam2) 

    # 2. Mesa Cam1 (Origen)
    v3_cam1_wcs = conv_cam1.get_wcs([V3_PIXEL_CAM1], dpath1)
    if v3_cam1_wcs is None or np.all(v3_cam1_wcs == 0):
        v3_anchor = rectify_polygon_geometry(raw_cam2)[3]
    else:
        v3_anchor = v3_cam1_wcs[0]

    v3_from_cam2 = rectify_polygon_geometry(raw_cam2)[3]
    translation = v3_anchor - v3_from_cam2
    table_cam1_original = rectify_polygon_geometry(raw_cam2) + translation
    
    # 3. Transformación
    try:
        R_corr, t_corr = find_rigid_transformation(table_cam2_ref, table_cam1_original)
    except Exception as e:
        print(f"[ERROR SVD] {e}")
        R_corr, t_corr = np.eye(3), np.zeros(3)

    table_cam1_corrected = (R_corr @ table_cam1_original.T).T + t_corr

    print("[OK] Mesas calculadas.")
    np.set_printoptions(precision=2, suppress=True)
    print("\n--- MATRIZ DE CORRECCIÓN (Cam1 -> Cam2) ---")
    print(f"R:\n{R_corr}")
    print(f"t:\n{t_corr}")
    print("-" * 30)

    return table_cam1_corrected, table_cam2_ref, R_corr, t_corr

def align_trajectory(points: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    if points is None or len(points) == 0: return np.array([])
    # P_new = R @ P_old + t
    return (R @ points.T).T + t

# =============================================================================
# 4. VISUALIZACIÓN
# =============================================================================

def rotate_points_around_x(points, angle_deg):
    if points is None or len(points) == 0: return points
    theta = np.radians(angle_deg)
    c, s = np.cos(theta), np.sin(theta)
    Rx = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    return np.dot(points, Rx.T)

def plot_only_tables(table_c1, table_c2):
    if table_c1 is None or table_c2 is None: return
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    all_vals = []
    # Cam1 (Azul - Corregida)
    t1 = rotate_points_around_x(table_c1, VISUAL_ROTATION_X)
    verts1 = [t1]
    ax.add_collection3d(Poly3DCollection(verts1, alpha=0.3, facecolor='cyan', edgecolor='blue'))
    loop1 = np.vstack([t1, t1[0]])
    ax.plot(loop1[:,0], loop1[:,1], loop1[:,2], c='blue', ls='--', label='Cam1 (Corregida)')
    all_vals.extend(t1)
    
    # Cam2 (Rojo - Referencia)
    t2 = rotate_points_around_x(table_c2, VISUAL_ROTATION_X)
    verts2 = [t2]
    ax.add_collection3d(Poly3DCollection(verts2, alpha=0.3, facecolor='orange', edgecolor='red'))
    loop2 = np.vstack([t2, t2[0]])
    ax.plot(loop2[:,0], loop2[:,1], loop2[:,2], c='red', ls='-', label='Cam2 (Referencia)')
    all_vals.extend(t2)

    ax.legend()
    ax.set_title("ALINEACIÓN MESAS (WCS) - CORREGIDA")
    
    # Escala
    if all_vals:
        all_vals = np.array(all_vals)
        mid = (np.max(all_vals, axis=0) + np.min(all_vals, axis=0)) / 2
        r = np.max(np.ptp(all_vals, axis=0)) / 2
        ax.set_xlim(mid[0]-r, mid[0]+r); ax.set_ylim(mid[1]-r, mid[1]+r); ax.set_zlim(mid[2]-r, mid[2]+r)
    
    ax.view_init(elev=30, azim=-45)
    plt.savefig(os.path.join(OUTPUT_DIR, "ONLY_TABLES_ALIGNMENT_CHECK_CORRECTED.png"), dpi=150)
    plt.close()

def load_trajectories(directory, cam_suffix, kind_filter):
    data_by_class = defaultdict(list)
    pattern = os.path.join(directory, f"*_{kind_filter}_WCS_{cam_suffix}.csv")
    files = glob.glob(pattern)
    print(f"[{cam_suffix}] Cargando {len(files)} trayectorias...")
    for fpath in files:
        try:
            parts = os.path.basename(fpath).split('_')
            if parts[0] == "ID" and parts[1].isdigit():
                class_id = int(parts[1])
                tid = "_".join(parts[:3])
                pts = []
                with open(fpath, 'r', encoding='utf-8') as f:
                    for row in csv.DictReader(f):
                        pts.append([float(row['Xw']), float(row['Yw']), float(row['Zw'])])
                if pts: data_by_class[class_id].append({'tid': tid, 'points': np.array(pts)})
        except: pass
    return data_by_class

def plot_combined(class_id, data_c1, data_c2, table_c1, table_c2):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    all_vals = []

    def plot_set(data, table, color):
        for item in data:
            p = rotate_points_around_x(item['points'], VISUAL_ROTATION_X)
            ax.plot(p[:,0], p[:,1], p[:,2], c=color, alpha=0.5, lw=1)
            all_vals.extend(p)
        if table is not None:
            t = rotate_points_around_x(table, VISUAL_ROTATION_X)
            verts = [t]
            face = 'cyan' if color == 'blue' else 'orange'
            ax.add_collection3d(Poly3DCollection(verts, alpha=0.2, facecolor=face, edgecolor=color))
            loop = np.vstack([t, t[0]])
            ax.plot(loop[:,0], loop[:,1], loop[:,2], c=color, ls='--')
            all_vals.extend(t)

    plot_set(data_c1, table_c1, 'blue')
    plot_set(data_c2, table_c2, 'red')

    ax.set_title(f"Class {class_id} - Cam1(Corregida) vs Cam2(Ref)")
    
    if all_vals:
        all_vals = np.array(all_vals)
        mid = (np.max(all_vals, axis=0) + np.min(all_vals, axis=0)) / 2
        r = np.max(np.ptp(all_vals, axis=0)) / 2
        ax.set_xlim(mid[0]-r, mid[0]+r); ax.set_ylim(mid[1]-r, mid[1]+r); ax.set_zlim(mid[2]-r, mid[2]+r)

    ax.view_init(elev=30, azim=-45)
    plt.savefig(os.path.join(OUTPUT_DIR, f"COMPARE_CLASS_{class_id:02d}_CORRECTED.png"), dpi=100)
    plt.close()

# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    table_c1_corr, table_c2_ref, R_corr, t_corr = calculate_tables()
    plot_only_tables(table_c1_corr, table_c2_ref)
    
    traj_c1 = load_trajectories(DIR_TRAJ_CAM1, "cam1", TRAJ_KIND)
    traj_c2 = load_trajectories(DIR_TRAJ_CAM2, "cam2", TRAJ_KIND)
    
    print("[ALIGN] Aplicando corrección a Cam1...")
    aligned_traj_c1 = defaultdict(list)
    for class_id, tracks in traj_c1.items():
        for track in tracks:
            pts_corr = align_trajectory(track['points'], R_corr, t_corr)
            aligned_traj_c1[class_id].append({'tid': track['tid'], 'points': pts_corr})
            
    all_ids = sorted(list(set(aligned_traj_c1.keys()) | set(traj_c2.keys())))
    print(f"[PLOT] Generando {len(all_ids)} gráficas...")
    for cid in all_ids:
        plot_combined(cid, aligned_traj_c1[cid], traj_c2[cid], table_c1_corr, table_c2_ref)
        
    print("[FIN] Completado.")