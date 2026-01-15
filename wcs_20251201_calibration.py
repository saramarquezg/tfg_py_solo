import os
import glob
import csv
import numpy as np
import cv2
import yaml
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from collections import defaultdict
from typing import Union

# =============================================================================
# 1. CONFIGURACIÓN (Rutas y Parámetros)
# =============================================================================

# Rutas de los CSVs de trayectorias
DIR_TRAJ_CAM1 = r"C:\TFGRepos\tfg_kalmanFilter\trajectories_cam1_TAB_p_20251130\WCS_trajectories_cam1"
DIR_TRAJ_CAM2 = r"C:\TFGRepos\tfg_kalmanFilter\trajectories_cam2_TAB_p_20251130\WCS_trajectories_cam2"

# Ruta de salida para las gráficas
OUTPUT_DIR = r"C:\TFGRepos\tfg_kalmanFilter\wcs_20251201_analyse_cam1_cam2\WCS_trajectories_cam1_cam2"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- CALIBRACIÓN Y DEPTH ---
# Archivo YAML de calibración (común)
YAML_FILE = r"C:\TFGRepos\GEINTRA_cameras_tools\geintra_cameras_tools\calibration_files\calibration_URJC_apartment.yaml"

# Directorios de Mapas de Profundidad (necesarios para calcular la mesa)
DEPTH_DIR_CAM1 = r"C:\TFGRepos\tfg_kalmanFilter\DATA\EYEFUL\EYEFULDB-DIST-INSERT\C013_AMC-20230414\TAB-101748\cam1_KZ1\depth"
DEPTH_DIR_CAM2 = r"C:\TFGRepos\tfg_kalmanFilter\DATA\EYEFUL\EYEFULDB-DIST-SPLIT\C013_AMC-20230414\TAB-101748\cam2_KR1\depth"

# Frame de referencia para calcular la mesa (Anclaje)
REF_FRAME_IDX = 3000

# --- GEOMETRÍA DE LA MESA (Píxeles) ---
# Polígono definido en tracker_cam2 (y usado en cam1 para la forma)
TABLE_POLY_PIXELS_CAM2 = np.array([
    [705.0, 445.0], [454.0, 460.0], [510.0, 290.0], [667.0, 290.0]
], dtype=np.float32)

# Vértice V3 en CAM1 (Píxel de anclaje)
V3_PIXEL_CAM1 = (773, 576)

# Rotación visual
VISUAL_ROTATION_X = -90
TRAJ_KIND = "correction" 

# =============================================================================
# 2. CLASES DE CALIBRACIÓN (Corregidas y Robustas)
# =============================================================================

class CalibrationProcessing:
    def read_yaml(self, yaml_file, room=None, camera=None, intrinsics=True, extrinsics=True):
        if not os.path.exists(yaml_file):
            print(f"[ERROR] No existe YAML: {yaml_file}")
            return []
        
        with open(yaml_file, 'r') as file:
            data = yaml.load(file, Loader=yaml.FullLoader)
        
        output = []
        
        # --- Navegar al nodo de la cámara ---
        if room and camera:
            try:
                cam_node = data[room][camera]
            except KeyError:
                print(f"[ERROR CALIB] No se encontró la ruta {room} -> {camera} en el YAML.")
                return [[0,0,0,0]] if intrinsics else []
        else:
            cam_node = data

        if intrinsics:
            # Buscar diccionario de intrínsecos
            intr_dict = cam_node.get('intrinsic', {})
            
            # Intentar bajar un nivel si es necesario (estructura tipo StereoLabs o RealSense)
            if 'left_cam' in intr_dict:
                intr_dict = intr_dict['left_cam']
            elif 'color' in intr_dict:
                intr_dict = intr_dict['color']
            elif 'rgb' in intr_dict:
                intr_dict = intr_dict['rgb']

            fx = intr_dict.get('fx')
            fy = intr_dict.get('fy')
            cx = intr_dict.get('cx')
            cy = intr_dict.get('cy')

            if None in [fx, fy, cx, cy]:
                print(f"[ERROR CALIB] {camera}: Intrínsecos incompletos o None. Leído: {intr_dict}")
                # Valores dummy para evitar crash inmediato (darán resultados 0,0,0 pero no rompen ejecución)
                vals = [1000.0, 1000.0, 500.0, 500.0] 
            else:
                vals = [float(fx), float(fy), float(cx), float(cy)]
            
            output.append(vals)

        if extrinsics:
            try:
                # A veces rot/trans están directos, a veces dentro de 'extrinsics'
                if 'rotation' in cam_node:
                    R = cam_node['rotation']
                    t = cam_node['translation']
                else:
                    # Fallback por si la estructura es diferente
                    print(f"[WARN] Buscando extrínsecos para {camera} en nodo raíz...")
                    R = cam_node.get('rotation', np.eye(3).tolist())
                    t = cam_node.get('translation', [0,0,0])
                
                output.extend([R, t])
            except Exception as e:
                print(f"[ERROR CALIB] Fallo leyendo extrínsecos {camera}: {e}")
                output.extend([np.eye(3).tolist(), [0,0,0]])

        return output

class UVToXYZ:
    def __init__(self, yaml_file, room, camera):
        self.calib = CalibrationProcessing()
        self.yaml, self.room, self.cam = yaml_file, room, camera
        self.fx, self.fy, self.cx, self.cy = 0,0,0,0
        
    def load(self):
        # Carga forzosa
        res = self.calib.read_yaml(self.yaml, self.room, self.cam, True, False)
        if res and len(res) > 0:
            self.fx, self.fy, self.cx, self.cy = res[0]
        else:
            print(f"[ERROR] No se pudieron cargar intrínsecos para {self.cam}")

    def uv_to_xyz(self, pixels, depth_map):
        if self.fx == 0: self.load()
        
        # Validación extra anti-crash
        if self.fx is None or self.fx == 0:
            print(f"[CRITICAL] {self.cam} no tiene calibración válida (fx=0/None). Retornando 0.")
            return np.zeros((len(pixels), 3))

        pixels = np.array(pixels)
        pts = []
        h, w = depth_map.shape
        
        for u, v in pixels:
            ui, vi = int(u), int(v)
            if 0 <= vi < h and 0 <= ui < w:
                z = depth_map[vi, ui]
                # Evitar división por cero si z es inválido o nulo
                if z > 0:
                    x = (ui - self.cx) * z / self.fx
                    y = (vi - self.cy) * z / self.fy
                    pts.append([x, y, z])
                else:
                    pts.append([0.0, 0.0, 0.0]) 
            else:
                pts.append([0.0, 0.0, 0.0])
        return np.array(pts)




class UVToXYZ:
    def __init__(self, yaml_file, room, camera):
        self.calib = CalibrationProcessing()
        self.yaml, self.room, self.cam = yaml_file, room, camera
        self.fx, self.fy, self.cx, self.cy = 0,0,0,0
    def load(self):
        intr = self.calib.read_yaml(self.yaml, self.room, self.cam, True, False)[0]
        self.fx, self.fy, self.cx, self.cy = intr
    def uv_to_xyz(self, pixels, depth_map):
        if self.fx == 0: self.load()
        pixels = np.array(pixels)
        pts = []
        h, w = depth_map.shape
        for u, v in pixels:
            ui, vi = int(u), int(v)
            if 0 <= vi < h and 0 <= ui < w:
                z = depth_map[vi, ui]
                if z > 0:
                    x = (ui - self.cx) * z / self.fx
                    y = (vi - self.cy) * z / self.fy
                    pts.append([x, y, z])
                else:
                    pts.append([0,0,0]) # Invalid depth
            else:
                pts.append([0,0,0])
        return np.array(pts)

class DefCoordSystem:
    def __init__(self, yaml_file, room, camera):
        self.calib = CalibrationProcessing()
        self.extr = self.calib.read_yaml(yaml_file, room, camera, False, True)
    def convert(self, points):
        if len(points) == 0: return np.array([])
        pts_m = points / 1000.0 # a metros
        R, t = self.extr[0], self.extr[1]
        Rm = np.vstack((R, [0,0,0]))
        tm = np.array(t).reshape(3,1)
        T = np.append(tm, [[1]], axis=0)
        H = np.hstack((Rm, T))
        
        pts_hom = np.hstack((pts_m, np.ones((pts_m.shape[0], 1))))
        pts_wcs = pts_hom @ H.T
        return pts_wcs[:, :-1] * 1000.0 # volver a mm

class UVToWCS:
    def __init__(self, yaml_file, room, camera):
        self.uv2xyz = UVToXYZ(yaml_file, room, camera)
        self.coord = DefCoordSystem(yaml_file, room, camera)
    def get_wcs(self, pixels, depth_map_path):
        if not os.path.exists(depth_map_path):
            return None
        dm = cv2.imread(depth_map_path, cv2.IMREAD_UNCHANGED)
        if dm is None: return None
        
        xyz = self.uv2xyz.uv_to_xyz(pixels, dm)
        wcs = self.coord.convert(xyz)
        return wcs

# =============================================================================
# 3. LÓGICA DE CÁLCULO DE MESA (Copiada de tus trackers)
# =============================================================================

def rectify_polygon_geometry(raw_wcs):
    """Asegura que la mesa sea rectangular y plana (Lógica de tracker_cam1)."""
    raw_wcs = np.array(raw_wcs, dtype=np.float32)
    if len(raw_wcs) < 4: return raw_wcs
    p0, p1, p2, p3 = raw_wcs
    
    # 1. Aplanar Y (Promedio de V2 y V3 que son fiables en Cam2)
    target_y = (p2[1] + p3[1]) / 2.0
    
    p2_xz = np.array([p2[0], p2[2]])
    p3_xz = np.array([p3[0], p3[2]])
    p0_xz = np.array([p0[0], p0[2]])
    p1_xz = np.array([p1[0], p1[2]])

    # 2. Vector base (Ancho mesa V3->V2)
    vec_base = p2_xz - p3_xz
    width = np.linalg.norm(vec_base)
    if width == 0: return raw_wcs
    unit_base = vec_base / width
    
    # 3. Vector perpendicular
    unit_depth = np.array([-unit_base[1], unit_base[0]])
    if np.dot(p0_xz - p3_xz, unit_depth) < 0: unit_depth = -unit_depth

    # 4. Profundidad
    dist_0 = np.dot(p0_xz - p3_xz, unit_depth)
    dist_1 = np.dot(p1_xz - p2_xz, unit_depth)
    max_depth = max(dist_0, dist_1, 100.0)

    # 5. Reconstruir
    new_v3 = np.array([p3_xz[0], target_y, p3_xz[1]])
    v2_calc = p3_xz + unit_base * width
    new_v2 = np.array([v2_calc[0], target_y, v2_calc[1]])
    v0_calc = p3_xz + unit_depth * max_depth
    new_v0 = np.array([v0_calc[0], target_y, v0_calc[1]])
    v1_calc = v2_calc + unit_depth * max_depth
    new_v1 = np.array([v1_calc[0], target_y, v1_calc[1]])
    
    return np.array([new_v0, new_v1, new_v2, new_v3], dtype=np.float32)

def calculate_tables():
    """
    Calcula las mesas WCS para Cam1 y Cam2 usando el frame de referencia.
    """
    print(f"[INIT] Calculando mesas usando Frame {REF_FRAME_IDX}...")
    
    # Paths imágenes profundidad
    dpath1 = os.path.join(DEPTH_DIR_CAM1, f"{REF_FRAME_IDX:06d}.png")
    dpath2 = os.path.join(DEPTH_DIR_CAM2, f"{REF_FRAME_IDX:06d}.png")
    
    if not os.path.exists(dpath1) or not os.path.exists(dpath2):
        print("[ERROR] No se encuentran mapas de profundidad. Revisa rutas.")
        return None, None

    # Inicializar conversores
    conv_cam1 = UVToWCS(YAML_FILE, "Kitchen", "cam1")
    conv_cam2 = UVToWCS(YAML_FILE, "Kitchen", "cam2")

    # --- 1. Calcular Mesa CAM2 (Nativa) ---
    # Lógica tracker_cam2: toma pixels, saca WCS raw.
    raw_cam2 = conv_cam2.get_wcs(TABLE_POLY_PIXELS_CAM2, dpath2)
    # Nota: tracker_cam2 no llama explícitamente a rectify en su init, 
    # pero para comparación justa con la híbrida (que sí rectifica la geometría base),
    # devolvemos la raw (como hace su script) y también podríamos rectificarla para ver.
    # Usemos RAW para Cam2 tal cual sale de su script.
    table_cam2 = raw_cam2 

    # Para el cálculo de Cam1, necesitamos la geometría rectificada de Cam2
    rectified_cam2 = rectify_polygon_geometry(raw_cam2)
    v3_from_cam2 = rectified_cam2[3]

    # --- 2. Calcular Mesa CAM1 (Híbrida) ---
    # Lógica tracker_cam1: Toma V3 de Cam1 y mueve la mesa de Cam2 allí.
    
    # Obtener V3 real en Cam1
    v3_cam1_wcs = conv_cam1.get_wcs([V3_PIXEL_CAM1], dpath1)
    if v3_cam1_wcs is None or np.all(v3_cam1_wcs == 0):
        print("[WARN] Fallo al obtener V3 en Cam1 (Depth inválido/cero).")
        anchor_v3 = v3_from_cam2 # Fallback peligroso
    else:
        anchor_v3 = v3_cam1_wcs[0]

    # Traslación
    translation = anchor_v3 - v3_from_cam2
    table_cam1 = rectified_cam2 + translation

    print("[OK] Mesas calculadas.")
    return table_cam1, table_cam2

# =============================================================================
# 4. FUNCIONES DE VISUALIZACIÓN
# =============================================================================

def rotate_points_around_x(points, angle_deg):
    if points is None or len(points) == 0: return points
    theta = np.radians(angle_deg)
    c, s = np.cos(theta), np.sin(theta)
    Rx = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    return np.dot(points, Rx.T)

def load_trajectories(directory, cam_suffix, kind_filter):
    data_by_class = defaultdict(list)
    pattern = os.path.join(directory, f"*_{kind_filter}_WCS_{cam_suffix}.csv")
    files = glob.glob(pattern)
    print(f"[{cam_suffix}] Cargando {len(files)} trayectorias de {directory}")
    
    for fpath in files:
        try:
            fname = os.path.basename(fpath)
            parts = fname.split('_')
            if parts[0] == "ID" and parts[1].isdigit():
                class_id = int(parts[1])
                tid = "_".join(parts[:3])
                
                pts = []
                with open(fpath, 'r', encoding='utf-8') as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        pts.append([float(row['Xw']), float(row['Yw']), float(row['Zw'])])
                
                if pts:
                    data_by_class[class_id].append({'tid': tid, 'points': np.array(pts)})
        except Exception: pass
    return data_by_class

def plot_combined(class_id, data_c1, data_c2, table_c1, table_c2):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    all_vals = []

    # Helper para pintar
    def plot_set(data, table, color, label_suf):
        # Trayectorias
        for item in data:
            p = rotate_points_around_x(item['points'], VISUAL_ROTATION_X)
            ax.plot(p[:,0], p[:,1], p[:,2], c=color, alpha=0.5, lw=1)
            all_vals.extend(p)
        # Mesa
        if table is not None:
            t = rotate_points_around_x(table, VISUAL_ROTATION_X)
            verts = [t]
            face = 'cyan' if color == 'blue' else 'orange'
            ax.add_collection3d(Poly3DCollection(verts, alpha=0.2, facecolor=face, edgecolor=color))
            # Dibujar contorno mesa
            t_loop = np.vstack([t, t[0]])
            ax.plot(t_loop[:,0], t_loop[:,1], t_loop[:,2], c=color, ls='--')
            # Etiqueta V3 para ver coincidencia
            ax.text(t[3,0], t[3,1], t[3,2], f"V3_{label_suf}", color=color)
            all_vals.extend(t)

    plot_set(data_c1, table_c1, 'blue', 'Cam1')
    plot_set(data_c2, table_c2, 'red', 'Cam2')

    # Ajustes
    ax.set_title(f"Class {class_id} - Cam1(Blue) vs Cam2(Red)")
    ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
    
    if all_vals:
        all_vals = np.array(all_vals)
        # Centrar vista
        mid = (np.max(all_vals, axis=0) + np.min(all_vals, axis=0)) / 2
        r = np.max(np.ptp(all_vals, axis=0)) / 2
        ax.set_xlim(mid[0]-r, mid[0]+r)
        ax.set_ylim(mid[1]-r, mid[1]+r)
        ax.set_zlim(mid[2]-r, mid[2]+r)

    ax.view_init(elev=30, azim=-45)
    
    out = os.path.join(OUTPUT_DIR, f"COMPARE_CLASS_{class_id:02d}.png")
    plt.savefig(out, dpi=100)
    plt.close()
    print(f" -> Guardado: {out}")

# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    # 1. Calcular Mesas 3D
    table1, table2 = calculate_tables()
    
    if table1 is not None and table2 is not None:
        # Check rápido de distancia entre centros
        c1 = np.mean(table1, axis=0)
        c2 = np.mean(table2, axis=0)
        dist = np.linalg.norm(c1 - c2)
        print(f"\n[CHECK] Distancia entre centros de mesa Cam1 y Cam2: {dist:.2f} mm")
        if dist > 50:
            print("[WARN] ¡Desviación significativa entre mesas! (>5cm)")
    
    # 2. Cargar Trayectorias
    traj_c1 = load_trajectories(DIR_TRAJ_CAM1, "cam1", TRAJ_KIND)
    traj_c2 = load_trajectories(DIR_TRAJ_CAM2, "cam2", TRAJ_KIND)
    
    # 3. Pintar
    all_ids = sorted(list(set(traj_c1.keys()) | set(traj_c2.keys())))
    print(f"\nGenerando {len(all_ids)} gráficas...")
    
    for cid in all_ids:
        plot_combined(cid, traj_c1[cid], traj_c2[cid], table1, table2)
        
    print("\n[FIN] Proceso completado.")