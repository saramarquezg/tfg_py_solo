import os
import sys
import cv2
import csv
import json
import math
import yaml
import types
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from collections import defaultdict
from typing import Union

# =============================================================================
#  CONFIGURACIÓN (AJUSTA ESTAS RUTAS)
# =============================================================================

# Ruta al JSON de detecciones (OD)
JSON_PATH = r"C:/TFGRepos/tfg_kalmanFilter/DATA/EYEFUL/EYEFULDB-labeling/pred_JSON/C013_AMC-20230414/TAB-101748/cam1_KZ1/20230414-101748-C013_AMC-TAB-0000-cam1_KZ1-OD.json"

# Ruta a la carpeta de profundidad (Depth) de la cámara 1
DEPTH_DIR = r"C:\TFGRepos\tfg_kalmanFilter\DATA\EYEFUL\EYEFULDB-DIST-INSERT\C013_AMC-20230414\TAB-101748\cam1_KZ1\depth"

# Ruta al fichero de calibración YAML
YAML_PATH = r"C:\TFGRepos\GEINTRA_cameras_tools\geintra_cameras_tools\calibration_files\calibration_URJC_apartment.yaml"

# Parámetros de la cámara en el YAML
CAM_ROOM = "Kitchen"
CAM_NAME = "cam1"  # o "cam1_KZ1" según tu yaml

# Polígono de la mesa en coordenadas de imagen (UV)
TABLE_POLY_UV = np.array([
    [1055, 386],    # V0
    [1251, 435],    # V1
    [992, 674],     # V2
    [773, 576]      # V3
], dtype=np.float32)

# Configuración de análisis de densidad
DENSITY_RADIUS_PX = 25.0
DENSITY_MIN_POINTS = 5
DENSITY_MIN_FRAME = 0   # Analizar desde el principio

# Nombres de clases para la leyenda
CLASS_NAMES = {
    3: "Cutterly",
    5: "Glass",
    12: "Napkin",
    14: "Tablecloth",
    26: "Soup Plate",
    27: "Dinner Plate"
}

# =============================================================================
#  STUBS Y CLASES DE CALIBRACIÓN (Copiadas para que sea standalone)
# =============================================================================

if 'stereolabs_tools' not in sys.modules:
    st = types.ModuleType('stereolabs_tools')
    class HumanJointsData: pass
    st.HumanJointsData = HumanJointsData
    sys.modules['stereolabs_tools'] = st

class CalibrationProcessing:
    def __int__(self): pass
    def read_yaml(self, yaml_file: str, room: str=None, camera: str=None, intrinsics: bool=True, extrinsics: bool=True) -> list[list]:
        assert os.path.exists(yaml_file), f"The file '{yaml_file}' should exist."
        with open(yaml_file, 'r') as file:
            data = yaml.load(file, Loader=yaml.FullLoader)
        output = []
        if intrinsics:
            if room is None or camera is None:
                if room is None and camera is None:
                    self.dict_data = data.get('intrinsic', {})
                else:
                    key = room if room is not None else camera
                    self.dict_data = data[key].get('intrinsic', {})
            else:
                self.dict_data = data[room][camera].get('intrinsic', {})
            output.extend([self.read_calibration_values()])
        if extrinsics:
            if room is None or camera is None:
                if room is None and camera is None:
                    R = data['rotation']; t = data['translation']
                else:
                    key = room if room is not None else camera
                    R = data[key]['rotation']; t = data[room]['translation']
            else:
                R = data[room][camera]['rotation']; t = data[room][camera]['translation']
            output.extend([R, t])
        return output

    def read_calibration_values(self, color: str='color') -> list:
        try:
            self.intrinsic_data = self.dict_data.get(color, {})
            return self.get_intrinsics_values()
        except KeyError:
            self.intrinsic_data = self.dict_data.get('left_cam', {})
            return self.get_intrinsics_values()

    def get_intrinsics_values(self) -> Union[list, None]:
        if len(self.intrinsic_data) == 0:
            # Fallback
            return [self.dict_data.get('fx'), self.dict_data.get('fy'), self.dict_data.get('cx'), self.dict_data.get('cy')]
        else:
            fx = self.intrinsic_data['fx']; fy = self.intrinsic_data['fy']
            cx = self.intrinsic_data['cx']; cy = self.intrinsic_data['cy']
            return [fx, fy, cx, cy]

class UVToXYZ:
    def __init__(self, yaml_file: str, room: str=None, camera: str=None):
        self.yaml_file = yaml_file; self.room = room; self.camera = camera
    def load_calibration(self) -> None:
        load_calibration = CalibrationProcessing()
        intrinsics = load_calibration.read_yaml(self.yaml_file, self.room, self.camera, intrinsics=True, extrinsics=False)
        self.fx, self.fy = intrinsics[0][0], intrinsics[0][1]
        self.cx, self.cy = intrinsics[0][2], intrinsics[0][3]
    def uv_to_xyz(self, pixels: list[tuple[float, float]], depth_map: np.ndarray) -> np.ndarray:
        # Se asume depth_map ya cargado como ndarray
        if not hasattr(self, 'fx'): self.load_calibration()
        pixels = np.array(pixels)
        valid_mask = ~np.isnan(pixels).any(axis=1)
        valid_pixels = np.full((pixels.shape[0], 2), np.nan)
        valid_pixels[valid_mask] = pixels[valid_mask].astype(int)
        
        h, w = depth_map.shape
        in_bounds_mask = (valid_mask == True) & (valid_pixels[:, 1] < h) & (valid_pixels[:, 0] < w)
        valid_pixels = valid_pixels[in_bounds_mask]
        converted_pixels = np.full((pixels.shape[0], 3), np.nan)
        
        if valid_pixels.size > 0:
            u, v = valid_pixels[:, 0].astype(int), valid_pixels[:, 1].astype(int)
            z = depth_map[v, u]
            x = (u - self.cx) * z / self.fx
            y = (v - self.cy) * z / self.fy
            converted_pixels[valid_mask & in_bounds_mask] = np.stack((x, y, z), axis=-1)
        return converted_pixels

class DefCoordSystem:
    def __init__(self, yaml_file: str, room: str, camera: str):
        self.yaml_file = yaml_file; self.room = room; self.camera = camera
        self.extrinsics = self.load_calibration()
    def load_calibration(self) -> list[list]:
        load_yaml = CalibrationProcessing()
        return load_yaml.read_yaml(self.yaml_file, self.room, self.camera, False, True)
    def convert_points_to_WCS(self, joints_3Ddata: np.ndarray, measurement_units: str = 'mm') -> np.ndarray:
        if len(np.array(joints_3Ddata)) == 0: return np.array([])
        units = 1000 if measurement_units == 'mm' else 1
        points = np.array(joints_3Ddata) / units
        rot, trans = self.extrinsics[0], self.extrinsics[1]
        R = np.vstack((rot, [0, 0, 0]))
        np_trans = np.array(trans); np_trans.resize(3, 1)
        T = np.append(np_trans, [[1]], axis=0)
        H = np.hstack((R, T))
        pointCCS1 = np.hstack((points, np.ones((points.shape[0], 1))))
        pointinWCS = pointCCS1 @ H.T
        return pointinWCS[:, :-1] * units

class UVToWCS:
    def __init__(self, yaml_file: str, room: str=None, camera: str=None, measurement_units: str='mm'):
        self.measurement_units = measurement_units
        self.yaml_file = yaml_file; self.room = room; self.camera = camera
        self.image_to_world = UVToXYZ(self.yaml_file, self.room, self.camera)
        self.change_cam_coordinates = DefCoordSystem(self.yaml_file, self.room, self.camera)
    def uv_to_wcs(self, pixels: list[tuple[float, float]], depth_map: np.ndarray) -> np.ndarray:
        converted_pixels = self.image_to_world.uv_to_xyz(pixels, depth_map)
        return self.change_cam_coordinates.convert_points_to_WCS(converted_pixels, self.measurement_units)

# =============================================================================
#  UTILIDADES Y LÓGICA DE DENSIDAD
# =============================================================================

def get_depth_map(frame_idx):
    """Carga el depth map dado un índice de frame."""
    path = os.path.join(DEPTH_DIR, f"{int(frame_idx):06d}.png")
    if not os.path.exists(path):
        # Intentar jpg
        path = path.replace(".png", ".jpg")
    
    if os.path.exists(path):
        return cv2.imread(path, cv2.IMREAD_UNCHANGED)
    return None

def uv_to_wcs_single(uv2wcs_engine, frame_idx, u, v):
    """Wrapper para convertir un solo punto."""
    dm = get_depth_map(frame_idx)
    if dm is None: return None
    try:
        wcs = uv2wcs_engine.uv_to_wcs([(float(u), float(v))], dm)
        if wcs is not None and len(wcs) > 0 and not np.isnan(wcs).any():
            return wcs[0]
    except Exception as e:
        pass
    return None

def collect_centroids(frames):
    """Recolecta todos los centroides válidos."""
    by_class = defaultdict(list)
    for i, frame in enumerate(frames):
        if i < DENSITY_MIN_FRAME: continue
        od = frame.get("od", [])
        for obj in od:
            cid = obj.get("objectClass")
            bbox = obj.get("bbox")
            if cid is not None and bbox is not None and len(bbox)==4:
                cx = (bbox[0] + bbox[2]) / 2.0
                cy = (bbox[1] + bbox[3]) / 2.0
                
                # Filtrar solo dentro de la mesa (UV)
                if cv2.pointPolygonTest(TABLE_POLY_UV, (cx, cy), False) >= 0:
                    by_class[cid].append((i, cx, cy))
    return by_class

def detect_density_zones(by_class, radius=25.0, min_pts=5):
    """Algoritmo voraz de clustering."""
    zones = defaultdict(list)
    
    for cid, points in by_class.items():
        if cid in [0, 14]: continue # Omitir persona y mantel para el test
        
        pts_data = []
        for p in points:
            pts_data.append({'f': p[0], 'x': p[1], 'y': p[2], 'used': False})
            
        pts_np = np.array([[p['x'], p['y']] for p in pts_data])
        if len(pts_np) < min_pts: continue
        
        while True:
            # Buscar índices no usados
            unused_indices = [i for i, p in enumerate(pts_data) if not p['used']]
            if len(unused_indices) < min_pts: break
            
            best_cluster = None
            max_neighbors = -1
            
            # Buscar punto con más vecinos
            current_pts = pts_np[unused_indices]
            
            for idx in unused_indices:
                center = pts_np[idx]
                dists = np.linalg.norm(current_pts - center, axis=1)
                neighbors = np.where(dists <= radius)[0]
                
                if len(neighbors) > max_neighbors:
                    max_neighbors = len(neighbors)
                    # Recuperar índices originales
                    original_indices = [unused_indices[n] for n in neighbors]
                    best_cluster = original_indices
            
            if best_cluster is None or len(best_cluster) < min_pts:
                break
                
            # Calcular centroide del cluster
            cluster_points = pts_np[best_cluster]
            mean_center = np.mean(cluster_points, axis=0)
            
            # Guardar zona
            # Usamos el frame mediano del cluster para buscar profundidad luego
            frames_in_cluster = sorted([pts_data[i]['f'] for i in best_cluster])
            ref_frame = frames_in_cluster[len(frames_in_cluster)//2]
            
            zones[cid].append({
                'center': mean_center, # (u,v)
                'count': len(best_cluster),
                'ref_frame': ref_frame
            })
            
            # Marcar usados
            for i in best_cluster:
                pts_data[i]['used'] = True
                
    return zones

def rectify_polygon_geometry(raw_wcs):
    """Rectifica geométricamente los vértices 3D para asegurar un plano."""
    raw_wcs = np.array(raw_wcs, dtype=np.float32)
    if len(raw_wcs) < 4: return raw_wcs
    p0, p1, p2, p3 = raw_wcs
    
    # Promediar altura (suponiendo eje Y vertical original, que luego será Z)
    target_y = (p2[1] + p3[1]) / 2.0
    
    # Plano XZ
    p2_xz = np.array([p2[0], p2[2]])
    p3_xz = np.array([p3[0], p3[2]])
    
    vec_base = p2_xz - p3_xz
    width = np.linalg.norm(vec_base)
    if width == 0: return raw_wcs 
    unit_base = vec_base / width
    unit_depth = np.array([-unit_base[1], unit_base[0]]) # Rot 90
    
    # Chequeo dirección
    p0_xz = np.array([p0[0], p0[2]])
    if np.dot(p0_xz - p3_xz, unit_depth) < 0: unit_depth = -unit_depth
    
    # Longitud estimada
    dist = np.dot(p0_xz - p3_xz, unit_depth)
    max_depth = max(dist, 100.0)
    
    # Reconstrucción
    new_v3 = np.array([p3_xz[0], target_y, p3_xz[1]])
    
    v2_calc = p3_xz + unit_base * width
    new_v2 = np.array([v2_calc[0], target_y, v2_calc[1]])
    
    v0_calc = p3_xz + unit_depth * max_depth
    new_v0 = np.array([v0_calc[0], target_y, v0_calc[1]])
    
    v1_calc = v2_calc + unit_depth * max_depth
    new_v1 = np.array([v1_calc[0], target_y, v1_calc[1]])
    
    return np.array([new_v0, new_v1, new_v2, new_v3], dtype=np.float32)

# =============================================================================
#  MAIN
# =============================================================================

def main():
    print(">>> Iniciando Diagnóstico de Densidad WCS...")
    
    # 1. Init Calibración
    try:
        uv2wcs = UVToWCS(YAML_PATH, CAM_ROOM, CAM_NAME)
        print("[OK] Calibración cargada.")
    except Exception as e:
        print(f"[ERROR] Fallo al cargar calibración: {e}")
        return

    # 2. Cargar JSON
    if not os.path.exists(JSON_PATH):
        print(f"[ERROR] JSON no encontrado: {JSON_PATH}")
        return
        
    with open(JSON_PATH, 'r') as f:
        data = json.load(f)
    frames = data.get("frames", [])
    print(f"[OK] JSON cargado ({len(frames)} frames).")

    # 3. Analizar Densidad en UV
    print(">>> Analizando clusters en 2D (UV)...")
    by_class = collect_centroids(frames)
    density_zones = detect_density_zones(by_class, DENSITY_RADIUS_PX, DENSITY_MIN_POINTS)
    
    total_zones = sum(len(v) for v in density_zones.values())
    print(f"[INFO] Detectadas {total_zones} zonas de densidad dentro de la mesa.")

    # 4. Proyección a WCS y Gráfico
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')
    
    # --- A) PROYECTAR Y PINTAR TABLERO ---
    # Usamos el primer frame con depth disponible como referencia para la mesa
    ref_frame_idx = 500
    raw_table_wcs = []
    
    print(">>> Proyectando tablero a WCS...")
    for uv in TABLE_POLY_UV:
        wcs = uv_to_wcs_single(uv2wcs, ref_frame_idx, uv[0], uv[1])
        if wcs is not None:
            raw_table_wcs.append(wcs)
        else:
            # Fallback simple si no hay depth en las esquinas
            raw_table_wcs.append([0,0,0]) 
            
    # Rectificar geometría
    rect_table = rectify_polygon_geometry(raw_table_wcs)
    
    # ** APLICAR ROTACIÓN 180º EJE X: (x, -y, -z) **
    rot_table = []
    for p in rect_table:
        rx = p[0]
        ry = -p[1]
        rz = -p[2]
        rot_table.append([rx, ry, rz])
    rot_table = np.array(rot_table)
    
    # Pintar Mesa
    if len(rot_table) == 4:
        # Loop para cerrar el dibujo
        t_loop = np.vstack([rot_table, rot_table[0]])
        
        # Superficie semitransparente
        verts = [rot_table]
        ax.add_collection3d(Poly3DCollection(verts, alpha=0.1, facecolor="cyan", edgecolor="gray"))
        
        # Bordes
        ax.plot(t_loop[:,0], t_loop[:,1], t_loop[:,2], c='orange', linewidth=2, label='Mesa')
        
        # Vértices
        for i, p in enumerate(rot_table):
            ax.text(p[0], p[1], p[2], f"V{i}", color='black')
    
    # --- B) PROYECTAR Y PINTAR ZONAS DENSIDAD ---
    print(">>> Proyectando zonas de densidad...")
    colors = {3:'blue', 5:'cyan', 12:'green', 26:'magenta', 27:'purple', 14:'yellow'}
    
    all_x, all_y, all_z = [], [], []
    
    # Añadir puntos de mesa para escalar bien el gráfico
    all_x.extend(rot_table[:,0]); all_y.extend(rot_table[:,1]); all_z.extend(rot_table[:,2])
    
    for cid, zones in density_zones.items():
        c_name = CLASS_NAMES.get(cid, str(cid))
        col = colors.get(cid, 'red')
        
        for z in zones:
            u, v = z['center']
            rf = z['ref_frame']
            
            wcs = uv_to_wcs_single(uv2wcs, rf, u, v)
            if wcs is not None:
                # ** ROTACIÓN 180º X **
                rx = wcs[0]
                ry = -wcs[1]
                rz = -wcs[2]
                
                ax.scatter(rx, ry, rz, c=col, s=80, edgecolors='white', alpha=0.9)
                ax.text(rx, ry, rz, f"{c_name}", fontsize=8)
                
                all_x.append(rx); all_y.append(ry); all_z.append(rz)
                print(f"   -> {c_name} @ ({rx:.0f}, {ry:.0f}, {rz:.0f})")

    # Ajustes finales gráfico
    ax.set_title("Diagnóstico WCS (Rotación 180º en X): (x, -y, -z)")
    ax.set_xlabel("X (Lateral)")
    ax.set_ylabel("Y (Altura invertida)")
    ax.set_zlabel("Z (Profundidad invertida)")
    
    # Escalar ejes igualados
    max_range = np.array([np.ptp(all_x), np.ptp(all_y), np.ptp(all_z)]).max() / 2.0
    mid_x = (np.max(all_x)+np.min(all_x)) * 0.5
    mid_y = (np.max(all_y)+np.min(all_y)) * 0.5
    mid_z = (np.max(all_z)+np.min(all_z)) * 0.5
    
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    # Vista inicial
    ax.view_init(elev=20, azim=-60)
    plt.legend()
    plt.show()

if __name__ == "__main__":
    main()