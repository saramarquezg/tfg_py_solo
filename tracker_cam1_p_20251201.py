# p_20251022_objects_export_fixed_integrated.py
# -----------------------------------------------------------------------------
# FINALIDAD:
#   - Generar trayectoria CONTINUA por objeto detectado (persona + objetos mesa)
#   - Persona (ID_00): Kalman OpenCV [x,y,vx,vy] + Mahalanobis + Hungarian
#   - Objetos {cutterly(2)=ID_03, glass(5)=ID_05, napkin(12)=ID_12, tablecloth(14)=ID_14, soup_plate(26)=ID_26,dinner_plate(27)=ID_27, spoon(28)=ID_28, knife(29)=ID_29, fork(30)=ID_30,}:
#       KF 8D por caja (x1,y1,x2,y2,vx1,vy1,vx2,vy2) estilo tracker.py
#       Coste = alpha*(1-IoU)+beta*dist_norm; gateo por distancia/IoU; Hungarian
#       Si no hay match: mantiene predicción; si no hay detección válida: misses++
#   - Exports:
#       * PERSONA: 8 ficheros exactos (pred/corr + RTS + plots)
#       * Cada CLASE de objetos: 8 ficheros (ANCHO: columnas por TrackID con
#         <tid>_cx, <tid>_cy, <tid>_x1, <tid>_y1, <tid>_x2, <tid>_y2), su RTS (cx,cy) y plots
#   - Dibujo: bbox, centroide e ID_XX_YY para TODOS los objetos
# -----------------------------------------------------------------------------
from __future__ import annotations
import os, cv2, csv, json, math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon, Circle
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from collections import defaultdict, OrderedDict
from scipy.optimize import linear_sum_assignment
import sys
import types
import yaml
import cv2
from typing import Union

# --- STUB DE STEREOLABS (Igual que en cam2) ---
if 'stereolabs_tools' not in sys.modules:
    st = types.ModuleType('stereolabs_tools')
    class HumanJointsData: pass
    st.HumanJointsData = HumanJointsData
    sys.modules['stereolabs_tools'] = st

# --- CLASES DE CALIBRACIÓN (Copiadas de cam2) ---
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
                    intrinsic_values = self.read_calibration_values()
                else:
                    key = room if room is not None else camera
                    self.dict_data = data[key].get('intrinsic', {})
                    intrinsic_values = self.read_calibration_values()
            else:
                self.dict_data = data[room][camera].get('intrinsic', {})
                intrinsic_values = self.read_calibration_values()
            output.extend([intrinsic_values])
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
            intrinsic_values = self.get_intrinsics_values()
        except KeyError:
            self.intrinsic_data = self.dict_data.get('left_cam', {})
            intrinsic_values = self.get_intrinsics_values()
        if len(self.intrinsic_data) != 0:
            fx = self.intrinsic_data['fx']; fy = self.intrinsic_data['fy']
            cx = self.intrinsic_data['cx']; cy = self.intrinsic_data['cy']
            intrinsic_values = [fx, fy, cx, cy]
        return intrinsic_values

    def get_intrinsics_values(self) -> Union[list, None]:
        if len(self.intrinsic_data) == 0:
            fx = self.intrinsic_data.get('fx', self.dict_data['fx'])
            fy = self.intrinsic_data.get('fy', self.dict_data['fy'])
            cx = self.intrinsic_data.get('cx', self.dict_data['cx'])
            cy = self.intrinsic_data.get('cy', self.dict_data['cy'])
            return [fx, fy, cx, cy]
        else:
            return None

class UVToXYZ:
    def __init__(self, yaml_file: str, room: str=None, camera: str=None):
        self.yaml_file = yaml_file; self.room = room; self.camera = camera
    def load_calibration(self) -> None:
        load_calibration = CalibrationProcessing()
        intrinsics = load_calibration.read_yaml(self.yaml_file, self.room, self.camera, intrinsics=True, extrinsics=False)
        self.fx, self.fy = intrinsics[0][0], intrinsics[0][1]
        self.cx, self.cy = intrinsics[0][2], intrinsics[0][3]
    def uv_to_xyz(self, pixels: list[tuple[float, float]], depth_map: Union[np.ndarray, str]) -> np.ndarray:
        if type(depth_map) == str:
            assert os.path.isfile(depth_map), f'The file {depth_map} does not exist'
            depth_map = cv2.imread(depth_map, cv2.IMREAD_UNCHANGED)
        self.load_calibration()
        pixels = np.array(pixels)
        valid_mask = ~np.isnan(pixels).any(axis=1)
        valid_pixels = np.full((pixels.shape[0], 2), np.nan)
        valid_pixels[valid_mask] = pixels[valid_mask].astype(int)
        in_bounds_mask = (valid_mask == True) & (valid_pixels[:, 1] < depth_map.shape[0]) & (valid_pixels[:, 0] < depth_map.shape[1])
        valid_pixels = valid_pixels[in_bounds_mask]
        converted_pixels = np.full((pixels.shape[0], 3), np.nan)
        if valid_pixels.size > 0:
            u, v = valid_pixels[:, 0].astype(int), valid_pixels[:, 1].astype(int)
            z = depth_map[v, u]
            x = (u - self.cx) * z / self.fx
            y = (v - self.cy) * z / self.fy
            converted_pixels[valid_mask & in_bounds_mask] = np.stack((x, y, z), axis=-1)
        return converted_pixels
    def xyz_to_uv(self, points: list[tuple[float, float, float]]) -> np.ndarray:
        self.load_calibration()
        points = np.array(points)
        x, y, z = points[:,0], points[:,1], points[:,2]
        u = self.cx + (x * self.fx) / z
        v = self.cy + (y * self.fy) / z
        return np.stack((u, v), axis=-1)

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
    def uv_to_wcs(self, pixels: list[tuple[float, float]], depth_map: Union[np.ndarray, str]) -> np.ndarray:
        converted_pixels = self.image_to_world.uv_to_xyz(pixels, depth_map)
        return self.change_cam_coordinates.convert_points_to_WCS(converted_pixels, self.measurement_units)

# =========================
# =========================
# PARÁMETROS / CONSTANTES
# =========================
# Ruta absoluta solicitada
OUTPUT_DIR = r"C:\TFGRepos\tfg_kalmanFilter\trajectories_cam1_TAB_p_20251201"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# === Salidas 3D WCS para cam1 ===
# Se creará automáticamente DENTRO de la carpeta anterior
WCS_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "WCS_trajectories_cam1")
os.makedirs(WCS_OUTPUT_DIR, exist_ok=True)

# RUTA A DEPTH DE CAM1 (Ajusta la ruta si es diferente, suele estar al lado de 'rgb')
CAM1_DEPTH_DIR = r"C:\TFGRepos\tfg_kalmanFilter\DATA\EYEFUL\EYEFULDB-DIST-INSERT\C013_AMC-20230414\TAB-101748\cam1_KZ1\depth"

# CONFIGURACIÓN DE CALIBRACIÓN
CAM1_YAML = r"C:\TFGRepos\GEINTRA_cameras_tools\geintra_cameras_tools\calibration_files\calibration_URJC_apartment.yaml"
CAM1_ROOM = "Kitchen"
CAM1_CAMERA = "cam1"   # <--- OJO: Revisa tu YAML. Puede ser "cam1" o "cam1_KZ1"
CAM1_MEAS_UNITS = "mm"

UV2WCS_CAM1 = None
TABLE_WCS_POLY = None
UV2WCS_FIRST_WARN = True

def uv_to_wcs_cam1(frame_index: int, cx: float, cy: float):
    """Convierte (cx, cy) a (Xw, Yw, Zw) usando depth de cam1."""
    global UV2WCS_CAM1, UV2WCS_FIRST_WARN
    if UV2WCS_CAM1 is None: return None
    
    # Asume nombre de archivo tipo 000010.png
    depth_path = os.path.join(CAM1_DEPTH_DIR, f"{int(frame_index):06d}.png")
    depth_map = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    if depth_map is None:
        if UV2WCS_FIRST_WARN:
            print(f"[WARN] Depth no encontrado: {depth_path}")
            UV2WCS_FIRST_WARN = False
        return None

    try:
        pts_wcs = UV2WCS_CAM1.uv_to_wcs([(float(cx), float(cy))], depth_map)
        if pts_wcs is None or len(pts_wcs) == 0: return None
        Xw, Yw, Zw = pts_wcs[0]
        return float(Xw), float(Yw), float(Zw)
    except Exception as e:
        return None


def rectify_polygon_geometry(raw_wcs):
    """
    Recalcula V0 y V1 basándose en la fiabilidad de V2 y V3.
    Impone: Rectángulo perfecto + Misma Y (plana).
    """
    # Asegurar que es array numpy
    raw_wcs = np.array(raw_wcs, dtype=np.float32)
    if len(raw_wcs) < 4: return raw_wcs

    p0, p1, p2, p3 = raw_wcs
    
    # 1. Aplanar Y (Usamos promedio de V2 y V3 que son los fiables)
    target_y = (p2[1] + p3[1]) / 2.0
    
    # Trabajaremos en el plano X-Z para la geometría
    p2_xz = np.array([p2[0], p2[2]])
    p3_xz = np.array([p3[0], p3[2]])
    p0_xz = np.array([p0[0], p0[2]])
    p1_xz = np.array([p1[0], p1[2]])

    # 2. Definir vector base (Ancho de la mesa: V3 -> V2)
    vec_base = p2_xz - p3_xz
    width = np.linalg.norm(vec_base)
    if width == 0: return raw_wcs 
    
    unit_base = vec_base / width
    
    # 3. Calcular vector perpendicular (Profundidad)
    # Rotamos 90 grados en 2D: (x, y) -> (-y, x)
    unit_depth = np.array([-unit_base[1], unit_base[0]])
    
    # Verificar dirección: El vector debe ir hacia donde están V0/V1
    check_vec = p0_xz - p3_xz
    if np.dot(check_vec, unit_depth) < 0:
        unit_depth = -unit_depth

    # 4. Calcular "Lado Máximo Posible" (Sobredimensionar)
    dist_0 = np.dot(p0_xz - p3_xz, unit_depth)
    dist_1 = np.dot(p1_xz - p2_xz, unit_depth)
    max_depth = max(dist_0, dist_1, 100.0) 

    # 5. Reconstruir los 4 puntos
    new_v3 = np.array([p3_xz[0], target_y, p3_xz[1]])
    
    v2_xz_calc = p3_xz + unit_base * width
    new_v2 = np.array([v2_xz_calc[0], target_y, v2_xz_calc[1]])
    
    v0_xz_calc = p3_xz + unit_depth * max_depth
    new_v0 = np.array([v0_xz_calc[0], target_y, v0_xz_calc[1]])
    
    v1_xz_calc = v2_xz_calc + unit_depth * max_depth
    new_v1 = np.array([v1_xz_calc[0], target_y, v1_xz_calc[1]])
    
    return np.array([new_v0, new_v1, new_v2, new_v3], dtype=np.float32)






def init_table_wcs_polygon(ref_frame_index: int):
    """
    Inicializa TABLE_WCS_POLY obteniendo puntos RAW y luego RECTIFICÁNDOLOS
    geométricamente para asegurar una mesa rectangular y plana.
    """
    global TABLE_WCS_POLY, UV2WCS_CAM1
    if UV2WCS_CAM1 is None: return

    # Buscar imagen
    depth_path = os.path.join(CAM1_DEPTH_DIR, f"{int(ref_frame_index):06d}.png")
    if not os.path.exists(depth_path):
        depth_path = depth_path.replace(".png", ".jpg")
    
    if not os.path.exists(depth_path):
        print(f"[WCS WARN] No se encuentra depth para init mesa: {depth_path}")
        return

    depth_map = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    if depth_map is None: return

    # 1. Obtener puntos RAW (con filtro de mediana para ceros)
    depth_patch = depth_map.copy()
    h_map, w_map = depth_patch.shape
    raw_pts = []

    for u_float, v_float in TABLE_POLY:
        u, v = int(round(u_float)), int(round(v_float))
        u = max(0, min(u, w_map - 1))
        v = max(0, min(v, h_map - 1))

        # Filtro de mediana si es 0
        if depth_patch[v, u] <= 0:
            r = 3
            y1, y2 = max(0, v-r), min(h_map, v+r+1)
            x1, x2 = max(0, u-r), min(w_map, u+r+1)
            neighborhood = depth_patch[y1:y2, x1:x2]
            valid_vals = neighborhood[neighborhood > 0]
            if len(valid_vals) > 0:
                depth_patch[v, u] = np.median(valid_vals)

        wcs = UV2WCS_CAM1.uv_to_wcs([(float(u), float(v))], depth_patch)
        if wcs is not None and len(wcs) > 0:
            raw_pts.append(wcs[0])
        else:
            # Placeholder si falla conversión (evita crash, aunque saldrá mal)
            raw_pts.append(np.array([0.0, 0.0, 0.0]))

    if len(raw_pts) < 4:
        print("[WCS ERROR] No se pudieron obtener los 4 vértices raw.")
        return

    # 2. APLICAR RECTIFICACIÓN GEOMÉTRICA (La magia del test)
    print("[WCS] Aplicando rectificación geométrica a la mesa...")
    rectified_pts = rectify_polygon_geometry(raw_pts)
    
    TABLE_WCS_POLY = rectified_pts
    print(f"[WCS] TABLE_WCS_POLY inicializado y rectificado ({len(TABLE_WCS_POLY)} vértices).")


# =====================================================================
# --- PARCHE: CÁLCULO DE MESA WCS USANDO DATOS FIABLES DE CAM2 ---
# =====================================================================
# =====================================================================
# --- PARCHE HÍBRIDO: GEOMETRÍA CAM2 + ANCLAJE EN V3 DE CAM1 ---
# =====================================================================
# =====================================================================
# --- PARCHE HÍBRIDO: GEOMETRÍA CAM2 + ANCLAJE EN V3 DE CAM1 ---
# =====================================================================
# =====================================================================
# --- PARCHE HÍBRIDO: GEOMETRÍA CAM2 + ANCLAJE EN V3 DE CAM1 ---
# =====================================================================
def init_table_wcs_HYBRID_ANCHOR(ref_frame_index: int):
    global TABLE_WCS_POLY, UV2WCS_CAM1
    print(f"\n[WCS-HYBRID] Iniciando fusión: Geometría CAM2 + Ancla V3 CAM1...")

    if UV2WCS_CAM1 is None: return

    # --- 1. ANCLAJE CAM1 (V3) ---
    depth_path_cam1 = os.path.join(CAM1_DEPTH_DIR, f"{int(ref_frame_index):06d}.png")
    if not os.path.exists(depth_path_cam1): depth_path_cam1 = depth_path_cam1.replace(".png", ".jpg")
    depth_map_cam1 = cv2.imread(depth_path_cam1, cv2.IMREAD_UNCHANGED)
    
    u3, v3 = 773, 576 # V3 de CAM1
    if depth_map_cam1 is None: return
    
    if depth_map_cam1[v3, u3] <= 0:
        patch = depth_map_cam1[v3-5:v3+6, u3-5:u3+6]
        valids = patch[patch > 0]
        if len(valids) > 0: depth_map_cam1[v3, u3] = np.median(valids)

    wcs_anchor = UV2WCS_CAM1.uv_to_wcs([(float(u3), float(v3))], depth_map_cam1)
    # CORRECCIÓN DE ERROR "AMBIGUOUS TRUTH VALUE":
    if wcs_anchor is None or len(wcs_anchor) == 0: 
        print("[WCS ERROR] Fallo ancla V3 Cam1"); return
    
    ANCHOR_V3_CAM1 = wcs_anchor[0]

    # --- 2. GEOMETRÍA CAM2 ---
    TABLE_POLY_CAM2 = np.array([[705.0, 445.0], [454.0, 460.0], [510.0, 290.0], [667.0, 290.0]], dtype=np.float32)
    
    # Rutas CAM2 (Hardcoded para el parche)
    YAML_PATH_CAM2 = r"C:\TFGRepos\GEINTRA_cameras_tools\geintra_cameras_tools\calibration_files\calibration_URJC_apartment.yaml"
    DEPTH_DIR_CAM2 = r"C:\TFGRepos\tfg_kalmanFilter\DATA\EYEFUL\EYEFULDB-DIST-SPLIT\C013_AMC-20230414\TAB-101748\cam2_KR1\depth"
    
    depth_path_cam2 = os.path.join(DEPTH_DIR_CAM2, f"{int(ref_frame_index):06d}.png")
    if not os.path.exists(depth_path_cam2): depth_path_cam2 = depth_path_cam2.replace(".png", ".jpg")
    depth_map_cam2 = cv2.imread(depth_path_cam2, cv2.IMREAD_UNCHANGED)
    
    try:
        converter_cam2 = UVToWCS(YAML_PATH_CAM2, "Kitchen", "cam2", "mm")
    except: return

    raw_pts_cam2 = []
    h2, w2 = depth_map_cam2.shape
    for u, v in TABLE_POLY_CAM2:
        u, v = int(u), int(v)
        if depth_map_cam2[v, u] <= 0:
             p = depth_map_cam2[max(0,v-3):min(h2,v+4), max(0,u-3):min(w2,u+4)]
             v_ok = p[p>0]
             if len(v_ok)>0: depth_map_cam2[v,u] = np.median(v_ok)
        
        pt = converter_cam2.uv_to_wcs([(float(u), float(v))], depth_map_cam2)
        if pt is not None and len(pt)>0: raw_pts_cam2.append(pt[0])
        else: raw_pts_cam2.append(np.array([0.,0.,0.]))

    if len(raw_pts_cam2) < 4: return

    # Rectificar
    rectified_poly_cam2 = rectify_polygon_geometry(raw_pts_cam2)
    V3_FROM_CAM2 = rectified_poly_cam2[3]

    # --- 3. FUSIÓN ---
    translation = ANCHOR_V3_CAM1 - V3_FROM_CAM2
    TABLE_WCS_POLY = rectified_poly_cam2 + translation
    print(f"[WCS-HYBRID] Mesa calculada. V3 Anclado: {TABLE_WCS_POLY[3]}")

# =====================================================================
# --- HELPER: ROTACIÓN SOLO PARA VISUALIZACIÓN ---
# =====================================================================
def rotate_points_around_x(points, angle_deg):
    """
    Rota puntos 3D alrededor del eje X para efectos visuales (tumbar el suelo).
    """
    if points is None or len(points) == 0:
        return points
    points = np.asarray(points)
    theta = np.radians(angle_deg)
    c, s = np.cos(theta), np.sin(theta)
    Rx = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    rotated_points = np.dot(points, Rx.T)
    return rotated_points


HUGE_COST = 1e9
# Mostrar el eje Y como en imagen (origen arriba). Si no lo quieres, pon False.
PLOTS_MATCH_IMAGE_Y = True

# --- AUTO-TUNE de costes (Opción B) ---
AUTO_TUNE_COST = False              # activa el cálculo automático
AUTO_TUNE_FORCE_OVERWRITE = False   # si True, pisa valores existentes en CLASS_PARAMS[3,5,12,26,27]
# Si prefieres conservar manuales cuando existan, ponlo a False.


N_FF = 2  # forward-fill de corrección para persona en misses cortos

# --- POLÍGONO TABLERO (en coords de imagen) ---
TABLE_POLY = np.array([
    [1055, 386],     #-> V0
    [1251, 435],    #-> V1
    [992, 674],    #-> V2
    [773, 576]      #-> V3
], dtype=np.float32)





# ---- ZONAS DE LA MESA (dos “lados” superiores) ----
# Referencias a vértices ya definidos en TABLE_POLY
V0, V1, V2, V3 = [TABLE_POLY[i] for i in range(4)]
P_A = np.array([923.0, 471.0], dtype=np.float32)   # punto intermedio superior-izq
P_B = np.array([1114.0, 567.0], dtype=np.float32)  # punto intermedio superior-der

TABLE_ZONE_L = np.array([V0, P_A, P_B, V3], dtype=np.float32)
TABLE_ZONE_R = np.array([P_A, V1, V2, P_B], dtype=np.float32)
TABLE_ZONES  = {"table_L": TABLE_ZONE_L, "table_R": TABLE_ZONE_R}

def which_table_zone(pt_xy):
    """Devuelve 'table_L', 'table_R' o None según el centroide esté dentro de alguna zona."""
    x, y = float(pt_xy[0]), float(pt_xy[1])
    for name, poly in TABLE_ZONES.items():
        if cv2.pointPolygonTest(poly, (x, y), False) >= 0:
            return name
    return None




# Objetos de mesa (board objects) para análisis de densidad
BOARD_CLASSES = {3, 5, 12, 26, 27}

# Parámetros para las zonas de densidad (mesa puesta)
DENSITY_MIN_FRAME = 2000        # analizar sólo desde este frame hasta el final
DENSITY_RADIUS_PX = 25.0        # radio (px) para agrupar centroides en una zona
DENSITY_RADIUS_GLASS_PX = 12.5  # radio específico para vasos (ID_05) = mitad
DENSITY_MIN_POINTS = 6          # puntos mínimos para considerar una zona
DENSITY_EXCLUDE_IDS = (0, 14)   # excluir persona y tablecloth



# --- ÁREA CONFLICTIVA (coords de imagen) ---
CONFLICT_POLY = np.array([
    [644.0 ,  33.1],
    [644.4 ,  10.1],
    [976.0 ,   9.8],
    [972.0 , 185.0],
    [801.8 , 260.0],
    [727.0 , 244.0]
], dtype=np.float32)


# --- ÁREA CONFLICTIVA 2 (cajón cocina) ---
DRAWER_CONFLICT_POLY = np.array([
    [530.0, 546.0],
    [605.0, 506.0],
    [618.0, 534.0],
    [541.0, 580.0]
], dtype=np.float32)


# --- ÁREAS CONFLICTIVAS EXTRA ---
CEILING_AREA = np.array([
    [0.0,   0.0],
    [730.0, 2.0],
    [0.0, 178.0]
], dtype=np.float32)

LAUNDARY_AREA = np.array([
    [903.0, 217.0],
    [976.0, 189.0],
    [985.0, 257.0],     #[990.0, 323.0],
    [909.0, 294]        #[922.0, 355.0] 
], dtype=np.float32)

# --- ÁREA PROHIBIDA PARA NACIMIENTO DE PLATOS (26,27) ---
NAPKIN_FORBIDDEN_POLY = np.array([
    [324.0, 293.0],
    [432.0, 242.0],
    [457.0, 328.0],
    [360.0, 387.0],
], dtype=np.float32)


CONFLICT_ZONES = [CONFLICT_POLY, DRAWER_CONFLICT_POLY, CEILING_AREA, LAUNDARY_AREA]


def _in_conflict_area(pt_xy):
    """True si el punto (x,y) cae dentro de cualquiera de las zonas conflictivas."""
    x, y = float(pt_xy[0]), float(pt_xy[1])
    polys = [CONFLICT_POLY, DRAWER_CONFLICT_POLY, CEILING_AREA, LAUNDARY_AREA]
    for poly in polys:
        # poly puede ser None si alguno no está definido
        if poly is not None and cv2.pointPolygonTest(poly, (x, y), False) >= 0:
            return True
    return False



class_labels = {
    "person": 0,
    "cutterly": 3,
    "glass": 5,
    "napkin": 12,
    "tablecloth": 14,
    "soup_plate": 26,
    "dinner_plate": 27,
#    "spoon": 28,
#    "knife": 29,
#    "fork": 30,
}
CLASS_ID_PREFIX = {0:"ID_00",
                   3:"ID_03", 
                   5:"ID_05", 
                   12:"ID_12", 
                   14:"ID_14", 
                   26:"ID_26", 
                   27:"ID_27" 
#                   , 28:"ID_28", 
#                   29:"ID_29", 
#                   30:"ID_30"
                    }

OBJECT_CLASS_IDS = [
                    5,
                    12,
                    14,
                    26,
                    27
#                    , 28,
#                    29,
#                    30
                    ]

# Parámetros por clase




CLASS_PARAMS = {
    0:  {"name":"person","max_detections":1,"max_missed":30,"min_hits":1,"gate_chi2":5.991},
    
    
    3:  {"name":"cutterly",
        "max_detections":20,
        "max_missed":30,
        "min_hits":1,
        "gate_dist_px":160.0,
        "min_iou":0.0,


         # --- Higiene de detecciones/tracks ---
        "nms_iou_thr": 0.95,        # NMS por frame (elimina duplicados muy solapados)
        "in_birth_guard_px": 40.0,  # radio anti-nacimientos pegados en mesa
        "out_birth_guard_px": 25.0, # ... fuera de mesa
        "birth_guard_iou": 0.60,    # si IoU con un track confirmado > umbral, NO crear otro

        # --- Merge + Prune de tracks parecidos ---
        "merge_last_k": 10,         # últimas K correcciones a comparar (historial ligero)
        "merge_dist_thr_px": 24.0,  # si dist media de centroides < umbral -> candidatos a merge
        "merge_iou_thr": 0.55,      # o si IoU actual de cajas > umbral


         "cost_alpha": 0.50,   # peso IoU vs distancia (ajusta con tus tests)
         "cost_max_d": 500.0,  # distancia de normalización ~ ancho mesa (PDF)
         "cost_kx": 1.0,       # factor k en eje X (sube p.ej. 1.5 si hay swaps)

         # ----- MODO FUERA DEL TABLERO (más dinámico) -----
        "out_cost_alpha": 0.50,
        "out_cost_max_d": 500,
        "out_cost_kx": 1.0, 
        "out_max_missed":30,
        "out_min_hits":1,
        "out_min_iou":0.0,
        "out_gate_dist_px":160.0,
        "out_vel_gamma": 1.0,        # 1.0 = sin freno de velocidad
        "out_q_pos_scale": 1.6,      # ↑ ruido de posición (más reactivo)
        "out_q_vel_scale": 3.5,      # ↑↑ ruido de velocidad (cambios rápidos)

        # ----- MODO DENTRO DEL TABLERO (muy rígido) -----
        "in_cost_alpha": 0.88,
        "in_cost_max_d": 90,
        "in_cost_kx": 1.10,
        "in_max_missed":40,
        "in_min_hits":1,
        "in_gate_dist_px":50.0,
        "in_min_iou":0.60,
        "in_vel_gamma": 0.02,        # frena casi a reposo
        "in_q_pos_scale": 0.18,      # posición muy estable
        "in_q_vel_scale": 0.04       # velocidad muy amortiguada
         },


    5:  {"name":"glass",
        "max_detections":6,
        "max_missed":40,
        "min_hits":1,
        "min_iou":0.50,
        "gate_dist_px":70.0,

        # --- Higiene de detecciones/tracks ---
        "nms_iou_thr": 0.95,        # NMS por frame (elimina duplicados muy solapados)
        "in_birth_guard_px": 45.0,  # radio anti-nacimientos pegados en mesa
        "out_birth_guard_px": 25.0, # ... fuera de mesa
        "birth_guard_iou": 0.60,    # si IoU con un track confirmado > umbral, NO crear otro

        # --- Merge + Prune de tracks parecidos ---
        "merge_last_k": 10,         # últimas K correcciones a comparar (historial ligero)
        "merge_dist_thr_px": 28.0,  # si dist media de centroides < umbral -> candidatos a merge
        "merge_iou_thr": 0.55,      # o si IoU actual de cajas > umbral



        "cost_alpha": 0.50,   # peso IoU vs distancia (ajusta con tus tests)
        "cost_max_d": 500.0,  # distancia de normalización ~ ancho mesa (PDF)
        "cost_kx": 1.0,       # factor k en eje X (sube p.ej. 1.5 si hay swaps)

        # ----- MODO FUERA DEL TABLERO (más dinámico) -----
        "out_cost_alpha": 0.50,
        "out_cost_max_d": 500,
        "out_cost_kx": 1.0,
        "out_max_missed":40,
        "out_min_hits":1,
        "out_min_iou":0.00,
        "out_gate_dist_px":100.0,
        "out_vel_gamma": 1.0,        # 1.0 = sin freno de velocidad
        "out_q_pos_scale": 1.6,      # ↑ ruido de posición (más reactivo)
        "out_q_vel_scale": 3.5,      # ↑↑ ruido de velocidad (cambios rápidos)

        # ----- MODO DENTRO DEL TABLERO (muy rígido) -----
        "in_cost_alpha": 0.88,
        "in_cost_max_d": 90,
        "in_cost_kx": 1.10,
        "in_max_missed":60,
        "in_min_hits":1,
        "in_gate_dist_px":20.0,
        "in_min_iou":0.65,
        "in_vel_gamma": 0.02,        # frena casi a reposo
        "in_q_pos_scale": 0.18,      # posición muy estable
        "in_q_vel_scale": 0.04       # velocidad muy amortiguada     
        },


    12: {"name":"napkin",
        "max_detections":6, 
        "max_missed":60,
        "min_hits":1,
        "gate_dist_px":160.0,        # ↑ más holgura fuera (antes 100.0)
        "min_iou":0.35,

        # --- Higiene de detecciones/tracks ---
        "nms_iou_thr": 0.95,        # NMS por frame (elimina duplicados muy solapados)
        "in_birth_guard_px": 45.0,  # radio anti-nacimientos pegados en mesa
        "out_birth_guard_px": 25.0, # ... fuera de mesa
        "birth_guard_iou": 0.60,    # si IoU con un track confirmado > umbral, NO crear otro

        # --- Merge + Prune de tracks parecidos ---
        "merge_last_k": 10,         # últimas K correcciones a comparar (historial ligero)
        "merge_dist_thr_px": 28.0,  # si dist media de centroides < umbral -> candidatos a merge
        "merge_iou_thr": 0.50,      # o si IoU actual de cajas > umbral


        "cost_alpha": 0.50,   # peso IoU vs distancia (ajusta con tus tests)
        "cost_max_d": 500.0,  # distancia de normalización ~ ancho mesa (PDF)
        "cost_kx": 1.0,       # factor k en eje X (sube p.ej. 1.5 si hay swaps)

        # ----- MODO FUERA DEL TABLERO (más dinámico) -----
        "out_cost_alpha": 0.20,
        "out_cost_max_d": 500,
        "out_cost_kx": 1.00,
        "out_max_missed":60,
        "out_min_hits":1,
        "out_gate_dist_px":160.0,        # ↑ más holgura fuera (antes 100.0)
        "out_min_iou":0.0,
        "out_vel_gamma": 1.0,        # 1.0 = sin freno de velocidad
        "out_q_pos_scale": 1.6,      # ↑ ruido de posición (más reactivo)
        "out_q_vel_scale": 4.5,      # ↑↑ ruido de velocidad (cambios rápidos)

        # ----- MODO DENTRO DEL TABLERO (muy rígido) -----
        "in_cost_alpha": 0.85,
        "in_cost_max_d": 30,
        "in_cost_kx": 1.00,
        "in_max_missed":500,
        "in_min_hits":1,
        "in_gate_dist_px":3.0,        # ↑ más holgura fuera (antes 100.0)
        "in_min_iou":0.80,
        "in_vel_gamma": 0.01,        # frena casi a reposo
        "in_q_pos_scale": 0.70,      # posición muy estable
        "in_q_vel_scale": 0.88       # velocidad muy amortiguada
        },

    
    14: {"name":"tablecloth",
         "max_detections":1,
         "max_missed":500,
         "min_hits":1,
         "gate_dist_px":1000.0,
         "min_iou":0.0,
         },


    26:  {"name":"soup_plate",
        "max_detections":4,
        "max_missed":30,
        "min_hits":1,
        "gate_dist_px":60.0,
        "min_iou":0.0,

        # --- Higiene de detecciones/tracks ---
        "nms_iou_thr": 0.95,        # NMS por frame (elimina duplicados muy solapados)
        "in_birth_guard_px": 20.0,  # radio anti-nacimientos pegados en mesa
        "out_birth_guard_px": 50.0, # ... fuera de mesa
        "birth_guard_iou": 0.90,    # si IoU con un track confirmado > umbral, NO crear otro

        # --- Merge + Prune de tracks parecidos ---
        "merge_last_k": 10,         # últimas K correcciones a comparar (historial ligero)
        "merge_dist_thr_px": 10.0,  # si dist media de centroides < umbral -> candidatos a merge
        "merge_iou_thr": 0.95,      # o si IoU actual de cajas > umbral



        # Coste (mejor asociación cerca)
        "cost_alpha": 0.60,      # + peso a IoU
        "cost_max_d": 300.0,     # distancia normalizada algo más estricta
        "cost_kx": 1.0,
        # ----- MODO FUERA DEL TABLERO (más dinámico) -----
        "out_cost_alpha": 0.40,
        "out_cost_max_d": 500,
        "out_cost_kx": 1.0,
        "out_max_missed":60,
        "out_min_hits":1,
        "out_gate_dist_px":500.0,        # ↑ más holgura fuera (antes 100.0)
        "out_min_iou":0.0,
        "out_vel_gamma": 1.0,        # 1.0 = sin freno de velocidad
        "out_q_pos_scale": 1.2,      # ↑ ruido de posición (más reactivo)
        "out_q_vel_scale": 2.0,      # ↑↑ ruido de velocidad (cambios rápidos)

        # ----- MODO DENTRO DEL TABLERO (muy rígido) -----
        "in_cost_alpha": 0.95,
        "in_cost_max_d": 8,
        "in_cost_kx": 1.0,
        "in_max_missed": 1000,
        "in_min_hits": 3,
        "in_gate_dist_px": 4.0,        # ↑ más holgura fuera (antes 100.0)
        "in_min_iou": 0.90,
        "in_vel_gamma": 0.02,        # frena casi a reposo
        "in_q_pos_scale": 0.70,      # posición muy estable
        "in_q_vel_scale": 0.80       # velocidad muy amortiguada
          },


    27:  {"name":"dinner_plate",
        "max_detections":4,
        "max_missed":40,
        "min_hits":1,
        "gate_dist_px":100.0,
        "min_iou":0.0,

        # --- Higiene de detecciones/tracks ---
        "nms_iou_thr": 0.95,        # NMS por frame (elimina duplicados muy solapados)
        "in_birth_guard_px": 20.0,  # radio anti-nacimientos pegados en mesa
        "out_birth_guard_px": 55.0, # ... fuera de mesa
        "birth_guard_iou": 0.95,    # si IoU con un track confirmado > umbral, NO crear otro

        # --- Merge + Prune de tracks parecidos ---
        "merge_last_k": 10,         # últimas K correcciones a comparar (historial ligero)
        "merge_dist_thr_px": 10.0,  # si dist media de centroides < umbral -> candidatos a merge
        "merge_iou_thr": 0.95,      # o si IoU actual de cajas > umbral


        # Coste
        "cost_alpha": 0.45,
        "cost_max_d": 400.0,
        "cost_kx": 1.0,

          
        # ----- MODO FUERA DEL TABLERO (más dinámico) -----
        "out_cost_alpha": 0.40,
        "out_cost_max_d": 330,
        "out_cost_kx": 1.0,
        "out_max_missed": 40,
        "out_min_hits":1,
        "out_gate_dist_px":500.0,        # ↑ más holgura fuera (antes 100.0)
        "out_min_iou":0.0,
        "out_vel_gamma": 1.0,        # 1.0 = sin freno de velocidad
        "out_q_pos_scale": 1.6,      # ↑ ruido de posición (más reactivo)
        "out_q_vel_scale": 1.5,      # ↑↑ ruido de velocidad (cambios rápidos)

        # ----- MODO DENTRO DEL TABLERO (muy rígido) -----
        "in_cost_alpha": 0.95,
        "in_cost_max_d": 8,
        "in_cost_kx": 1.0,
        "in_max_missed": 500,
        "in_min_hits": 3,
        "in_gate_dist_px": 3.0,        # ↑ más holgura fuera (antes 100.0)
        "in_min_iou":0.90,
        "in_vel_gamma": 0.02,        # frena casi a reposo
        "in_q_pos_scale": 0.05,      # posición muy estable
        "in_q_vel_scale": 0.01       # velocidad muy amortiguada
        },


    #   28:  {"name":"spoon","max_detections":4,"max_missed":20,"min_hits":1,"gate_dist_px":160.0,"min_iou":0.0},
    #   29:  {"name":"knife","max_detections":4,"max_missed":20,"min_hits":1,"gate_dist_px":160.0,"min_iou":0.0},
    #   30:  {"name":"fork","max_detections":4,"max_missed":20,"min_hits":1,"gate_dist_px":160.0,"min_iou":0.0},
    
}

# Eximir a tablecloth de las limitaciones de tablero
CLASS_PARAMS[14].update({"skip_board_limit": True})


# =========================
# [CNTR-F] Parámetros de 'congelación' en mesa (objeto dejado)
# =========================
for _cid in BOARD_CLASSES:  # {3,5,12,26,27}
    # IN: sobre tablero
    CLASS_PARAMS[_cid].setdefault("in_freeze_still_px", 2.0)      # px de margen de vibración en mesa
    CLASS_PARAMS[_cid].setdefault("in_freeze_still_frames", 3)    # nº frames quieto para congelar en mesa

    # OUT: fuera de tablero
    CLASS_PARAMS[_cid].setdefault("out_freeze_still_px", 3.0)     # mismo umbral de píxeles
    CLASS_PARAMS[_cid].setdefault("out_freeze_still_frames", 3)   # necesita 3 frames quieto fuera

    # Compatibilidad hacia atrás (por si alguna parte antigua aún mira freeze_still_*)
    CLASS_PARAMS[_cid].setdefault("freeze_still_px", 3.0)
    CLASS_PARAMS[_cid].setdefault("freeze_still_frames", 1)

    # Comportamiento del track congelado
    CLASS_PARAMS[_cid].setdefault("freeze_hard", True)            # si True, no se vuelve a asociar ese track
    CLASS_PARAMS[_cid].setdefault("freeze_keep_forever", True)    # si True, no se poda por misses
 

    CLASS_PARAMS[26].update({
        "freeze_hard": False,
    })

    CLASS_PARAMS[27].update({
        "freeze_hard": False,
    })


def draw_table_edges(image_rgb,
                     poly_np=TABLE_POLY,
                     color=(0, 255, 255),
                     thickness=2,
                     show_vertices=True,
                     annotate=True,
                     dashed=False,
                     dash_px=14,
                     gap_px=8):
    """
    Dibuja los lados del tablero definido por TABLE_POLY sobre image_rgb.

    Params:
      - image_rgb: np.ndarray (RGB/BGR da igual para líneas)
      - poly_np: np.ndarray Nx2 (float o int) con los vértices del tablero
      - color: BGR (OpenCV)
      - thickness: grosor de línea
      - show_vertices: si True, pone puntos en vértices y etiqueta V0..Vn
      - annotate: si True, etiqueta L1..Ln con longitud en px a mitad de cada lado
      - dashed: si True, líneas discontinuas; si False, línea continua
      - dash_px/gap_px: tamaño del trazo y del hueco en píxeles (si dashed=True)

    Return:
      - Imagen con las líneas pintadas (np.ndarray)
    """
    if poly_np is None or len(poly_np) < 2:
        return image_rgb

    import numpy as np, cv2, math

    img = image_rgb.copy()
    pts_f = np.asarray(poly_np, dtype=float)
    N = len(pts_f)

    def _draw_segment(p1, p2):
        if not dashed:
            cv2.line(img, tuple(np.int32(p1)), tuple(np.int32(p2)), color, thickness, cv2.LINE_AA)
            return
        # Línea discontinua
        v = p2 - p1
        L = float(np.hypot(v[0], v[1]))
        if L < 1e-6:
            return
        u = v / L
        d = 0.0
        while d < L:
            a = p1 + u * d
            b = p1 + u * min(d + dash_px, L)
            cv2.line(img, tuple(np.int32(a)), tuple(np.int32(b)), color, thickness, cv2.LINE_AA)
            d += dash_px + gap_px

    # Dibuja todos los lados (cerrado)
    for i in range(N):
        p1 = pts_f[i]
        p2 = pts_f[(i + 1) % N]
        _draw_segment(p1, p2)

    # Vértices + etiquetas
    if show_vertices or annotate:
        for i in range(N):
            p1 = pts_f[i]
            p2 = pts_f[(i + 1) % N]
            mid = (p1 + p2) * 0.5
            if show_vertices:
                cv2.circle(img, tuple(np.int32(p1)), 5, color, -1, lineType=cv2.LINE_AA)
                # Halo para legibilidad
                cv2.putText(img, f"V{i}", tuple(np.int32(p1 + [6, -6])),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(img, f"V{i}", tuple(np.int32(p1 + [6, -6])),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
            if annotate:
                length = int(round(math.hypot(p2[0] - p1[0], p2[1] - p1[1])))
                txt = f"L{i+1}:{length}px"
                cv2.putText(img, txt, tuple(np.int32(mid + [6, -6])),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(img, txt, tuple(np.int32(mid + [6, -6])),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    return img



def draw_translucent_poly(img, poly_np, fill_bgr, edge_bgr, alpha=0.18, edge_th=2):
    """Rellena polígono translúcido y dibuja su borde."""
    overlay = img.copy()
    poly_i32 = np.asarray(poly_np, dtype=np.int32)
    cv2.fillPoly(overlay, [poly_i32], color=fill_bgr)
    img = cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0.0)
    cv2.polylines(img, [poly_i32], isClosed=True, color=edge_bgr, thickness=edge_th, lineType=cv2.LINE_AA)
    return img



# =========================
# UTILIDADES / GEOMETRÍA
# =========================
def ensure_dir(path:str):
    d = os.path.dirname(path)
    if d and not os.path.exists(d): os.makedirs(d, exist_ok=True)

def savefig_force(path, *args, **kwargs):
    """
    Borra 'path' si existe y guarda la figura.
    Úsalo en lugar de plt.savefig(...) para forzar actualización.
    """
    ensure_dir(path)
    try:
        if os.path.exists(path):
            os.remove(path)
    except Exception:
        # si hay bloqueo del visor o permisos, no interrumpas el guardado
        pass
    plt.savefig(path, *args, **kwargs)


def get_class_name_by_id(class_id):
    for name, idx in class_labels.items():
        if idx == class_id:
            return name
    return f"Unknown({class_id})"   # <- verás el código exactamente




def normalize_bbox_xyxy(b, img_w=None, img_h=None):
    """Garantiza x2>x1, y2>y1 y recorta a la imagen si se conoce W,H."""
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

def euclid_centroid_dist(a, b, kx=1.0):
    ca, cb = centroid_xyxy(a), centroid_xyxy(b)
    dx = cb[0] - ca[0]
    dy = cb[1] - ca[1]
    return float(math.hypot(kx * dx, dy))  # √((kx·dx)^2 + dy^2)


# --- Coste combinado IoU + Distancia ---
def cost_iou_dist(box_pred, box_det, max_distance=20.0, alpha=0.7, kx=1.0):
    """
    alpha: peso del término IoU (↑alpha = más importancia al solape)
    max_distance: normalización para distancia (en píxeles)
    kx: factor de anisotropía en X (p. ej. >1 si los movimientos en X son más “baratos/caros”)
    """
    i = iou_xyxy(box_pred, box_det)                     # [0..1]
    d = euclid_centroid_dist(box_pred, box_det, kx=kx)  # px
    d_norm = min(d / max_distance, 1.0)                 # [0..1]
    return alpha * (1.0 - i) + (1.0 - alpha) * d_norm

def _closest_point_on_segment(p, a, b):
    """Punto más cercano del segmento AB al punto P (todo np.array float)."""
    p = np.array(p, dtype=float); a = np.array(a, dtype=float); b = np.array(b, dtype=float)
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom <= 1e-9:
        return a.copy()
    t = float(np.dot(p - a, ab)) / denom
    t = max(0.0, min(1.0, t))
    return a + t * ab

def _project_point_to_polygon(p, poly_np):
    """
    Si p está dentro de poly -> (p, 0.0, True).
    Si está fuera -> (q*, dist, False) donde q* es el punto más cercano del polígono.
    """
    inside = cv2.pointPolygonTest(poly_np, (float(p[0]), float(p[1])), False) >= 0
    if inside:
        return np.array(p, dtype=float), 0.0, True
    best_q = None; best_d = 1e18
    N = len(poly_np)
    for i in range(N):
        a = poly_np[i]
        b = poly_np[(i+1) % N]
        q = _closest_point_on_segment(p, a, b)
        d = float(math.hypot(q[0]-p[0], q[1]-p[1]))
        if d < best_d:
            best_d = d; best_q = q
    return np.array(best_q, dtype=float), best_d, False

def clamp_bbox_inside_polygon(bbox, poly_np, max_iter=6, shrink_if_needed=True):
    """
    Mueve (y si hace falta, reduce) una bbox axis-aligned para que TODAS sus esquinas
    queden dentro de poly_np. Devuelve [x1,y1,x2,y2].
    """
    x1,y1,x2,y2 = map(float, bbox)
    for _ in range(max_iter):
        corners = np.array([[x1,y1],[x1,y2],[x2,y1],[x2,y2]], dtype=float)
        inside_flags = [cv2.pointPolygonTest(poly_np, (float(px), float(py)), False) >= 0
                        for (px,py) in corners]
        if all(inside_flags):
            return [x1,y1,x2,y2]
        # vector de traslación promedio hacia el polígono
        trans = np.zeros(2, dtype=float); cnt = 0
        for i, ok in enumerate(inside_flags):
            if not ok:
                q, _, _ = _project_point_to_polygon(corners[i], poly_np)
                trans += (q - corners[i]); cnt += 1
        if cnt > 0:
            trans /= float(cnt)
            x1 += trans[0]; x2 += trans[0]; y1 += trans[1]; y2 += trans[1]
    # Fallback: reducir alrededor del centro
    if shrink_if_needed:
        cx = 0.5*(x1+x2); cy = 0.5*(y1+y2)
        for _ in range(12):
            x1 = cx + 0.95*(x1-cx); x2 = cx + 0.95*(x2-cx)
            y1 = cy + 0.95*(y1-cy); y2 = cy + 0.95*(y2-cy)
            corners = np.array([[x1,y1],[x1,y2],[x2,y1],[x2,y2]], dtype=float)
            if all(cv2.pointPolygonTest(poly_np, (float(px), float(py)), False) >= 0
                   for (px,py) in corners):
                return [x1,y1,x2,y2]
    # Último recurso: ajustar cada esquina al borde (puede recortar más de lo deseado)
    corners = np.array([[x1,y1],[x1,y2],[x2,y1],[x2,y2]], dtype=float)
    snapped = []
    for pt in corners:
        q,_,_ = _project_point_to_polygon(pt, poly_np)
        snapped.append(q)
    xs = [p[0] for p in snapped]; ys = [p[1] for p in snapped]
    return [min(xs), min(ys), max(xs), max(ys)]



def _areas_xyxy(b):
    return max(0.0, (b[2]-b[0]+1.0)) * max(0.0, (b[3]-b[1]+1.0))

def nms_iou_dicts(dets, iou_thr=0.65):
    """
    NMS simple por IoU manteniendo la caja de mayor área cuando no hay 'score'.
    dets: [{"bbox":[x1,y1,x2,y2], ...}, ...]
    """
    if len(dets) <= 1: 
        return dets
    boxes = [d["bbox"] for d in dets]
    areas = np.array([_areas_xyxy(b) for b in boxes], dtype=float)
    order = np.argsort(areas)[::-1]  # mayor área primero
    keep_idx, sup = [], set()
    for ii in order:
        if ii in sup: 
            continue
        keep_idx.append(ii)
        bi = boxes[ii]
        for jj in order:
            if jj <= ii or jj in sup:
                continue
            if iou_xyxy(bi, boxes[jj]) >= float(iou_thr):
                sup.add(jj)
    return [dets[i] for i in keep_idx]





def cost_iou_dist(box_pred, box_det, max_distance=500.0, alpha=0.5, kx=1.0):
    i = iou_xyxy(box_pred, box_det)
    d = euclid_centroid_dist(box_pred, box_det, kx=kx)
    d_norm = min(d/max_distance, 1.0)
    return alpha*(1.0 - i) + (1.0 - alpha)*d_norm


# ===== Helpers polígono/mesa =====
def _point_in_poly(pt_xy, poly_np):
    # True si el punto cae dentro del polígono (o en el borde)
    return cv2.pointPolygonTest(poly_np, (float(pt_xy[0]), float(pt_xy[1])), False) >= 0

def is_inside_table(cx: float, cy: float, poly_np=TABLE_POLY) -> bool:
    """
    Devuelve True si el punto (cx, cy) está dentro del polígono del tablero.
    Usa cv2.pointPolygonTest sobre TABLE_POLY.
    """
    if poly_np is None or len(poly_np) < 3:
        return False
    contour = np.asarray(poly_np, dtype=np.float32).reshape(-1, 1, 2)
    # >=0 => dentro o en el borde
    res = cv2.pointPolygonTest(contour, (float(cx), float(cy)), False)
    return res >= 0


def detect_high_prob_circles(by_class,
                             radius_px: float = 5.0,
                             min_points: int = 4,
                             max_circles_per_class: int = 4,
                             exclude_ids=(0, 14)):
    """
    Detecta, para cada CLASS_ID (excepto exclude_ids),
    círculos de radio radius_px que contienen >= min_points centroides
    SOLO considerando puntos dentro del tablero (TABLE_POLY).

    - by_class: dict[class_id] -> lista de (frame_idx, cx, cy)
    - Devuelve lista de diccionarios:
        {
          "class_id": cid,
          "center": (cx, cy),
          "n_points": n,
          "frames": [f1, f2, ...]
        }

    Para cada class_id:
      * Se filtran los centroides que están fuera del tablero.
      * Se busca de forma voraz el punto con mayor densidad local (radio radius_px).
      * Se aceptan como máximo max_circles_per_class círculos por clase.
    """
    circles = []

    for cid, rows in by_class.items():
        if cid in exclude_ids:
            continue   # ignorar persona (0) y tablecloth (14)
        if not rows:
            continue

        # Filtrar SOLO centroides dentro del tablero
        rows_in = []
        for (frame_idx, cx, cy) in rows:
            if is_inside_table(cx, cy, TABLE_POLY):
                rows_in.append((frame_idx, cx, cy))

        if len(rows_in) < min_points:
            continue

        frames_arr = np.array([r[0] for r in rows_in], dtype=int)
        pts = np.array([[r[1], r[2]] for r in rows_in], dtype=float)
        N = len(pts)
        remaining = list(range(N))

        circles_this_cid = []

        while True:
            if len(remaining) < min_points:
                break
            if len(circles_this_cid) >= max_circles_per_class:
                break

            best_count = 0
            best_members = None

            # Buscamos el punto con mayor "densidad" local
            for idx_center in remaining:
                center = pts[idx_center]
                pts_remaining = pts[remaining]
                dists = np.linalg.norm(pts_remaining - center, axis=1)
                local_members_idx = [remaining[j]
                                     for j, d in enumerate(dists)
                                     if d <= radius_px]
                count = len(local_members_idx)
                if count > best_count:
                    best_count = count
                    best_members = local_members_idx

            if best_count < min_points or best_members is None:
                # ya no hay círculos suficientemente densos
                break

            # Centro medio del círculo a partir de sus miembros
            cluster_pts = pts[best_members]
            center_x, center_y = cluster_pts.mean(axis=0)
            cluster_frames = [int(frames_arr[i]) for i in best_members]

            circle_info = {
                "class_id": cid,
                "center": (float(center_x), float(center_y)),
                "n_points": int(best_count),
                "frames": sorted(cluster_frames),
            }
            circles_this_cid.append(circle_info)

            # Eliminamos esos puntos de 'remaining' y seguimos buscando
            remove_set = set(best_members)
            remaining = [i for i in remaining if i not in remove_set]

        circles.extend(circles_this_cid)

    # Log por terminal
    print(f"\n[high-prob circles] SOLO dentro del tablero | radio<={radius_px:.1f}px, min_points={min_points}")
    if not circles:
        print("  (ningún círculo encontrado)")
    else:
        for c in circles:
            cid = c["class_id"]
            cx, cy = c["center"]
            n = c["n_points"]
            f1 = c["frames"][0]
            f2 = c["frames"][-1]
            print(f"  CLASS {cid:2d} | n={n:2d} pts | centro≈({cx:.1f}, {cy:.1f}) | frames {f1:06d}..{f2:06d}")

    return circles

def detect_density_zones_by_class(by_class: dict[int, list[tuple]],
                                  min_frame: int = DENSITY_MIN_FRAME,
                                  radius_px: float = DENSITY_RADIUS_PX,
                                  min_points: int = DENSITY_MIN_POINTS,
                                  exclude_ids=DENSITY_EXCLUDE_IDS):
    """
    Envuelve detect_high_prob_circles pero:
      - filtra sólo frames >= min_frame
      - trabaja sólo con centroides dentro del tablero
      - devuelve dict: cid -> lista de zonas (máx. 4 por clase)
      - usa un radio más pequeño para ID_05 (vasos)
    """
    # 1) Filtramos por frame y sólo objetos de mesa
    filtered_by_class: dict[int, list[tuple]] = {}
    for cid, rows in by_class.items():
        if cid not in BOARD_CLASSES:
            continue
        rows_f = [(fi, cx, cy) for (fi, cx, cy) in rows if fi >= min_frame]
        filtered_by_class[cid] = rows_f

    # 2) Separamos vasos (ID_05) del resto
    cid_glass = 5
    filtered_normal = {
        cid: rows for cid, rows in filtered_by_class.items()
        if cid != cid_glass
    }
    filtered_glass = {}
    if cid_glass in filtered_by_class:
        filtered_glass[cid_glass] = filtered_by_class[cid_glass]

    # 3) Círculos para el resto de clases con radio normal
    circles_all = []

    if filtered_normal:
        circles_normal = detect_high_prob_circles(
            filtered_normal,
            radius_px=radius_px,
            min_points=min_points,
            max_circles_per_class=4,
            exclude_ids=exclude_ids
        )
        circles_all.extend(circles_normal)

    # 4) Círculos para vasos (ID_05) con radio más pequeño
    if filtered_glass:
        circles_glass = detect_high_prob_circles(
            filtered_glass,
            radius_px=DENSITY_RADIUS_GLASS_PX,
            min_points=min_points,
            max_circles_per_class=4,
            exclude_ids=exclude_ids
        )
        circles_all.extend(circles_glass)

    # 5) Reorganizamos por class_id
    density_by_class = defaultdict(list)
    for c in circles_all:
        cid = c["class_id"]
        density_by_class[cid].append(c)

    # 6) Ordenamos por nº de puntos (más densos primero)
    for cid in density_by_class:
        density_by_class[cid].sort(key=lambda z: z["n_points"], reverse=True)

    # 7) Regla específica: SIEMPRE usar zonas de 26 como zonas de 27
    CID_SOUP_PLATE = 26
    CID_DINNER_PLATE = 27

    if density_by_class.get(CID_SOUP_PLATE):
        density_by_class[CID_DINNER_PLATE] = []
        for z in density_by_class[CID_SOUP_PLATE]:
            z2 = dict(z)
            z2["class_id"] = CID_DINNER_PLATE
            z2["source_class_id"] = CID_SOUP_PLATE
            density_by_class[CID_DINNER_PLATE].append(z2)

    return density_by_class




def bbox_in_poly(bbox, poly_np, method="centroid", min_corners=2):
    """
    method='centroid'  -> usa el centroide de la bbox
    method='corners'   -> cuenta cuántas esquinas caen dentro (>=min_corners)
    """
    if method == "centroid":
        c = centroid_xyxy(bbox)
        return _point_in_poly(c, poly_np)
    else:
        x1,y1,x2,y2 = map(float, bbox)
        corners = [(x1,y1),(x1,y2),(x2,y1),(x2,y2)]
        inside = sum(1 for p in corners if _point_in_poly(p, poly_np))
        return inside >= int(min_corners)


def _plot_table_poly(ax, poly_np=TABLE_POLY, edgecolor='orange', linewidth=1.8,
                     facecolor='none', linestyle='-', alpha=0.9, annotate=False, zorder=0):
    """
    Dibuja TABLE_POLY en el eje ax (coordenadas de píxel: cx, cy).
    - edgecolor/facecolor/linestyle/linewidth: estilo del polígono
    - annotate: si True, marca vértices V0..Vn
    """
    if poly_np is None or len(poly_np) < 3:
        return
    poly = np.asarray(poly_np, dtype=float)
    patch = MplPolygon(poly, closed=True,
                       edgecolor=edgecolor, facecolor=facecolor,
                       linestyle=linestyle, linewidth=linewidth,
                       alpha=alpha, zorder=zorder)
    ax.add_patch(patch)
    if annotate:
        for i, (x, y) in enumerate(poly):
            ax.text(x, y, f"V{i}", fontsize=8, color=edgecolor,
                    ha='left', va='bottom', alpha=alpha, zorder=zorder+1)



def _table_diag_px(poly_np=TABLE_POLY):
    """Diagonal (máxima distancia entre vértices) del polígono del tablero, en px."""
    vs = np.asarray(poly_np, dtype=float)
    mx = 0.0
    for i in range(len(vs)):
        for j in range(i+1, len(vs)):
            d = float(math.hypot(vs[i,0]-vs[j,0], vs[i,1]-vs[j,1]))
            if d > mx: mx = d
    return mx


# =========================
# DENSITY REGIONS helpers
# =========================
def _collect_centroids_all_frames(frames_all):
    """
    Devuelve dict: class_id -> lista de (frame_idx, cx, cy)
    usando TODOS los frames preprocesados (process_object_detections).
    """
    by_class = defaultdict(list)
    for fi, fr in enumerate(frames_all):
        for o in fr.get("od", []):
            cid = o.get("objectClass")
            c   = o.get("centroid")
            if cid is None or c is None:
                continue
            by_class[int(cid)].append((int(fi), float(c[0]), float(c[1])))
    return by_class


def _detect_high_prob_circles(by_class,
                              radius_px: float = 5.0,
                              min_points: int = 4,
                              max_circles_per_class: int = 4,
                              exclude_ids=(0, 14)):
    """
    Versión local del algoritmo de analyse_cam1_20251119:
    - Para cada class_id (excepto exclude_ids), busca hasta max_circles_per_class
      círculos (centro libre) de radio radius_px que contengan >= min_points centroides,
      SOLO dentro del tablero (TABLE_POLY).
    - Devuelve lista de diccionarios:
        {
          "class_id": cid,
          "center": (cx, cy),
          "n_points": n,
          "frames": [f1, f2, ...]
        }
    """
    circles = []

    for cid, rows in by_class.items():
        if cid in exclude_ids:
            continue
        if not rows:
            continue

        # Filtramos SOLO centroides dentro del tablero
        rows_in = []
        for (frame_idx, cx, cy) in rows:
            if _point_in_poly((cx, cy), TABLE_POLY):
                rows_in.append((frame_idx, cx, cy))

        if len(rows_in) < min_points:
            continue

        frames_arr = np.array([r[0] for r in rows_in], dtype=int)
        pts = np.array([[r[1], r[2]] for r in rows_in], dtype=float)
        N = len(pts)
        remaining = list(range(N))

        circles_this_cid = []

        while True:
            if len(remaining) < min_points:
                break
            if len(circles_this_cid) >= max_circles_per_class:
                break

            best_count = 0
            best_members = None

            # Buscamos el punto con mayor densidad local
            for idx_center in remaining:
                center = pts[idx_center]
                pts_remaining = pts[remaining]
                dists = np.linalg.norm(pts_remaining - center, axis=1)
                local_members_idx = [remaining[j]
                                     for j, d in enumerate(dists)
                                     if d <= radius_px]
                count = len(local_members_idx)
                if count > best_count:
                    best_count = count
                    best_members = local_members_idx

            if best_count < min_points or best_members is None:
                break

            cluster_pts = pts[best_members]
            center_x, center_y = cluster_pts.mean(axis=0)
            cluster_frames = [int(frames_arr[i]) for i in best_members]

            circle_info = {
                "class_id": cid,
                "center": (float(center_x), float(center_y)),
                "n_points": int(best_count),
                "frames": sorted(cluster_frames),
            }
            circles_this_cid.append(circle_info)

            # Eliminamos esos puntos de 'remaining'
            remove_set = set(best_members)
            remaining = [i for i in remaining if i not in remove_set]

        circles.extend(circles_this_cid)

    print(f"\n[high-prob circles density] radio<={radius_px:.1f}px, min_points={min_points}")
    if not circles:
        print("  (ningún círculo de densidad encontrado)")
    else:
        for c in circles:
            cid = c["class_id"]
            cx, cy = c["center"]
            n = c["n_points"]
            f1 = c["frames"][0]
            f2 = c["frames"][-1]
            print(f"  CLASS {cid:2d} | n={n:2d} pts | centro≈({cx:.1f}, {cy:.1f}) | frames {f1:06d}..{f2:06d}")

    return circles


def detect_density_zones_by_class(by_class: dict[int, list[tuple]],
                                  min_frame: int = DENSITY_MIN_FRAME,
                                  radius_px: float = DENSITY_RADIUS_PX,
                                  min_points: int = DENSITY_MIN_POINTS,
                                  exclude_ids=(0, 14)):
    """
    - Filtra frames >= min_frame.
    - Usa radios distintos: normal (radius_px) y especial para vasos (ID_05).
    - Reutiliza _detect_high_prob_circles.
    - Devuelve dict: cid -> lista de zonas (máx. 4 por clase),
      cada zona = {"class_id", "center", "n_points", "frames"}.
    - Fuerza que las zonas de 27 sean COPIA de 26.
    """
    # 1) Filtrar por frame y solo clases de interés (BOARD_CLASSES + 26/27)
    filtered_by_class: dict[int, list[tuple]] = {}
    for cid, rows in by_class.items():
        if cid not in BOARD_CLASSES and cid not in (26, 27):
            continue
        rows_f = [(fi, cx, cy) for (fi, cx, cy) in rows if fi >= min_frame]
        filtered_by_class[cid] = rows_f

    # 2) Separar vasos del resto
    cid_glass = 5
    filtered_normal = {
        cid: rows for cid, rows in filtered_by_class.items()
        if cid != cid_glass
    }
    filtered_glass = {}
    if cid_glass in filtered_by_class:
        filtered_glass[cid_glass] = filtered_by_class[cid_glass]

    circles_all = []

    # Resto con radio normal
    if filtered_normal:
        circles_normal = _detect_high_prob_circles(
            filtered_normal,
            radius_px=radius_px,
            min_points=min_points,
            max_circles_per_class=4,
            exclude_ids=exclude_ids
        )
        circles_all.extend(circles_normal)

    # Vasos con radio pequeño
    if filtered_glass:
        circles_glass = _detect_high_prob_circles(
            filtered_glass,
            radius_px=DENSITY_RADIUS_GLASS_PX,
            min_points=min_points,
            max_circles_per_class=4,
            exclude_ids=exclude_ids
        )
        circles_all.extend(circles_glass)

    # 3) Agrupar por class_id
    density_by_class = defaultdict(list)
    for c in circles_all:
        cid = c["class_id"]
        density_by_class[cid].append(c)

    # 4) Ordenar por nº de puntos
    for cid in density_by_class:
        density_by_class[cid].sort(key=lambda z: z["n_points"], reverse=True)

    # 5) Zonas 26 -> 27 (platos hondos -> llanos)
    CID_SOUP_PLATE = 26
    CID_DINNER_PLATE = 27
    if density_by_class.get(CID_SOUP_PLATE):
        density_by_class[CID_DINNER_PLATE] = []
        for z in density_by_class[CID_SOUP_PLATE]:
            z2 = dict(z)
            z2["class_id"] = CID_DINNER_PLATE
            z2["source_class_id"] = CID_SOUP_PLATE
            density_by_class[CID_DINNER_PLATE].append(z2)

    return density_by_class



def _estimate_kx_from_motion(frames_all, class_id, first_n=600):
    """
    Estima kx a partir de la anisotropía del movimiento real dentro del tablero:
      kx = (std(dy)/std(dx))**2  acotado a [0.5, 3.0]
    Solo usa centroides de esa clase dentro del tablero y fuera de zonas conflictivas.
    """
    xs, ys = [], []
    N = min(first_n, len(frames_all))
    for fidx in range(N):
        for o in frames_all[fidx].get('od', []):
            if o.get('objectClass') != class_id:
                continue
            c = o.get('centroid', create_centroid(o['bbox']))
            if _in_conflict_area(c):
                continue
            if not bbox_in_poly(o['bbox'], TABLE_POLY, method='centroid'):
                continue
            xs.append(float(c[0])); ys.append(float(c[1]))
    if len(xs) < 10:
        return 1.0
    dx = np.diff(xs); dy = np.diff(ys)
    sx = float(np.std(dx)); sy = float(np.std(dy))
    if sx < 1e-6:
        return 1.0
    kx = (sy/sx)**2
    return float(np.clip(kx, 0.5, 3.0))




# =========================
# PRE-PROCESADO DE DETECC.
# =========================
def process_object_detections(od_list, frame_index, img_w=None, img_h=None):
    """
    - Unifica bbox -> XYXY y lo normaliza/recorta a imagen si hay W,H.
    - Calcula centroide y módulo y añade det_id.
    - DESCARTA objetos (no persona) si su centroide cae en el área conflictiva.
    """
    filtered = []
    for i, obj in enumerate(od_list):
        bbox = obj.get("bbox", [])
        if len(bbox) != 4:
            continue
        bbox = normalize_bbox_xyxy(bbox, img_w, img_h)  # ya NO intentamos convertir xywh
        c, module = position_analysis(bbox)
        obj["bbox"] = bbox
        obj["centroid"] = c
        obj["module"] = module
        obj["det_id"] = f"{frame_index}-{i}"

        cid = obj.get("objectClass")
        # PERSONA NO se filtra. El resto de objetos sí.
        if cid != 0 and _in_conflict_area(c):
            # descartar por completo
            continue

        # Platos (26,27) NO pueden aparecer dentro del polígono NAPKIN_FORBIDDEN_POLY
        if cid in (26, 27) and _point_in_poly(c, NAPKIN_FORBIDDEN_POLY):
            # descartar detección de plato en esa zona
            continue


        filtered.append(obj)

    return filtered



def collect_centroids_all_frames(frames_all):
    """
    Versión simplificada de collect_centroids del analyse:
    devuelve dict: class_id -> lista de (frame_idx, cx, cy)
    usando TODOS los frames ya preprocesados (con 'bbox').
    """
    by_class = defaultdict(list)
    for fi, fr in enumerate(frames_all):
        for o in fr.get('od', []):
            cid = o.get('objectClass', None)
            bb  = o.get('bbox', None)
            if cid is None or bb is None:
                continue
            c = centroid_xyxy(bb)
            by_class[int(cid)].append((int(fi), float(c[0]), float(c[1])))
    return by_class




def collect_centroids_all_frames(frames_all):
    """
    Versión simplificada de collect_centroids del analyse:
    devuelve dict: class_id -> lista de (frame_idx, cx, cy)
    usando TODOS los frames de frames_all ya preprocesados (con 'bbox' y 'centroid').
    """
    by_class = defaultdict(list)
    for fi, fr in enumerate(frames_all):
        for o in fr.get('od', []):
            cid = o.get('objectClass', None)
            bb  = o.get('bbox', None)
            if cid is None or bb is None:
                continue
            c = centroid_xyxy(bb)
            by_class[int(cid)].append((int(fi), float(c[0]), float(c[1])))
    return by_class



# =========================
# KALMAN PERSON (OpenCV)
# =========================
class KalmanTracker:
    """PERSONA: estado [x,y,vx,vy], medida [x,y]."""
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
# KALMAN OBJETOS (8D)
# =========================
class BoxKF8:
    """Estado [x1,y1,x2,y2,vx1,vy1,vx2,vy2], medida [x1,y1,x2,y2]."""
    def __init__(self, init_bbox, dt=1.0, q_pos=1e-2, q_vel=1e-1, r_meas=3.0):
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
    ASOCIACIÓN PARA OBJETOS POR CLASE (Coste IoU + Distancia + Hungarian)
    - Mantiene pista por clase (tid->KF8 + contadores).
    - Predice, construye coste IoU+dist (con gateo), Hungarian, corrige.
    - Registra PRED/CORR en matrices ANCHAS:
      frame_index -> {<tid>_cx, <tid>_cy, <tid>_x1, <tid>_y1, <tid>_x2, <tid>_y2}
    """
    def __init__(self, class_id:int, params:dict):
        self.class_id = class_id
        self.params = params
        self.tracks = {}   # tid -> {"kf":BoxKF8, "misses":int, "hits":int, "state":str}
        self.tid2bbox_pred = {}
        self.frames_seen = set()
        self.pred_rows = OrderedDict()  # frame -> dict columnas
        self.corr_rows = OrderedDict()
        self.all_tids = []          # orden de aparición

        # DENSITY REGIONS (se rellenan desde process_and_visualize)
        self.density_regions = []   # lista de zonas de alta densidad para esta clase
        self.region_owners = {}     # region_idx -> tid pionero
        # Cada track tendrá opcionalmente node["density_region_id"]
        self.tid2zone = {}          # tid -> "table_L", "table_R" o None




    def _new_tid(self) -> str:
        base = CLASS_ID_PREFIX[self.class_id]
        # Y = #tracks creados + 1 (orden de creación por clase)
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
        """Predice todos y guarda fila ANCHA de predicción (centroide + bbox).
        En mesa: frena velocidad y CLAMPEA bbox al polígono TABLE_POLY."""
        self.tid2bbox_pred.clear()
        to_drop = []
        skip_board_limit = bool(self.params.get("skip_board_limit", False))


        # ----- Escalas por modo (con defaults sensatos) -----
        in_vel_gamma   = float(self.params.get("in_vel_gamma",   0.02))
        in_q_pos_scale = float(self.params.get("in_q_pos_scale", 0.25))
        in_q_vel_scale = float(self.params.get("in_q_vel_scale", 0.05))

        out_vel_gamma   = float(self.params.get("out_vel_gamma",   1.0))
        out_q_pos_scale = float(self.params.get("out_q_pos_scale", 1.0))
        out_q_vel_scale = float(self.params.get("out_q_vel_scale", 1.0))

        for tid, node in self.tracks.items():
            kf: BoxKF8 = node["kf"]  # <-- AÑADE ESTO ANTES DE CUALQUIER USO DE kf
            # ---- FREEZE: si el track está congelado, fijar predicción y salir ----
            if node.get("frozen", False):
                fb = np.array(node.get("freeze_bbox", kf.bbox()), dtype=float)
                kf.set_dt(dt)
                # Fijar posición y anular velocidad / ruido para que no derive
                kf.x[0], kf.x[1], kf.x[2], kf.x[3] = fb[0], fb[1], fb[2], fb[3]
                kf.x[4:8] = 0.0
                kf.Q = np.diag([1e-8,1e-8,1e-8,1e-8, 1e-8,1e-8,1e-8,1e-8]).astype(float)

                node["on_table"] = True          # consolidar estado en mesa
                self.tid2bbox_pred[tid] = fb
                self._write_pred_row(frame_index, tid, fb)
                continue  # no aplicar dinámica normal


            kf: BoxKF8 = node["kf"]

            # cache Q base si no está
            if not hasattr(kf, "_Q_base"):
                kf._Q_base = kf.Q.copy()

            # Estado actual
            b_now = kf.bbox()
            c_now = centroid_xyxy(b_now)
            current_in = cv2.pointPolygonTest(TABLE_POLY, (float(c_now[0]), float(c_now[1])), False) >= 0
            if not skip_board_limit:
                node["board_lat"] = node.get("board_lat", False) or current_in
            on_table = (not skip_board_limit) and node.get("board_lat", False)

            # Si cae en área conflictiva, fuera
            if _in_conflict_area(c_now):
                to_drop.append(tid)
                continue

            # ¿Está sobre el tablero? -> usar latch con board_lat y exponerlo
            # (on_table ya calculado arriba con latch)
            node["on_table"] = bool(on_table)
            # Ajusta dinámica


            # Ajusta dinámica
            kf.set_dt(dt)
            kf.Q = kf._Q_base.copy()

            if on_table:
                # ---- MODO DENTRO: rígido ----
                kf.F[4,4] = kf.F[5,5] = kf.F[6,6] = kf.F[7,7] = in_vel_gamma
                for i in range(4):   kf.Q[i,i] *= in_q_pos_scale
                for i in range(4,8): kf.Q[i,i] *= in_q_vel_scale
            else:
                # ---- MODO FUERA: dinámico ----
                kf.F[4,4] = kf.F[5,5] = kf.F[6,6] = kf.F[7,7] = out_vel_gamma  # suele ser 1.0
                for i in range(4):   kf.Q[i,i] *= out_q_pos_scale
                for i in range(4,8): kf.Q[i,i] *= out_q_vel_scale


            # Predicción
            x_pred = kf.predict()
            b_pred = kf.bbox()

            # Si está en mesa, CLAMP de la bbox al polígono (ninguna coord. fuera)
            if on_table:
                b_clamped = clamp_bbox_inside_polygon(b_pred, TABLE_POLY, max_iter=12, shrink_if_needed=False)
                # Si hemos modificado, actualizamos el estado posicional del KF (dejando vel amortiguada)
                if (abs(b_clamped[0]-b_pred[0]) > 1e-3 or
                    abs(b_clamped[1]-b_pred[1]) > 1e-3 or
                    abs(b_clamped[2]-b_pred[2]) > 1e-3 or
                    abs(b_clamped[3]-b_pred[3]) > 1e-3):
                    kf.x[0] = b_clamped[0]; kf.x[1] = b_clamped[1]
                    kf.x[2] = b_clamped[2]; kf.x[3] = b_clamped[3]
                    # amortigua aún más la velocidad si pegó contra el borde
                    kf.x[4] *= 0.3; kf.x[5] *= 0.3; kf.x[6] *= 0.3; kf.x[7] *= 0.3
                b_pred = kf.bbox()  # re-lee tras el clamp

            # Log de predicción
            self.tid2bbox_pred[tid] = b_pred
            self._write_pred_row(frame_index, tid, b_pred)

        # eliminar tracks conflictivos
        for tid in to_drop:
            self.tracks.pop(tid, None)

        self.frames_seen.add(frame_index)

    
    def _maybe_freeze_track(self, tid:str, node:dict, b_corr):
        """
        Congela el track si su centroide apenas se mueve durante N frames.
        Distingue entre dentro (in_) y fuera (out_) del tablero.
        Efecto de 'frozen': no se reasigna, la bbox queda fija y no se poda por misses.
        """
        if self.class_id not in BOARD_CLASSES:
            return

        on_table = bool(node.get("on_table", False))

        # Umbrales IN/OUT con fallback a freeze_still_* y a defaults
        in_thr_px  = float(self.params.get("in_freeze_still_px",
                              self.params.get("freeze_still_px", 4.0)))
        in_need    = int(self.params.get("in_freeze_still_frames",
                              self.params.get("freeze_still_frames", 2)))
        out_thr_px = float(self.params.get("out_freeze_still_px", in_thr_px))
        out_need   = int(self.params.get("out_freeze_still_frames", in_need))

        thr_px = in_thr_px if on_table else out_thr_px
        need   = in_need   if on_table else out_need

        c = centroid_xyxy(b_corr)
        lc = node.get("last_corr_c")
        if lc is None:
            node["last_corr_c"] = c
            node["still_count"] = 1
            return

        d = float(math.hypot(c[0]-lc[0], c[1]-lc[1]))
        if d <= thr_px:
            node["still_count"] = node.get("still_count", 0) + 1
        else:
            node["still_count"] = 1
        node["last_corr_c"] = c

        if (not node.get("frozen")) and node["still_count"] >= need:
            node["frozen"] = True
            node["freeze_bbox"] = list(map(float, b_corr))
            # Apaga velocidades actuales
            kf: BoxKF8 = node["kf"]
            kf.x[4:8] = 0.0


    def _maybe_freeze_in_density_region(self, tid: str, node: dict, b_corr):
        """
        Si el track está Confirmed, sobre la mesa y su centro cae en una density_region
        libre, lo marcamos como pionero de esa región y lo congelamos (freeze).
        """
        if self.class_id not in BOARD_CLASSES:
            return
        if not self.density_regions:
            return
        if not node.get("on_table", False):
            return
        if node.get("density_region_id") is not None:
            return

        c = centroid_xyxy(b_corr)

        for rid, reg in enumerate(self.density_regions):
            center = reg.get("center")
            if center is None:
                continue
            cx_r, cy_r = center
            radius_reg = DENSITY_RADIUS_GLASS_PX if self.class_id == 5 else DENSITY_RADIUS_PX
            d = float(math.hypot(c[0] - cx_r, c[1] - cy_r))
            if d <= radius_reg:
                owner = self.region_owners.get(rid)
                if owner is not None and owner != tid:
                    # región ya tiene pionero, no la robamos
                    continue
                
                
                # Forzar a Confirmed si aún era Tentative
                if node.get("state") != "Confirmed":
                    node["state"] = "Confirmed"
                    # Asegura que los hits cumplen el mínimo dentro del tablero
                    min_hits_in = int(self.params.get(
                        "in_min_hits",
                        self.params.get("min_hits", 1)
                    ))
                    node["hits"] = max(node.get("hits", 0), min_hits_in)

                # Nos convertimos en pioneros de esta región
                self.region_owners[rid] = tid
                node["density_region_id"] = rid
                node["frozen"] = True
                node["freeze_bbox"] = list(map(float, b_corr))
                print(f"[freeze_density] class {self.class_id} tid={tid} -> region Z{rid+1} center=({cx_r:.1f},{cy_r:.1f})")
                break




    def _build_cost(self, dets, alpha=0.5, max_d=100.0, kx=1.0):
        tids = list(self.tracks.keys())
        N, M = len(tids), len(dets)
        if N == 0 or M == 0: return tids, None

        #Gateo IN/OUT POR CLASE
        cost = np.full((N, M), HUGE_COST, dtype=float)
        for i, tid in enumerate(tids):

            node = self.tracks[tid]
            # Si está congelado y freeze_hard=True, este track NO acepta detecciones nuevas
            if node.get("frozen", False) and bool(self.params.get("freeze_hard", True)):
                continue  # deja la fila en HUGE_COST

            pb = self.tid2bbox_pred.get(tid, self.tracks[tid]["kf"].bbox())

            # Solo aplicar lógica in/out a cutterly (3), glass (5), napkin (12), soup_plate (26), dinner_plate (27)
            if self.class_id in (3, 5, 12, 26, 27):
                node_on = bool(self.tracks[tid].get("on_table", False))
                gd_key   = "in_gate_dist_px" if node_on else "out_gate_dist_px"
                miou_key = "in_min_iou"      if node_on else "out_min_iou"
                gd   = float(self.params.get(gd_key,   self.params.get("gate_dist_px", 9999.0)))
                miou = float(self.params.get(miou_key, self.params.get("min_iou", 0.0)))
                
                



            else:
                gd   = float(self.params.get("gate_dist_px", 9999.0))
                miou = float(self.params.get("min_iou", 0.0))


            # ---- Selección de parámetros de coste IN/OUT por pista ----
            alpha_i = alpha
            max_d_i = max_d
            kx_i    = kx

            if self.class_id in (3, 5, 12, 26, 27):
                # node_on ya calculado arriba
                if node_on:
                    alpha_i = float(self.params.get("in_cost_alpha", alpha))
                    max_d_i = float(self.params.get("in_cost_max_d", max_d))
                    kx_i    = float(self.params.get("in_cost_kx",    kx))
                else:
                    alpha_i = float(self.params.get("out_cost_alpha", alpha))
                    max_d_i = float(self.params.get("out_cost_max_d", max_d))
                    kx_i    = float(self.params.get("out_cost_kx",    kx))



            for j, det in enumerate(dets):
                db = det["bbox"]

                if euclid_centroid_dist(pb, db, kx=kx) > gd:
                    continue
                if miou > 0.0 and iou_xyxy(pb, db) < miou:
                    continue

                # --- GATEO POR DENSITY REGION (si el track pertenece a una) ---
                if self.class_id in BOARD_CLASSES and self.density_regions:
                    rid = node.get("density_region_id")
                    if rid is not None and 0 <= rid < len(self.density_regions):
                        center = self.density_regions[rid]["center"]
                        cx_r, cy_r = center
                        det_c = det.get("centroid", centroid_xyxy(db))
                        d_reg = float(math.hypot(det_c[0] - cx_r, det_c[1] - cy_r))
                        radius_reg = DENSITY_RADIUS_GLASS_PX if self.class_id == 5 else DENSITY_RADIUS_PX
                        if d_reg > radius_reg:
                            # detección de otra región, no se acepta para este track
                            continue

                base = cost_iou_dist(pb, db, max_distance=max_d_i, alpha=alpha_i, kx=kx_i)
                cost[i, j] = base

                
                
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
        # 2) Asociación
        # Parámetros base de coste; el in/out se decide luego por track dentro de _build_cost
        alpha = float(self.params.get("cost_alpha", 0.75))
        max_d = float(self.params.get("cost_max_d", 500.0))
        kx    = float(self.params.get("cost_kx",    1.0))
        
        tids, cost = self._build_cost(dets, alpha=alpha, max_d=max_d, kx=kx)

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

            # <-- OJO: lee la bbox corregida ANTES de usar 'b' (arreglo UnboundLocalError)
            b = kf.bbox()

            node["misses"] = 0
            node["hits"] = node.get("hits", 0) + 1

            # min_hits in/out por clase (como ya lo tienes)
            if self.class_id in (3, 5, 12, 26, 27):
                node_on = bool(node.get("on_table", False))
                min_hits = int(self.params.get("in_min_hits" if node_on else "out_min_hits",
                                            self.params.get("min_hits", 1)))
            else:
                min_hits = int(self.params.get("min_hits", 1))

            # Al pasar a Confirmed, fija la zona si aún no la tiene
            # Al pasar a Confirmed, fija la zona L/R (solo 26/27) si está en el tablero
            if node.get("state","Tentative") == "Tentative" and node["hits"] >= min_hits:
                node["state"] = "Confirmed"

                # Solo para platos (26,27) y si está en mesa
                if self.class_id in (26, 27) and node_on:
                    c_now = centroid_xyxy(b)
                    z = which_table_zone(c_now)
                    # Si el centroide cae claramente en L o R, guardamos esa zona
                    if z is not None:
                        self.tid2zone[tid] = z
                    else:
                        # Si no cae en ninguna (zona central/borde), no forzamos zona
                        self.tid2zone[tid] = self.tid2zone.get(tid, None)
                else:
                    # Para el resto de clases mantenemos comportamiento anterior (sin bloqueo por L/R)
                    self.tid2zone[tid] = self.tid2zone.get(tid, None)



            # (resto igual)
            self._write_corr_row(frame_index, tid, b)
            dets[j]["id"] = tid if node["state"] == "Confirmed" else f"{tid}(tentative)"
            # ...




            # Propagar al objeto original del frame (para que draw_interface lo vea)
            src = dets[j].get("_src")
            if isinstance(src, dict):
                src["id"] = dets[j]["id"]
                src["bbox"] = b.tolist()  # opcional: dibujar la corrección
                src["centroid"] = centroid_xyxy(b).tolist()

            
            # Primero, si cae en una density region, lo congelamos como pionero
            # Primero: si cae en una density region, lo congelamos como pionero de esa zona
            self._maybe_freeze_in_density_region(tid, node, b)
            # Además mantenemos el freeze clásico por "quieto"
            self._maybe_freeze_track(tid, node, b)




            if tid not in self.all_tids:
                self.all_tids.append(tid)

        # 4) Crear nuevas pistas para detecciones libres (si hay hueco)
        max_det = int(self.params.get("max_detections", 9999))
        # nº confirmadas actuales:
        confirmed = sum(1 for n in self.tracks.values() if n.get("state") == "Confirmed")
        for j, det in enumerate(dets):
            if j in used_dets: 
                continue
            if confirmed >= max_det:
                continue

            # --- BIRTH GUARD SOLO 3,5,12,26,27 ---
            if self.class_id in (3,5,12,26,27):
                c = det["centroid"]
                in_table = bbox_in_poly(det["bbox"], TABLE_POLY, method="centroid")
                rg = float(self.params.get("in_birth_guard_px" if in_table else "out_birth_guard_px",
                                        45.0 if in_table else 25.0))
                iou_thr = float(self.params.get("birth_guard_iou", 0.60))
                # Si hay un track confirmado muy cerca o con IoU alto -> NO crear
                skip_create = False
                for tid0, node0 in self.tracks.items():
                    if node0.get("state") != "Confirmed":
                        continue
                    b0 = node0["kf"].bbox()
                    if euclid_centroid_dist(b0, det["bbox"]) <= rg or iou_xyxy(b0, det["bbox"]) >= iou_thr:
                        skip_create = True
                        break
                if skip_create:
                    continue
            # --- FIN birth guard ---

            tid = self._new_tid()
            kf = BoxKF8(det["bbox"], dt=dt)
            self.tid2zone[tid] = None  # zonas L/R desactivadas
            self.tracks[tid] = {
                "kf": kf, "misses": 0, "hits": 1, "state": "Tentative",
                "board_lat": False,
                "still_count": 1,
                "last_corr_c": centroid_xyxy(kf.bbox()),
                "frozen": False
            }


            det["id"] = f"{tid}(tentative)"


            src = dets[j].get("_src")
            if isinstance(src, dict):
                src["id"] = det["id"]
                bb = kf.bbox()
                src["bbox"] = bb.tolist()
                src["centroid"] = centroid_xyxy(bb).tolist()


            if tid not in self.all_tids:
                self.all_tids.append(tid)
            # Semilla de corrección en el frame de creación para evitar CSV vacío:
            self._write_corr_row(frame_index, tid, kf.bbox())

        
        # 5) Misses y poda  (¡además escribimos la predicción como "corrección" para no dejar huecos!)
        for tid in list(self.tracks.keys()):

            node = self.tracks[tid]
            if node.get("frozen", False):
                # Mantener bbox fija y no contar como miss
                bfix = np.array(node.get("freeze_bbox", node["kf"].bbox()), dtype=float)
                self._write_corr_row(frame_index, tid, bfix)
                node["misses"] = 0
                # Si quieres evitar poda de cualquier modo:
                if bool(self.params.get("freeze_keep_forever", True)):
                    continue  # saltar resto de lógica de misses/poda


            if tid in used_tids:
                continue
            self.tracks[tid]["misses"] = self.tracks[tid].get("misses", 0) + 1

            # también escribimos corrección con la predicción para no dejar huecos
            bpred = self.tid2bbox_pred.get(tid, self.tracks[tid]["kf"].bbox())
            self._write_corr_row(frame_index, tid, bpred)

            if self.class_id in (3, 5, 12, 26, 27):
                node_on = bool(self.tracks[tid].get("on_table", False))
                max_missed_thr = int(self.params.get("in_max_missed" if node_on else "out_max_missed",
                                                    self.params.get("max_missed", 20)))
            else:
                max_missed_thr = int(self.params.get("max_missed", 20))

            if self.tracks[tid]["misses"] > max_missed_thr:
                self.tracks.pop(tid, None)




    
    #Inject_draw_labels
        
    @staticmethod
    def _base_id(s: str) -> str:
        return s.split('(')[0] if isinstance(s, str) else s

    def inject_draw_labels(self, od_list):
        present_ids = {self._base_id(o.get("id")) for o in od_list if isinstance(o.get("id"), str)}
        for tid, b in self.tid2bbox_pred.items():
            if tid in present_ids:
                continue
            c = centroid_xyxy(b)
            if self.class_id != 0 and _in_conflict_area(c):
                continue
            od_list.append({
                "objectClass": self.class_id,
                "bbox": b.tolist(),
                "centroid": c,
                "id": tid
            })





    #
    def _export_wcs_3d_all(self, base_prefix: str, pred_csv: str, corr_csv: str, corr_rts_csv: str):
        """
        Genera DOS sets de salidas 3D:
        1. ORIGINALES: 'WCS_trajectories_cam1' (Raw WCS).
        2. GRID LIMIT: 'WCS_trajectories_cam1/grid_limit' (Clampeo inteligente sobre la mesa).
        """
        csv_by_kind = {
            "prediction": pred_csv,
            "correction": corr_csv,
            "correction_RTS": corr_rts_csv,
        }

        # --- 1. CONFIGURACIÓN DE CARPETAS ---
        global WCS_OUTPUT_DIR, OUTPUT_DIR
        
        # A) Carpeta Base WCS
        # Si WCS_OUTPUT_DIR no está definida, la construimos desde OUTPUT_DIR
        if 'WCS_OUTPUT_DIR' not in globals() or WCS_OUTPUT_DIR is None:
             WCS_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "WCS_trajectories_cam1")
        
        # Aseguramos creación explícita de la carpeta base
        os.makedirs(WCS_OUTPUT_DIR, exist_ok=True)
        
        # B) Subcarpeta Grid Limit (Aquí estaba el fallo)
        GRID_LIMIT_DIR = os.path.join(WCS_OUTPUT_DIR, "grid_limit")
        # Usamos os.makedirs directamente para forzar la creación de la carpeta
        os.makedirs(GRID_LIMIT_DIR, exist_ok=True) 

        # --- 2. PREPARAR EL "SUELO VIRTUAL" (MESA) ---
        TABLE_HEIGHT_Y = None
        table_contour_xz = None
        
        global TABLE_WCS_POLY
        if TABLE_WCS_POLY is not None and len(TABLE_WCS_POLY) >= 3:
            # a) Altura media de la mesa
            TABLE_HEIGHT_Y = np.mean(TABLE_WCS_POLY[:, 1])
            # b) Polígono 2D en el plano X-Z
            table_contour_xz = TABLE_WCS_POLY[:, [0, 2]].astype(np.float32)
            print(f"[WCS-GRID] Malla activada. Altura Y={TABLE_HEIGHT_Y:.2f}")

        for kind, csv_in in csv_by_kind.items():
            if not csv_in or not os.path.exists(csv_in): continue

            try:
                with open(csv_in, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f); rows = list(reader)
                    if not rows: continue
                    cols = reader.fieldnames or []
                    tids_local = [c[:-3] for c in cols if c.endswith("_cx")]

                    traj_3d = {tid: {"frame": [], "Xw": [], "Yw": [], "Zw": []} for tid in tids_local}

                    for r in rows:
                        fr = int(float(r["frame_index"]))
                        for tid in tids_local:
                            cx, cy = r.get(f"{tid}_cx"), r.get(f"{tid}_cy")
                            if not cx or not cy: continue
                            
                            wcs = uv_to_wcs_cam1(fr, float(cx), float(cy))
                            if wcs is None: continue
                            
                            traj_3d[tid]["frame"].append(fr)
                            traj_3d[tid]["Xw"].append(wcs[0])
                            traj_3d[tid]["Yw"].append(wcs[1])
                            traj_3d[tid]["Zw"].append(wcs[2])

                    # Procesar cada track
                    for tid, data in traj_3d.items():
                        if not data["frame"]: continue
                        
                        frames_arr = np.array(data["frame"])
                        Xs = np.array(data["Xw"])
                        Ys = np.array(data["Yw"])
                        Zs = np.array(data["Zw"])

                        order = np.argsort(frames_arr)
                        frames_sorted = frames_arr[order]
                        Xs = Xs[order]; Ys = Ys[order]; Zs = Zs[order]

                        # =========================================================
                        # A) EXPORTACIÓN ESTÁNDAR (ORIGINAL)
                        # =========================================================
                        csv3d_path = os.path.join(WCS_OUTPUT_DIR, f"{tid}_{kind}_WCS_cam1.csv")
                        with open(csv3d_path, "w", newline="", encoding="utf-8") as fo:
                            w = csv.writer(fo); w.writerow(["frame", "Xw", "Yw", "Zw"])
                            for i in range(len(Xs)): w.writerow([int(frames_sorted[i]), Xs[i], Ys[i], Zs[i]])
                        
                        png3d_path = os.path.join(WCS_OUTPUT_DIR, f"{tid}_{kind}_trajectory_WCS_3D_cam1.png")
                        self._plot_3d_trajectory(png3d_path, Xs, Ys, Zs, tid, kind, "Original")

                        # =========================================================
                        # B) EXPORTACIÓN GRID LIMIT (TRATADA)
                        # =========================================================
                        if TABLE_HEIGHT_Y is not None and table_contour_xz is not None:
                            Ys_clamped = Ys.copy()
                            
                            # Margen de tolerancia 1cm
                            margin_mm = 10.0
                            limit_y = TABLE_HEIGHT_Y + margin_mm

                            for i in range(len(Ys)):
                                point_xz = (float(Xs[i]), float(Zs[i]))
                                # Comprobar si estamos 'dentro' de la mesa (visto desde arriba)
                                inside = cv2.pointPolygonTest(table_contour_xz, point_xz, False) >= 0
                                
                                # Si estamos dentro Y atravesando el suelo (Y > limit), corregimos
                                if inside and Ys[i] > limit_y:
                                    Ys_clamped[i] = limit_y

                            # Guardar CSV Tratado
                            csv_grid_path = os.path.join(GRID_LIMIT_DIR, f"{tid}_{kind}_WCS_cam1_GRID.csv")
                            with open(csv_grid_path, "w", newline="", encoding="utf-8") as fo:
                                w = csv.writer(fo); w.writerow(["frame", "Xw", "Yw", "Zw"])
                                for i in range(len(Xs)): w.writerow([int(frames_sorted[i]), Xs[i], Ys_clamped[i], Zs[i]])
                            
                            # Plot Tratado
                            png_grid_path = os.path.join(GRID_LIMIT_DIR, f"{tid}_{kind}_trajectory_WCS_3D_cam1_GRID.png")
                            self._plot_3d_trajectory(png_grid_path, Xs, Ys_clamped, Zs, tid, kind, "Grid-Limit")
                            
                            print(f"[OK] Grid Limit generado: {tid} {kind}")

            except Exception as e:
                print(f"[FATAL ERROR] _export_wcs_3d_all({kind}): {e}")

    def _plot_3d_trajectory(self, filepath, Xs, Ys, Zs, tid, kind, label_suffix):
        """Función auxiliar para ploteo 3D con rotación visual"""
        try:
            fig = plt.figure(figsize=(10, 8))
            ax = fig.add_subplot(111, projection="3d")
            
            # Rotación Visual -90 en X
            raw_traj = np.column_stack((Xs, Ys, Zs))
            rot_traj = rotate_points_around_x(raw_traj, -90)
            plot_X, plot_Y, plot_Z = rot_traj[:, 0], rot_traj[:, 1], rot_traj[:, 2]

            ax.plot(plot_X, plot_Y, plot_Z, linewidth=2, label=f'Trayectoria {label_suffix}', color='blue')
            ax.scatter(plot_X[0], plot_Y[0], plot_Z[0], c='green', s=30, label='Inicio')
            ax.scatter(plot_X[-1], plot_Y[-1], plot_Z[-1], c='red', s=30, label='Fin')

            # Pintar Mesa Híbrida
            all_x, all_y, all_z = plot_X, plot_Y, plot_Z
            global TABLE_WCS_POLY
            if TABLE_WCS_POLY is not None and len(TABLE_WCS_POLY) >= 3:
                tr_rot = rotate_points_around_x(TABLE_WCS_POLY, -90)
                from mpl_toolkits.mplot3d.art3d import Poly3DCollection
                verts = [tr_rot]
                mesh = Poly3DCollection(verts, alpha=0.15, facecolor="green", edgecolor="darkgreen", linewidths=0.5)
                ax.add_collection3d(mesh)
                tloop = np.vstack([tr_rot, tr_rot[0]])
                ax.plot(tloop[:, 0], tloop[:, 1], tloop[:, 2], color='darkgreen', linewidth=2, linestyle='--')
                
                all_x = np.concatenate([all_x, tr_rot[:, 0]])
                all_y = np.concatenate([all_y, tr_rot[:, 1]])
                all_z = np.concatenate([all_z, tr_rot[:, 2]])

            ax.set_xlabel("X (Lat)"); ax.set_ylabel("Y (Prof)"); ax.set_zlabel("Z (Alt)")
            ax.set_title(f"{tid} — {kind} ({label_suffix})")
            
            try:
                max_range = np.array([np.ptp(all_x), np.ptp(all_y), np.ptp(all_z)]).max() / 2.0
                mid_x, mid_y, mid_z = (all_x.max()+all_x.min())*0.5, (all_y.max()+all_y.min())*0.5, (all_z.max()+all_z.min())*0.5
                ax.set_xlim(mid_x-max_range, mid_x+max_range)
                ax.set_ylim(mid_y-max_range, mid_y+max_range)
                ax.set_zlim(mid_z-max_range, mid_z+max_range)
            except: pass

            ax.view_init(elev=30, azim=-45)
            savefig_force(filepath, bbox_inches="tight", dpi=150)
            plt.close(fig)
        except Exception as e:
            print(f"Error plot 3d helper: {e}")



    def _plot_3d_trajectory(self, filepath, Xs, Ys, Zs, tid, kind, label_suffix):
        # Mantenemos esta función auxiliar sin cambios.
        try:
            VISUAL_ROTATION_X = -90 
            fig = plt.figure(figsize=(10, 8))
            ax = fig.add_subplot(111, projection="3d")
            
            # Rotación Visual para pintar
            raw_traj = np.column_stack((Xs, Ys, Zs))
            rot_traj = rotate_points_around_x(raw_traj, VISUAL_ROTATION_X)
            plot_X, plot_Y, plot_Z = rot_traj[:, 0], rot_traj[:, 1], rot_traj[:, 2]

            ax.plot(plot_X, plot_Y, plot_Z, linewidth=2, label=f'Trayectoria {label_suffix}', color='blue')
            ax.scatter(plot_X[0], plot_Y[0], plot_Z[0], c='green', s=30, label='Inicio')
            ax.scatter(plot_X[-1], plot_Y[-1], plot_Z[-1], c='red', s=30, label='Fin')

            # Pintar Mesa Híbrida
            all_x, all_y, all_z = plot_X, plot_Y, plot_Z
            global TABLE_WCS_POLY
            if TABLE_WCS_POLY is not None and len(TABLE_WCS_POLY) >= 3:
                tr_rot = rotate_points_around_x(TABLE_WCS_POLY, VISUAL_ROTATION_X)
                from mpl_toolkits.mplot3d.art3d import Poly3DCollection
                verts = [tr_rot]
                mesh = Poly3DCollection(verts, alpha=0.15, facecolor="green", edgecolor="darkgreen", linewidths=0.5)
                ax.add_collection3d(mesh)
                tloop = np.vstack([tr_rot, tr_rot[0]])
                ax.plot(tloop[:, 0], tloop[:, 1], tloop[:, 2], color='darkgreen', linewidth=2, linestyle='--')
                all_x = np.concatenate([all_x, tr_rot[:, 0]])
                all_y = np.concatenate([all_y, tr_rot[:, 1]])
                all_z = np.concatenate([all_z, tr_rot[:, 2]])

            ax.set_xlabel("X (Lat)"); ax.set_ylabel("Y (Prof)"); ax.set_zlabel("Z (Alt)")
            ax.set_title(f"{tid} — {kind} ({label_suffix})")
            
            try:
                max_range = np.array([np.ptp(all_x), np.ptp(all_y), np.ptp(all_z)]).max() / 2.0
                mid_x, mid_y, mid_z = (all_x.max()+all_x.min())*0.5, (all_y.max()+all_y.min())*0.5, (all_z.max()+all_z.min())*0.5
                ax.set_xlim(mid_x-max_range, mid_x+max_range)
                ax.set_ylim(mid_y-max_range, mid_y+max_range)
                ax.set_zlim(mid_z-max_range, mid_z+max_range)
            except: pass

            ax.view_init(elev=30, azim=-45)
            savefig_force(filepath, bbox_inches="tight", dpi=150)
            plt.close(fig)
        except Exception as e:
            print(f"Error plot 3d helper: {e}")



    def _plot_3d_trajectory(self, filepath, Xs, Ys, Zs, tid, kind, label_suffix):
        """Función auxiliar de ploteo (Mantiene rotación visual -90 en X)"""
        try:
            fig = plt.figure(figsize=(10, 8))
            ax = fig.add_subplot(111, projection="3d")
            
            # Rotación Visual para pintar
            raw_traj = np.column_stack((Xs, Ys, Zs))
            rot_traj = rotate_points_around_x(raw_traj, -90)
            plot_X, plot_Y, plot_Z = rot_traj[:, 0], rot_traj[:, 1], rot_traj[:, 2]

            ax.plot(plot_X, plot_Y, plot_Z, linewidth=2, label=f'Trayectoria {label_suffix}', color='blue')
            ax.scatter(plot_X[0], plot_Y[0], plot_Z[0], c='green', s=30, label='Inicio')
            ax.scatter(plot_X[-1], plot_Y[-1], plot_Z[-1], c='red', s=30, label='Fin')

            # Pintar Mesa Híbrida
            all_x, all_y, all_z = plot_X, plot_Y, plot_Z
            global TABLE_WCS_POLY
            if TABLE_WCS_POLY is not None and len(TABLE_WCS_POLY) >= 3:
                tr_rot = rotate_points_around_x(TABLE_WCS_POLY, -90)
                from mpl_toolkits.mplot3d.art3d import Poly3DCollection
                verts = [tr_rot]
                mesh = Poly3DCollection(verts, alpha=0.15, facecolor="green", edgecolor="darkgreen", linewidths=0.5)
                ax.add_collection3d(mesh)
                tloop = np.vstack([tr_rot, tr_rot[0]])
                ax.plot(tloop[:, 0], tloop[:, 1], tloop[:, 2], color='darkgreen', linewidth=2, linestyle='--')
                all_x = np.concatenate([all_x, tr_rot[:, 0]])
                all_y = np.concatenate([all_y, tr_rot[:, 1]])
                all_z = np.concatenate([all_z, tr_rot[:, 2]])

            ax.set_xlabel("X (Lat)"); ax.set_ylabel("Y (Prof)"); ax.set_zlabel("Z (Alt)")
            ax.set_title(f"{tid} — {kind} ({label_suffix})")
            
            try:
                max_range = np.array([np.ptp(all_x), np.ptp(all_y), np.ptp(all_z)]).max() / 2.0
                mid_x, mid_y, mid_z = (all_x.max()+all_x.min())*0.5, (all_y.max()+all_y.min())*0.5, (all_z.max()+all_z.min())*0.5
                ax.set_xlim(mid_x-max_range, mid_x+max_range)
                ax.set_ylim(mid_y-max_range, mid_y+max_range)
                ax.set_zlim(mid_z-max_range, mid_z+max_range)
            except: pass

            ax.view_init(elev=30, azim=-45)
            savefig_force(filepath, bbox_inches="tight", dpi=150)
            plt.close(fig)
        except Exception as e:
            print(f"Error plot 3d helper: {e}")


                
    # ===== EXPORTACIÓN (8 ficheros por clase) =====
    # ===== EXPORTACIÓN (8 ficheros por clase + 3D WCS) =====
    def export_wide_csvs_and_plots(self, base_prefix:str):
        """
        Genera para esta clase (p.ej. base_prefix='ID_04'):
          - CSVs y PNGs de trayectorias 2D (predicción, corrección, RTS).
          - CSVs y PNGs de trayectorias 3D WCS (llamando a _export_wcs_3d_all).
        """
        frames_sorted = sorted(self.frames_seen)
        tids = list(self.all_tids)

        # --- Función interna para escribir CSV ancho ---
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

        # 1. Generar CSVs de Predicción y Corrección (2D)
        pred_csv = os.path.join(OUTPUT_DIR, f"{base_prefix}_prediction_trajectory_cam1.csv")
        corr_csv = os.path.join(OUTPUT_DIR, f"{base_prefix}_correction_trajectory_cam1.csv")
        write_wide(self.pred_rows, pred_csv)
        write_wide(self.corr_rows, corr_csv)
        print(f"[OK] {pred_csv}")
        print(f"[OK] {corr_csv}")

        # --- Función interna para plotear 2D ---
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
                
                # Dibujar tablero base (UV)
                _plot_table_poly(
                    ax, TABLE_POLY, edgecolor='orange', linewidth=1.8,
                    facecolor='none', linestyle='-', alpha=0.9, annotate=False, zorder=0
                )

                if PLOTS_MATCH_IMAGE_Y:
                    ax.invert_yaxis()

                for tid, d in series.items():
                    if d["x"] and d["y"]:
                        plt.plot(d["x"], d["y"], linewidth=1.2, label=tid)
                
                plt.title(title); plt.xlabel("cx (px)"); plt.ylabel("cy (px)")
                plt.gca().set_aspect("equal", adjustable="box")
                plt.grid(True, linestyle="--", alpha=0.3)
                if len(series) > 0: plt.legend(fontsize=8, ncol=2)
                
                ensure_dir(png_out)
                savefig_force(png_out, bbox_inches="tight", dpi=150)
                plt.close()
                print(f"[OK] {png_out}")
            except Exception as e:
                print(f"[WARN] plot_wide {csv_in}: {e}")

        # 2. Generar Plots 2D normales
        plot_wide(pred_csv,
                  os.path.join(OUTPUT_DIR, f"{base_prefix}_prediction_trajectory_line_cam1.png"),
                  f"{base_prefix} — prediction (cx,cy)")
        plot_wide(corr_csv,
                  os.path.join(OUTPUT_DIR, f"{base_prefix}_correction_trajectory_line_cam1.png"),
                  f"{base_prefix} — correction (cx,cy)")

        # --- Función interna para RTS (Suavizado) ---
        def rts_wide(csv_in, csv_out, png_out, title, q_proc=5e-4, r_meas=4.0):
            try:
                with open(csv_in, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    rows = list(reader)
                    if not rows: return

                    frames = [int(float(r["frame_index"])) for r in rows]
                    cols = reader.fieldnames or []
                    tids_local = [c[:-3] for c in cols if c.endswith("_cx")]

                    headers = (["frame_index"] + [f"{tid}_cx" for tid in tids_local] + [f"{tid}_cy" for tid in tids_local])
                    ensure_dir(csv_out)
                    
                    with open(csv_out, "w", newline="", encoding="utf-8") as fo:
                        w = csv.writer(fo); w.writerow(headers)
                        series = defaultdict(lambda: {"x": [], "y": []})
                        frames_sorted = sorted(frames)
                        out_rows = {fr: [fr] + [""] * len(tids_local) + [""] * len(tids_local) for fr in frames_sorted}

                        for idx, tid in enumerate(tids_local):
                            cx_key, cy_key = f"{tid}_cx", f"{tid}_cy"
                            f_all, x_all, y_all, inside_flags = [], [], [], []

                            for r in rows:
                                if r.get(cx_key, "") != "" and r.get(cy_key, "") != "":
                                    fr = int(float(r["frame_index"]))
                                    x, y = float(r[cx_key]), float(r[cy_key])
                                    f_all.append(fr); x_all.append(x); y_all.append(y)
                                    inside_flags.append(_point_in_poly((x, y), TABLE_POLY))

                            if not f_all: continue
                            
                            xs_sm, ys_sm = list(x_all), list(y_all)
                            off_idx = [i for i, inside in enumerate(inside_flags) if not inside]

                            if len(off_idx) >= 2:
                                frames_off = [f_all[i] for i in off_idx]
                                xs_off = [x_all[i] for i in off_idx]
                                ys_off = [y_all[i] for i in off_idx]
                                xs_off_s, ys_off_s = _rts_xy_series(frames_off, xs_off, ys_off, q_proc=q_proc, r_meas=r_meas)
                                for local_i, global_i in enumerate(off_idx):
                                    xs_sm[global_i] = xs_off_s[local_i]
                                    ys_sm[global_i] = ys_off_s[local_i]

                            for fr, x_s, y_s in zip(f_all, xs_sm, ys_sm):
                                row = out_rows.get(fr)
                                if row is not None:
                                    row[1 + idx] = x_s
                                    row[1 + len(tids_local) + idx] = y_s

                            order = np.argsort(f_all)
                            xs_plot = np.array(xs_sm)[order]
                            ys_plot = np.array(ys_sm)[order]
                            series[tid]["x"] = xs_plot.tolist()
                            series[tid]["y"] = ys_plot.tolist()

                        for fr in frames_sorted: w.writerow(out_rows[fr])

                    print(f"[OK] {csv_out}")

                    # Plot RTS
                    plt.figure()
                    ax = plt.gca()
                    _plot_table_poly(ax, TABLE_POLY, edgecolor='orange', linewidth=1.8, facecolor='none', linestyle='-', alpha=0.9, annotate=False, zorder=0)
                    
                    # Puntos P_A y P_B
                    ax.scatter([P_A[0], P_B[0]], [P_A[1], P_B[1]], s=25, c="lightgray", marker="o", zorder=1)

                    if PLOTS_MATCH_IMAGE_Y: ax.invert_yaxis()

                    for tid, d in series.items():
                        if d["x"] and d["y"]: plt.plot(d["x"], d["y"], linewidth=1.2, label=tid)

                    plt.title(title + " (RTS fuera de mesa)"); plt.xlabel("cx (px)"); plt.ylabel("cy (px)")
                    plt.gca().set_aspect("equal", adjustable="box"); plt.grid(True, linestyle="--", alpha=0.3)
                    if len(series) > 0: plt.legend(fontsize=8, ncol=2)

                    ensure_dir(png_out)
                    savefig_force(png_out, bbox_inches="tight", dpi=150)
                    plt.close()
                    print(f"[OK] {png_out}")

            except Exception as e:
                print(f"[WARN] rts_wide {csv_in}: {e}")

        # 3. Generar CSV y Plot RTS (2D)
        rts_csv_path = os.path.join(OUTPUT_DIR, f"{base_prefix}_correction_trajectory_RTS_cam1.csv")
        rts_wide(corr_csv,
                 rts_csv_path,
                 os.path.join(OUTPUT_DIR, f"{base_prefix}_correction_trajectory_RTS_line_cam1.png"),
                 f"{base_prefix} — correction RTS")
        
        # ===================================================================
        # --- AQUÍ ESTÁ LA LLAMADA CLAVE PARA QUE SALGAN LOS WCS 3D ---
        # ===================================================================
        # Pasamos las rutas de los 3 CSVs que acabamos de generar
        self._export_wcs_3d_all(base_prefix, pred_csv, corr_csv, rts_csv_path)

    def merge_and_prune(self, frame_index:int):
        """
        Une tracks muy similares y respeta max_detections eligiendo los mejores.
        Criterios de merge:
        - IoU actual > merge_iou_thr  OR
        - media de distancia de centroides en las últimas K correcciones < merge_dist_thr_px
        Política: se conserva el track con más 'hits' (y más antiguo), se elimina el otro.
        """
        K = int(self.params.get("merge_last_k", 10))
        dthr = float(self.params.get("merge_dist_thr_px", 28.0))
        iou_thr = float(self.params.get("merge_iou_thr", 0.85))
        max_det = int(self.params.get("max_detections", 9999))

        tids = list(self.tracks.keys())
        if len(tids) <= 1:
            return

        # Helper: historial de centroides (últimos K) desde corr_rows
        def _last_centroids(tid, K):
            xs, ys = [], []
            for fr in sorted(self.corr_rows.keys(), reverse=True):
                row = self.corr_rows[fr]
                cxk, cyk = f"{tid}_cx", f"{tid}_cy"
                if cxk in row and cyk in row:
                    try:
                        xs.append(float(row[cxk])); ys.append(float(row[cyk]))
                    except:
                        pass
                    if len(xs) >= K:
                        break
            if not xs:
                # fallback al bbox actual
                b = self.tracks[tid]["kf"].bbox()
                c = centroid_xyxy(b)
                return np.array([c], dtype=float)
            return np.stack([np.array(xs), np.array(ys)], axis=1)

        # 5.1) MERGE por pares
        removed = set()
        for i in range(len(tids)):
            ti = tids[i]
            if ti in removed or ti not in self.tracks: 
                continue
            bi = self.tracks[ti]["kf"].bbox()
            hi = int(self.tracks[ti].get("hits", 0))
            for j in range(i+1, len(tids)):
                tj = tids[j]
                if tj in removed or tj not in self.tracks:
                    continue
                bj = self.tracks[tj]["kf"].bbox()
                hj = int(self.tracks[tj].get("hits", 0))

                similar_now = (iou_xyxy(bi, bj) >= iou_thr)
                similar_hist = False
                if not similar_now and K > 1:
                    ci = _last_centroids(ti, K)
                    cj = _last_centroids(tj, K)
                    L = min(len(ci), len(cj))
                    if L >= 3:
                        d = np.linalg.norm(ci[:L] - cj[:L], axis=1).mean()
                        similar_hist = (d <= dthr)

                if similar_now or similar_hist:
                    # Elige quién se queda: más hits, si empate el más antiguo (menor índice de creación)
                    keep, drop = (ti, tj) if (hi > hj or (hi == hj and ti < tj)) else (tj, ti)
                    removed.add(drop)
                    # Eliminar del diccionario de tracks
                    self.tracks.pop(drop, None)

        # 5.2) PRUNE si excede max_detections (solo Confirmed)
        confirmed = [tid for tid, n in self.tracks.items() if n.get("state") == "Confirmed"]
        if len(confirmed) > max_det:
            # Ranking: más hits, menos misses, on_table primero
            def _score(tid):
                n = self.tracks[tid]
                sc = 1000.0 if n.get("on_table") else 0.0
                sc += 10.0 * float(n.get("hits", 0)) - 2.0 * float(n.get("misses", 0))
                return sc
            ranked = sorted(confirmed, key=_score, reverse=True)
            to_drop = ranked[max_det:]
            for tid in to_drop:
                self.tracks.pop(tid, None)

        # (opcional) log mínimo
        # print(f"[merge_and_prune][{self.class_id}] kept={len(self.tracks)} at frame {frame_index}")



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
                    if row.get("cx")=="" or row.get("cy")=="": continue
                    xs.append(float(row["cx"])); ys.append(float(row["cy"]))
        except FileNotFoundError: return
        plt.figure()

        ax = plt.gca()
        _plot_table_poly(ax, TABLE_POLY, edgecolor='orange', linewidth=1.8, facecolor='none', linestyle='-',
                        alpha=0.9, annotate=False, zorder=0)
        if PLOTS_MATCH_IMAGE_Y:
            ax.invert_yaxis()


        if xs and ys:
            plt.plot(xs,ys,linewidth=1.5); plt.scatter(xs,ys,s=10)
        plt.title(title); plt.xlabel("cx (px)"); plt.ylabel("cy (px)")
        plt.gca().set_aspect("equal",adjustable="box"); plt.grid(True,linestyle="--",alpha=0.3)

        ensure_dir(png_out)
        savefig_force(png_out, bbox_inches="tight", dpi=150)
        #jpg_out = os.path.splitext(png_out)[0] + ".jpg"
        #savefig_force(jpg_out, bbox_inches="tight", dpi=150)
        plt.close()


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
        _plot_table_poly(ax, TABLE_POLY, edgecolor='orange', linewidth=1.8, facecolor='none', linestyle='-',
                        alpha=0.9, annotate=False, zorder=0)
        if PLOTS_MATCH_IMAGE_Y:
            ax.invert_yaxis()


        plt.plot(xs_s,ys_s,linewidth=1.5); plt.scatter(xs_s,ys_s,s=10)
        plt.title(title+" (RTS)"); plt.xlabel("cx (px)"); plt.ylabel("cy (px)")
        plt.gca().set_aspect("equal",adjustable="box"); plt.grid(True,linestyle="--",alpha=0.3)
        
        ensure_dir(png_out)
        savefig_force(png_out, bbox_inches="tight", dpi=150)
        #jpg_out = os.path.splitext(png_out)[0] + ".jpg"
        #savefig_force(jpg_out, bbox_inches="tight", dpi=150)
        plt.close()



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
    """Dibuja SOLO tracks con ID para clases conocidas; Unknown en gris; nada en zona conflictiva.
       Además sombrea ambas zonas conflictivas (principal y cajón) antes de todo."""
    H, W = image_rgb.shape[:2]

    # === 1) Sombreado de zonas conflictivas ===
    # === 1) Sombreado de zonas conflictivas ===
    overlay = image_rgb.copy()
    polys_i32 = [p.astype(np.int32) for p in CONFLICT_ZONES if p is not None]
    cv2.fillPoly(overlay, polys_i32, color=(128,128,128))
    cv2.polylines(image_rgb, polys_i32, isClosed=True, color=(160,160,160), thickness=2)

    # === 1.b) Zonas L/R translúcidas - desactivadas ===
    # === 1.b) Zonas L/R translúcidas ===
    # Pinta las dos zonas de la mesa para depuración (L = verde, R = rojo)
#    image_rgb = draw_translucent_poly(
#        image_rgb,
#        TABLE_ZONE_L,
#        fill_bgr=(0, 255, 0),
#        edge_bgr=(0, 255, 0),
#        alpha=0.15,
#        edge_th=2
#    )
#    image_rgb = draw_translucent_poly(
#        image_rgb,
#        TABLE_ZONE_R,
#        fill_bgr=(0, 0, 255),
#        edge_bgr=(0, 0, 255),
#        alpha=0.15,
#        edge_th=2
#    )



    # === 2) Dibujo habitual de objetos ===
    for obj in od_sorted:
        cid = obj.get("objectClass")
        label = obj.get("id")
        is_known = cid in class_labels.values()

        # Evita dibujar objetos (no persona) dentro de zonas conflictivas
        if cid != 0 and "centroid" in obj and _in_conflict_area(obj["centroid"]):
            continue

        # Para clases conocidas: SOLO si tienen ID
        if is_known and not label:
            continue

        bbox = obj.get("bbox", [])
        if len(bbox) == 4 and all(isinstance(v, (int, float)) for v in bbox):
            x1, y1, x2, y2 = bbox
            if not np.isfinite([x1, y1, x2, y2]).all():
                continue
            if x2 < x1: x1, x2 = x2, x1
            if y2 < y1: y1, y2 = y2, y1
            x1 = int(max(0, min(x1, W-1))); x2 = int(max(0, min(x2, W-1)))
            y1 = int(max(0, min(y1, H-1))); y2 = int(max(0, min(y2, H-1)))
            if x2 <= x1 or y2 <= y1:
                continue
            color = CLASS_COLORS.get(cid, CLASS_COLORS["Unknown"])
            cv2.rectangle(image_rgb, (x1, y1), (x2, y2), color, 2)

        if "centroid" in obj:
            cx, cy = obj["centroid"]
            if np.isfinite([cx, cy]).all():
                cx, cy = int(cx), int(cy)
                cv2.circle(image_rgb, (cx, cy), 5, (255, 0, 0), -1)
                if label:
                    cv2.putText(image_rgb, label, (cx+8, cy-8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                    
    image_rgb = draw_table_edges(image_rgb, TABLE_POLY, color=(0,255,255), thickness=2,
                             show_vertices=True, annotate=True, dashed=False)
    #P_A/P_B
    # Pinta P_A y P_B en gris clarito (para referencia suave)
    for pt in (P_A, P_B):
        x, y = int(pt[0]), int(pt[1])
        cv2.circle(image_rgb, (x, y), 5, (200, 200, 200), -1)
    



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

    # --- NUEVO: listar cada detección con su clase/ID numérico/bbox ---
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
TRACK_META = {}       # SOLO PERSON: track_id -> {"class_id":0,"misses":int,"hits":int,"state":...}
ACTIVE_TRACKERS = {}  # SOLO PERSON: track_id -> KalmanTracker

def track_step(all_k, all_k1, k_idx, k1_idx, person_logger: PersonLoggerExact, class_trackers: dict[int,ClassObjectTracker]):
    """Función orquestadora de predicción + asociación + corrección + gestión de misses"""
    global ACTIVE_TRACKERS, TRACK_META
    dt_real = max(1, k1_idx - k_idx)

    # ---- PERSONA ----
    for tid, tr in ACTIVE_TRACKERS.items():
        tr.set_dt(float(dt_real))
        tr.predict()
    # log de pred si confirmado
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

    # crear si queda libre y hay hueco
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
            # avanzar statePost = statePre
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
        dets_raw = []
        for d in all_k1:
            if d.get("objectClass")==cid and not _in_conflict_area(d.get("centroid", create_centroid(d["bbox"]))):
                dets_raw.append({
                    "bbox": list(map(float, d["bbox"])),
                    "centroid": d.get("centroid", create_centroid(d["bbox"])),
                    "_src": d,  # <-- REFERENCIA AL DICCIONARIO ORIGINAL EN frames_all[k1_idx]["od"]
                })

        # --- NMS SOLO para {3,5,12,26,27} ---
        if cid in BOARD_CLASSES:
            thr = float(CLASS_PARAMS[cid].get("nms_iou_thr", 1.0))
            dets_c = nms_iou_dicts(dets_raw, iou_thr=thr)  # conserva "_src"
        else:
            dets_c = dets_raw

        cot.update(dets_c, dt=float(dt_real), frame_index=int(k1_idx))

        # --- MERGE & PRUNE (solo 3,5,12,26,27) ---
        if cid in BOARD_CLASSES:
            cot.merge_and_prune(frame_index=int(k1_idx))

        # RE-activar la inyección de fantasmas SOLO si el tid no está ya en all_k1
        cot.inject_draw_labels(all_k1)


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
        plt.clf(); plt.imshow(rgb); plt.axis('off')
        plt.title(f"Frame {frame_index}", fontsize=10, color='black')
        plt.pause(pause)
        # === Guardar frame con overlay ===
        out_dir = os.path.join(OUTPUT_DIR, "frames_overlay")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"{frame_index:06d}.png")
        cv2.imwrite(out_path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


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

    # 2) Leer 1 imagen de referencia para (W,H)
    probe_img_path = os.path.join(path_imgs, f"{frame_indices[0]:06d}.png")
    probe = cv2.imread(probe_img_path)
    img_h = img_w = None
    if probe is not None:
        img_h, img_w = probe.shape[:2]
        print(f"[DEBUG] Imagen de referencia: W={img_w}, H={img_h}")
    else:
        print(f"[WARN] No se pudo abrir {probe_img_path}. Se normaliza bbox sin recorte a imagen.")

    # 3) Pre-procesado (unificar bbox + centroides)
    print("--- Pre-procesamiento ---")
    for i in range(len(frames_all)):
        frames_all[i]["od"] = process_object_detections(frames_all[i].get("od", []), i, img_w, img_h)
    print("--- OK ---")


    # 3bis) Calcular DENSITY REGIONS en toda la secuencia (igual que en analyse_cam1_20251119)
    by_class = collect_centroids_all_frames(frames_all)
    density_zones_by_class = detect_density_zones_by_class(
        by_class,
        min_frame=DENSITY_MIN_FRAME,
        radius_px=DENSITY_RADIUS_PX,
        min_points=DENSITY_MIN_POINTS,
        exclude_ids=DENSITY_EXCLUDE_IDS,
    )

    print("\n[DENSITY] Zonas de alta densidad (para freeze por región):")
    for cid in sorted(density_zones_by_class.keys()):
        zones = density_zones_by_class[cid]
        print(f"  CLASS {cid}: {len(zones)} zona(s)")
        for i, z in enumerate(zones):
            cx, cy = z["center"]
            n = z["n_points"]
            print(f"    Z{i+1}: centro≈({cx:.1f},{cy:.1f}) px | n={n} pts")

    
    # --- Auto-tune coste INICIAL (solo 3,5,12,26,27) ---
    if AUTO_TUNE_COST:
        table_diag = _table_diag_px(TABLE_POLY)
        default_max_d = 0.45 * table_diag  # normalización ligada a la mesa

        # Valores por defecto razonables para cost_alpha
        def _default_alpha(cid):
            return 0.60 if cid in (5, 26, 27) else 0.50  # rígidos vs. flexibles/pequeños

        for cid in (3, 5, 12, 26, 27):
            cp = CLASS_PARAMS[cid]

            # cost_alpha
            if AUTO_TUNE_FORCE_OVERWRITE or ('cost_alpha' not in cp):
                cp['cost_alpha'] = _default_alpha(cid)

            # cost_max_d desde geometría del tablero
            if AUTO_TUNE_FORCE_OVERWRITE or ('cost_max_d' not in cp) or (float(cp.get('cost_max_d', -1)) <= 0):
                cp['cost_max_d'] = float(default_max_d)

            # cost_kx desde datos reales (fallback=1.0)
            if AUTO_TUNE_FORCE_OVERWRITE or ('cost_kx' not in cp):
                cp['cost_kx'] = _estimate_kx_from_motion(frames_all, cid)

        # Log de lo aplicado
        print("[AUTO-TUNE] Parametrización de coste:")
        for cid in (3, 5, 12, 26, 27):
            cp = CLASS_PARAMS[cid]
            print(f"  - {CLASS_ID_PREFIX[cid]}: alpha={cp['cost_alpha']:.2f}, "
                  f"max_d={cp['cost_max_d']:.1f}, kx={cp['cost_kx']:.2f}")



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



    # 5) Crear gestores por clase (objetos de mesa) + inyectar density regions
    class_trackers = {}
    for cid in OBJECT_CLASS_IDS:
        cot = ClassObjectTracker(cid, CLASS_PARAMS[cid])
        cot.density_regions = density_zones_by_class.get(cid, [])
        class_trackers[cid] = cot



    # 6) Tracking hacia adelante
    print("\n--- Tracking ---")
    for i in range(len(frame_indices)-1):
        k_idx  = frame_indices[i]
        k1_idx = frame_indices[i+1]
        if not (0<=k_idx<len(frames_all) and 0<=k1_idx<len(frames_all)): continue
        all_k  = frames_all[k_idx].get("od", [])
        all_k1 = frames_all[k1_idx].get("od", [])

        # etiqueta pred de persona (para debug visual)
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
        base_prefix = CLASS_ID_PREFIX[cid]  # e.g., "ID_04"
        cot.export_wide_csvs_and_plots(base_prefix)

# =========================
# ENTRY POINT
# =========================
if __name__ == '__main__':
    # RUTAS / PARÁMETROS (ajusta si hace falta):
    route_json_OD   = r"C:/TFGRepos/tfg_kalmanFilter/DATA/EYEFUL/EYEFULDB-labeling/pred_JSON/C013_AMC-20230414/TAB-101748/cam1_KZ1/20230414-101748-C013_AMC-TAB-0000-cam1_KZ1-OD.json"
    route_json_imag = r"C:/TFGRepos/tfg_kalmanFilter/DATA/EYEFUL/EYEFULDB-DIST-INSERT/C013_AMC-20230414/TAB-101748/cam1_KZ1/rgb-l"
    k_inicial = 0
    k_final   = 3500
    n_k       = 10
    pause     = 0.000000001
    #K para vasos : 2700 -3500

    #
    frame_indices = list(range(k_inicial, k_final+1, n_k))
    print("Frames to be analyzed:", frame_indices)

    # === INICIALIZAR WCS CAM1 ===
    try:
        UV2WCS_CAM1 = UVToWCS(CAM1_YAML, CAM1_ROOM, CAM1_CAMERA, CAM1_MEAS_UNITS)
        print("[WCS] UVToWCS_CAM1 inicializado.")
        
        if frame_indices:
            
            # --- CORRECCIÓN CRÍTICA: ANCLAJE AL FRAME 3000 ---
            # Si el Frame 3000 está en la lista de frames a analizar, úsalo.
            # Si no, usa el primer frame (aunque es menos estable).
            ANCHOR_FRAME = 3000
            
            if ANCHOR_FRAME in frame_indices:
                ref_frame = ANCHOR_FRAME
            elif frame_indices:
                ref_frame = frame_indices[0] # Usa el primer frame como fallback
            else:
                print("[WARN] No hay frames en el rango. No se calcula WCS de la mesa.")
                ref_frame = None

            if ref_frame is not None:
                print(f"[WCS-INIT] Calculando mesa WCS Híbrida anclada en el Frame {ref_frame}...")
                init_table_wcs_HYBRID_ANCHOR(ref_frame) 
            
    except Exception as e:
        # Esto capturará cualquier fallo general en la inicialización WCS
        print(f"[WARN] Fallo init WCS cam1 (general): {e}")
        UV2WCS_CAM1 = None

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
