import os
import sys
import cv2
import yaml
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import types
from typing import Union
from matplotlib.patches import Polygon as MplPolygon

# =====================================================================
# === STUB DE STEREOLABS ===
# =====================================================================
if 'stereolabs_tools' not in sys.modules:
    st = types.ModuleType('stereolabs_tools')
    class HumanJointsData: pass
    st.HumanJointsData = HumanJointsData
    sys.modules['stereolabs_tools'] = st

# =====================================================================
# --- CLASES DE CALIBRACIÓN ---
# =====================================================================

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

# =====================================================================
# --- PARÁMETROS CAM2 ---
# =====================================================================

OUTPUT_ROOT = "a_20251130_table_cam2_uv_wcs"

CAM2_DEPTH_DIR = r"C:\TFGRepos\tfg_kalmanFilter\DATA\EYEFUL\EYEFULDB-DIST-SPLIT\C013_AMC-20230414\TAB-101748\cam2_KR1\depth"
CAM2_RGB_DIR   = r"C:\TFGRepos\tfg_kalmanFilter\DATA\EYEFUL\EYEFULDB-DIST-SPLIT\C013_AMC-20230414\TAB-101748\cam2_KR1\rgb"
CAM2_YAML      = r"C:\TFGRepos\GEINTRA_cameras_tools\geintra_cameras_tools\calibration_files\calibration_URJC_apartment.yaml"

CAM2_ROOM = "Kitchen"
CAM2_CAMERA = "cam2" 
CAM2_MEAS_UNITS = "mm"

# Polígono TABLE_POLY_2---DEFINITIVAS PARA ANÁLISIS
TABLE_POLY_2 = np.array([
    [705.0, 445.0],     # V0
    [454.0, 460.0],     # V1
    [510.0, 290.0],     # V2
    [667.0, 290.0]     # V3
], dtype=np.float32)

UV2WCS_CAM2 = None
TABLE_WCS_POLY = None

# =====================================================================
# --- FUNCIONES DE CÁLCULO ---
# =====================================================================

def rectify_polygon_geometry(raw_wcs: np.ndarray) -> np.ndarray:
    raw_wcs = np.array(raw_wcs, dtype=np.float32)
    if len(raw_wcs) < 4: return raw_wcs
    p0, p1, p2, p3 = raw_wcs
    target_y = (p2[1] + p3[1]) / 2.0
    
    p2_xz = np.array([p2[0], p2[2]])
    p3_xz = np.array([p3[0], p3[2]])
    p0_xz = np.array([p0[0], p0[2]])
    p1_xz = np.array([p1[0], p1[2]])

    vec_base = p2_xz - p3_xz
    width = np.linalg.norm(vec_base)
    if width == 0: return raw_wcs 
    
    unit_base = vec_base / width
    unit_depth = np.array([-unit_base[1], unit_base[0]])
    
    check_vec = p0_xz - p3_xz
    if np.dot(check_vec, unit_depth) < 0:
        unit_depth = -unit_depth

    dist_0 = np.dot(p0_xz - p3_xz, unit_depth)
    dist_1 = np.dot(p1_xz - p2_xz, unit_depth)
    max_depth = max(dist_0, dist_1, 100.0) 

    new_v3 = np.array([p3_xz[0], target_y, p3_xz[1]])
    v2_xz_calc = p3_xz + unit_base * width
    new_v2 = np.array([v2_xz_calc[0], target_y, v2_xz_calc[1]])
    v0_xz_calc = p3_xz + unit_depth * max_depth
    new_v0 = np.array([v0_xz_calc[0], target_y, v0_xz_calc[1]])
    v1_xz_calc = v2_xz_calc + unit_depth * max_depth
    new_v1 = np.array([v1_xz_calc[0], target_y, v1_xz_calc[1]])
    
    return np.array([new_v0, new_v1, new_v2, new_v3], dtype=np.float32)


def init_table_wcs_polygon(ref_frame_index: int):
    global TABLE_WCS_POLY, UV2WCS_CAM2
    if UV2WCS_CAM2 is None: return

    depth_path = os.path.join(CAM2_DEPTH_DIR, f"{int(ref_frame_index):06d}.png")
    if not os.path.exists(depth_path):
        print(f"[WARN] Depth missing: {depth_path}")
        return

    depth_map = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    if depth_map is None: return

    depth_patch = depth_map.copy()
    h_map, w_map = depth_patch.shape
    raw_pts = []

    for u_float, v_float in TABLE_POLY_2:
        u, v = int(round(u_float)), int(round(v_float))
        u = max(0, min(u, w_map - 1))
        v = max(0, min(v, h_map - 1))

        if depth_patch[v, u] <= 0:
            r = 3
            y1, y2 = max(0, v-r), min(h_map, v+r+1)
            x1, x2 = max(0, u-r), min(w_map, u+r+1)
            neighborhood = depth_patch[y1:y2, x1:x2]
            valid_vals = neighborhood[neighborhood > 0]
            if len(valid_vals) > 0:
                depth_patch[v, u] = np.median(valid_vals)

        wcs = UV2WCS_CAM2.uv_to_wcs([(float(u), float(v))], depth_patch)
        if wcs is not None and len(wcs) > 0:
            raw_pts.append(wcs[0])
        else:
            raw_pts.append(np.array([0.0, 0.0, 0.0]))

    if len(raw_pts) < 4: return
    TABLE_WCS_POLY = rectify_polygon_geometry(raw_pts)


# =====================================================================
# --- FUNCION DE ROTACIÓN VISUAL (LA CLAVE) ---
# =====================================================================

def rotate_points_around_x(points, angle_deg):
    """
    Rota puntos 3D alrededor del eje X para efectos visuales.
    """
    theta = np.radians(angle_deg)
    c, s = np.cos(theta), np.sin(theta)
    Rx = np.array([
        [1, 0,  0],
        [0, c, -s],
        [0, s,  c]
    ])
    rotated_points = np.dot(points, Rx.T)
    return rotated_points

# =====================================================================
# --- PLOTEO ---
# =====================================================================

def plot_uv_polygon(poly_uv, output_path):
    fig, ax = plt.subplots(figsize=(10, 8))
    polygon = MplPolygon(poly_uv, closed=True, edgecolor='blue', facecolor='lightblue', alpha=0.5, linewidth=2)
    ax.add_patch(polygon)
    
    for i, (u, v) in enumerate(poly_uv):
        ax.text(u + 15, v, f'V{i}', color='black', fontsize=12)
        ax.scatter(u, v, c='red', s=40)
        
    u_min, v_min = np.min(poly_uv, axis=0)
    u_max, v_max = np.max(poly_uv, axis=0)
    margin = 50
    ax.set_xlim(u_min - margin, u_max + margin)
    ax.set_ylim(v_min - margin, v_max + margin)
    ax.invert_yaxis()
    ax.set_title("1. Polígono UV CAM2")
    ax.grid(True)
    plt.savefig(output_path)
    plt.close()
    print(f"✅ Imagen UV guardada: {output_path}")

def plot_uv_on_rgb(poly_uv, frame_index, rgb_dir, output_path):
    rgb_path = os.path.join(rgb_dir, f"{int(frame_index):06d}.png")
    if not os.path.exists(rgb_path):
        rgb_path = os.path.join(rgb_dir, f"{int(frame_index):06d}.jpg")
    
    if os.path.exists(rgb_path):
        img = cv2.imread(rgb_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        fig, ax = plt.subplots(figsize=(12, 9))
        ax.imshow(img_rgb)
        polygon = MplPolygon(poly_uv, closed=True, edgecolor='yellow', facecolor='yellow', alpha=0.3, linewidth=3)
        ax.add_patch(polygon)
        for i, (u, v) in enumerate(poly_uv):
            ax.text(u+10, v, f'V{i}', color='white', fontsize=12, fontweight='bold', bbox=dict(facecolor='black', alpha=0.5))
            ax.scatter(u, v, c='red', s=60)
        ax.set_title(f"2. UV sobre RGB (Frame {frame_index})")
        ax.axis('off')
        plt.savefig(output_path)
        plt.close()
        print(f"✅ Imagen RGB guardada: {output_path}")

def plot_wcs_polygon_rotated(poly_wcs, output_path):
    """
    Pinta el polígono 3D APLICANDO ROTACIÓN VISUAL (-90º en X).
    """
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')

    # --- APLICAMOS LA ROTACIÓN VISUAL AQUÍ ---
    # Rotamos -90 grados para que la profundidad (Z) se convierta en el suelo plano
    poly_rot = rotate_points_around_x(poly_wcs, -90)

    X = poly_rot[:, 0]
    Y = poly_rot[:, 1]
    Z = poly_rot[:, 2]

    # Dibuja contorno
    poly_closed = np.vstack((poly_rot, poly_rot[0])) 
    ax.plot(poly_closed[:, 0], poly_closed[:, 1], poly_closed[:, 2], 
            color='purple', linewidth=2, marker='o')
    
    # Relleno
    verts = [list(zip(X, Y, Z))]
    poly_3d = Poly3DCollection(verts, alpha=0.4, facecolor='violet', edgecolor='purple')
    ax.add_collection3d(poly_3d)

    # Texto (mostrando coordenadas visuales o reales según prefieras, aquí muestro las rotadas para referencia visual)
    for i in range(len(poly_rot)):
        ax.text(X[i], Y[i], Z[i], f'V{i}', color='black', fontsize=10)
        
    ax.set_xlabel('X (Visual Lateral)')
    ax.set_ylabel('Y (Visual Profundidad)')
    ax.set_zlabel('Z (Visual Altura)')
    ax.set_title("3. WCS Polígono CAM2 (Rotado -90º en X para visualizar)")

    # Ajustar límites
    all_pts = poly_rot
    max_range = (np.max(all_pts) - np.min(all_pts)) / 2.0
    mid_x, mid_y, mid_z = np.mean(all_pts, axis=0)
    
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    ax.view_init(elev=20, azim=-60)
    
    plt.savefig(output_path)
    plt.close()
    print(f"✅ Imagen WCS Rotada guardada: {output_path}")

# =====================================================================
# --- MAIN ---
# =====================================================================

def main():
    global UV2WCS_CAM2, TABLE_WCS_POLY
    
    FRAME_INDEX = 1000
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    print(f"Carpeta de salida: {OUTPUT_ROOT}")

    # 1. Plot UV
    plot_uv_polygon(TABLE_POLY_2, os.path.join(OUTPUT_ROOT, "table_poly_cam2_uv.png"))

    # 2. Plot RGB
    plot_uv_on_rgb(TABLE_POLY_2, FRAME_INDEX, CAM2_RGB_DIR, os.path.join(OUTPUT_ROOT, "table_poly_cam2_rgb.png"))
    
    # 3. Init WCS
    print("\nInicializando WCS CAM2...")
    try:
        UV2WCS_CAM2 = UVToWCS(CAM2_YAML, CAM2_ROOM, CAM2_CAMERA, CAM2_MEAS_UNITS)
    except Exception as e:
        print(f"Error fatal init WCS: {e}"); return

    # 4. Calc Polygon
    init_table_wcs_polygon(FRAME_INDEX)
    
    if TABLE_WCS_POLY is not None:
        # 5. Plot WCS ROTADO -90º
        plot_wcs_polygon_rotated(TABLE_WCS_POLY, os.path.join(OUTPUT_ROOT, "table_poly_cam2_wcs.png"))
    else:
        print("Error: No se pudo calcular el polígono WCS.")

if __name__ == "__main__":
    main()