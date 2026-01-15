import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import cv2
import yaml
import os
import sys

# ==========================================
# CONFIGURACIÓN
# ==========================================
CAM1_YAML = r"C:\TFGRepos\GEINTRA_cameras_tools\geintra_cameras_tools\calibration_files\calibration_URJC_apartment.yaml"
CAM1_DEPTH_DIR = r"C:\TFGRepos\tfg_kalmanFilter\DATA\EYEFUL\EYEFULDB-DIST-INSERT\C013_AMC-20230414\TAB-101748\cam1_KZ1\depth"
FRAME_INDEX = 4000  # Frame de referencia

CAM1_ROOM = "Kitchen"
CAM1_CAMERA = "cam1"
CAM1_MEAS_UNITS = "mm"

TABLE_POLY = np.array([
    [1055, 386],    # V0
    [1251, 435],    # V1
    [992, 674],     # V2
    [773, 576]      # V3
], dtype=np.float32)

# ==========================================
# CLASES DE CALIBRACIÓN
# ==========================================
class CalibrationProcessing:
    def read_yaml(self, yaml_file, room=None, camera=None, intrinsics=True, extrinsics=True):
        if not os.path.exists(yaml_file): raise FileNotFoundError(f"Falta YAML: {yaml_file}")
        with open(yaml_file, 'r') as file: data = yaml.load(file, Loader=yaml.FullLoader)
        output = []
        cam_data = data[room][camera] if (room and camera) else data
        if intrinsics:
            intr = cam_data.get('intrinsic', {})
            vals = self._get_vals(intr) or self._get_vals(intr.get('color', {})) or self._get_vals(intr.get('left_cam', {}))
            if not vals: raise ValueError("No se encontraron intrínsecos.")
            output.append(vals)
        if extrinsics:
            output.extend([cam_data['rotation'], cam_data['translation']])
        return output
    def _get_vals(self, d):
        return [float(d[k]) for k in ['fx','fy','cx','cy']] if d and 'fx' in d else None

class UVToWCS:
    def __init__(self, yaml_file, room, camera, units='mm'):
        cp = CalibrationProcessing()
        intr = cp.read_yaml(yaml_file, room, camera, True, False)[0]
        self.fx, self.fy, self.cx, self.cy = intr
        self.extrinsics = cp.read_yaml(yaml_file, room, camera, False, True)
        self.units = units

    def uv_to_wcs(self, pixels, depth_map):
        u, v = int(pixels[0][0]), int(pixels[0][1])
        h, w = depth_map.shape
        u, v = np.clip(u, 0, w-1), np.clip(v, 0, h-1)
        z = depth_map[v, u]
        if z <= 0: return None
        
        x_c = (u - self.cx) * z / self.fx
        y_c = (v - self.cy) * z / self.fy
        p_ccs = np.array([x_c, y_c, z])

        factor = 1000 if self.units == 'mm' else 1
        p_ccs = p_ccs / factor
        
        R = np.vstack((self.extrinsics[0], [0,0,0]))
        T = np.append(np.array(self.extrinsics[1]).reshape(3,1), [[1]], axis=0)
        H = np.hstack((R, T))
        
        p_hom = np.append(p_ccs, 1)
        p_wcs = p_hom @ H.T 
        return p_wcs[:-1] * factor

# ==========================================
# LÓGICA DE RECONSTRUCCIÓN
# ==========================================

def get_raw_wcs_points(converter, depth_map, poly_2d):
    wcs_points = []
    depth_patch = depth_map.copy()
    for u_f, v_f in poly_2d:
        u, v = int(round(u_f)), int(round(v_f))
        if depth_patch[v,u] <= 0:
            patch = depth_patch[max(0,v-3):v+4, max(0,u-3):u+4]
            valid = patch[patch > 0]
            if len(valid) > 0: depth_patch[v,u] = np.median(valid)
        p = converter.uv_to_wcs([(u, v)], depth_patch)
        if p is not None: wcs_points.append(p)
        else: wcs_points.append(np.array([0,0,0]))
    return np.array(wcs_points)

def rectify_polygon_geometry(raw_wcs):
    p0, p1, p2, p3 = raw_wcs
    
    # 1. Aplanar Y (Promedio V2, V3)
    target_y = (p2[1] + p3[1]) / 2.0
    
    p2_xz = np.array([p2[0], p2[2]])
    p3_xz = np.array([p3[0], p3[2]])
    p0_xz = np.array([p0[0], p0[2]])
    p1_xz = np.array([p1[0], p1[2]])

    # 2. Vector base (V3 -> V2)
    vec_base = p2_xz - p3_xz
    width = np.linalg.norm(vec_base)
    if width == 0: return raw_wcs
    unit_base = vec_base / width
    
    # 3. Vector perpendicular
    unit_depth = np.array([-unit_base[1], unit_base[0]])
    check_vec = p0_xz - p3_xz
    if np.dot(check_vec, unit_depth) < 0: unit_depth = -unit_depth

    # 4. Profundidad máxima
    dist_0 = np.dot(p0_xz - p3_xz, unit_depth)
    dist_1 = np.dot(p1_xz - p2_xz, unit_depth)
    max_depth = max(dist_0, dist_1, 100.0)
    
    print(f"\n--- PARAMETROS CALCULADOS ---")
    print(f"Ancho (V3->V2): {width:.1f} mm")
    print(f"Profundidad   : {max_depth:.1f} mm")
    print(f"Altura Y      : {target_y:.1f} mm")

    # 5. Reconstruir
    new_v3 = np.array([p3_xz[0], target_y, p3_xz[1]])
    
    v2_xz_calc = p3_xz + unit_base * width
    new_v2 = np.array([v2_xz_calc[0], target_y, v2_xz_calc[1]])
    
    v0_xz_calc = p3_xz + unit_depth * max_depth
    new_v0 = np.array([v0_xz_calc[0], target_y, v0_xz_calc[1]])
    
    v1_xz_calc = v2_xz_calc + unit_depth * max_depth
    new_v1 = np.array([v1_xz_calc[0], target_y, v1_xz_calc[1]])
    
    return np.array([new_v0, new_v1, new_v2, new_v3])

# ==========================================
# MAIN
# ==========================================
def main():
    img_name = f"{FRAME_INDEX:06d}.png"
    depth_path = os.path.join(CAM1_DEPTH_DIR, img_name)
    if not os.path.exists(depth_path):
        depth_path = depth_path.replace(".png", ".jpg")
    
    if not os.path.exists(depth_path):
        print(f"ERROR: No imagen {depth_path}")
        return

    depth_map = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    try:
        converter = UVToWCS(CAM1_YAML, CAM1_ROOM, CAM1_CAMERA, CAM1_MEAS_UNITS)
    except Exception as e:
        print(f"Error calibración: {e}")
        return

    # 1. Obtener puntos
    raw_wcs = get_raw_wcs_points(converter, depth_map, TABLE_POLY)
    rectified_wcs = rectify_polygon_geometry(raw_wcs)

    # === IMPRESIÓN DE COORDENADAS SOLICITADA ===
    print("\n" + "="*50)
    print("COORDENADAS WCS SIN CORREGIR (RAW - X, Y, Z)")
    print("==================================================")
    for i, p in enumerate(raw_wcs):
        print(f"V{i}: [{p[0]:8.2f}, {p[1]:8.2f}, {p[2]:8.2f}] mm")

    print("\n" + "="*50)
    print("COORDENADAS WCS CORREGIDAS (RECTIFIED - X, Y, Z)")
    print("==================================================")
    for i, p in enumerate(rectified_wcs):
        print(f"V{i}: [{p[0]:8.2f}, {p[1]:8.2f}, {p[2]:8.2f}] mm")
    print("="*50 + "\n")
    # ===========================================

    # 3. Visualizar
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')

    raw_loop = np.vstack([raw_wcs, raw_wcs[0]])
    ax.plot(raw_loop[:,0], raw_loop[:,1], raw_loop[:,2], c='blue', ls='--', lw=1, label='Raw')
    ax.scatter(raw_wcs[:,0], raw_wcs[:,1], raw_wcs[:,2], c='red', s=30)

    rect_loop = np.vstack([rectified_wcs, rectified_wcs[0]])
    ax.plot(rect_loop[:,0], rect_loop[:,1], rect_loop[:,2], c='green', lw=3, label='Rectificada')
    
    for i, p in enumerate(rectified_wcs):
        ax.text(p[0], p[1], p[2], f" V{i}", color='green', weight='bold')

    ax.set_xlabel('X (mm)')
    ax.set_ylabel('Y (mm)')
    ax.set_zlabel('Z (mm)')
    ax.set_title(f'Mesa Frame {FRAME_INDEX}')
    
    # Corrección NumPy 2.0 aplicada aquí
    all_p = np.vstack([raw_wcs, rectified_wcs])
    max_range = np.array([np.ptp(all_p[:,0]), np.ptp(all_p[:,1]), np.ptp(all_p[:,2])]).max() / 2.0
    
    mid_x = (all_p[:,0].max()+all_p[:,0].min()) * 0.5
    mid_y = (all_p[:,1].max()+all_p[:,1].min()) * 0.5
    mid_z = (all_p[:,2].max()+all_p[:,2].min()) * 0.5
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)

    plt.legend()
    plt.show()

if __name__ == "__main__":
    main()