import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import cv2
import yaml
import os
import sys

# ==========================================
# CONFIGURACIÓN (VERIFICA TUS RUTAS)
# ==========================================
CAM1_YAML = r"C:\TFGRepos\GEINTRA_cameras_tools\geintra_cameras_tools\calibration_files\calibration_URJC_apartment.yaml"
CAM1_DEPTH_DIR = r"C:\TFGRepos\tfg_kalmanFilter\DATA\EYEFUL\EYEFULDB-DIST-INSERT\C013_AMC-20230414\TAB-101748\cam1_KZ1\depth"
FRAME_INDEX = 2000  # Probamos solo con el primer frame

CAM1_ROOM = "Kitchen"
CAM1_CAMERA = "cam1"  # Asegúrate que coincida con la clave en tu YAML
CAM1_MEAS_UNITS = "mm"

# Coordenadas exactas de tu TABLE_POLY
TABLE_POLY = np.array([
    [1059, 389],    # V0
    [1251, 436],    # V1
    [988, 670],     # V2
    [780, 577]      # V3
], dtype=np.float32)


# ==========================================
# CLASES DE CALIBRACIÓN (ROBUSTAS)
# ==========================================
class CalibrationProcessing:
    def read_yaml(self, yaml_file, room=None, camera=None, intrinsics=True, extrinsics=True):
        if not os.path.exists(yaml_file):
            raise FileNotFoundError(f"No se encuentra el YAML: {yaml_file}")
            
        with open(yaml_file, 'r') as file:
            data = yaml.load(file, Loader=yaml.FullLoader)
        
        output = []
        
        # Localizar el nodo de la cámara
        if room is not None and camera is not None:
            try:
                cam_data = data[room][camera]
            except KeyError:
                raise KeyError(f"No se encontró la cámara '{camera}' en la habitación '{room}' del YAML.")
        else:
            cam_data = data

        if intrinsics:
            intr_node = cam_data.get('intrinsic', {})
            
            # Búsqueda Robusta:
            # 1. Intentar leer directamente (formato simple)
            vals = self._extract_vals(intr_node)
            
            # 2. Si falla, intentar leer dentro de 'color' (formato RealSense)
            if vals is None:
                vals = self._extract_vals(intr_node.get('color', {}))
            
            # 3. Si falla, intentar leer dentro de 'left_cam' (formato ZED)
            if vals is None:
                vals = self._extract_vals(intr_node.get('left_cam', {}))
                
            if vals is None:
                raise ValueError(f"Estructura de intrínsecos no reconocida en {yaml_file}. Se buscó fx, fy, cx, cy.")
            
            output.append(vals)

        if extrinsics:
            try:
                R = cam_data['rotation']
                t = cam_data['translation']
                output.extend([R, t])
            except KeyError:
                raise KeyError("No se encontraron 'rotation' o 'translation' en el YAML.")
                
        return output

    def _extract_vals(self, node):
        """Intenta extraer fx, fy, cx, cy de un diccionario."""
        if not node: return None
        # A veces se llaman fx, fy...
        if 'fx' in node and 'cx' in node:
            return [float(node['fx']), float(node['fy']), float(node['cx']), float(node['cy'])]
        return None

class UVToXYZ:
    def __init__(self, yaml_file, room, camera):
        self.yaml_file, self.room, self.camera = yaml_file, room, camera
        self.load_calibration()
        
    def load_calibration(self):
        cp = CalibrationProcessing()
        # Esto devolverá [[fx, fy, cx, cy]]
        intrinsics = cp.read_yaml(self.yaml_file, self.room, self.camera, True, False)
        self.fx, self.fy, self.cx, self.cy = intrinsics[0]
        print(f"Intrínsecos cargados: fx={self.fx}, cx={self.cx}")

    def uv_to_xyz(self, pixels, depth_map):
        pixels = np.array(pixels)
        # Asegurar que pixels no esté vacío
        if pixels.size == 0: return np.array([])

        u, v = pixels[:, 0].astype(int), pixels[:, 1].astype(int)
        
        # Check bounds
        h, w = depth_map.shape
        u = np.clip(u, 0, w-1)
        v = np.clip(v, 0, h-1)
        
        z = depth_map[v, u]
        
        # Evitar división por cero si fx es None (aunque la carga robusta debería evitarlo)
        if self.fx is None or self.cx is None:
            raise ValueError("Error crítico: Intrínsecos (fx, cx) son None. Falló la carga del YAML.")

        x = (u - self.cx) * z / self.fx
        y = (v - self.cy) * z / self.fy
        return np.stack((x, y, z), axis=-1)

class DefCoordSystem:
    def __init__(self, yaml_file, room, camera):
        self.extrinsics = CalibrationProcessing().read_yaml(yaml_file, room, camera, False, True)
        
    def convert_points_to_WCS(self, points, units='mm'):
        factor = 1000 if units == 'mm' else 1
        points = np.array(points) / factor
        
        rot, trans = self.extrinsics
        R = np.vstack((rot, [0, 0, 0]))
        T = np.append(np.array(trans).reshape(3,1), [[1]], axis=0)
        H = np.hstack((R, T))
        
        # Transform: p_WCS = p_CCS * H^T (Inversa de la vista) o directo dependiendo def.
        # Usando la lógica de tu script principal:
        ones = np.ones((points.shape[0], 1))
        points_hom = np.hstack((points, ones))
        
        # NOTA: En tu script principal usabas H.T. Mantenemos esa convención.
        points_wcs = points_hom @ H.T
        
        return points_wcs[:, :-1] * factor

class UVToWCS:
    def __init__(self, yaml_file, room, camera, units='mm'):
        self.uv2xyz = UVToXYZ(yaml_file, room, camera)
        self.coord_sys = DefCoordSystem(yaml_file, room, camera)
        self.units = units
    def uv_to_wcs(self, pixels, depth_map):
        xyz = self.uv2xyz.uv_to_xyz(pixels, depth_map)
        return self.coord_sys.convert_points_to_WCS(xyz, self.units)

# ==========================================
# LÓGICA PRINCIPAL
# ==========================================

def get_robust_wcs_polygon(uv2wcs, depth_map, poly_2d):
    """
    Obtiene coordenadas WCS aplicando filtro de mediana si la profundidad es 0.
    """
    wcs_points = []
    h_map, w_map = depth_map.shape
    depth_patch = depth_map.copy() 

    print(f"\n--- Analizando {len(poly_2d)} vértices ---")

    for i, (u_float, v_float) in enumerate(poly_2d):
        u, v = int(round(u_float)), int(round(v_float))
        u = max(0, min(u, w_map - 1))
        v = max(0, min(v, h_map - 1))

        val = depth_patch[v, u]
        print(f"V{i} ({u}, {v}) -> Profundidad RAW: {val}", end="")

        if val <= 0:
            print(" [BAD] -> Buscando vecinos...", end="")
            r = 3
            y1, y2 = max(0, v-r), min(h_map, v+r+1)
            x1, x2 = max(0, u-r), min(w_map, u+r+1)
            neighborhood = depth_patch[y1:y2, x1:x2]
            valid_vals = neighborhood[neighborhood > 0]
            
            if len(valid_vals) > 0:
                new_val = np.median(valid_vals)
                depth_patch[v, u] = new_val
                print(f" CORREGIDO a: {new_val}")
            else:
                print(" ERROR: Vecinos inválidos.")
        else:
            print(" [OK]")

        wcs = uv2wcs.uv_to_wcs([(float(u), float(v))], depth_patch)
        if wcs is not None and len(wcs) > 0:
            wcs_points.append(wcs[0])
    
    return np.array(wcs_points)

def main():
    # 1. Buscar imagen
    img_name = f"{FRAME_INDEX:06d}.png"
    depth_path = os.path.join(CAM1_DEPTH_DIR, img_name)
    
    if not os.path.exists(depth_path):
        # Intentar jpg
        depth_path = depth_path.replace(".png", ".jpg")
        if not os.path.exists(depth_path):
            print(f"[ERROR] No se encuentra imagen: {depth_path}")
            return

    print(f"Cargando frame: {depth_path}")
    depth_map = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    
    if depth_map is None:
        print("[ERROR] No se pudo leer la imagen.")
        return

    # 2. Inicializar
    try:
        converter = UVToWCS(CAM1_YAML, CAM1_ROOM, CAM1_CAMERA, CAM1_MEAS_UNITS)
    except Exception as e:
        print(f"[ERROR CRÍTICO] Fallo carga calibración: {e}")
        return

    # 3. Obtener Polígono
    try:
        wcs_poly = get_robust_wcs_polygon(converter, depth_map, TABLE_POLY)
    except Exception as e:
        print(f"[ERROR] Fallo cálculo WCS: {e}")
        return

    if len(wcs_poly) < 3:
        print("Pocos puntos validos.")
        return

    print("\nCoordenadas WCS Resultantes (X, Y, Z):")
    print(wcs_poly)

    # 4. Visualizar
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')

    plot_poly = np.vstack([wcs_poly, wcs_poly[0]])
    xs, ys, zs = plot_poly[:, 0], plot_poly[:, 1], plot_poly[:, 2]

    ax.plot(xs, ys, zs, color='b', linewidth=2, label='Mesa WCS (Raw)')
    ax.scatter(xs, ys, zs, color='r', s=50)

    for i, (x, y, z) in enumerate(wcs_poly):
        ax.text(x, y, z, f" V{i}", color='black')

    ax.set_xlabel('X (mm)')
    ax.set_ylabel('Y (mm)')
    ax.set_zlabel('Z (mm)')
    ax.set_title(f'Test WCS Mesa Frame {FRAME_INDEX}')
    
    # Auto escala
    max_range = np.array([xs.max()-xs.min(), ys.max()-ys.min(), zs.max()-zs.min()]).max() / 2.0
    mid_x, mid_y, mid_z = (xs.max()+xs.min())*0.5, (ys.max()+ys.min())*0.5, (zs.max()+zs.min())*0.5
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)

    plt.legend()
    plt.show()

if __name__ == "__main__":
    main()