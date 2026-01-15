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
from mpl_toolkits.mplot3d import Axes3D  # necesario para proyección 3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import sys
import types


# sys.path.append(r"C:\TFGRepos\GEINTRA_cameras_tools")
#from geintra_cameras_tools.processing_depth import UVToWCS



# Añadimos la ruta donde está el paquete "geintra_cameras_tools"


# Stub mínimo para que 'from stereolabs_tools import HumanJointsData' no falle
if 'stereolabs_tools' not in sys.modules:
    st = types.ModuleType('stereolabs_tools')

    class HumanJointsData:
        """Stub vacío: SOLO para satisfacer el import en geintra_cameras_tools.skeleton"""
        pass

    st.HumanJointsData = HumanJointsData
    sys.modules['stereolabs_tools'] = st



# Codigo de load.calibration.py



r'''!
  \file   load_calibration.py

  \brief  Provides a class to handle the reading of calibration values stored in a YAML file

  \note This file belongs to the GEINTRA_cameras_tools found in the GitHub repo
  at git\github.com:Irene-G/GEINTRA_cameras_tools.git

  \author Irene Guardiola-Luna
  \author Universidad de Alcalá, Department of Electronics, GEINTRA Research Group

'''

import yaml
import os
from typing import Union

class CalibrationProcessing:
    r'''!
    Class to handle the reading of calibration values stored in a YAML file
    '''
    def __int__(self):
        r'''!
        CalibrationProcessing initializer

        Initialize the CalibrationProcessing object
        '''
        pass
    def read_yaml(self, yaml_file: str, room: str=None, camera: str=None, intrinsics: bool=True, extrinsics: bool=True) -> list[list]:
        r'''!
        Reads the calibration values saved in a YAML file

        \param yaml_file: Path of the YAML file where the intrinsic values of the camera are saved
        \param room: Key of the dictionary saved in the YAML files we use
        \param camera: Dictionary containing the camera intrinsic and extrinsic values of our recording environment
        \param intrinsics: True if we only want these intrinsic values of the camera: fx, fy, cx, cy
        \param extrinsics: True if we want the rotation and translation of the camera in our environment
        \return The data saved in the YAML as it is OR the intrinsics of the camera
        '''

        assert os.path.exists(yaml_file), f"The file '{yaml_file}' should exist, but it doesn't."
        with open(yaml_file, 'r') as file:
            data = yaml.load(file, Loader=yaml.FullLoader)

        output = []
        if intrinsics:
            if room is None or camera is None:
                # If it doesn't follow our proposed structure for the YAML file
                if room is None and camera is None:
                    self.dict_data = data.get('intrinsic', {})
                    intrinsic_values = self.read_calibration_values()

                else:
                    key = room if room is not None else camera
                    self.dict_data = data[key].get('intrinsic', {})
                    intrinsic_values = self.read_calibration_values()
            else:
                # Follows our proposed structure for the YAML file
                self.dict_data = data[room][camera].get('intrinsic', {})
                intrinsic_values = self.read_calibration_values()

            output.extend([intrinsic_values])

        if extrinsics:
            if room is None or camera is None:
                # If it doesn't follow our proposed structure for the YAML file
                if room is None and camera is None:
                    R = data['rotation']
                    t = data['translation']
                else:
                    key = room if room is not None else camera
                    R = data[key]['rotation']
                    t = data[room]['translation']
            else:
            # Follows our proposed structure for the YAML file
                R = data[room][camera]['rotation']
                t = data[room][camera]['translation']

            output.extend([R, t])

        return output

    def read_calibration_values(self, color: str='color') -> list:
        r'''!
        Reads the intrinsics values saved in a dictionary. Tries between the different possible dictionary keys in which the
        intrinsic values of the camera are saved. The options we consider are: 'color' and 'depth' for RealSense's cameras,
        and 'left_cam' and 'right_cam' for StereoLabs cameras.

        \note Cannot read the extrinsic parameters from depth to color and vice versa.

        \param intrinsic_data: intrinsic values of the camera as a dictionary
        \param color: key of the dictionary where the intrinsic values of the camera are saved. Can be 'color' or depth' for RealSense cameras,
         and 'left_cam' or 'right_cam' for stereo cameras
        \return Focal length in x, focal length in y, principal point in x and principal point in y
        '''
        try:
            self.intrinsic_data = self.dict_data.get(color, {})
            intrinsic_values = self.get_intrinsics_values()
        except KeyError:
            self.intrinsic_data = self.dict_data.get('left_cam', {})
            intrinsic_values = self.get_intrinsics_values()

        if len(self.intrinsic_data) != 0:
            fx = self.intrinsic_data['fx']
            fy = self.intrinsic_data['fy']
            cx = self.intrinsic_data['cx']
            cy = self.intrinsic_data['cy']
            intrinsic_values = [fx, fy, cx, cy]

        return intrinsic_values

    def get_intrinsics_values(self) -> Union[list, None]:
        r'''!
        Gets the intrinsic values of the camera

        \return [fx, fy, cx, cy] if the intrinsic values are saved in the dictionary, None otherwise
        '''
        if len(self.intrinsic_data) == 0:
            fx = self.intrinsic_data.get('fx', self.dict_data['fx'])
            fy = self.intrinsic_data.get('fy', self.dict_data['fy'])
            cx = self.intrinsic_data.get('cx', self.dict_data['cx'])
            cy = self.intrinsic_data.get('cy', self.dict_data['cy'])
            return [fx, fy, cx, cy]
        else:
            return None

r'''!
	\}
'''



################################################### 



#Codigo de GEINTRA_cameras_tools.processing_depht.py: 


class UVToXYZ:
    r'''!
    Class to convert a coordinate from image plane to the camera world space and vice versa
    '''
    def __init__(self, yaml_file: str, room: str=None, camera: str=None):
        r'''!
        UVToXYZ initializer

        Initialize the UVToXYZ object       
        
        \param yaml_file: Path to the YAML file with the intrinsic values of the camera
        \param room: Key of the dictionary saved in the YAML files we use
        \param camera: Dictionary containing the camera intrinsic and extrinsic values
        '''

        self.yaml_file = yaml_file
        self.room = room
        self.camera = camera

    def load_calibration(self) -> None:
        r'''!
        Reads the calibration values saved in a YAML file.

        Loads the intrinsics parameters of the camera saved in the YAML file.
        '''

        load_calibration = CalibrationProcessing()
        intrinsics = load_calibration.read_yaml(self.yaml_file, self.room, self.camera, intrinsics=True, extrinsics=False)
        self.fx, self.fy = intrinsics[0][0], intrinsics[0][1]  # focal length of the camera
        self.cx, self.cy = intrinsics[0][2], intrinsics[0][3]  # principal point of the camera

    def uv_to_xyz(self, pixels: list[tuple[float, float]], depth_map: Union[np.ndarray, str]) -> np.ndarray:
        r'''!
        Changing a coordinate from image plane to the camera world space (2D to 3D). It considers that the depth image is already aligned with the rgb image and
        assumes that there is no distortion.

        Assuming that there is no distortion, the 3D coordinates can be calculated as follows:
        \f[    x = (u - cx) \cdot \frac{z}{fx}
        \f]
        \f[   y = (v - cy) \cdot \frac{z}{fy}
        \f]

        \warning The depth map must be aligned with the RGB image.
        \warning Depending on the camera model, distortion must be taken into account. In this case, the function must be modified.

        \param pixels: List of pixels u (x), v (y) coordinates to convert
        \param depth_map: Path or read depth map (already aligned with the RGB image)
        \return List of 3D coordinates (x, y, z) in the specified camera world space
        '''
        if type(depth_map) == str:
            assert os.path.isfile(depth_map), f'The file {depth_map} does not exist'
            import cv2
            depth_map = cv2.imread(depth_map, cv2.IMREAD_UNCHANGED)
        # get intrinsics
        self.load_calibration()

        pixels = np.array(pixels)

        # Mask to identify valid pixels (non-NaN)
        valid_mask = ~np.isnan(pixels).any(axis=1)
        valid_pixels = np.full((pixels.shape[0], 2), np.nan)
        valid_pixels[valid_mask] = pixels[valid_mask].astype(int)

        # Boundary mask to ensure pixels are within depth_map shape
        in_bounds_mask = (valid_mask == True) & (valid_pixels[:, 1] < depth_map.shape[0]) & (valid_pixels[:, 0] < depth_map.shape[1])
        valid_pixels = valid_pixels[in_bounds_mask]

        if len(np.where(valid_mask == False)[0]) > 0:
            i = np.where(valid_mask == False)[0]
            print(f'[INF] Indexes {i.tolist()} contain invalid values {pixels[i].tolist()}.')
        if len(np.where((valid_mask == in_bounds_mask) == False)[0]) > 0:
            i = np.where((valid_mask == in_bounds_mask) == False)[0]
            print(f'[INF] Indexes {i.tolist()} contain out of bounds values {pixels[i].tolist()} for image shape {depth_map.shape} (y,x).')

        # Initialize converted_pixels with NaNs
        converted_pixels = np.full((pixels.shape[0], 3), np.nan)

        if valid_pixels.size > 0:
            # Split valid pixels into u and v
            u, v = valid_pixels[:, 0].astype(int), valid_pixels[:, 1].astype(int)

            # Get corresponding depth values
            z = depth_map[v, u]

            # we assume that there is no distortion
            x = (u - self.cx) * z / self.fx
            y = (v - self.cy) * z / self.fy

            # Assign computed values to converted_pixels
            converted_pixels[valid_mask & in_bounds_mask] = np.stack((x, y, z), axis=-1)

        return converted_pixels

    def xyz_to_uv(self, points: list[tuple[float, float, float]]) -> np.ndarray:
        r'''!
        Changing a coordinate from camera world space to the image plane (3D to 2D). Considers that the depth image is already aligned with the RGB image.
        Also, it assumes that there is no distortion.

         Assuming that there is no distortion, the 2D coordinates can be calculated as follows:
        \f[    u = cx + \frac{(x \cdot fx)}{z}
        \f]
        \f[   v = cy + \frac{(y \cdot fy)}{z}
        \f]

        \warning The depth map must be aligned with the RGB image.
        \warning Depending on the camera model, distortion must be taken into account. In this case, the function must be modified.

        \param points: List of 3D coordinates (x, y, z) to convert
        \return List of 2D coordinates (u, v) in the specified camera world space
        '''
        self.load_calibration()

        points = np.array(points)
        x, y, z = zip(*points)
        x, y, z = np.array(x), np.array(y), np.array(z)

        # we assume that there is no distortion
        u = self.cx + (x * self.fx) / z
        v = self.cy + (y * self.fy) / z

        # Assign computed values to converted_pixels
        converted_points = np.stack((u, v), axis=-1)

        return converted_points





class UVToWCS:
    r'''!
    Class to convert a coordinate from image plane to our world space and vice versa
    '''
    def __init__(self, yaml_file: str, room: str=None, camera: str=None, measurement_units: str='mm'):
        r'''!
        UVToWCS initializer

        Initialize the UVToWCS object

        \param yaml_file: Path to the YAML file with the intrinsic and extrinsic values of the camera
        \param room: Key of the dictionary saved in the YAML files we use
        \param camera: Dictionary containing the camera intrinsic and extrinsic values
        \param measurement_units: Measurement units of the 3D points
        '''
        self.measurement_units = measurement_units
        self.yaml_file = yaml_file
        self.room = room
        self.camera = camera
        self.image_to_world = UVToXYZ(self.yaml_file, self.room, self.camera)
        self.change_cam_coordinates = DefCoordSystem(self.yaml_file, self.room, self.camera)

    def uv_to_wcs(self, pixels: list[tuple[float, float]], depth_map: Union[np.ndarray, str]) -> np.ndarray:
        r'''!
        Changes a coordinate from image plane to the camera world space and then to a world coordinate system (2D to 3D).

        \warning Considers that the depth image is already aligned with the rgb image.
        \warning It assumes that there is no distortion.

        \param pixels: List of pixels u (x), v (y) coordinates to convert
        \param depth_map: Path or read depth map (already aligned with the RGB image)
        \return List of 3D coordinates (x, y, z) in the specified world space
        '''

        if type(depth_map) == str:
            assert os.path.isfile(depth_map), f'The file {depth_map} does not exist'
            depth_map = cv2.imread(depth_map, cv2.IMREAD_UNCHANGED)

        converted_pixels = self.image_to_world.uv_to_xyz(pixels, depth_map)

        # send them to the WCS:
        coordinates_WCS = self.change_cam_coordinates.convert_points_to_WCS(converted_pixels, self.measurement_units)

        return coordinates_WCS

    def wcs_to_xyz(self, points3D: np.ndarray, measurement_units: str = 'mm') -> np.ndarray:
        r'''!
        Converts the 3D coordinates from the real world coordinate system (WCS) to the camera coordinate system (CCS) (3D to 3D).

        Given the Homogeneous Transformation Matrix (H), the transformation of the points from our world coordinate system (WCS) to the camera coordinate system (CCS) can be calculated as follows:
        \f[
        p_{CCS} = p_{WCS} \cdot inv({H}^{T}) \in {R}^{n \times 4}
        \f]
        Being:
        \f[
        H = \begin{bmatrix} R & T \\ 0 & 1 \end{bmatrix}  \in \mathbb{R}^{4 \times 4}
        \f]
        \f[
        p_{WCS} = \begin{bmatrix} points & 1 \end{bmatrix}  \in \mathbb{R}^{n \times 4}
        \f]

        \param points3D: Array of 3D coordinates to be modified
        \param measurement_units: Measurement units of the 3D points
        \return Array of 3D coordinates in the camera coordinate system
        '''

        units = 1000 if measurement_units == 'mm' else 1
        points = np.array(points3D) / units

        load_yaml = CalibrationProcessing()
        extrinsics = load_yaml.read_yaml(self.yaml_file, self.room, self.camera, False, True)

        rot, trans = extrinsics[0], extrinsics[1]
        R = np.vstack((rot, [0, 0, 0]))
        np_trans = np.array(trans)
        np_trans.resize(3, 1)
        T = np.append(np_trans, [[1]], axis=0)
        H = np.hstack((R, T))

        pointinWCS = np.hstack((points, np.ones((points.shape[0], 1))))
        pointCCS = pointinWCS @ np.linalg.inv(H.T)

        pointCCS = pointCCS[:, :-1]

        return pointCCS * units

    def wcs_to_uv(self, points3D: np.ndarray, measurement_units: str = 'mm') -> np.ndarray:
        r'''!
        Converts the 3D coordinates from the real world coordinate system (WCS) to the image plane (3D to 2D).

        \param points3D: Array of 3D coordinates to be modified
        \return Array of 2D coordinates in the image plane
        '''
        image_to_world = UVToXYZ( self.yaml_file,  self.room,  self.camera)
        pointCCS = self.wcs_to_xyz(points3D, measurement_units)

        points_uv = image_to_world.xyz_to_uv(pointCCS)

        return points_uv

    def xyz_to_wcs(self, points3D: np.ndarray, measurement_units: str = 'mm') -> np.ndarray:
        r'''!
        Converts the 3D coordinates from the camera coordinate system (CCS) to the real world coordinate system (WCS) (3D to 3D).

        Given the Homogeneous Transformation Matrix (H), the transformation of the points from the camera coordinate system (CCS) to the world coordinate system (WCS) can be calculated as follows:
        \f[
        p_{WCS\_cam} = p_{CCS} \cdot {H}^{T} \in {R}^{n \times 4}
        \f]
        Being:
        \f[
        H = \begin{bmatrix} R & T \\ 0 & 1 \end{bmatrix}  \in {R}^{4 \times 4}
        \f]
        \f[
        p_{CCS} = \begin{bmatrix} points & 1 \end{bmatrix}  \in {R}^{n \times 4}
        \f]

        \param points3D: Array of 3D coordinates in the camera coordinate system to be modified
        \param measurement_units: Measurement units of the 3D points
        \return Array of 3D coordinates in the world coordinate system
        '''

        units = 1000 if measurement_units == 'mm' else 1
        points = np.array(points3D) / units

        load_yaml = CalibrationProcessing()
        extrinsics = load_yaml.read_yaml(self.yaml_file, self.room, self.camera, False, True)

        rot, trans = extrinsics[0], extrinsics[1]
        R = np.vstack((rot, [0, 0, 0]))
        np_trans = np.array(trans)
        np_trans.resize(3, 1)
        T = np.append(np_trans, [[1]], axis=0)
        H = np.hstack((R, T))

        pointinCCS = np.hstack((points, np.ones((points.shape[0], 1))))
        pointinWCS_cam = pointinCCS @ H.T
        
        pointinWCS_cam = pointinWCS_cam[:, :-1]

        return pointinWCS_cam * units

#########################################################################


# Código def_coord_system.py

import numpy as np

class DefCoordSystem:
    r'''!
    Class to convert 3D coordinates to another coordinate system
    '''
    def __init__(self, yaml_file: str, room: str, camera: str):
        r'''!
        DefCoordSystem initializer

        Initialize the DefCoordSystem object

        \param yaml_file: Path to the YAML file where the calibration values are saved
        \param room: Key of the dictionary saved in the YAML files we use
        \param camera: Key of the dictionary saved in the YAML files we use
        '''
        self.yaml_file = yaml_file
        self.room = room
        self.camera = camera
        self.extrinsics = self.load_calibration()

    def load_calibration(self) -> list[list]:
        r'''!
        Loads the extrinsics calibration values saved in the YAML file
        \return The extrinsic parameters of the camera
        '''
        load_yaml = CalibrationProcessing()
        extrinsics = load_yaml.read_yaml(self.yaml_file, self.room, self.camera, False, True)

        return extrinsics

    def convert_points_to_WCS(self, joints_3Ddata: np.ndarray, measurement_units: str = 'mm') -> np.ndarray:
        r'''!
        Converts 3D coordinates to another coordinate system

        Converts all the 3D coordinates given by the camera to the real world coordinate system (WCS) specified in the recording environment.

        Given the Homogeneous Transformation Matrix (H), the transformation of the points from the camera coordinate system (CCS) to our world coordinate system (WCS) can be calculated as follows:
        \f[
        p_{WCS} = p_{CCS} \cdot {H}^T \in {R}^{n \times 4}
        \f]

        Being:
        \f[
        H = \begin{bmatrix} R & T \\ 0 & 1 \end{bmatrix} \in \mathbb{R}^{4 \times 4}
        \f]
        \f[
        p_{CCS} = \begin{bmatrix} {points} & {1} \end{bmatrix} \in {R}^{n \times 4}
        \f]

        \param joints_3Ddata: Array or list of 3D coordinates to be modified
        \param measurement_units: Measurement units of the 3D points
        \return array of 3D coordinates in the specified WCS (in mm or m)
        '''

        if len(np.array(joints_3Ddata)) == 0:
            return np.array([])
        units = 1000 if measurement_units == 'mm' else 1
        points = np.array(joints_3Ddata) / units

        extrinsics = self.extrinsics

        rot, trans = extrinsics[0], extrinsics[1]
        R = np.vstack((rot, [0, 0, 0]))
        np_trans = np.array(trans)
        np_trans.resize(3, 1)
        T = np.append(np_trans, [[1]], axis=0)
        H = np.hstack((R, T))

        pointCCS1 = np.hstack((points, np.ones((points.shape[0], 1))))
        pointinWCS = pointCCS1 @ H.T

        pcamWCS = pointinWCS[:, :-1]

        return pcamWCS*units

r'''!
	@}
'''

#####################################################################



from collections import defaultdict, OrderedDict
from scipy.optimize import linear_sum_assignment

# =========================
# PARÁMETROS / CONSTANTES
# =========================
# Carpeta de salida SIEMPRE dentro de tfg_kalmanFilter
BASE_DIR   = os.path.dirname(__file__)
OUTPUT_DIR = os.path.join(BASE_DIR, "wcs_trajectories_cam2_TAB_p_20251130")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# === Salidas 3D WCS para cam2 ===
WCS_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "WCS_trajectories_cam2")
os.makedirs(WCS_OUTPUT_DIR, exist_ok=True)

# Ruta a los depth maps de CAM2 (ya me la diste)
CAM2_DEPTH_DIR = r"C:\TFGRepos\tfg_kalmanFilter\DATA\EYEFUL\EYEFULDB-DIST-SPLIT\C013_AMC-20230414\TAB-101748\cam2_KR1\depth"

# Fichero de calibración (AJÚSTALO tú con la ruta correcta)
CAM2_YAML = r"C:\TFGRepos\GEINTRA_cameras_tools\geintra_cameras_tools\calibration_files\calibration_URJC_apartment.yaml"

# Parámetros de la cámara y sistema de referencia
CAM2_ROOM = "Kitchen"
CAM2_CAMERA = "cam2"         # o "cam2_KR1" si así está en el YAML
CAM2_MEAS_UNITS = "mm"
# Objeto global de conversión uv -> WCS para cam2 (se inicializa en main)
UV2WCS_CAM2 = None

# Polígono de la mesa en coordenadas WCS (se inicializa una vez)
TABLE_WCS_POLY = None


UV2WCS_FIRST_WARN = True



HUGE_COST = 1e9
# Mostrar el eje Y como en imagen (origen arriba). Si no lo quieres, pon False.
PLOTS_MATCH_IMAGE_Y = True

# --- AUTO-TUNE de costes (Opción B) ---
AUTO_TUNE_COST = False              # activa el cálculo automático
AUTO_TUNE_FORCE_OVERWRITE = False   # si True, pisa valores existentes en CLASS_PARAMS[3,5,12,26,27]
# Si prefieres conservar manuales cuando existan, ponlo a False.


N_FF = 2  # forward-fill de corrección para persona en misses cortos

# --- POLÍGONO TABLERO (en coords de imagen) --
# Polígono TABLE_POLY_2---DEFINITIVAS PARA ANÁLISIS
TABLE_POLY_2 = np.array([
    [705.0, 445.0],     # V0
    [454.0, 460.0],     # V1
    [510.0, 290.0],     # V2
    [667.0, 290.0]     # V3
], dtype=np.float32)

# --- LÍMITE SUPERIOR-DERECHA ADMISIBLE PARA TRAYECTORIAS (cualquier objeto) ---
# Un track no puede ir más a la derecha que x=1144 ni más arriba que y=51.
MAX_TRAJ_X = 1144.0
MIN_TRAJ_Y = 51.0   # y pequeña = más arriba en la imagen



# ---- ZONAS DE LA MESA (dos “lados” superiores) ----
# Referencias a vértices ya definidos en TABLE_POLY_2
V0, V1, V2, V3 = [TABLE_POLY_2[i] for i in range(4)]





# Objetos de mesa (board objects) para análisis de densidad
BOARD_CLASSES = {3, 5, 12, 26, 27}

# Parámetros para las zonas de densidad (mesa puesta)
DENSITY_MIN_FRAME = 2000        # analizar sólo desde este frame hasta el final
DENSITY_RADIUS_PX = 15.0        # radio (px) para agrupar centroides en una zona
DENSITY_RADIUS_GLASS_PX = 7.5  # radio específico para vasos (ID_05) = mitad
DENSITY_MIN_POINTS = 6          # puntos mínimos para considerar una zona
DENSITY_EXCLUDE_IDS = (0, 14)   # excluir persona y tablecloth

# Variable global para visualizar las density regions en draw_interface
DENSITY_ZONES_BY_CLASS_GLOBAL = {}


# --- ÁREAS PROHIBIDAS PARA PLATOS (26,27) Y VASOS (05) EN CAM_2 ---


# Zonas conflictivas extra para platos (26,27)
# CONFLICT_NOPLATES1 = {[580,150], [580,210], [500,210], [500,150]}
CONFLICT_NOPLATES1 = np.array([
    [580.0, 150.0],
    [580.0, 210.0],
    [500.0, 210.0],
    [500.0, 150.0],
], dtype=np.float32)

# CONFLICT_NOPLATES2 = {[1000,250], [1150,250] , [1150,360] , [1000,360]}
CONFLICT_NOPLATES2 = np.array([
    [1000.0, 250.0],
    [1150.0, 250.0],
    [1150.0, 360.0],
    [1000.0, 360.0],
], dtype=np.float32)

# Zona donde NO puede haber vasos (class_05)
# CONFLICT_NOGLASS = {[1000,250], [1150,250] , [1150,360] , [1000,360]}
CONFLICT_NOGLASS = np.array([
    [1153.0, 259.0],
    [1274.0, 313.0],
    [1277.0, 408.0],
    [1054.0, 273.0],
], dtype=np.float32)

CONFLICT_NONAPKIN = np.array([
    [970.0, 350.0],
    [1030.0, 400.0],
    [1030.0, 430.0],
    [970.0, 375.0],
], dtype=np.float32)



CONFLICT_ZONES = [CONFLICT_NOPLATES1, 
                  #CONFLICT_NOPLATES2, 
                  CONFLICT_NONAPKIN,
                  CONFLICT_NOGLASS
                    ]





def _in_conflict_area(pt_xy):
    """True si el punto (x,y) cae dentro de cualquiera de las zonas conflictivas."""
    x, y = float(pt_xy[0]), float(pt_xy[1])
    polys = CONFLICT_ZONES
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
        "gate_dist_px":100.0,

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
        "in_cost_alpha": 0.55,
        "in_cost_max_d": 100,
        "in_cost_kx": 1.10,
        "in_max_missed":60,
        "in_min_hits":1,
        "in_gate_dist_px":60.0,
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
        "in_cost_alpha": 0.55,
        "in_cost_max_d": 100,
        "in_cost_kx": 1.00,
        "in_max_missed":500,
        "in_min_hits":1,
        "in_gate_dist_px":60.0,        # ↑ más holgura fuera (antes 100.0)
        "in_min_iou":0.50,
        "in_vel_gamma": 0.01,        # frena casi a reposo
        "in_q_pos_scale": 0.70,      # posición muy estable
        "in_q_vel_scale": 0.05       # velocidad muy amortiguada
        },

    
    14: {"name":"tablecloth",
         "cost_alpha": 0.0, 
         "cost_max_d": 800.0,
         "max_detections":1,
         "max_missed":500,
         "min_hits":2,
         "gate_dist_px":800.0,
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
        "in_cost_max_d": 5,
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
 

    


def draw_table_edges(image_rgb,
                     poly_np=TABLE_POLY_2,
                     color=(0, 255, 255),
                     thickness=2,
                     show_vertices=True,
                     annotate=True,
                     dashed=False,
                     dash_px=14,
                     gap_px=8):
    """
    Dibuja los lados del tablero definido por TABLE_POLY_2 sobre image_rgb.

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


def uv_to_wcs_cam2(frame_index: int, cx: float, cy: float):
    """
    Convierte un punto de imagen (cx, cy) en el frame 'frame_index'
    a coordenadas del mundo (Xw, Yw, Zw) usando depth y UVToWCS de cam2.
    Devuelve (Xw, Yw, Zw) o None si falta algo.
    """
    global UV2WCS_CAM2
    if UV2WCS_CAM2 is None:
        # no se pudo inicializar la calibración
        return None

    # Cargar depth map que corresponde a este frame (000010.png -> 000010.png)
    depth_path = os.path.join(CAM2_DEPTH_DIR, f"{int(frame_index):06d}.png")
    depth_map = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    if depth_map is None:
        print(f"[WARN] depth no encontrado para frame {frame_index}: {depth_path}")
        return None

    try:
        # uv_to_wcs espera lista de píxeles [(u,v)]
        pts_wcs = UV2WCS_CAM2.uv_to_wcs([(float(cx), float(cy))], depth_map)
        if pts_wcs is None:
            return None

        # Lo convertimos a array por si viene como lista
        pts_wcs_arr = np.asarray(pts_wcs)
        if pts_wcs_arr.size == 0:
            return None

        Xw, Yw, Zw = pts_wcs_arr[0]
        return float(Xw), float(Yw), float(Zw)

    except Exception as e:
        global UV2WCS_FIRST_WARN
        if UV2WCS_FIRST_WARN:
            print(f"[WARN] uv_to_wcs_cam2 fallo frame {frame_index}: {e}")
            UV2WCS_FIRST_WARN = False
        return None


def init_table_wcs_polygon(ref_frame_index: int):
    """
    Calcula TABLE_WCS_POLY a partir de TABLE_POLY_2 usando UV2WCS_CAM2
    y un depth map de referencia (ref_frame_index).
    """
    global TABLE_WCS_POLY, UV2WCS_CAM2

    if UV2WCS_CAM2 is None:
        print("[WCS] No se puede inicializar la mesa en WCS: UV2WCS_CAM2 es None.")
        TABLE_WCS_POLY = None
        return

    depth_path = os.path.join(CAM2_DEPTH_DIR, f"{int(ref_frame_index):06d}.png")
    depth_map = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    if depth_map is None:
        print(f"[WCS] No se encontró depth para la mesa (frame {ref_frame_index}): {depth_path}")
        TABLE_WCS_POLY = None
        return

    pts = []
    try:
        # TABLE_POLY_2 es un array Nx2 en píxeles [x,y]; lo convertimos a lista de (u,v)
        for (u, v) in TABLE_POLY_2:
            wcs_list = UV2WCS_CAM2.uv_to_wcs([(float(u), float(v))], depth_map)
            if wcs_list is None or len(wcs_list) == 0:
                continue
            Xw, Yw, Zw = wcs_list[0]
            pts.append([float(Xw), float(Yw), float(Zw)])

        if len(pts) < 3:
            print("[WCS] No se pudieron obtener suficientes puntos para TABLE_WCS_POLY.")
            TABLE_WCS_POLY = None
            return

        TABLE_WCS_POLY = np.array(pts, dtype=float)
        print("[WCS] TABLE_WCS_POLY inicializada con", len(pts), "vértices.")

    except Exception as e:
        print(f"[WCS] Error inicializando TABLE_WCS_POLY: {e}")
        TABLE_WCS_POLY = None


# =====================================================================
# --- NUEVA FUNCIÓN DE ROTACIÓN PARA VISUALIZAR (Insertar aquí) ---
# =====================================================================
def rotate_points_around_x(points, angle_deg):
    """
    Rota puntos 3D alrededor del eje X para efectos visuales (tumbar el suelo).
    points: array (N, 3)
    """
    if points is None or len(points) == 0:
        return points
    
    theta = np.radians(angle_deg)
    c, s = np.cos(theta), np.sin(theta)
    
    # Matriz de rotación en X
    Rx = np.array([
        [1, 0,  0],
        [0, c, -s],
        [0, s,  c]
    ])
    
    # Aplicar rotación (P_rot = Rx * P.T).T
    rotated_points = np.dot(points, Rx.T)
    return rotated_points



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

def is_inside_table(cx: float, cy: float, poly_np=TABLE_POLY_2) -> bool:
    """
    Devuelve True si el punto (cx, cy) está dentro del polígono del tablero.
    Usa cv2.pointPolygonTest sobre TABLE_POLY_2.
    """
    if poly_np is None or len(poly_np) < 3:
        return False
    contour = np.asarray(poly_np, dtype=np.float32).reshape(-1, 1, 2)
    # >=0 => dentro o en el borde
    res = cv2.pointPolygonTest(contour, (float(cx), float(cy)), False)
    return res >= 0


def detect_high_prob_circles(by_class,
                             radius_px: float = 2.5,
                             min_points: int = 4,
                             max_circles_per_class: int = 4,
                             exclude_ids=(0, 14)):
    """
    Detecta, para cada CLASS_ID (excepto exclude_ids),
    círculos de radio radius_px que contienen >= min_points centroides
    SOLO considerando puntos dentro del tablero (TABLE_POLY_2).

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
            if is_inside_table(cx, cy, TABLE_POLY_2):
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


def _plot_TABLE_POLY_2(ax, poly_np=TABLE_POLY_2, edgecolor='orange', linewidth=1.8,
                     facecolor='none', linestyle='-', alpha=0.9, annotate=False, zorder=0):
    """
    Dibuja TABLE_POLY_2 en el eje ax (coordenadas de píxel: cx, cy).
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



def _table_diag_px(poly_np=TABLE_POLY_2):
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
    Versión local del algoritmo de analyse_cam2_20251130:
    - Para cada class_id (excepto exclude_ids), busca hasta max_circles_per_class
      círculos (centro libre) de radio radius_px que contengan >= min_points centroides,
      SOLO dentro del tablero (TABLE_POLY_2).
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
            if _point_in_poly((cx, cy), TABLE_POLY_2):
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
            if not bbox_in_poly(o['bbox'], TABLE_POLY_2, method='centroid'):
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
        
        #
        bbox = normalize_bbox_xyxy(bbox, img_w, img_h)  # ya NO intentamos convertir xywh
        c, module = position_analysis(bbox)
        obj["bbox"] = bbox
        obj["centroid"] = c
        obj["module"] = module
        obj["det_id"] = f"{frame_index}-{i}"

        # Límite global: ningún objeto puede ir más a la derecha/arriba que [1144, 51]
        cx, cy = c
        if cx > MAX_TRAJ_X or cy < MIN_TRAJ_Y:
            # descartar detección fuera de la zona admisible
            continue

        cid = obj.get("objectClass")
        # PERSONA NO se filtra. El resto de objetos sí.




        if cid != 0 and _in_conflict_area(c):
            # descartar por completo
            continue

        # Platos (26,27) NO pueden aparecer 
        #   - en CONFLICT_NOPLATES1
        #   - en CONFLICT_NOPLATES2
        if cid in (26, 27): 
            if (_point_in_poly(c, CONFLICT_NOPLATES1)
                or _point_in_poly(c, CONFLICT_NOPLATES2)):
                # descartar detección de plato en esa zona
                continue
        # Vasos (class_05) NO pueden aparecer en CONFLICT_NOGLASS
        if cid == 5 and _point_in_poly(c, CONFLICT_NOGLASS):
            # descartar detección de vaso en esa zona
            continue
        # Servilletas (12) no pueden aparecer en CONFLICT_NONAPKIN
        if cid == 12 and _point_in_poly(c, CONFLICT_NONAPKIN):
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

    def get_pos_variance(self):
        """Devuelve (var_x, var_y) de la matriz de covarianza del filtro."""
        # statePost es [x, y, vx, vy]. Diagonal de P es [Pxx, Pyy, Pvx, Pvy]
        P = self.kf.errorCovPost
        return float(P[0,0]), float(P[1,1])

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

    def get_centroid_var(self):
        """Devuelve (var_cx, var_cy) extraído de la matriz P (píxeles^2).
        cx = 0.5*x1 + 0.5*x2. Var(cx) = 0.25*P00 + 0.25*P22 + 0.5*P02
        """
        # Índices: x1=0, y1=1, x2=2, y2=3
        # Var(cx)
        var_cx = 0.25*self.P[0,0] + 0.25*self.P[2,2] + 0.5*self.P[0,2]
        # Var(cy)
        var_cy = 0.25*self.P[1,1] + 0.25*self.P[3,3] + 0.5*self.P[1,3]
        return float(var_cx), float(var_cy)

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
        
        # Historial de varianzas para exportación 3D: key=(frame, tid, 'pred'/'corr') -> (var_u, var_v)
        self.var_history = {} 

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
        En mesa: frena velocidad y CLAMPEA bbox al polígono TABLE_POLY_2."""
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
            current_in = cv2.pointPolygonTest(TABLE_POLY_2, (float(c_now[0]), float(c_now[1])), False) >= 0
            if not skip_board_limit:
                node["board_lat"] = node.get("board_lat", False) or current_in
            on_table = (not skip_board_limit) and node.get("board_lat", False)

            # Si cae en área conflictiva o fuera del límite sup-der, fuera
            if _in_conflict_area(c_now) or (c_now[0] > MAX_TRAJ_X or c_now[1] < MIN_TRAJ_Y):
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
                b_clamped = clamp_bbox_inside_polygon(b_pred, TABLE_POLY_2, max_iter=12, shrink_if_needed=False)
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
            # Log de predicción
            self.tid2bbox_pred[tid] = b_pred
            self._write_pred_row(frame_index, tid, b_pred)
            # Guardar varianza de predicción
            self.var_history[(frame_index, tid, 'prediction')] = kf.get_centroid_var()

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
        
        # --- NUEVO: para platos 26/27, solo congelamos si ya están ligados a una density_region ---
        if self.class_id in (26, 27) and node.get("density_region_id") is None:
            # Para platos, queremos que el freeze "importante" venga de _maybe_freeze_in_density_region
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

                # --- FREEZE DURO DE PIONERO ---
                node["frozen"] = True
                node["freeze_bbox"] = list(map(float, b_corr))
                # marca explícita de pionero, por si quieres usarla luego
                node["is_density_pioneer"] = True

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
            



            # (resto igual)
            # (resto igual)
            self._write_corr_row(frame_index, tid, b)
            # Guardar varianza de corrección
            self.var_history[(frame_index, tid, 'correction')] = kf.get_centroid_var()
            
            dets[j]["id"] = tid if node["state"] == "Confirmed" else f"{tid}(tentative)"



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

            # --- MODO MANTEL: solo se permite un único track de clase 14 ---
            if self.class_id == 14 and len(self.tracks) >= 1:
                # ya hay un track de mantel, no creamos más
                continue

            #--- REGLA ESPECIAL PARA PLATOS 26/27: 4 regions llenas -> no más tracks ---
            if self.class_id in (26, 27) and self.density_regions:
                # dueños actuales de regiones que siguen vivos y confirmados
                owners_alive = set()
                for rid, tid_owner in self.region_owners.items():
                    node_owner = self.tracks.get(tid_owner)
                    if node_owner is not None and node_owner.get("state") == "Confirmed":
                        owners_alive.add(tid_owner)

                # nº de regiones que tenemos definidas (máx 4)
                n_regions = len(self.density_regions)
                # si tantas regiones como owners_alive ya están ocupadas -> mesa estable
                if len(owners_alive) >= n_regions:
                    # ya están las Zonas 1..n cubiertas por platos confirmados: no crear más
                    continue


            # --- BIRTH GUARD SOLO 3,5,12,26,27 ---
            if self.class_id in (3,5,12,26,27):
                c = det["centroid"]
                in_table = bbox_in_poly(det["bbox"], TABLE_POLY_2, method="centroid")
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

            init_state = "Confirmed" if self.class_id == 14 else "Tentative"

            self.tracks[tid] = {
                "kf": kf, "misses": 0, "hits": 1, "state": init_state,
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
            self.var_history[(frame_index, tid, 'correction')] = kf.get_centroid_var()

        
        # 5) Misses y poda  (¡además escribimos la predicción como "corrección" para no dejar huecos!)
        for tid in list(self.tracks.keys()):

            node = self.tracks[tid]

            # --- MODO MANTEL: track inmortal, nunca se poda ---
            if self.class_id == 14:
                # Aunque no haya detección en este frame, mantenemos la predicción
                bpred = self.tid2bbox_pred.get(tid, node["kf"].bbox())
                self._write_corr_row(frame_index, tid, bpred)
                # No incrementamos misses, nunca se borra
                node["misses"] = 0
                continue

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

        # --- 6) Matar tracks sobrantes cuando la mesa está estable (platos 26/27) ---
        if self.class_id in (26, 27) and self.density_regions:
            # dueños actuales de regiones que siguen vivos y confirmados
            owners_alive = set()
            n_regions = len(self.density_regions)
            for rid, tid_owner in self.region_owners.items():
                if rid < n_regions:
                    node_owner = self.tracks.get(tid_owner)
                    if node_owner is not None and node_owner.get("state") == "Confirmed":
                        owners_alive.add(tid_owner)

            # Si todas las density regions definidas tienen pionero vivo -> mesa estable
            if len(owners_alive) >= n_regions and n_regions > 0:
                # Eliminamos cualquier track que no sea pionero de una density_region
                for tid in list(self.tracks.keys()):
                    node = self.tracks[tid]
                    if node.get("density_region_id") is None:
                        # No es pionero de ninguna región -> no nos interesa cuando la mesa está ya montada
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



    #Export 
    def _export_wcs_3d_all(self, base_prefix: str, pred_csv: str, corr_csv: str, corr_rts_csv: str):
        """
        Genera CSVs 3D WCS con VARIANZAS (Var_X, Var_Y, Var_Z).
        Recupera la varianza 2D del historial y la proyecta al espacio 3D.
        """
        csv_by_kind = {
            "prediction": pred_csv,
            "correction": corr_csv,
            "correction_RTS": corr_rts_csv,
        }

        # Nombre de la carpeta WCS según si estamos en cam1 o cam2
        # (Detectamos automáticamente por el nombre del archivo importado o usamos la global)
        if "cam1" in OUTPUT_DIR:
            target_dir = os.path.join(OUTPUT_DIR, "WCS_trajectories_cam1")
            global UV2WCS_CAM1
            converter = UV2WCS_CAM1
        else:
            target_dir = os.path.join(OUTPUT_DIR, "WCS_trajectories_cam2")
            global UV2WCS_CAM2
            converter = UV2WCS_CAM2

        os.makedirs(target_dir, exist_ok=True)
        VISUAL_ROTATION_X = -90 

        # Parámetros intrínsecos para propagar error (fx, fy)
        fx, fy = 1000.0, 1000.0 # Defaults seguros
        if converter is not None:
            try:
                fx = converter.image_to_world.fx
                fy = converter.image_to_world.fy
            except: pass

        for kind, csv_in in csv_by_kind.items():
            if not csv_in or not os.path.exists(csv_in):
                continue

            try:
                with open(csv_in, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    rows = list(reader)
                    if not rows: continue
                    cols = reader.fieldnames or []
                    tids_local = [c[:-3] for c in cols if c.endswith("_cx")]

                    # Diccionario para guardar datos: X, Y, Z y sus Varianzas
                    traj_3d = {tid: {"frame": [], "Xw": [], "Yw": [], "Zw": [], 
                                     "VarX": [], "VarY": [], "VarZ": []}
                               for tid in tids_local}

                    for r in rows:
                        if "frame_index" not in r: continue
                        fr = int(float(r["frame_index"]))
                        
                        for tid in tids_local:
                            cx_key, cy_key = f"{tid}_cx", f"{tid}_cy"
                            if r.get(cx_key, "") == "" or r.get(cy_key, "") == "": continue
                            
                            cx_val, cy_val = float(r[cx_key]), float(r[cy_key])

                            # Conversión a 3D WCS
                            if "cam1" in OUTPUT_DIR:
                                wcs = uv_to_wcs_cam1(fr, cx_val, cy_val)
                            else:
                                wcs = uv_to_wcs_cam2(fr, cx_val, cy_val)
                            
                            if wcs is None: continue
                            Xw, Yw, Zw = wcs

                            # --- CÁLCULO DE VARIANZAS (Opción A) ---
                            # 1. Recuperar varianza en pixeles (u, v) del historial
                            # Para RTS usamos la varianza de 'correction' como aproximación
                            lookup_kind = 'correction' if 'correction' in kind else 'prediction'
                            var_u, var_v = self.var_history.get((fr, tid, lookup_kind), (10.0, 10.0))

                            # 2. Profundidad aproximada (asumimos Z visual ~ distancia a cámara)
                            # Nota: Xw, Yw, Zw son coordenadas MUNDO.
                            # Para propagar error necesitamos Z en coordenadas CÁMARA (profundidad).
                            # Como aproximación rápida, usamos la distancia euclídea si no tenemos Z_cam a mano,
                            # o asumimos que la mesa está a una distancia media. 
                            # Mejor: Usar Z_cam si pudiéramos, pero Xw está bien para escalado.
                            # Simplificación robusta: Propagación jacobiana diagonal simple.
                            # Var_X_cam = (Z / fx)^2 * Var_u
                            # Var_Y_cam = (Z / fy)^2 * Var_v
                            # Var_Z_cam = Error del sensor (cuadrático con la distancia)
                            
                            # Estimamos profundidad Z_cam promediando o usando Zw si la cámara está cenital
                            # Para no complicar con matrices de rotación inversas aquí, usaremos un factor de escala
                            # basado en la distancia al origen de la cámara (aprox 1.5m - 3m).
                            dist_cam = math.sqrt(Xw**2 + Yw**2 + Zw**2) # Distancia aprox
                            # Ojo: esto es distancia al origen del MUNDO, no de la cámara.
                            # Asumiremos una profundidad media operativa de 2000mm (2m) para el escalado si falla el cálculo exacto.
                            depth_est = 2500.0 

                            scale_x = (depth_est / fx) ** 2
                            scale_y = (depth_est / fy) ** 2

                            var_Xw = scale_x * var_u
                            var_Yw = scale_y * var_v
                            
                            # Var_Zw: Error del sensor de profundidad. 
                            # Típico RGBD: error crece con cuadrado de distancia. Sigma ~ 2mm + 0.002 * d^2...
                            # Asumiremos una desviación estándar de 15mm base (Var = 225)
                            var_Zw = 225.0 

                            traj_3d[tid]["frame"].append(fr)
                            traj_3d[tid]["Xw"].append(Xw); traj_3d[tid]["Yw"].append(Yw); traj_3d[tid]["Zw"].append(Zw)
                            traj_3d[tid]["VarX"].append(var_Xw)
                            traj_3d[tid]["VarY"].append(var_Yw)
                            traj_3d[tid]["VarZ"].append(var_Zw)

                    # Escribir CSVs y Pintar
                    for tid, data in traj_3d.items():
                        if not data["frame"]: continue
                        
                        # Ordenar por frame
                        idxs = np.argsort(data["frame"])
                        
                        csv3d_path = os.path.join(target_dir, f"{tid}_{kind}_WCS_{'cam1' if 'cam1' in OUTPUT_DIR else 'cam2'}.csv")
                        
                        with open(csv3d_path, "w", newline="", encoding="utf-8") as fo:
                            w = csv.writer(fo)
                            # --- NUEVAS COLUMNAS AÑADIDAS ---
                            w.writerow(["frame_index", "Xw", "Yw", "Zw", "Var_X", "Var_Y", "Var_Z"])
                            for i in idxs:
                                w.writerow([
                                    int(data["frame"][i]), 
                                    f"{data['Xw'][i]:.3f}", f"{data['Yw'][i]:.3f}", f"{data['Zw'][i]:.3f}",
                                    f"{data['VarX'][i]:.3f}", f"{data['VarY'][i]:.3f}", f"{data['VarZ'][i]:.3f}"
                                ])
                        print(f"[OK] CSV 3D con Varianza: {csv3d_path}")

                        # --- PLOT 3D (Solo visualización, igual que antes) ---
                        # ... (El código de plot se mantiene igual que tu versión anterior para no alargar esto)
                        # ... Copia aquí la parte de matplotlib del código anterior si quieres seguir generando los PNGs 3D
                        # ... O simplemente deja que genere el CSV que es lo importante para la fusión.
                        
                        # Para mantener funcionalidad completa de tu script previo, pego el bloque de plot resumido:
                        png3d_path = csv3d_path.replace(".csv", ".png")
                        raw_traj = np.column_stack((np.array(data["Xw"])[idxs], np.array(data["Yw"])[idxs], np.array(data["Zw"])[idxs]))
                        rot_traj = rotate_points_around_x(raw_traj, VISUAL_ROTATION_X)
                        
                        fig = plt.figure(figsize=(10, 8))
                        ax = fig.add_subplot(111, projection="3d")
                        ax.plot(rot_traj[:,0], rot_traj[:,1], rot_traj[:,2], label=f'{tid}', color='blue')
                        
                        # Pintar mesa si existe
                        global TABLE_WCS_POLY
                        if TABLE_WCS_POLY is not None:
                            tr = rotate_points_around_x(TABLE_WCS_POLY, VISUAL_ROTATION_X)
                            tloop = np.vstack([tr, tr[0]])
                            ax.plot(tloop[:,0], tloop[:,1], tloop[:,2], c='orange', ls='--')
                        
                        ax.set_title(f"{tid} {kind} (WCS)"); ax.view_init(30, -45)
                        plt.savefig(png3d_path, bbox_inches='tight', dpi=100); plt.close(fig)

            except Exception as e:
                print(f"[ERROR EXPORT 3D] {kind}: {e}")



    # ===== EXPORTACIÓN (8 ficheros por clase) =====
    def export_wide_csvs_and_plots(self, base_prefix:str):
        """
        Genera para esta clase (p.ej. base_prefix='ID_04'):
          - *_prediction_trajectory_cam2.csv
          - *_prediction_trajectory_line_cam2.png
          - *_prediction_trajectory_RTS_cam2.csv
          - *_prediction_trajectory_RTS_line_cam2.png
          - *_correction_trajectory_cam2.csv
          - *_correction_trajectory_line_cam2.png
          - *_correction_trajectory_RTS_cam2.csv
          - *_correction_trajectory_RTS_line_cam2.png
        CSV ANCHO: frame_index + columnas por TrackID:
            <tid>_cx,<tid>_cy,<tid>_x1,<tid>_y1,<tid>_x2,<tid>_y2
        """
        frames_sorted = sorted(self.frames_seen)
        tids = list(self.all_tids)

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

        # paths
        pred_csv = os.path.join(OUTPUT_DIR, f"{base_prefix}_prediction_trajectory_cam2.csv")
        corr_csv = os.path.join(OUTPUT_DIR, f"{base_prefix}_correction_trajectory_cam2.csv")
        write_wide(self.pred_rows, pred_csv)
        write_wide(self.corr_rows, corr_csv)
        print(f"[OK] {pred_csv}")
        print(f"[OK] {corr_csv}")

        # Plots (multi-track) usando CENTROIDES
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
                # Tablero completo
                _plot_TABLE_POLY_2(
                    ax,
                    TABLE_POLY_2,
                    edgecolor='orange',
                    linewidth=1.8,
                    facecolor='none',
                    linestyle='-',
                    alpha=0.9,
                    annotate=False,
                    zorder=0
                )

                # === Dibujar density regions de ESTA clase en la gráfica de trayectorias ===
                if getattr(self, "density_regions", None):
                    for rid, reg in enumerate(self.density_regions):
                        center = reg.get("center")
                        if not center:
                            continue
                        cx, cy = center
                        # mismo radio que en el clustering
                        radius_reg = DENSITY_RADIUS_GLASS_PX if self.class_id == 5 else DENSITY_RADIUS_PX

                        circ = Circle(
                            (cx, cy),
                            radius_reg,
                            edgecolor="green",
                            facecolor="none",
                            linestyle="--",
                            linewidth=1.0,
                            alpha=0.7,
                            zorder=1,
                        )
                        ax.add_patch(circ)
                        ax.text(
                            cx,
                            cy,
                            f"Z{rid+1}",
                            fontsize=7,
                            color="green",
                            ha="left",
                            va="bottom",
                            alpha=0.8,
                        )
                
                # Zonas L/R de la mesa para depuración
                #_plot_TABLE_POLY_2(
                #    ax,
                #    TABLE_ZONE_L,
                #    edgecolor='green',
                #    linewidth=1.4,
                #    facecolor='none',
                #    linestyle='--',
                #    alpha=0.7,
                #    annotate=False,
                #    zorder=0
                #)
                #_plot_TABLE_POLY_2(
                #    ax,
                #    TABLE_ZONE_R,
                #    edgecolor='blue',
                #    linewidth=1.4,
                #    facecolor='none',
                #    linestyle='--',
                #    alpha=0.7,
                #    annotate=False,
                #    zorder=0
                #)
                

                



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
                #jpg_out = os.path.splitext(png_out)[0] + ".jpg"
                #savefig_force(jpg_out, bbox_inches="tight", dpi=150)


                plt.close()
                print(f"[OK] {png_out}")
            except Exception as e:
                print(f"[WARN] plot_wide {csv_in}: {e}")

        plot_wide(pred_csv,
                  os.path.join(OUTPUT_DIR, f"{base_prefix}_prediction_trajectory_line_cam2.png"),
                  f"{base_prefix} — prediction (cx,cy)")
        plot_wide(corr_csv,
                  os.path.join(OUTPUT_DIR, f"{base_prefix}_correction_trajectory_line_cam2.png"),
                  f"{base_prefix} — correction (cx,cy)")

        # RTS por centroide (columna por tid) + plot
        def rts_wide(csv_in, csv_out, png_out, title, q_proc=5e-4, r_meas=4.0):
            """
            RTS solo FUERA del tablero:
              - para cada track (tid):
                  * se lee toda la trayectoria (correction)
                  * se detecta si el punto está dentro o fuera de TABLE_POLY_2
                  * se aplica RTS solo a los puntos FUERA
                  * los puntos DENTRO se mantienen tal cual
              - el CSV y el plot son continuos (no se pierden puntos en mesa)
            """
            try:
                with open(csv_in, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    rows = list(reader)
                    if not rows:
                        return

                    frames = [int(float(r["frame_index"])) for r in rows]
                    cols = reader.fieldnames or []
                    tids_local = [c[:-3] for c in cols if c.endswith("_cx")]

                    headers = (
                        ["frame_index"]
                        + [f"{tid}_cx" for tid in tids_local]
                        + [f"{tid}_cy" for tid in tids_local]
                    )
                    ensure_dir(csv_out)
                    with open(csv_out, "w", newline="", encoding="utf-8") as fo:
                        w = csv.writer(fo)
                        w.writerow(headers)

                        # suavizados + serie para plot
                        series = defaultdict(lambda: {"x": [], "y": []})

                        # construir fila a fila (frames ordenados)
                        frames_sorted = sorted(frames)
                        out_rows = {
                            fr: [fr]
                            + [""] * len(tids_local)
                            + [""] * len(tids_local)
                            for fr in frames_sorted
                        }

                        # ---- por cada track (tid) aplicamos RTS solo fuera de mesa ----
                        for idx, tid in enumerate(tids_local):
                            cx_key = f"{tid}_cx"
                            cy_key = f"{tid}_cy"

                            f_all, x_all, y_all = [], [], []
                            inside_flags = []

                            # recogemos TODA la serie (mesa + fuera)
                            for r in rows:
                                if r.get(cx_key, "") != "" and r.get(cy_key, "") != "":
                                    fr = int(float(r["frame_index"]))
                                    x = float(r[cx_key])
                                    y = float(r[cy_key])
                                    f_all.append(fr)
                                    x_all.append(x)
                                    y_all.append(y)
                                    # ¿está el punto dentro del tablero?
                                    inside = _point_in_poly((x, y), TABLE_POLY_2)
                                    inside_flags.append(inside)

                            if not f_all:
                                continue

                            # por defecto: la serie suavizada es igual que la original
                            xs_sm = list(x_all)
                            ys_sm = list(y_all)

                            # índices de puntos FUERA de la mesa
                            off_idx = [i for i, inside in enumerate(inside_flags) if not inside]

                            # si hay al menos 2 puntos fuera, aplicamos RTS SOLO a esos
                            if len(off_idx) >= 2:
                                frames_off = [f_all[i] for i in off_idx]
                                xs_off = [x_all[i] for i in off_idx]
                                ys_off = [y_all[i] for i in off_idx]

                                xs_off_s, ys_off_s = _rts_xy_series(
                                    frames_off, xs_off, ys_off,
                                    q_proc=q_proc, r_meas=r_meas
                                )

                                # mapeamos de vuelta los suavizados solo a los puntos fuera
                                for local_i, global_i in enumerate(off_idx):
                                    xs_sm[global_i] = xs_off_s[local_i]
                                    ys_sm[global_i] = ys_off_s[local_i]

                            # volcamos TODA la serie (mesa + fuera) al CSV
                            for fr, x_s, y_s in zip(f_all, xs_sm, ys_sm):
                                row = out_rows.get(fr)
                                if row is not None:
                                    row[1 + idx] = x_s  # bloque cx
                                    row[1 + len(tids_local) + idx] = y_s  # bloque cy

                            # serie para plot, ordenada por frame
                            order = np.argsort(f_all)
                            xs_plot = np.array(xs_sm)[order]
                            ys_plot = np.array(ys_sm)[order]
                            series[tid]["x"] = xs_plot.tolist()
                            series[tid]["y"] = ys_plot.tolist()

                        # volcar todas las filas
                        for fr in frames_sorted:
                            w.writerow(out_rows[fr])

                    print(f"[OK] {csv_out}")

                    # ---- PLOT RTS (igual que antes, pero usando 'series') ----
                    plt.figure()
                    ax = plt.gca()
                    _plot_TABLE_POLY_2(
                        ax,
                        TABLE_POLY_2,
                        edgecolor='orange',
                        linewidth=1.8,
                        facecolor='none',
                        linestyle='-',
                        alpha=0.9,
                        annotate=False,
                        zorder=0
                    )
                    # === Dibujar density regions de ESTA clase también en la RTS ===
                    if getattr(self, "density_regions", None):
                        for rid, reg in enumerate(self.density_regions):
                            center = reg.get("center")
                            if not center:
                                continue
                            cx, cy = center
                            radius_reg = DENSITY_RADIUS_GLASS_PX if self.class_id == 5 else DENSITY_RADIUS_PX

                            circ = Circle(
                                (cx, cy),
                                radius_reg,
                                edgecolor="green",
                                facecolor="none",
                                linestyle="--",
                                linewidth=1.0,
                                alpha=0.7,
                                zorder=1,
                            )
                            ax.add_patch(circ)
                            ax.text(
                                cx,
                                cy,
                                f"Z{rid+1}",
                                fontsize=7,
                                color="green",
                                ha="left",
                                va="bottom",
                                alpha=0.8,
                            )


                    if PLOTS_MATCH_IMAGE_Y:
                        ax.invert_yaxis()

                    for tid, d in series.items():
                        if d["x"] and d["y"]:
                            plt.plot(d["x"], d["y"], linewidth=1.2, label=tid)

                    plt.title(title + " (RTS fuera de mesa)")
                    plt.xlabel("cx (px)")
                    plt.ylabel("cy (px)")
                    plt.gca().set_aspect("equal", adjustable="box")
                    plt.grid(True, linestyle="--", alpha=0.3)
                    if len(series) > 0:
                        plt.legend(fontsize=8, ncol=2)

                    ensure_dir(png_out)
                    savefig_force(png_out, bbox_inches="tight", dpi=150)
                    plt.close()
                    print(f"[OK] {png_out}")
            except Exception as e:
                print(f"[WARN] rts_wide {csv_in}: {e}")



            #altura de except    

        #rts_wide(pred_csv,
        #         os.path.join(OUTPUT_DIR, f"{base_prefix}_prediction_trajectory_RTS_cam2.csv"),
        #         os.path.join(OUTPUT_DIR, f"{base_prefix}_prediction_trajectory_RTS_line_cam2.png"),
        #         f"{base_prefix} — prediction RTS")
        corr_rts_csv = os.path.join(OUTPUT_DIR, f"{base_prefix}_correction_trajectory_RTS_cam2.csv")
        corr_rts_png = os.path.join(OUTPUT_DIR, f"{base_prefix}_correction_trajectory_RTS_line_cam2.png")

        rts_wide(corr_csv,
                 corr_rts_csv,
                 corr_rts_png,
                 f"{base_prefix} — correction RTS")

        # === NUEVO: exportar también trayectorias en 3D WCS (por track y tipo) ===
        self._export_wcs_3d_all(base_prefix, pred_csv, corr_csv, corr_rts_csv)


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
# =========================
# PERSON LOGGER (8 ficheros + WCS 3D con Varianza)
# =================================================
class PersonLoggerExact:
    def __init__(self):
        # Guardamos: (frame, cx, cy, var_x, var_y)
        self.pred = []  
        self.corr = []  

    def add_pred(self, frame_index, state_pre, variance=(10.0, 10.0)):
        self.pred.append((int(frame_index), float(state_pre[0]), float(state_pre[1]), variance[0], variance[1]))

    def add_corr(self, frame_index, state_post, variance=(10.0, 10.0)):
        self.corr.append((int(frame_index), float(state_post[0]), float(state_post[1]), variance[0], variance[1]))

    def _write_csv(self, rows, path):
        ensure_dir(path)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w=csv.writer(f); w.writerow(["frame_index","cx","cy"])
            for r in rows: w.writerow([r[0], r[1], r[2]]) # Solo frame, cx, cy para el CSV 2D antiguo

    def _plot_csv(self, csv_in, png_out, title):
        # (Misma lógica de plot que tenías, usamos solo cx, cy)
        xs,ys=[],[]
        try:
            with open(csv_in,"r",encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    if row.get("cx")=="" or row.get("cy")=="": continue
                    xs.append(float(row["cx"])); ys.append(float(row["cy"]))
        except FileNotFoundError: return
        plt.figure()
        ax = plt.gca()
        # CORRECCIÓN: Usar la función específica de Cam2 (_plot_TABLE_POLY_2)
        _plot_TABLE_POLY_2(ax, TABLE_POLY_2, 
                           edgecolor='orange', linewidth=1.8, facecolor='none', linestyle='-',
                           alpha=0.9, annotate=False, zorder=0)
        if PLOTS_MATCH_IMAGE_Y: ax.invert_yaxis()
        if xs and ys:
            plt.plot(xs,ys,linewidth=1.5); plt.scatter(xs,ys,s=10)
        plt.title(title); plt.xlabel("cx (px)"); plt.ylabel("cy (px)")
        plt.gca().set_aspect("equal",adjustable="box"); plt.grid(True,linestyle="--",alpha=0.3)
        ensure_dir(png_out)
        savefig_force(png_out, bbox_inches="tight", dpi=150)
        plt.close()
        print(f"[OK] {png_out}")

    def _export_wcs_person(self, rows, kind, cam_suffix):
        """Genera el CSV 3D WCS con VARIANZAS para el Fusionador."""
        # Detectar conversor global (cam1 o cam2)
        converter = UV2WCS_CAM1 if 'UV2WCS_CAM1' in globals() and UV2WCS_CAM1 else None
        if not converter: 
            converter = UV2WCS_CAM2 if 'UV2WCS_CAM2' in globals() and UV2WCS_CAM2 else None
        
        if not converter: return

        # Determinar carpeta de salida WCS correcta
        wcs_dir = os.path.join(OUTPUT_DIR, f"WCS_trajectories_{cam_suffix}")
        os.makedirs(wcs_dir, exist_ok=True)
        
        csv_path = os.path.join(wcs_dir, f"ID_00_{kind}_WCS_{cam_suffix}.csv")
        
        # Parámetros intrínsecos para error 3D
        try: fx, fy = converter.image_to_world.fx, converter.image_to_world.fy
        except: fx, fy = 1000.0, 1000.0

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["frame_index", "Xw", "Yw", "Zw", "Var_X", "Var_Y", "Var_Z"])
            
            # rows contiene: (frame, cx, cy, var_x, var_y)
            # Ordenar por frame
            rows_sorted = sorted(rows, key=lambda x: x[0])
            
            for item in rows_sorted:
                fr, cx, cy, vx, vy = item
                
                # Convertir a WCS
                # Nota: necesitamos la función global uv_to_wcs_camX correcta
                if cam_suffix == "cam1":
                    wcs = uv_to_wcs_cam1(fr, cx, cy) if 'uv_to_wcs_cam1' in globals() else None
                else:
                    wcs = uv_to_wcs_cam2(fr, cx, cy) if 'uv_to_wcs_cam2' in globals() else None
                
                if wcs is None: continue
                Xw, Yw, Zw = wcs
                
                # Propagar Varianza a 3D (Misma lógica que ClassObjectTracker)
                depth_est = 2500.0 # mm aprox
                scale_x = (depth_est / fx) ** 2
                scale_y = (depth_est / fy) ** 2
                
                Var_X = scale_x * vx
                Var_Y = scale_y * vy
                Var_Z = 225.0 # Error fijo en profundidad
                
                w.writerow([fr, f"{Xw:.3f}", f"{Yw:.3f}", f"{Zw:.3f}", 
                            f"{Var_X:.3f}", f"{Var_Y:.3f}", f"{Var_Z:.3f}"])
        print(f"[OK] Person WCS 3D: {csv_path}")

    def _rts_file(self, csv_in, csv_out, png_out, title):
        # (Misma lógica RTS 2D, sin cambios, solo para visualización local)
        # ... [Omitido para brevedad, mantener tu código original aquí o copiar del bloque anterior si lo borraste]
        # Si prefieres mantenerlo simple, la exportación RTS 3D de Persona 
        # requeriría recalcular el RTS sobre los datos guardados.
        pass 

    def export_all(self):
        # Ordenar
        self.pred.sort(key=lambda t:t[0])
        self.corr.sort(key=lambda t:t[0])
        
        # Detectar cámara
        cam_suffix = "cam1" if "cam1" in OUTPUT_DIR else "cam2"
        
        # 1. Exportar 2D (Legacy/Plots)
        base_pred = os.path.join(OUTPUT_DIR, f"ID_00_prediction_trajectory_{cam_suffix}.csv")
        base_corr = os.path.join(OUTPUT_DIR, f"ID_00_correction_trajectory_{cam_suffix}.csv")
        
        self._write_csv(self.pred, base_pred)
        self._write_csv(self.corr, base_corr)
        self._plot_csv(base_pred, base_pred.replace(".csv", ".png"), f"ID_00 Pred {cam_suffix}")
        self._plot_csv(base_corr, base_corr.replace(".csv", ".png"), f"ID_00 Corr {cam_suffix}")
        
        # 2. EXPORTAR 3D WCS (¡CRÍTICO PARA FUSIÓN!)
        self._export_wcs_person(self.pred, "prediction", cam_suffix)
        self._export_wcs_person(self.corr, "correction", cam_suffix)
        
        # Nota: RTS para persona lo dejamos opcional o basado en 2D, 
        # pero para fusión "correction" es lo más importante.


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
    
    overlay = image_rgb.copy()
    polys_i32 = [p.astype(np.int32) for p in CONFLICT_ZONES if p is not None]

    # Gris clarito translúcido
    alpha = 0.25  # transparencia del relleno
    cv2.fillPoly(overlay, polys_i32, color=(210, 210, 210))  # gris claro
    image_rgb = cv2.addWeighted(overlay, alpha, image_rgb, 1.0 - alpha, 0.0)



    

    # Borde un poco más oscuro
    cv2.polylines(
        image_rgb,
        polys_i32,
        isClosed=True,
        color=(170, 170, 170),
        thickness=2
    )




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
                    
    image_rgb = draw_table_edges(image_rgb, TABLE_POLY_2, color=(0,255,255), thickness=2,
                             show_vertices=True, annotate=True, dashed=False)
    
    # === 3) Dibujar TODAS las density regions detectadas (círculos verdes) ===
    # === 3) Dibujar TODAS las density regions detectadas (círculos verdes) ===
    # (desactivado para no pintar las density regions en los frames overlay)
    # try:
    #     for cid, zones in DENSITY_ZONES_BY_CLASS_GLOBAL.items():
    #         for rid, reg in enumerate(zones):
    #             center = reg.get("center")
    #             if not center:
    #                 continue
    #             cx, cy = center
    #             if not np.isfinite([cx, cy]).all():
    #                 continue
    #
    #             radius_reg = DENSITY_RADIUS_GLASS_PX if cid == 5 else DENSITY_RADIUS_PX
    #
    #             cv2.circle(
    #                 image_rgb,
    #                 (int(cx), int(cy)),
    #                 int(radius_reg),
    #                 (0, 255, 0),
    #                 2,
    #             )
    #
    #             txt = f"{cid}_Z{rid+1}"
    #             cv2.putText(
    #                 image_rgb,
    #                 txt,
    #                 (int(cx) + 4, int(cy) - 4),
    #                 cv2.FONT_HERSHEY_SIMPLEX,
    #                 0.45,
    #                 (0, 255, 0),
    #                 1,
    #                 cv2.LINE_AA,
    #             )
    # except NameError:
    #     # Por si aún no se han calculado las density regions
    #     pass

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
        if meta["state"]=="Confirmed":
            kf = ACTIVE_TRACKERS[tid].kf
            # Obtener varianza usando el nuevo método
            var_p = ACTIVE_TRACKERS[tid].get_pos_variance()
            person_logger.add_pred(k1_idx, kf.statePre.flatten(), var_p)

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
            var_c = tr.get_pos_variance()
            person_logger.add_corr(k1_idx, tr.get_state(), var_c)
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


    # 3bis) Calcular DENSITY REGIONS en toda la secuencia (igual que en analyse_cam2_20251130)
    by_class = collect_centroids_all_frames(frames_all)
    density_zones_by_class = detect_density_zones_by_class(
        by_class,
        min_frame=DENSITY_MIN_FRAME,
        radius_px=DENSITY_RADIUS_PX,
        min_points=DENSITY_MIN_POINTS,
        exclude_ids=DENSITY_EXCLUDE_IDS,
    )


    # Hacer accesibles las zonas de densidad para la visualización
    global DENSITY_ZONES_BY_CLASS_GLOBAL
    DENSITY_ZONES_BY_CLASS_GLOBAL = density_zones_by_class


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
        table_diag = _table_diag_px(TABLE_POLY_2)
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
    route_json_OD     = "C:/TFGRepos/tfg_kalmanFilter/DATA/EYEFUL/EYEFULDB-labeling/pred_JSON/C013_AMC-20230414/TAB-101748/cam2_KR1/20230414-101748-C013_AMC-TAB-0000-cam2_KR1-OD.json"
    route_json_imag   = "C:/TFGRepos/tfg_kalmanFilter/DATA/EYEFUL/EYEFULDB-DIST-SPLIT/C013_AMC-20230414/TAB-101748/cam2_KR1/rgb"
    
    k_inicial = 0
    k_final   = 3500
    n_k       = 10
    pause     = 0.000000001
    #K para vasos : 2700 -3500

    frame_indices = list(range(k_inicial, k_final+1, n_k))
    print("Frames to be analyzed:", frame_indices)

     # === Inicializar conversor uv->WCS para cam2 ===
    try:
        UV2WCS_CAM2 = UVToWCS(CAM2_YAML, CAM2_ROOM, CAM2_CAMERA, CAM2_MEAS_UNITS)
        print("[WCS] UVToWCS_CAM2 inicializado correctamente.")

        # Intentar inicializar la mesa en WCS usando el primer frame analizado
        if frame_indices:
            init_table_wcs_polygon(frame_indices[0])

    except Exception as e:
        UV2WCS_CAM2 = None
        print(f"[WARN] No se pudo inicializar UVToWCS_CAM2: {e}")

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
