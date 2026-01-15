import sys
sys.path.append(r"C:\TFGRepos\GEINTRA_cameras_tools")

# Stub
import types
st = types.ModuleType("stereolabs_tools")
class HumanJointsData: pass
st.HumanJointsData = HumanJointsData
sys.modules["stereolabs_tools"] = st

from geintra_cameras_tools import UVToWCS
import cv2

yaml_path = r"C:\TFGRepos\GEINTRA_cameras_tools\geintra_cameras_tools\calibration_files\calibration_URJC_apartment.yaml"
room = "Kitchen"
camera = "cam2"
units = "mm"

converter = UVToWCS(yaml_path, room, camera, units)

# PON AQUI UN FRAME QUE EXISTE EN TUS DEPTH
depth_path = r"C:\TFGRepos\tfg_kalmanFilter\DATA\EYEFUL\EYEFULDB-DIST-SPLIT\C013_AMC-20230414\TAB-101748\cam2_KR1\depth\000010.png"

depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
print("depth shape =", depth.shape, depth.dtype)

# Píxel cualquiera
u, v = 1000, 500  
try:
    wcs = converter.uv_to_wcs([(u, v)], depth)
    print("result:", wcs)
except Exception as e:
    print("EXCEPTION:", e)
