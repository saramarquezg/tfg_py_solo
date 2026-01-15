# wcs_20260101_table_poly_management.py
# ------------------------------------------------------------
# Standalone script to generate 6 PNG images for TFG explanation.
#
# Outputs (PNG) to:
#   C:\TFGRepos\SMG_MemoriaTFG\Book\figures\wcs_20260101_table_poly_management
#
# Files:
#   1) cam1_table_poly_frame_ref.png
#   2) cam2_table_poly_frame_ref.png
#   3) cam1_table_poly_wcs_raw.png
#   4) cam2_table_poly_wcs_raw.png
#   5) cam1_table_poly_wcs_hybrid_anchor.png
#   6) cam1_table_poly_wcs_raw_vs_hybrid.png  (HYBRID defines the view; RAW is overlaid after)
#
# Key requirements implemented:
# - Uses ONLY exact REF_FRAME_INDEX (default 3000). No "closest frame".
# - All 3D figures are rotated (visualization-only) so the table plane appears horizontal.
# - In the comparison figure, the view/rotation is defined using HYBRID_ANCHOR, then RAW is drawn afterwards.
#
# Dependencies: numpy, opencv-python, matplotlib, pyyaml
# ------------------------------------------------------------

import os
from pathlib import Path
import numpy as np
import cv2
import yaml

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


# ============================================================
# CONFIG (AJUSTA SOLO ESTO SI HACE FALTA)
# ============================================================

# IMPORTANT: user wants the images here (TFG book figures folder)
OUT_DIR = r"C:\TFGRepos\SMG_MemoriaTFG\Book\figures\wcs_20260101_table_poly_management"

# Exact frame to use for EVERYTHING
REF_FRAME_INDEX = 3000

# Data paths (adjust if needed)
CAM1_RGB_DIR   = r"C:\TFGRepos\tfg_kalmanFilter\DATA\EYEFUL\EYEFULDB-DIST-INSERT\C013_AMC-20230414\TAB-101748\cam1_KZ1\rgb-l"
CAM1_DEPTH_DIR = r"C:\TFGRepos\tfg_kalmanFilter\DATA\EYEFUL\EYEFULDB-DIST-INSERT\C013_AMC-20230414\TAB-101748\cam1_KZ1\depth"

CAM2_RGB_DIR   = r"C:\TFGRepos\tfg_kalmanFilter\DATA\EYEFUL\EYEFULDB-DIST-SPLIT\C013_AMC-20230414\TAB-101748\cam2_KR1\rgb"
CAM2_DEPTH_DIR = r"C:\TFGRepos\tfg_kalmanFilter\DATA\EYEFUL\EYEFULDB-DIST-SPLIT\C013_AMC-20230414\TAB-101748\cam2_KR1\depth"

# Calibration
YAML_PATH = r"C:\TFGRepos\GEINTRA_cameras_tools\geintra_cameras_tools\calibration_files\calibration_URJC_apartment.yaml"
ROOM_NAME = "Kitchen"
CAM1_NAME = "cam1"
CAM2_NAME = "cam2"

# Depth units (usually mm). Keep consistent with your pipeline.
MEAS_UNITS = "mm"  # "mm" or "m"

# Exact filename patterns to locate frame 3000. Add patterns if your dataset differs.
FRAME_PATTERNS = [
    "{idx:06d}.{ext}",        # 0003000.png
    "frame_{idx:06d}.{ext}",  # frame_0003000.png
    "rgb_{idx:06d}.{ext}",    # rgb_0003000.png
    "{idx}.{ext}",            # 3000.png
]

# Table polygons in image coordinates (as used in your pipeline)
TABLE_POLY_CAM1 = np.array([
    [1055, 386],  # V0
    [1251, 435],  # V1
    [992,  674],  # V2
    [773,  576],  # V3 (anchor)
], dtype=np.float32)

TABLE_POLY_CAM2 = np.array([
    [705.0, 445.0],  # V0
    [454.0, 460.0],  # V1
    [510.0, 290.0],  # V2
    [667.0, 290.0],  # V3
], dtype=np.float32)

# 3D plot view (after plane is made horizontal)
VIEW_ELEV_AZIM = (25, -55)


# ============================================================
# IO: EXACT FRAME READERS
# ============================================================

def _list_dir_sample(folder: str, n=12):
    p = Path(folder)
    if not p.exists():
        return []
    files = sorted([x.name for x in p.iterdir() if x.is_file()])
    return files[:n]


def _find_exact_frame_file(folder: str, frame_idx: int, exts=("png", "jpg", "jpeg"), patterns=None):
    if patterns is None:
        patterns = FRAME_PATTERNS
    for ext in exts:
        for pat in patterns:
            fname = pat.format(idx=frame_idx, ext=ext)
            fp = os.path.join(folder, fname)
            if os.path.exists(fp):
                return fp
    return None


def read_rgb_exact(rgb_dir: str, frame_idx: int):
    fp = _find_exact_frame_file(rgb_dir, frame_idx, exts=("png", "jpg", "jpeg"))
    if fp is None:
        sample = _list_dir_sample(rgb_dir)
        raise RuntimeError(
            f"No existe RGB exacto del frame {frame_idx} en:\n  {rgb_dir}\n"
            f"Patrones probados: {FRAME_PATTERNS}\n"
            f"Ejemplo de archivos en carpeta: {sample}"
        )
    img = cv2.imread(fp, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"OpenCV no pudo leer el RGB: {fp}")
    return img, fp


def read_depth_exact(depth_dir: str, frame_idx: int):
    fp = _find_exact_frame_file(depth_dir, frame_idx, exts=("png", "jpg", "jpeg"))
    if fp is None:
        sample = _list_dir_sample(depth_dir)
        raise RuntimeError(
            f"No existe DEPTH exacto del frame {frame_idx} en:\n  {depth_dir}\n"
            f"Patrones probados: {FRAME_PATTERNS}\n"
            f"Ejemplo de archivos en carpeta: {sample}"
        )
    depth = cv2.imread(fp, cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise RuntimeError(f"OpenCV no pudo leer el DEPTH: {fp}")
    return depth, fp


# ============================================================
# CALIBRATION (flexible YAML parser)
# ============================================================

def _flatten_keys(d, prefix=""):
    items = []
    if isinstance(d, dict):
        for k, v in d.items():
            kk = f"{prefix}/{k}" if prefix else str(k)
            items.extend(_flatten_keys(v, kk))
    else:
        items.append((prefix, d))
    return items


def _as_3x3(m):
    # OpenCV-like dict format
    if isinstance(m, dict) and "data" in m and "rows" in m and "cols" in m:
        rows, cols = int(m["rows"]), int(m["cols"])
        data = np.array(m["data"], dtype=float).reshape(rows, cols)
        if data.shape == (3, 3):
            return data
    arr = np.array(m, dtype=float)
    return arr if arr.shape == (3, 3) else None


def _try_get_intrinsics_from_node(node):
    if not isinstance(node, dict):
        return None

    # direct list
    for key in ("intrinsics", "Intrinsics", "intri", "K_params"):
        if key in node and isinstance(node[key], (list, tuple)) and len(node[key]) == 4:
            fx, fy, cx, cy = node[key]
            return float(fx), float(fy), float(cx), float(cy)

    # camera matrix
    for key in ("K", "camera_matrix", "CameraMatrix"):
        if key in node:
            K = _as_3x3(node[key])
            if K is not None:
                return float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])

    # explicit fields
    if all(k in node for k in ("fx", "fy", "cx", "cy")):
        return float(node["fx"]), float(node["fy"]), float(node["cx"]), float(node["cy"])

    return None


def _try_get_extrinsics_from_node(node):
    if not isinstance(node, dict):
        return None

    # 4x4 matrix
    for key in ("H", "T", "extrinsic_matrix", "extrinsics_matrix"):
        if key in node:
            H = np.array(node[key], dtype=float)
            if H.shape == (4, 4):
                return H[:3, :3], H[:3, 3]

    # nested dict
    if "extrinsics" in node and isinstance(node["extrinsics"], dict):
        ex = node["extrinsics"]
        for rk in ("rotation", "R", "rot"):
            for tk in ("translation", "t", "trans"):
                if rk in ex and tk in ex:
                    R = _as_3x3(ex[rk])
                    t = np.array(ex[tk], dtype=float).reshape(3,)
                    if R is not None:
                        return R, t

    # direct keys
    for rk in ("rotation", "R", "rot"):
        for tk in ("translation", "t", "trans"):
            if rk in node and tk in node:
                R = _as_3x3(node[rk])
                t = np.array(node[tk], dtype=float).reshape(3,)
                if R is not None:
                    return R, t

    return None


def load_camera_calibration(yaml_path: str, room: str, camera: str):
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    node = None
    if isinstance(data, dict):
        room_node = data.get(room) or data.get(room.lower()) or data.get(room.upper())
        if isinstance(room_node, dict):
            node = room_node.get(camera) or room_node.get(camera.lower()) or room_node.get(camera.upper())

    search_space = []
    if isinstance(node, dict):
        search_space.append(node)

    # scan for key == camera
    if isinstance(data, dict):
        flat = _flatten_keys(data)
        for path, value in flat:
            if path.split("/")[-1] == camera and isinstance(value, dict):
                search_space.append(value)

    search_space.append(data)

    intr = None
    extr = None

    def scan(dct):
        nonlocal intr, extr
        if not isinstance(dct, dict):
            return
        intr = intr or _try_get_intrinsics_from_node(dct)
        extr = extr or _try_get_extrinsics_from_node(dct)
        if intr is not None and extr is not None:
            return
        for _, v in dct.items():
            if isinstance(v, dict):
                scan(v)
            if intr is not None and extr is not None:
                return

    for sp in search_space:
        scan(sp)
        if intr is not None and extr is not None:
            break

    if intr is None or extr is None:
        raise RuntimeError(
            f"No se pudo extraer intrínsecos/extrínsecos del YAML para room='{room}', camera='{camera}'.\n"
            f"YAML: {yaml_path}"
        )

    fx, fy, cx, cy = intr
    R, t = extr
    return (fx, fy, cx, cy), np.array(R, dtype=float), np.array(t, dtype=float).reshape(3,)


# ============================================================
# UV+DEPTH -> WCS (minimal)
# ============================================================

class UVToWCS:
    def __init__(self, yaml_path: str, room: str, camera: str, meas_units: str = "mm"):
        self.meas_units = meas_units
        self.intr, self.R, self.t = load_camera_calibration(yaml_path, room, camera)

    def uv_to_wcs(self, pixels_uv, depth_map):
        fx, fy, cx, cy = self.intr
        out = []
        for (u, v) in pixels_uv:
            u_i, v_i = int(u), int(v)
            z = float(depth_map[v_i, u_i])
            if z <= 0:
                out.append(None)
                continue
            x = (u - cx) * z / fx
            y = (v - cy) * z / fy
            p_ccs = np.array([x, y, z], dtype=float)
            p_wcs = (self.R @ p_ccs) + self.t
            if self.meas_units == "m":
                p_wcs = p_wcs * 0.001
            out.append(p_wcs)
        return out


def repair_depth_local_median(depth_map, u, v, win=5):
    """If depth_map[v,u] <= 0, replace with median of local patch."""
    h, w = depth_map.shape[:2]
    u = int(u); v = int(v)
    if not (0 <= u < w and 0 <= v < h):
        return False
    if depth_map[v, u] > 0:
        return True

    y1 = max(0, v - win)
    y2 = min(h, v + win + 1)
    x1 = max(0, u - win)
    x2 = min(w, u + win + 1)

    patch = depth_map[y1:y2, x1:x2]
    valids = patch[patch > 0]
    if valids.size == 0:
        return False

    depth_map[v, u] = np.median(valids).astype(depth_map.dtype)
    return depth_map[v, u] > 0


def uv_poly_to_wcs(converter: UVToWCS, poly_uv: np.ndarray, depth_map, repair_win=5, require_n=4):
    poly_uv = np.array(poly_uv, dtype=float)
    d = depth_map.copy()

    pixels = []
    for (u, v) in poly_uv:
        repair_depth_local_median(d, u, v, win=repair_win)
        pixels.append((float(u), float(v)))

    pts = converter.uv_to_wcs(pixels, d)

    if require_n is not None:
        bad = [i for i, p in enumerate(pts) if p is None]
        if bad:
            raise RuntimeError(
                f"No se pudieron proyectar {len(bad)} vértices (depth inválido) en índices {bad}. "
                f"Prueba aumentar repair_win o revisar DEPTH en esos píxeles."
            )

    return np.array([p for p in pts if p is not None], dtype=float)


# ============================================================
# RECTIFICATION (table plane + rectangle approximation)
# ============================================================

def rectify_polygon_geometry(raw_wcs_4x3: np.ndarray):
    """
    Forces a rectangle and a flat plane (constant Y) to reduce noise.
    Expects order [V0,V1,V2,V3]. Uses V2,V3 as base and rebuilds V0,V1.
    """
    raw = np.array(raw_wcs_4x3, dtype=float)
    if raw.shape[0] < 4:
        return raw

    p0, p1, p2, p3 = raw[0], raw[1], raw[2], raw[3]

    # flatten plane using average Y of V2,V3
    target_y = 0.5 * (p2[1] + p3[1])

    p3_xz = np.array([p3[0], p3[2]], dtype=float)
    p2_xz = np.array([p2[0], p2[2]], dtype=float)

    base_vec = p2_xz - p3_xz
    width = float(np.linalg.norm(base_vec))
    if width < 1e-6:
        unit_base = np.array([1.0, 0.0], dtype=float)
        width = 1.0
    else:
        unit_base = base_vec / width

    # estimate depth from (noisier) points
    p0_xz = np.array([p0[0], p0[2]], dtype=float)
    p1_xz = np.array([p1[0], p1[2]], dtype=float)
    d0 = float(np.linalg.norm(p0_xz - p3_xz))
    d1 = float(np.linalg.norm(p1_xz - p2_xz))
    depth = max(d0, d1, 1.0)

    perp = np.array([-unit_base[1], unit_base[0]], dtype=float)
    if np.dot((p0_xz - p3_xz), perp) < 0:
        perp = -perp
    unit_depth = perp / (np.linalg.norm(perp) + 1e-12)

    new_v3 = np.array([p3_xz[0], target_y, p3_xz[1]], dtype=float)
    v2_xz = p3_xz + unit_base * width
    new_v2 = np.array([v2_xz[0], target_y, v2_xz[1]], dtype=float)

    v0_xz = p3_xz + unit_depth * depth
    new_v0 = np.array([v0_xz[0], target_y, v0_xz[1]], dtype=float)

    v1_xz = v2_xz + unit_depth * depth
    new_v1 = np.array([v1_xz[0], target_y, v1_xz[1]], dtype=float)

    return np.array([new_v0, new_v1, new_v2, new_v3], dtype=float)


# ============================================================
# HYBRID ANCHOR (standalone)
# ============================================================

def init_table_wcs_HYBRID_ANCHOR(
    ref_frame_index: int,
    cam1_converter: UVToWCS,
    cam2_converter: UVToWCS,
    cam1_depth_dir: str,
    cam2_depth_dir: str,
    table_poly_cam2_uv: np.ndarray,
    anchor_v3_cam1_uv: tuple,
):
    """
    Hybrid strategy:
      - Anchor: V3 from CAM1 projected to WCS (using CAM1 depth).
      - Geometry: CAM2 table polygon projected to WCS, then rectified.
      - Fusion: translate CAM2 rectified polygon so its V3 matches CAM1 anchor V3.
    """
    depth1, _ = read_depth_exact(cam1_depth_dir, ref_frame_index)
    depth2, _ = read_depth_exact(cam2_depth_dir, ref_frame_index)

    u3, v3 = anchor_v3_cam1_uv
    ok = repair_depth_local_median(depth1, u3, v3, win=7)
    if not ok:
        raise RuntimeError("Depth inválido en ancla V3 de CAM1 incluso tras reparación local.")

    anchor_list = cam1_converter.uv_to_wcs([(float(u3), float(v3))], depth1)
    if not anchor_list or anchor_list[0] is None:
        raise RuntimeError("Fallo proyectando V3 ancla de CAM1 a WCS.")
    anchor_v3_wcs = np.array(anchor_list[0], dtype=float)

    cam2_poly_wcs_raw = uv_poly_to_wcs(cam2_converter, table_poly_cam2_uv, depth2, repair_win=5, require_n=4)
    cam2_poly_wcs_rect = rectify_polygon_geometry(cam2_poly_wcs_raw)

    v3_from_cam2 = cam2_poly_wcs_rect[3]
    translation = anchor_v3_wcs - v3_from_cam2
    cam1_poly_wcs_hybrid = cam2_poly_wcs_rect + translation

    return cam1_poly_wcs_hybrid, anchor_v3_wcs, cam2_poly_wcs_raw, cam2_poly_wcs_rect


# ============================================================
# 2D DRAWING (overlay on frame)
# ============================================================

def draw_table_poly_on_frame(img_bgr, poly_uv: np.ndarray, title: str = ""):
    img = img_bgr.copy()
    poly = np.array(poly_uv, dtype=int)

    for i in range(len(poly)):
        p1 = tuple(poly[i])
        p2 = tuple(poly[(i + 1) % len(poly)])
        cv2.line(img, p1, p2, (0, 255, 255), 2, cv2.LINE_AA)

    for i, (u, v) in enumerate(poly):
        cv2.circle(img, (int(u), int(v)), 6, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(img, f"V{i}", (int(u) + 8, int(v) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

    if title:
        cv2.putText(img, title, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)

    return img


# ============================================================
# 3D PLOTTING (rotate plane to horizontal for visualization)
# ============================================================

def _set_axes_equal_3d(ax):
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()

    x_range = abs(x_limits[1] - x_limits[0])
    x_middle = np.mean(x_limits)
    y_range = abs(y_limits[1] - y_limits[0])
    y_middle = np.mean(y_limits)
    z_range = abs(z_limits[1] - z_limits[0])
    z_middle = np.mean(z_limits)

    plot_radius = 0.5 * max([x_range, y_range, z_range])
    ax.set_xlim3d([x_middle - plot_radius, x_middle + plot_radius])
    ax.set_ylim3d([y_middle - plot_radius, y_middle + plot_radius])
    ax.set_zlim3d([z_middle - plot_radius, z_middle + plot_radius])


def _plane_normal_svd(points: np.ndarray):
    """Normal of best-fit plane using SVD (last right-singular vector)."""
    pts = np.array(points, dtype=float)
    c = pts.mean(axis=0)
    X = pts - c
    _, _, vh = np.linalg.svd(X, full_matrices=False)
    n = vh[-1, :]
    n = n / (np.linalg.norm(n) + 1e-12)
    return n, c


def _rotation_align_vectors(a: np.ndarray, b: np.ndarray):
    """Rodrigues rotation that maps vector a to b."""
    a = a / (np.linalg.norm(a) + 1e-12)
    b = b / (np.linalg.norm(b) + 1e-12)

    v = np.cross(a, b)
    s = np.linalg.norm(v)
    c = float(np.dot(a, b))

    if s < 1e-9:
        if c > 0:
            return np.eye(3)
        # 180-degree rotation around any axis orthogonal to a
        axis = np.array([1.0, 0.0, 0.0])
        if abs(np.dot(axis, a)) > 0.9:
            axis = np.array([0.0, 1.0, 0.0])
        v = np.cross(a, axis)
        v = v / (np.linalg.norm(v) + 1e-12)
        return -np.eye(3) + 2.0 * np.outer(v, v)

    vx = np.array([
        [0, -v[2], v[1]],
        [v[2], 0, -v[0]],
        [-v[1], v[0], 0],
    ], dtype=float)

    R = np.eye(3) + vx + (vx @ vx) * ((1 - c) / (s ** 2))
    return R


def _rotate_polys_for_plot(poly_arrays: list, ref_poly_index=0, target_axis=np.array([0.0, 0.0, 1.0])):
    """
    Rotate all polygons so that the plane of the reference polygon becomes horizontal (normal -> target_axis).
    Rotation is visualization-only.
    """
    ref = np.array(poly_arrays[ref_poly_index], dtype=float)
    n, center = _plane_normal_svd(ref)
    R = _rotation_align_vectors(n, target_axis)

    rotated = []
    for p in poly_arrays:
        p = np.array(p, dtype=float)
        pr = (p - center) @ R.T
        rotated.append(pr)
    return rotated


def plot_poly_3d(ax, poly_wcs: np.ndarray, label_prefix="", linewidth=2.0):
    pts = np.array(poly_wcs, dtype=float)
    if pts.shape[0] < 3:
        return
    closed = np.vstack([pts, pts[0]])
    ax.plot(closed[:, 0], closed[:, 1], closed[:, 2], linewidth=linewidth)
    for i, p in enumerate(pts):
        ax.scatter([p[0]], [p[1]], [p[2]], s=30)
        ax.text(p[0], p[1], p[2], f"{label_prefix}V{i}", fontsize=9)


def save_3d_fig(out_path: str, title: str, polys: list,
                view=VIEW_ELEV_AZIM, rotate_plane_to_horizontal=True, ref_poly_index=0):
    """
    polys: list of tuples (poly_wcs, label_prefix, linewidth)
    ref_poly_index: which polygon defines the plane alignment (view priority)
    """
    poly_arrays = [np.array(p[0], dtype=float) for p in polys]

    if rotate_plane_to_horizontal and len(poly_arrays) > 0:
        rotated_arrays = _rotate_polys_for_plot(poly_arrays, ref_poly_index=ref_poly_index)
    else:
        rotated_arrays = poly_arrays

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_title(title)

    for (orig, lab, lw), pr in zip(polys, rotated_arrays):
        plot_poly_3d(ax, pr, label_prefix=lab, linewidth=lw)

    ax.set_xlabel("X (WCS rotado)")
    ax.set_ylabel("Y (WCS rotado)")
    ax.set_zlabel("Z (WCS rotado)")
    ax.view_init(elev=view[0], azim=view[1])
    _set_axes_equal_3d(ax)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


# ============================================================
# MAIN
# ============================================================

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # --- Read EXACT RGB/DEPTH frame ---
    cam1_img, cam1_rgb_path = read_rgb_exact(CAM1_RGB_DIR, REF_FRAME_INDEX)
    cam2_img, cam2_rgb_path = read_rgb_exact(CAM2_RGB_DIR, REF_FRAME_INDEX)

    depth1, cam1_depth_path = read_depth_exact(CAM1_DEPTH_DIR, REF_FRAME_INDEX)
    depth2, cam2_depth_path = read_depth_exact(CAM2_DEPTH_DIR, REF_FRAME_INDEX)

    print("[OK] CAM1 RGB  :", cam1_rgb_path)
    print("[OK] CAM1 DEPTH:", cam1_depth_path)
    print("[OK] CAM2 RGB  :", cam2_rgb_path)
    print("[OK] CAM2 DEPTH:", cam2_depth_path)

    # --- 2D overlays ---
    out1 = os.path.join(OUT_DIR, "cam1_table_poly_frame_ref.png")
    out2 = os.path.join(OUT_DIR, "cam2_table_poly_frame_ref.png")

    img1 = draw_table_poly_on_frame(cam1_img, TABLE_POLY_CAM1, title=f"CAM1 | frame {REF_FRAME_INDEX:06d}")
    img2 = draw_table_poly_on_frame(cam2_img, TABLE_POLY_CAM2, title=f"CAM2 | frame {REF_FRAME_INDEX:06d}")

    cv2.imwrite(out1, img1)
    cv2.imwrite(out2, img2)

    # --- WCS converters ---
    cam1_conv = UVToWCS(YAML_PATH, ROOM_NAME, CAM1_NAME, MEAS_UNITS)
    cam2_conv = UVToWCS(YAML_PATH, ROOM_NAME, CAM2_NAME, MEAS_UNITS)

    # --- WCS raw polygons (direct) ---
    cam1_poly_wcs_raw = uv_poly_to_wcs(cam1_conv, TABLE_POLY_CAM1, depth1, repair_win=7, require_n=4)
    cam2_poly_wcs_raw = uv_poly_to_wcs(cam2_conv, TABLE_POLY_CAM2, depth2, repair_win=5, require_n=4)

    out3 = os.path.join(OUT_DIR, "cam1_table_poly_wcs_raw.png")
    out4 = os.path.join(OUT_DIR, "cam2_table_poly_wcs_raw.png")

    save_3d_fig(
        out3,
        title=f"CAM1 mesa WCS RAW (directo, sin anchor) | frame {REF_FRAME_INDEX:06d}",
        polys=[(cam1_poly_wcs_raw, "C1_", 2.2)],
        rotate_plane_to_horizontal=True,
        ref_poly_index=0,
    )

    save_3d_fig(
        out4,
        title=f"CAM2 mesa WCS RAW (directo) | frame {REF_FRAME_INDEX:06d}",
        polys=[(cam2_poly_wcs_raw, "C2_", 2.2)],
        rotate_plane_to_horizontal=True,
        ref_poly_index=0,
    )

    # --- HYBRID ANCHOR (table in CAM1 WCS) ---
    cam1_poly_wcs_hybrid, _, _, _ = init_table_wcs_HYBRID_ANCHOR(
        ref_frame_index=REF_FRAME_INDEX,
        cam1_converter=cam1_conv,
        cam2_converter=cam2_conv,
        cam1_depth_dir=CAM1_DEPTH_DIR,
        cam2_depth_dir=CAM2_DEPTH_DIR,
        table_poly_cam2_uv=TABLE_POLY_CAM2,
        anchor_v3_cam1_uv=(float(TABLE_POLY_CAM1[3, 0]), float(TABLE_POLY_CAM1[3, 1])),
    )

    out5 = os.path.join(OUT_DIR, "cam1_table_poly_wcs_hybrid_anchor.png")
    save_3d_fig(
        out5,
        title="CAM1 mesa WCS HYBRID_ANCHOR (Cam2 rectificada + ancla V3 Cam1)",
        polys=[(cam1_poly_wcs_hybrid, "H_", 2.8)],
        rotate_plane_to_horizontal=True,
        ref_poly_index=0,
    )

    # --- Comparison: HYBRID defines view + then RAW is overlaid ---
    # IMPORTANT: HYBRID first => ref_poly_index=0 (HYBRID plane defines horizontalization).
    out6 = os.path.join(OUT_DIR, "cam1_table_poly_wcs_raw_vs_hybrid.png")
    save_3d_fig(
        out6,
        title="Comparativa WCS: CAM1 RAW (directo) vs HYBRID_ANCHOR",
        polys=[
            (cam1_poly_wcs_hybrid, "H_", 2.8),   # HYBRID first: defines perspective/plane
            (cam1_poly_wcs_raw, "RAW_", 1.6),    # RAW drawn after: overlay
        ],
        rotate_plane_to_horizontal=True,
        ref_poly_index=0,
    )

    print("\n[OK] Imágenes generadas en:")
    print(" ", OUT_DIR)
    print("  -", out1)
    print("  -", out2)
    print("  -", out3)
    print("  -", out4)
    print("  -", out5)
    print("  -", out6)


if __name__ == "__main__":
    main()
