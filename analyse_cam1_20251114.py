#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
analyse_detections_cam1.py
---------------------------------
Recorre un JSON de detecciones y:
  1) Genera overlays por frame pintando TODAS las detecciones (mismo color por CLASS_ID).
  2) Genera, para cada CLASS_ID, una gráfica 2D (PNG) con los centroides a lo largo del tiempo
     (con la mesa en perspectiva) coloreados progresivamente con un arcoíris para indicar orden temporal.

Salida: carpetas "detections_20251114" y "trajectories_20251114" (y subcarpetas).
"""

from __future__ import annotations
import os
import json
import math
from collections import defaultdict

import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.cm import get_cmap

# =========================
# PARÁMETROS GLOBALES
# =========================
DETECTIONS_DIR = "detections_20251114"
TRAJ_DIR = os.path.join(DETECTIONS_DIR, "trajectories")
os.makedirs(DETECTIONS_DIR, exist_ok=True)
os.makedirs(TRAJ_DIR, exist_ok=True)



# Mismo sistema de ejes que la imagen (origen arriba-izquierda)
PLOTS_MATCH_IMAGE_Y = True

# --- POLÍGONO TABLERO (coords de imagen) ---
TABLE_POLY = np.array([
    [770.0, 576.3],     # V0
    [1054.1, 383.6],    # V1
    [1259.7, 435.7],    # V2
    [996.3, 680.5]      # V3
], dtype=np.float32)

# =========================
# UTILS
# =========================
def ensure_dir(path: str):
    d = os.path.dirname(path)
    if d and not os.path.exists(d):
        os.makedirs(d, exist_ok=True)

def savefig_force(path, *args, **kwargs):
    ensure_dir(path)
    try:
        if os.path.exists(path):
            os.remove(path)
    except Exception:
        pass
    plt.savefig(path, *args, **kwargs)

def normalize_bbox_xyxy(b):
    x1, y1, x2, y2 = map(float, b)
    if x2 < x1: x1, x2 = x2, x1
    if y2 < y1: y1, y2 = y2, y1
    return [x1, y1, x2, y2]

def centroid_xyxy(b):
    return np.array([(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0], dtype=float)

def draw_table_edges(image_rgb,
                     poly_np=TABLE_POLY,
                     color=(0, 255, 255),
                     thickness=2,
                     show_vertices=False,
                     annotate=False):
    if poly_np is None or len(poly_np) < 2:
        return image_rgb
    img = image_rgb.copy()
    pts_f = np.asarray(poly_np, dtype=float)
    N = len(pts_f)
    for i in range(N):
        p1 = pts_f[i]
        p2 = pts_f[(i + 1) % N]
        cv2.line(img, tuple(np.int32(p1)), tuple(np.int32(p2)), color, thickness, cv2.LINE_AA)
    if show_vertices or annotate:
        for i in range(N):
            p1 = pts_f[i]
            if show_vertices:
                cv2.circle(img, tuple(np.int32(p1)), 4, color, -1, lineType=cv2.LINE_AA)
                cv2.putText(img, f"V{i}", tuple(np.int32(p1 + [6, -6])),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2, cv2.LINE_AA)
                cv2.putText(img, f"V{i}", tuple(np.int32(p1 + [6, -6])),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return img

def plot_table_poly(ax, poly_np=TABLE_POLY,
                    edgecolor='orange', linewidth=1.8,
                    facecolor='none', linestyle='-', alpha=0.9, annotate=False):
    if poly_np is None or len(poly_np) < 3:
        return
    poly = np.asarray(poly_np, dtype=float)
    patch = MplPolygon(poly, closed=True,
                       edgecolor=edgecolor, facecolor=facecolor,
                       linestyle=linestyle, linewidth=linewidth,
                       alpha=alpha, zorder=0)
    ax.add_patch(patch)
    if annotate:
        for i, (x, y) in enumerate(poly):
            ax.text(x, y, f"V{i}", fontsize=8, color=edgecolor,
                    ha='left', va='bottom', alpha=alpha, zorder=1)

# =========================
# LECTURA Y VISUALIZACIÓN
# =========================
def read_od_json(json_path: str):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    frames = data.get('frames', [])
    return frames

def overlay_detections(frames, frame_indices, path_imgs: str | None, class_colors: dict[int, tuple]):
    out_dir = os.path.join(DETECTIONS_DIR, "frames_overlay")
    os.makedirs(out_dir, exist_ok=True)

    # Intenta obtener tamaño de imagen a partir de la primera
    H = W = None
    if path_imgs is not None and len(frame_indices) > 0:
        probe = os.path.join(path_imgs, f"{frame_indices[0]:06d}.png")
        img0 = cv2.imread(probe)
        if img0 is not None:
            H, W = img0.shape[:2]

    for fi in frame_indices:
        if not (0 <= fi < len(frames)):
            continue
        img = None
        if path_imgs:
            img_path = os.path.join(path_imgs, f"{fi:06d}.png")
            img = cv2.imread(img_path)
        if img is None:
            # si no hay imagen, crea un lienzo en blanco razonable
            if H is None or W is None:
                H, W = 720, 1280
            img = np.full((H, W, 3), 255, dtype=np.uint8)

        # Dibuja mesa
        img = draw_table_edges(img, TABLE_POLY, color=(0, 255, 255), thickness=2,
                            show_vertices=False, annotate=False)

        # Dibuja detecciones
        ods = frames[fi].get('od', [])
        for o in ods:
            bbox = o.get('bbox', None)
            cid = o.get('objectClass', None)
            if bbox is None or cid is None:
                continue
            bbox = normalize_bbox_xyxy(bbox)
            x1, y1, x2, y2 = map(int, bbox)
            color = class_colors.get(cid, (128, 128, 128))
            # caja
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            # centroide
            c = centroid_xyxy(bbox)
            cx, cy = int(c[0]), int(c[1])
            cv2.circle(img, (cx, cy), 4, color, -1, lineType=cv2.LINE_AA)
            # etiqueta
            cv2.putText(img, f"C{cid}", (cx + 6, cy - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 2, cv2.LINE_AA)
            cv2.putText(img, f"C{cid}", (cx + 6, cy - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

        out_path = os.path.join(out_dir, f"{fi:06d}.png")
        cv2.imwrite(out_path, img)
        print(f"[overlay] {out_path}")
    
#preview de overlays
def preview_overlays(frame_indices, max_plots=9):
    """
    Muestra en una ventana de matplotlib algunos frames overlay generados en
    DETECTIONS_DIR/frames_overlay para visualizarlos rápidamente.
    """
    out_dir = os.path.join(DETECTIONS_DIR, "frames_overlay")

    # Elegimos los primeros frames que realmente existan en disco
    picks = []
    for fi in frame_indices:
        img_path = os.path.join(out_dir, f"{fi:06d}.png")
        if os.path.exists(img_path):
            picks.append(fi)
        if len(picks) >= max_plots:
            break

    if not picks:
        print("[preview_overlays] No se encontraron PNG en frames_overlay para los índices dados.")
        return

    n = len(picks)
    ncols = min(3, n)
    nrows = math.ceil(n / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows))
    axes = np.array(axes).reshape(-1)

    for ax, fi in zip(axes, picks):
        img_path = os.path.join(out_dir, f"{fi:06d}.png")
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            ax.axis('off')
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        ax.imshow(img_rgb)
        ax.set_title(f"Frame {fi:06d}")
        ax.axis('off')

    # Apaga ejes sobrantes si hay más subplots que imágenes
    for ax in axes[len(picks):]:
        ax.axis('off')

    plt.tight_layout()
    plt.show()


def show_overlays_sequence(frame_indices, delay=0.1):
    """
    Muestra secuencialmente los PNG generados en DETECTIONS_DIR/frames_overlay
    usando una sola figura de matplotlib y plt.pause().
    """
    out_dir = os.path.join(DETECTIONS_DIR, "frames_overlay")

    # Activamos modo interactivo
    plt.ion()
    fig, ax = plt.subplots(figsize=(8, 6))
    im_handle = None

    for fi in frame_indices:
        img_path = os.path.join(out_dir, f"{fi:06d}.png")
        if not os.path.exists(img_path):
            continue

        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        if im_handle is None:
            im_handle = ax.imshow(img_rgb)
            ax.set_title(f"Frame {fi:06d}")
            ax.axis("off")
        else:
            im_handle.set_data(img_rgb)
            ax.set_title(f"Frame {fi:06d}")

        plt.pause(delay)

    # Al terminar, podemos dejar la última imagen en pantalla
    plt.ioff()
    plt.show()


def collect_centroids(frames, frame_indices):
    """Devuelve dict: class_id -> lista de (frame_idx, cx, cy)"""
    by_class = defaultdict(list)
    for fi in frame_indices:
        if not (0 <= fi < len(frames)):
            continue
        for o in frames[fi].get('od', []):
            cid = o.get('objectClass', None)
            bb  = o.get('bbox', None)
            if cid is None or bb is None:
                continue
            bb = normalize_bbox_xyxy(bb)
            c = centroid_xyxy(bb)
            by_class[int(cid)].append((int(fi), float(c[0]), float(c[1])))
    return by_class



def plot_centroids_per_class(by_class: dict[int, list[tuple]], title_prefix="CLASS"):
    """
    Para cada CLASS_ID genera un PNG con:
      - Polígono de la mesa
      - Centroides coloreados por tiempo (arcoíris) y unidos por una línea tenue
    """
    for cid, rows in by_class.items():
        if not rows:
            continue
        # ordena por frame
        rows = sorted(rows, key=lambda t: t[0])
        frames = np.array([r[0] for r in rows], dtype=float)
        xs = np.array([r[1] for r in rows], dtype=float)
        ys = np.array([r[2] for r in rows], dtype=float)

        # Normaliza a [0,1] para colorear por tiempo
        if len(frames) > 1:
            t_norm = (frames - frames.min()) / (frames.max() - frames.min() + 1e-9)
        else:
            t_norm = np.zeros_like(frames)

        cmap = get_cmap('hsv')  # arcoíris
        colors = cmap(t_norm)

        plt.figure(figsize=(6, 6))
        ax = plt.gca()
        plot_table_poly(ax, TABLE_POLY, edgecolor='orange', linewidth=1.8,
                        facecolor='none', linestyle='-', alpha=0.9, annotate=False)

        
        # trayectoria (solo para person (0) y tablecloth (14))
        if len(xs) >= 2 and cid in (0, 14):
            ax.plot(xs, ys, linewidth=1.0, alpha=0.35)





        sc = ax.scatter(xs, ys, c=t_norm, cmap='hsv', s=16, edgecolors='none')

        if PLOTS_MATCH_IMAGE_Y:
            ax.invert_yaxis()
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel('cx (px)')
        ax.set_ylabel('cy (px)')
        ax.set_title(f"{title_prefix}_{cid} — detecciones (cx,cy)")

        # barras de color discretas no necesarias, pero útil para comprobar progresión
        cbar = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Progresión temporal (0 → 1)')

        out_png = os.path.join(TRAJ_DIR, f"CLASS_{cid}_detecciones_cam1.png")
        savefig_force(out_png, bbox_inches='tight', dpi=150)
        plt.close()
        print(f"[plot] {out_png}")


def plot_detections_per_frame(frames, frame_indices, class_colors, title_prefix="FRAME"):
    """
    Para cada frame en frame_indices genera un PNG con:
      - Polígono de la mesa
      - Centroides de TODAS las detecciones de ese frame (coloreadas por CLASS_ID)
    """
    for fi in frame_indices:
        if not (0 <= fi < len(frames)):
            continue

        ods = frames[fi].get('od', [])
        if not ods:
            continue

        xs, ys, cols = [], [], []

        for o in ods:
            cid = o.get('objectClass', None)
            bb = o.get('bbox', None)
            if cid is None or bb is None:
                continue

            bb = normalize_bbox_xyxy(bb)
            c = centroid_xyxy(bb)
            xs.append(c[0])
            ys.append(c[1])

            # Color por clase usando la misma paleta que en los overlays
            bgr = class_colors.get(int(cid), (128, 128, 128))
            b, g, r = bgr
            cols.append((r / 255.0, g / 255.0, b / 255.0))

        if not xs:
            continue

        plt.figure(figsize=(6, 6))
        ax = plt.gca()

        # Polígono mesa
        plot_table_poly(ax, TABLE_POLY, edgecolor='orange', linewidth=1.8,
                        facecolor='none', linestyle='-', alpha=0.9, annotate=False)

        # Detecciones (centroides)
        ax.scatter(xs, ys, c=cols, s=20, edgecolors='black', linewidths=0.3)

        if PLOTS_MATCH_IMAGE_Y:
            ax.invert_yaxis()
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel('cx (px)')
        ax.set_ylabel('cy (px)')
        ax.set_title(f"{title_prefix}_{fi:06d} — detecciones (cx,cy)")

        


def build_class_palette(frames, frame_indices):
    """Devuelve un mapa cid->BGR (para OpenCV) estable según los cid presentes en los frames seleccionados."""
    cids = set()
    for fi in frame_indices:
        if not (0 <= fi < len(frames)):
            continue
        for o in frames[fi].get('od', []):
            cid = o.get('objectClass', None)
            if cid is not None:
                cids.add(int(cid))
    if not cids:
        return {}
    cids_sorted = sorted(list(cids))
    # usa cmap 'tab20' para colores distintos por clase
    cmap = get_cmap('tab20')
    class_colors = {}
    for idx, cid in enumerate(cids_sorted):
        rgba = cmap(float(idx) / max(1, len(cids_sorted)-1))
        # matplotlib RGBA [0..1] -> OpenCV BGR [0..255]
        r, g, b, a = rgba
        class_colors[cid] = (int(b*255), int(g*255), int(r*255))
    return class_colors

# =========================
# MAIN
# =========================


# =========================
# MAIN
# =========================
def main():
        # ---- Ajusta estas rutas a tu entorno ----
        route_json_OD   = "C:/TFGRepos/tfg_kalmanFilter/DATA/EYEFUL/EYEFULDB-labeling/pred_JSON/C013_AMC-20230414/TAB-101748/cam1_KZ1/20230414-101748-C013_AMC-TAB-0000-cam1_KZ1-OD.json"
        path_imgs       = "C:/TFGRepos/tfg_kalmanFilter/DATA/EYEFUL/EYEFULDB-DIST-INSERT/C013_AMC-20230414/TAB-101748/cam1_KZ1/rgb-l"

        # Rango de frames (usa el mismo esquema que usas en tu pipeline)
        k_inicial = 0
        k_final   = 45000
        n_k       = 10  # <- como pediste
        frame_indices = list(range(k_inicial, k_final + 1, n_k))

        print("Frames to be analyzed:", frame_indices)

        # 1) Cargar JSON
        try:
            frames = read_od_json(route_json_OD)
        except FileNotFoundError:
            print(f"[ERROR] JSON no encontrado: {route_json_OD}")
            return
        except json.JSONDecodeError:
            print(f"[ERROR] JSON inválido: {route_json_OD}")
            return
        if not frames:
            print("[ERROR] 'frames' vacío en el JSON")
            return

        # 2) Paleta fija por CLASS_ID (para overlays)
        class_colors = build_class_palette(frames, frame_indices)

        # 3) Overlays por frame (si no hay imágenes, se usa lienzo en blanco)
        overlay_detections(frames, frame_indices, path_imgs, class_colors)

        # 3bis) Reproducción secuencial de los overlays
        show_overlays_sequence(frame_indices, delay=0.1)

        # 4) Recolecta centroides por clase (en los frames elegidos)
        by_class = collect_centroids(frames, frame_indices)


        # 5) Gráficas 2D por CLASS_ID con arcoíris temporal
        plot_centroids_per_class(by_class, title_prefix="CLASS")

        # 6) Gráficas 2D por FRAME (cada n_k) con las detecciones pintadas
        plot_detections_per_frame(frames, frame_indices, class_colors, title_prefix="FRAME")

        print(f"\n[OK] Salida en:")
        print(f"   - Detecciones (overlays): {os.path.abspath(DETECTIONS_DIR)}")
        print(f"   - Trayectorias (plots 2D): {os.path.abspath(TRAJ_DIR)}")


if __name__ == "__main__":
    main()
