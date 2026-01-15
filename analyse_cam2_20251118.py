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

# Objetos de mesa (board objects)
BOARD_OBJECTS_ID = {3, 5, 12, 26, 27}

DENSITY_EXCLUDE_IDS = (0, 14)   # persona y tablecloth, por si acaso para otras funciones


DETECTIONS_DIR = "detections_cam2_20251118"
TRAJ_DIR = os.path.join(DETECTIONS_DIR, "trajectories")
DENSITY_DIR = os.path.join(DETECTIONS_DIR, "density")
os.makedirs(DETECTIONS_DIR, exist_ok=True)
os.makedirs(TRAJ_DIR, exist_ok=True)
os.makedirs(DENSITY_DIR, exist_ok=True)

# Parámetros para las zonas de densidad (mesa puesta)
DENSITY_MIN_FRAME = 2000        # analizar sólo desde este frame hasta el final
DENSITY_RADIUS_PX = 25.0        # radio (px) para agrupar centroides en una zona
DENSITY_RADIUS_GLASS_PX = 12.5     # radio específico para vasos (ID_05) = mitad
DENSITY_MIN_POINTS = 6          # puntos mínimos para considerar una zona
DENSITY_EXCLUDE_IDS = (0, 14)   # excluir persona y tablecloth


# Mismo sistema de ejes que la imagen (origen arriba-izquierda)
PLOTS_MATCH_IMAGE_Y = True

# --- POLÍGONO TABLERO (coords de imagen) ---
TABLE_POLY_2 = np.array([
    [507.0, 285.0],     # V0
    [667.0, 280.0],    # V1
    [711.0, 451.0],    # V2
    [450.0, 467.0]      # V3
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
                     poly_np=TABLE_POLY_2,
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

def plot_TABLE_POLY_2(ax, poly_np=TABLE_POLY_2,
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
                             radius_px: float = 5.0,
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
        if cid not in BOARD_OBJECTS_ID:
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



def print_density_stats(density_by_class: dict[int, list[dict]],
                        min_frame: int = DENSITY_MIN_FRAME):
    """
    Imprime por terminal:
      - centros de las zonas por CLASS_ID
      - distancias euclídeas entre cada par de zonas
    """
    print(f"\n[density] Zonas de alta densidad dentro del tablero "
          f"(frames >= {min_frame})")

    if not density_by_class:
        print("  (no se han encontrado zonas de densidad)")
        return

    for cid in sorted(density_by_class.keys()):
        zones = density_by_class[cid]
        if not zones:
            continue

        print(f"\n  CLASS {cid:2d}: {len(zones)} zona(s) detectadas")
        for i, z in enumerate(zones):
            cx, cy = z["center"]
            n = z["n_points"]
            frames = z.get("frames", [])
            if frames:
                f1 = frames[0]
                f2 = frames[-1]
                frames_txt = f"{f1:06d}..{f2:06d}"
            else:
                frames_txt = "N/A"

            print(f"    Z{i+1}: centro≈({cx:.1f}, {cy:.1f}) px "
                  f"| n={n} pts | frames {frames_txt}")

        # Distancias entre zonas
        if len(zones) >= 2:
            print("    Distancias euclídeas entre zonas (px):")
            for i in range(len(zones)):
                for j in range(i + 1, len(zones)):
                    x1, y1 = zones[i]["center"]
                    x2, y2 = zones[j]["center"]
                    d = math.hypot(x1 - x2, y1 - y2)
                    print(f"      Z{i+1}-Z{j+1}: {d:.2f} px")


def plot_density_per_class(by_class: dict[int, list[tuple]],
                           density_by_class: dict[int, list[dict]],
                           min_frame: int = DENSITY_MIN_FRAME,
                           radius_px: float = DENSITY_RADIUS_PX,
                           title_prefix: str = "CLASS_DENSITY"):
    """
    Para cada CLASS_ID de objetos de mesa:
      - rehace la gráfica tipo 'trajectories' (centroides dentro del tablero)
      - añade los círculos de las zonas densas
    Guarda los PNG en DENSITY_DIR como:
      CLASS_<cid>_density_cam1.png
    """
    os.makedirs(DENSITY_DIR, exist_ok=True)

    for cid, rows in by_class.items():
        # Sólo objetos de mesa
        if cid not in BOARD_OBJECTS_ID:
            continue

        # Filtrar por frame y por estar dentro del tablero
        rows_f = []
        for (fi, cx, cy) in rows:
            if fi < min_frame:
                continue
            if not is_inside_table(cx, cy, TABLE_POLY_2):
                continue
            rows_f.append((fi, cx, cy))

        if not rows_f:
            continue

        rows_f = sorted(rows_f, key=lambda t: t[0])
        frames_arr = np.array([r[0] for r in rows_f], dtype=float)
        xs = np.array([r[1] for r in rows_f], dtype=float)
        ys = np.array([r[2] for r in rows_f], dtype=float)

        # Normalizamos frames para colorear por tiempo (como en plot_centroids_per_class)
        f_min = frames_arr.min()
        f_max = frames_arr.max()
        if f_max > f_min:
            t_norm = (frames_arr - f_min) / (f_max - f_min)
        else:
            t_norm = np.zeros_like(frames_arr)

        cmap = get_cmap('hsv')
        cols = cmap(t_norm)

        fig, ax = plt.subplots(figsize=(6, 6))

        # Polígono de la mesa
        plot_TABLE_POLY_2(ax, TABLE_POLY_2,
                        edgecolor='orange',
                        linewidth=1.8,
                        facecolor='none',
                        linestyle='-',
                        alpha=0.9,
                        annotate=False)

        # Centroides
        ax.scatter(xs, ys, c=cols, s=16, edgecolors='none', zorder=2)

        # Círculos de densidad (si los hay para esta clase)
        zones = density_by_class.get(cid, [])
        for i, z in enumerate(zones):
            cx, cy = z["center"]

            # Radio visual: más pequeño para vasos (ID_05)
            if cid == 5:
                r_vis = DENSITY_RADIUS_GLASS_PX
            else:
                r_vis = radius_px

            circ = plt.Circle((cx, cy),
                              r_vis,
                              fill=False,
                              linestyle='--',
                              linewidth=2.0,
                              edgecolor='red',
                              alpha=0.85,
                              zorder=3)
            ax.add_patch(circ)



            ax.text(cx, cy,
                    f"Z{i+1}",
                    fontsize=10,
                    color='red',
                    ha='center',
                    va='center',
                    zorder=4)

        if PLOTS_MATCH_IMAGE_Y:
            ax.invert_yaxis()
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel('cx (px)')
        ax.set_ylabel('cy (px)')
        ax.set_title(f"{title_prefix}_{cid} — frames >= {min_frame}")

        out_png = os.path.join(DENSITY_DIR, f"CLASS_{cid}_density_cam1.png")
        savefig_force(out_png, bbox_inches='tight', dpi=150)
        plt.close(fig)
        print(f"[density plot] {out_png}")




# =========================
# LECTURA Y VISUALIZACIÓN
# =========================
def read_od_json(json_path: str):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    frames = data.get('frames', [])
    return frames

def overlay_detections(frames, frame_indices, path_imgs: str | None, class_colors: dict[int, tuple], pause_s: float = 0.01):
    out_dir = os.path.join(DETECTIONS_DIR, "frames_overlay")
    os.makedirs(out_dir, exist_ok=True)

    # Intenta obtener tamaño de imagen a partir de la primera
    H = W = None
    if path_imgs is not None and len(frame_indices) > 0:
        probe = os.path.join(path_imgs, f"{frame_indices[0]:06d}.png")
        img0 = cv2.imread(probe)
        if img0 is not None:
            H, W = img0.shape[:2]

    # --- Preparar una sola figura de matplotlib para ir actualizando ---
    plt.ion()
    fig, ax = plt.subplots(figsize=(14, 6))
    im_handle = None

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
        img = draw_table_edges(img, TABLE_POLY_2, color=(0, 255, 255), thickness=2,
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
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(img, f"C{cid}", (cx + 6, cy - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

        # === Mostrar el overlay correspondiente con matplotlib (secuencial) ===
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if im_handle is None:
            im_handle = ax.imshow(img_rgb)
            ax.set_title(f"overlay frame {fi:06d}")
            ax.axis("off")
        else:
            im_handle.set_data(img_rgb)
            ax.set_title(f"overlay frame {fi:06d}")

        plt.pause(pause_s)

        # Guardar en disco
        out_path = os.path.join(out_dir, f"{fi:06d}.png")
        cv2.imwrite(out_path, img)
        print(f"[overlay] {out_path}")

    # dejamos la última imagen visible, sin cerrar la figura
    # si quieres cerrar automáticamente, descomenta la siguiente línea:
    # plt.close(fig)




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


def detect_stable_clusters(by_class,
                           radius_px: float = 5.0,
                           min_points: int = 4,
                           exclude_ids=(0, 14)):
    """
    Detecta, para cada CLASS_ID (excepto los de exclude_ids),
    secuencias de ≥ min_points puntos consecutivos cuyos centroides
    caen dentro de un círculo de radio radius_px.

    - by_class: dict[class_id] -> lista de (frame_idx, cx, cy).
    - Devuelve una lista de diccionarios con:
        {
          "class_id": cid,
          "start_frame": ...,
          "end_frame": ...,
          "n_points": ...,
          "center": (cx_med, cy_med),
        }
    """
    clusters = []

    for cid, rows in by_class.items():
        if cid in exclude_ids:
            # person (0) y tablecloth (14) no se consideran board objects
            continue
        if not rows:
            continue

        # Orden temporal
        rows_sorted = sorted(rows, key=lambda t: t[0])

        run = []
        anchor = None  # centro del círculo actual

        for frame_idx, cx, cy in rows_sorted:
            pt = np.array([cx, cy], dtype=float)

            if anchor is None:
                # Empezamos nueva corrida
                anchor = pt
                run = [(frame_idx, cx, cy)]
                continue

            dist = np.linalg.norm(pt - anchor)

            if dist <= radius_px:
                # Sigue dentro del mismo “manchón” casi estático
                run.append((frame_idx, cx, cy))
            else:
                # Cerramos la corrida anterior, si es suficientemente larga
                if len(run) >= min_points:
                    xs_run = [p[1] for p in run]
                    ys_run = [p[2] for p in run]
                    center_x = float(np.mean(xs_run))
                    center_y = float(np.mean(ys_run))
                    clusters.append({
                        "class_id": cid,
                        "start_frame": run[0][0],
                        "end_frame": run[-1][0],
                        "n_points": len(run),
                        "center": (center_x, center_y),
                    })
                # Empezamos nueva corrida con el nuevo punto como ancla
                anchor = pt
                run = [(frame_idx, cx, cy)]

        # Revisión final de la última corrida
        if len(run) >= min_points:
            xs_run = [p[1] for p in run]
            ys_run = [p[2] for p in run]
            center_x = float(np.mean(xs_run))
            center_y = float(np.mean(ys_run))
            clusters.append({
                "class_id": cid,
                "start_frame": run[0][0],
                "end_frame": run[-1][0],
                "n_points": len(run),
                "center": (center_x, center_y),
            })

    # Log por terminal para análisis rápido
    print(f"\n[clusters] Zonas casi estáticas (radio <= {radius_px:.1f}px, >= {min_points} puntos) en board_objects:")
    if not clusters:
        print("  (ninguna encontrada)")
    else:
        for c in clusters:
            cid = c["class_id"]
            sf  = c["start_frame"]
            ef  = c["end_frame"]
            n   = c["n_points"]
            cx, cy = c["center"]
            print(f"  CLASS {cid:2d} | frames {sf:06d}-{ef:06d} | n={n:2d} | centro≈({cx:.1f}, {cy:.1f})")

    return clusters



def plot_centroids_per_class(by_class: dict[int, list[tuple]],
                             circles=None,
                             title_prefix="CLASS"):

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
        plot_TABLE_POLY_2(ax, TABLE_POLY_2, edgecolor='orange', linewidth=1.8,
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

    Los PNG se guardan en TRAJ_DIR como:
      FRAME_XXXXXX_detecciones_cam1.png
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

        # Nueva figura SOLO para guardar el PNG, sin interacción
        fig, ax = plt.subplots(figsize=(6, 6))

        # Polígono mesa
        plot_TABLE_POLY_2(ax, TABLE_POLY_2, edgecolor='orange', linewidth=1.8,
                        facecolor='none', linestyle='-', alpha=0.9, annotate=False)

        # Detecciones (centroides)
        ax.scatter(xs, ys, c=cols, s=20, edgecolors='black', linewidths=0.3)

        if PLOTS_MATCH_IMAGE_Y:
            ax.invert_yaxis()
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel('cx (px)')
        ax.set_ylabel('cy (px)')
        ax.set_title(f"{title_prefix}_{fi:06d} — detecciones (cx,cy)")

        # Guardar directamente en TRAJ_DIR
        out_png = os.path.join(TRAJ_DIR, f"FRAME_{fi:06d}_detecciones_cam1.png")
        savefig_force(out_png, bbox_inches='tight', dpi=150)
        plt.close(fig)
        print(f"[plot_frame] {out_png}")
        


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
#        route_json_OD   = "C:/TFGRepos/tfg_kalmanFilter/DATA/EYEFUL/EYEFULDB-labeling/pred_JSON/C013_AMC-20230414/TAB-101748/cam1_KZ1/20230414-101748-C013_AMC-TAB-0000-cam1_KZ1-OD.json"
#        path_imgs       = "C:/TFGRepos/tfg_kalmanFilter/DATA/EYEFUL/EYEFULDB-DIST-INSERT/C013_AMC-20230414/TAB-101748/cam1_KZ1/rgb-l"
        path_imgs   = "C:/TFGRepos/tfg_kalmanFilter/DATA/EYEFUL/EYEFULDB-DIST-SPLIT/C013_AMC-20230414/TAB-101748/cam2_KR1/rgb"
        route_json_OD       = "C:/TFGRepos/tfg_kalmanFilter/DATA/EYEFUL/EYEFULDB-labeling/pred_JSON/C013_AMC-20230414/TAB-101748/cam2_KR1/20230414-101748-C013_AMC-TAB-0000-cam2_KR1-OD.json"



        # Rango de frames (usa el mismo esquema que usas en tu pipeline)
        k_inicial = 0000
        k_final   = 4500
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
        #    (Aquí YA se hace el plt.pause() secuencial y se ven los overlays)
        overlay_detections(frames, frame_indices, path_imgs, class_colors)

        # Muy importante: desactivamos el modo interactivo para que
        # las figuras de 'trajectories' NO se dibujen en pantalla.
        import matplotlib.pyplot as plt
        plt.ioff()

        # 4) Recolecta centroides por clase (en los frames elegidos)
        by_class = collect_centroids(frames, frame_indices)

        # 4bis) Círculos de alta probabilidad por CLASS_ID (board_objects)
        circles = detect_high_prob_circles(by_class,
                                           radius_px=5.0,
                                           min_points=4,
                                           max_circles_per_class=4,
                                           exclude_ids=(0, 14))

        # 5) Gráficas 2D por CLASS_ID con arcoíris temporal + círculos
        plot_centroids_per_class(by_class, circles, title_prefix="CLASS")



        # 6) Zonas de alta densidad (mesa "ya puesta") sólo con frames >= DENSITY_MIN_FRAME
        density_by_class = detect_density_zones_by_class(
            by_class,
            min_frame=DENSITY_MIN_FRAME,
            radius_px=DENSITY_RADIUS_PX,
            min_points=DENSITY_MIN_POINTS,
            exclude_ids=DENSITY_EXCLUDE_IDS,
        )

        # Imprimir centros y distancias por CLASS_ID
        print_density_stats(density_by_class, min_frame=DENSITY_MIN_FRAME)

        # Generar plots de densidad en carpeta "density"
        plot_density_per_class(
            by_class,
            density_by_class,
            min_frame=DENSITY_MIN_FRAME,
            radius_px=DENSITY_RADIUS_PX,
            title_prefix="CLASS_DENSITY",
        )



       
        print(f"/n[OK] Salida en:")
        print(f"   - Detecciones (overlays): {os.path.abspath(DETECTIONS_DIR)}")
        print(f"   - Trayectorias (plots 2D): {os.path.abspath(TRAJ_DIR)}")


if __name__ == "__main__":
    main()
