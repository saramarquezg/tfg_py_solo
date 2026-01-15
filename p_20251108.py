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
from matplotlib.patches import Polygon as MplPolygon
from collections import defaultdict, OrderedDict
from scipy.optimize import linear_sum_assignment

# =========================
# PARÁMETROS / CONSTANTES
# =========================
OUTPUT_DIR = "trajectories_cam1_TAB_p_20251108"
os.makedirs(OUTPUT_DIR, exist_ok=True)

HUGE_COST = 1e9
# Mostrar el eje Y como en imagen (origen arriba). Si no lo quieres, pon False.
PLOTS_MATCH_IMAGE_Y = True

# --- AUTO-TUNE de costes (Opción B) ---
AUTO_TUNE_COST = True              # activa el cálculo automático
AUTO_TUNE_FORCE_OVERWRITE = True   # si True, pisa valores existentes en CLASS_PARAMS[3,5,12,26,27]
# Si prefieres conservar manuales cuando existan, ponlo a False.


N_FF = 2  # forward-fill de corrección para persona en misses cortos

# --- POLÍGONO TABLERO (en coords de imagen) ---
TABLE_POLY = np.array([
    [770.0, 576.3],     #-> V0
    [1054.1, 383.6],    #-> V1
    [1259.7, 435.7],    #-> V2
    [996.3, 680.5]      #-> V3
], dtype=np.float32)






# ==== Homografía imagen -> UV mesa (0..1) ====
def _order_quad(poly4):
    p = np.asarray(poly4, dtype=np.float32)
    s = p.sum(axis=1); d = (p[:,0]-p[:,1])
    tl = p[np.argmin(s)]; br = p[np.argmax(s)]
    tr = p[np.argmin(d)]; bl = p[np.argmax(d)]
    return np.array([tl,tr,br,bl], dtype=np.float32)

def _compute_table_homographies(poly_np):
    src = _order_quad(poly_np)
    dst = np.array([[0,0],[1,0],[1,1],[0,1]], dtype=np.float32)
    H_img2uv  = cv2.getPerspectiveTransform(src, dst)
    H_uv2img  = cv2.getPerspectiveTransform(dst, src)
    return H_img2uv, H_uv2img

H_TABLE_IMG2UV, H_TABLE_UV2IMG = _compute_table_homographies(TABLE_POLY)

def imgpt_to_uv(pt_xy):
    p = np.array([[pt_xy]], dtype=np.float32)  # shape (1,1,2)
    q = cv2.perspectiveTransform(p, H_TABLE_IMG2UV)[0,0]
    return float(q[0]), float(q[1])  # (u,v) en [0,1] si está dentro

def uvrect_to_imgpoly(uv_box):  # (umin,vmin,umax,vmax) -> Nx2 image pts
    u0,v0,u1,v1 = uv_box
    poly_uv = np.array([[u0,v0],[u1,v0],[u1,v1],[u0,v1]], dtype=np.float32).reshape(1,-1,2)
    poly_img = cv2.perspectiveTransform(poly_uv, H_TABLE_UV2IMG)[0]
    return poly_img

def _uv_in_box(uv, box, margin=0.0):
    u,v = uv; u0,v0,u1,v1 = box
    u0 -= margin; v0 -= margin; u1 += margin; v1 += margin
    return (u0 <= u <= u1) and (v0 <= v <= v1)


BOARD_CLASSES = {3, 5, 12, 26, 27}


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


def _in_conflict_area(pt_xy):
    """True si el punto (x,y) cae dentro de cualquiera de las zonas conflictivas."""
    x, y = float(pt_xy[0]), float(pt_xy[1])
    in_conf1 = cv2.pointPolygonTest(CONFLICT_POLY, (x, y), False) >= 0
    # Si no definiste DRAWER_CONFLICT_POLY, ponlo arriba (paso 1).
    in_conf2 = cv2.pointPolygonTest(DRAWER_CONFLICT_POLY, (x, y), False) >= 0
    return in_conf1 or in_conf2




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
                    3,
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
        "max_detections":8,
        "max_missed":30,
        "min_hits":1,
        "gate_dist_px":160.0,
        "min_iou":0.0,


         # --- Higiene de detecciones/tracks ---
        "nms_iou_thr": 0.55,        # NMS por frame (elimina duplicados muy solapados)
        "in_birth_guard_px": 65.0,  # radio anti-nacimientos pegados en mesa
        "out_birth_guard_px": 25.0, # ... fuera de mesa
        "birth_guard_iou": 0.75,    # si IoU con un track confirmado > umbral, NO crear otro

        # --- Merge + Prune de tracks parecidos ---
        "merge_last_k": 10,         # últimas K correcciones a comparar (historial ligero)
        "merge_dist_thr_px": 24.0,  # si dist media de centroides < umbral -> candidatos a merge
        "merge_iou_thr": 0.55,      # o si IoU actual de cajas > umbral


         "cost_alpha": 0.70,   # peso IoU vs distancia (ajusta con tus tests)
         "cost_max_d": 260.0,  # distancia de normalización ~ ancho mesa (PDF)
         "cost_kx": 1.0,       # factor k en eje X (sube p.ej. 1.5 si hay swaps)

         # ----- MODO FUERA DEL TABLERO (más dinámico) -----
        "out_max_missed":30,
        "out_min_hits":1,
        "out_min_iou":0.0,
        "out_gate_dist_px":160.0,
        "out_vel_gamma": 1.0,        # 1.0 = sin freno de velocidad
        "out_q_pos_scale": 1.6,      # ↑ ruido de posición (más reactivo)
        "out_q_vel_scale": 3.5,      # ↑↑ ruido de velocidad (cambios rápidos)

        # ----- MODO DENTRO DEL TABLERO (muy rígido) -----
        "in_max_missed":40,
        "in_min_hits":3,
        "in_gate_dist_px":50.0,
        "in_min_iou":0.75,
        "in_vel_gamma": 0.02,        # frena casi a reposo
        "in_q_pos_scale": 0.18,      # posición muy estable
        "in_q_vel_scale": 0.04       # velocidad muy amortiguada
         },


    5:  {"name":"glass",
        "max_detections":4,
        "max_missed":40,
        "min_hits":1,
        "min_iou":0.50,
        "gate_dist_px":100.0,

        # --- Higiene de detecciones/tracks ---
        "nms_iou_thr": 0.55,        # NMS por frame (elimina duplicados muy solapados)
        "in_birth_guard_px": 65.0,  # radio anti-nacimientos pegados en mesa
        "out_birth_guard_px": 25.0, # ... fuera de mesa
        "birth_guard_iou": 0.75,    # si IoU con un track confirmado > umbral, NO crear otro

        # --- Merge + Prune de tracks parecidos ---
        "merge_last_k": 10,         # últimas K correcciones a comparar (historial ligero)
        "merge_dist_thr_px": 28.0,  # si dist media de centroides < umbral -> candidatos a merge
        "merge_iou_thr": 0.55,      # o si IoU actual de cajas > umbral



        "cost_alpha": 0.70,   # peso IoU vs distancia (ajusta con tus tests)
        "cost_max_d": 260.0,  # distancia de normalización ~ ancho mesa (PDF)
        "cost_kx": 1.0,       # factor k en eje X (sube p.ej. 1.5 si hay swaps)

        # ----- MODO FUERA DEL TABLERO (más dinámico) -----
        "out_max_missed":40,
        "out_min_hits":1,
        "out_min_iou":0.50,
        "out_gate_dist_px":100.0,
        "out_vel_gamma": 1.0,        # 1.0 = sin freno de velocidad
        "out_q_pos_scale": 1.6,      # ↑ ruido de posición (más reactivo)
        "out_q_vel_scale": 3.5,      # ↑↑ ruido de velocidad (cambios rápidos)

        # ----- MODO DENTRO DEL TABLERO (muy rígido) -----
        "in_max_missed":30,
        "in_min_hits":2,
        "in_gate_dist_px":70.0,
        "in_min_iou":0.60,
        "in_vel_gamma": 0.02,        # frena casi a reposo
        "in_q_pos_scale": 0.18,      # posición muy estable
        "in_q_vel_scale": 0.04       # velocidad muy amortiguada     
        },


    12: {"name":"napkin",
        "max_detections":4, 
        "max_missed":40,
        "min_hits":1,
        "gate_dist_px":160.0,        # ↑ más holgura fuera (antes 100.0)
        "min_iou":0.35,

        # --- Higiene de detecciones/tracks ---
        "nms_iou_thr": 0.55,        # NMS por frame (elimina duplicados muy solapados)
        "in_birth_guard_px": 65.0,  # radio anti-nacimientos pegados en mesa
        "out_birth_guard_px": 25.0, # ... fuera de mesa
        "birth_guard_iou": 0.75,    # si IoU con un track confirmado > umbral, NO crear otro

        # --- Merge + Prune de tracks parecidos ---
        "merge_last_k": 10,         # últimas K correcciones a comparar (historial ligero)
        "merge_dist_thr_px": 28.0,  # si dist media de centroides < umbral -> candidatos a merge
        "merge_iou_thr": 0.50,      # o si IoU actual de cajas > umbral


        "cost_alpha": 0.70,   # peso IoU vs distancia (ajusta con tus tests)
        "cost_max_d": 260.0,  # distancia de normalización ~ ancho mesa (PDF)
        "cost_kx": 1.0,       # factor k en eje X (sube p.ej. 1.5 si hay swaps)

        # ----- MODO FUERA DEL TABLERO (más dinámico) -----
        "out_max_missed":60,
        "out_min_hits":1,
        "out_gate_dist_px":160.0,        # ↑ más holgura fuera (antes 100.0)
        "out_min_iou":0.0,
        "out_vel_gamma": 1.0,        # 1.0 = sin freno de velocidad
        "out_q_pos_scale": 1.6,      # ↑ ruido de posición (más reactivo)
        "out_q_vel_scale": 3.5,      # ↑↑ ruido de velocidad (cambios rápidos)

        # ----- MODO DENTRO DEL TABLERO (muy rígido) -----
        "in_max_missed":45,
        "in_min_hits":3,
        "in_gate_dist_px":60.0,        # ↑ más holgura fuera (antes 100.0)
        "in_min_iou":0.75,
        "in_vel_gamma": 0.02,        # frena casi a reposo
        "in_q_pos_scale": 0.70,      # posición muy estable
        "in_q_vel_scale": 0.80       # velocidad muy amortiguada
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
        "max_missed":40,
        "min_hits":1,
        "gate_dist_px":60.0,
        "min_iou":0.0,

        # --- Higiene de detecciones/tracks ---
        "nms_iou_thr": 0.55,        # NMS por frame (elimina duplicados muy solapados)
        "in_birth_guard_px": 65.0,  # radio anti-nacimientos pegados en mesa
        "out_birth_guard_px": 50.0, # ... fuera de mesa
        "birth_guard_iou": 0.75,    # si IoU con un track confirmado > umbral, NO crear otro

        # --- Merge + Prune de tracks parecidos ---
        "merge_last_k": 10,         # últimas K correcciones a comparar (historial ligero)
        "merge_dist_thr_px": 28.0,  # si dist media de centroides < umbral -> candidatos a merge
        "merge_iou_thr": 0.55,      # o si IoU actual de cajas > umbral



        # Coste (mejor asociación cerca)
        "cost_alpha": 0.70,      # + peso a IoU
        "cost_max_d": 260.0,     # distancia normalizada algo más estricta
        "cost_kx": 1.0,
        # ----- MODO FUERA DEL TABLERO (más dinámico) -----
        "out_max_missed":60,
        "out_min_hits":1,
        "out_gate_dist_px":160.0,        # ↑ más holgura fuera (antes 100.0)
        "out_min_iou":0.0,
        "out_vel_gamma": 1.0,        # 1.0 = sin freno de velocidad
        "out_q_pos_scale": 1.2,      # ↑ ruido de posición (más reactivo)
        "out_q_vel_scale": 2.0,      # ↑↑ ruido de velocidad (cambios rápidos)

        # ----- MODO DENTRO DEL TABLERO (muy rígido) -----
        "in_max_missed":50,
        "in_min_hits":3,
        "in_gate_dist_px":85.0,        # ↑ más holgura fuera (antes 100.0)
        "in_min_iou":0.75,
        "in_vel_gamma": 0.02,        # frena casi a reposo
        "in_q_pos_scale": 0.70,      # posición muy estable
        "in_q_vel_scale": 0.50       # velocidad muy amortiguada
          },


    27:  {"name":"dinner_plate",
        "max_detections":4,
        "max_missed":40,
        "min_hits":1,
        "gate_dist_px":100.0,
        "min_iou":0.0,

        # --- Higiene de detecciones/tracks ---
        "nms_iou_thr": 0.55,        # NMS por frame (elimina duplicados muy solapados)
        "in_birth_guard_px": 65.0,  # radio anti-nacimientos pegados en mesa
        "out_birth_guard_px": 25.0, # ... fuera de mesa
        "birth_guard_iou": 0.75,    # si IoU con un track confirmado > umbral, NO crear otro

        # --- Merge + Prune de tracks parecidos ---
        "merge_last_k": 10,         # últimas K correcciones a comparar (historial ligero)
        "merge_dist_thr_px": 28.0,  # si dist media de centroides < umbral -> candidatos a merge
        "merge_iou_thr": 0.55,      # o si IoU actual de cajas > umbral


        # Coste
        "cost_alpha": 0.70,
        "cost_max_d": 260.0,
        "cost_kx": 1.0,

          
        # ----- MODO FUERA DEL TABLERO (más dinámico) -----
        "out_max_missed":40,
        "out_min_hits":1,
        "out_gate_dist_px":160.0,        # ↑ más holgura fuera (antes 100.0)
        "out_min_iou":0.0,
        "out_vel_gamma": 1.0,        # 1.0 = sin freno de velocidad
        "out_q_pos_scale": 1.6,      # ↑ ruido de posición (más reactivo)
        "out_q_vel_scale": 1.5,      # ↑↑ ruido de velocidad (cambios rápidos)

        # ----- MODO DENTRO DEL TABLERO (muy rígido) -----
        "in_max_missed":30,
        "in_min_hits":3,
        "in_gate_dist_px":70.0,        # ↑ más holgura fuera (antes 100.0)
        "in_min_iou":0.75,
        "in_vel_gamma": 0.02,        # frena casi a reposo
        "in_q_pos_scale": 0.55,      # posición muy estable
        "in_q_vel_scale": 0.08       # velocidad muy amortiguada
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
# [CNTR-F] Parámetros de 'congelación' + inercia/carry/fall por clase
# =========================
for _cid in BOARD_CLASSES:  # {3,5,12,26,27}
    # Congelación en mesa
    CLASS_PARAMS[_cid].setdefault("freeze_still_px", 6.0)
    CLASS_PARAMS[_cid].setdefault("freeze_still_frames", 2)
    CLASS_PARAMS[_cid].setdefault("freeze_hard", True)
    CLASS_PARAMS[_cid].setdefault("freeze_keep_forever", True)

    # Inercia (objeto inerte no se mueve “solo” si no está carried/falling)
    # napkin suele ser más ligera → puedes poner False si te conviene
    CLASS_PARAMS[_cid].setdefault("inert_guard", _cid in (3,5,26,27))

    # Gating lateral cuando está “free”
    CLASS_PARAMS[_cid].setdefault("guard_dx_max_px", 12.0)
    CLASS_PARAMS[_cid].setdefault("guard_dy_small_px", 8.0)

    # Carried (anclaje relativo a la persona)
    CLASS_PARAMS[_cid].setdefault("attach_dist_px", 120.0)   # distancia para nacer o mantenerse 'carried'
    CLASS_PARAMS[_cid].setdefault("rel_sigma_px", 20.0)      # escala para error relativo
    CLASS_PARAMS[_cid].setdefault("rel_blend", 0.40)         # mezcla pos con persona en predict (0..1)
    CLASS_PARAMS[_cid].setdefault("rel_cost_lambda", 0.30)   # penalización en coste por alejarse de cP+r_ref
    CLASS_PARAMS[_cid].setdefault("carry_exit_k", 3)         # frames de violación antes de salir a 'free'
    CLASS_PARAMS[_cid].setdefault("carry_exit_dist_px", 40.0)

    # Falling (caída vertical evidente)
    CLASS_PARAMS[_cid].setdefault("fall_k", 4)               # nº detecciones seguidas para confirmar caída
    CLASS_PARAMS[_cid].setdefault("fall_y_min_step_px", 10.0)
    CLASS_PARAMS[_cid].setdefault("fall_x_max_step_px", 4.0)
    CLASS_PARAMS[_cid].setdefault("fall_vy_min_px", 18.0)    # velocidad media mínima en Y
    CLASS_PARAMS[_cid].setdefault("fall_acc_min_px", 3.0)    # aceleración mínima en Y
    CLASS_PARAMS[_cid].setdefault("freeze_offtable_after_fall", True)



# ==== Zonas UV por clase (rectángulos en [0,1]x[0,1]) ====
UV_REGIONS = {
    27: [  # dinner_plate
        ("plate_left",  (0.05, 0.45, 0.48, 0.92)),
        ("plate_right", (0.52, 0.45, 0.95, 0.92)),
    ],
    # Si quieres, puedes definir también para 26 (soup_plate), etc.
}

# Margen y política de gating por región
CLASS_PARAMS[27].update({
    "region_margin_uv": 0.08,   # tolerancia alrededor del rectángulo
    "region_hard_gate": True,   # True=descarta emparejamientos fuera; False=penaliza coste
    "region_lock_hits": 2,      # fija región cuando el track esté Confirmed con ≥ hits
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


def bbox_xywh_to_xyxy(b):
    x, y, w, h = map(float, b)
    return [x, y, x+w, y+h]

def normalize_bbox_xyxy(b, img_w=None, img_h=None):
    """Garantiza x2>x1, y2>y1 y recorta a la imagen si se conoce W,H."""
    x1,y1,x2,y2 = map(float, b)
    if x2 < x1: x1,x2 = x2,x1
    if y2 < y1: y1,y2 = y2,y1
    if img_w is not None and img_h is not None:
        x1 = max(0, min(x1, img_w-1)); x2 = max(0, min(x2, img_w-1))
        y1 = max(0, min(y1, img_h-1)); y2 = max(0, min(y2, img_h-1))
    return [x1,y1,x2,y2]

def unify_bbox_to_xyxy(b, img_w=None, img_h=None):
    """
    Si el bbox parece (x,y,w,h), convierto a xyxy; si ya era xyxy, normalizo.
    Heurística: si w/h parecen "más pequeños" que x/y (posible xywh).
    """
    b = list(map(float, b))
    looks_xywh = (b[2] >= 0 and b[3] >= 0 and (b[2] < b[0] or b[3] < b[1]))
    if looks_xywh:
        b = bbox_xywh_to_xyxy(b)
    return normalize_bbox_xyxy(b, img_w, img_h)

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
def cost_iou_dist(box_pred, box_det, max_distance=500.0, alpha=0.5, kx=1.0):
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
        bbox = unify_bbox_to_xyxy(bbox, img_w, img_h)  # robusto XYWH/XYXY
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

        filtered.append(obj)

    return filtered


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
        self.all_tids = []  # orden de aparición
        self.tid2region = {}   # tid -> índice de región UV (para 27)
        self.regions_uv = UV_REGIONS.get(class_id)  # lista o None
        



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

            

            # ======== [CNTR-H3] Presets por modo antes de predict() ========
            mode = node.get("mode", "free")
            inert_guard = bool(self.params.get("inert_guard", True))

            # Copia Q base si no existe
            if not hasattr(kf, "_Q_base"):
                kf._Q_base = kf.Q.copy()

            # Ajuste por modo
            if mode == "carried" and getattr(self, "person_ctx", {"ok":False})["ok"]:
                # Seguimos a la persona con offset r_ref
                rel_blend = float(self.params.get("rel_blend", 0.4))
                # Leve aumento de Q para permitir giros
                kf.Q = (kf._Q_base * 1.25).copy()
                # Amortigua menos la velocidad fuera de mesa
                # (se re-ajusta abajo por IN/OUT igualmente)
                node.setdefault("r_ref", np.zeros(2, dtype=float))
            elif mode == "free" and inert_guard and (not node.get("on_table", False)):
                # Objeto inerte fuera de mesa: casi parado (evita “deriva”)
                for ii in range(4,8):
                    kf.F[ii,ii] = min(kf.F[ii,ii], 0.05)  # gamma vel muy baja
                for ii in range(4):   kf.Q[ii,ii] *= 0.15
                for ii in range(4,8): kf.Q[ii,ii] *= 0.05
            elif mode == "falling":
                # Caída: sin movimiento lateral, prioriza Y
                kf.F[4,4] = 0.02; kf.F[6,6] = 0.02  # vx amortiguado casi a 0
                # más libertad en Y
                kf.Q[1,1] *= 2.0; kf.Q[3,3] *= 2.0
                kf.Q[5,5] *= 2.0; kf.Q[7,7] *= 2.0



            # Predicción
            x_pred = kf.predict()
            b_pred = kf.bbox()
            # ======== [CNTR-H3] Pseudo-medición para 'carried' ========
            if mode == "carried" and getattr(self, "person_ctx", {"ok":False})["ok"]:
                cP = self.person_ctx["c"]
                r_ref = node.get("r_ref", np.zeros(2, dtype=float))
                rel_blend = float(self.params.get("rel_blend", 0.4))
                # objetivo relativo
                tgt = cP + r_ref
                # mueve la caja hacia el objetivo manteniendo tamaño
                bc = centroid_xyxy(b_pred)
                delta = (tgt - bc) * rel_blend
                x1,y1,x2,y2 = b_pred
                b_pred = np.array([x1+delta[0], y1+delta[1], x2+delta[0], y2+delta[1]], dtype=float)
                # Escribe en el estado (pos), amortigua vel si pegó fuerte
                kf.x[0],kf.x[1],kf.x[2],kf.x[3] = b_pred[0],b_pred[1],b_pred[2],b_pred[3]
                kf.x[4:8] *= 0.7

            # Mantener política de clamp en mesa (tu código existente)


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


    def _centroid_uv(self, bbox):
        c = centroid_xyxy(bbox)
        return imgpt_to_uv((c[0], c[1]))

    def _pick_region_for_uv(self, uv):
        if not self.regions_uv:
            return None
        # 1) si cae dentro de alguna región, usa esa
        for k, (_, box) in enumerate(self.regions_uv):
            if _uv_in_box(uv, box, margin=0.0):
                return k
        # 2) si no, elige la más cercana por u (centro)
        centers = [((b[0]+b[2])/2.0, (b[1]+b[3])/2.0) for _, b in self.regions_uv]
        du = [abs(uv[0]-cu) + 0.5*abs(uv[1]-cv) for (cu,cv) in centers]
        return int(np.argmin(du))
    
    def _maybe_freeze_track(self, tid:str, node:dict, b_corr):
        """
        Congela el track si está en mesa y su centroide apenas se mueve durante N frames.
        Efecto de 'frozen': no se reasigna, la bbox queda fija y no se poda por misses.
        """
        if self.class_id not in BOARD_CLASSES:
            return
        if not node.get("on_table", False):
            # fuera de mesa no acumulamos quietud
            node["still_count"] = 0
            node["last_corr_c"] = centroid_xyxy(b_corr)
            return

        thr_px = float(self.params.get("freeze_still_px", 4.0))
        need   = int(self.params.get("freeze_still_frames", 3))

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




    def _build_cost(self, dets, alpha=0.5, max_d=500.0, kx=1.0):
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


            for j, det in enumerate(dets):
                db = det["bbox"]
                # --- [NUEVO] gating por región UV para dinner_plate (27) (tu bloque existente) ---
                if self.class_id == 27 and self.regions_uv:
                    reg_idx = self.tid2region.get(tid, None)
                    node_r = self.tracks[tid]
                    if reg_idx is not None and node_r.get("state") == "Confirmed":
                        box = self.regions_uv[reg_idx][1]
                        margin = float(self.params.get("region_margin_uv", 0.08))
                        uv = self._centroid_uv(db)
                        in_region = _uv_in_box(uv, box, margin=margin)
                        if self.params.get("region_hard_gate", True):
                            if not in_region:
                                continue
                        else:
                            if not in_region:
                                u,v = uv
                                cu = (box[0]+box[2])/2.0
                                off = min(abs(u-cu)/max(1e-6,(box[2]-box[0])/2.0), 2.0)
                                region_penalty = 1.0 + 0.75*off
                            else:
                                region_penalty = 1.0
                    else:
                        region_penalty = 1.0
                else:
                    region_penalty = 1.0
                # --- [FIN bloque UV] ---

                if euclid_centroid_dist(pb, db, kx=kx) > gd:
                    continue
                if miou > 0.0 and iou_xyxy(pb, db) < miou:
                    continue

                # ===== [CNTR-H4] Guardas por modo =====
                node_i = self.tracks[tid]
                mode = node_i.get("mode", "free")
                inert_guard = bool(self.params.get("inert_guard", True))
                c_last = node_i.get("last_corr_c", centroid_xyxy(pb))
                c_det  = centroid_xyxy(db)
                dx = abs(float(c_det[0] - c_last[0]))
                dy =     float(c_det[1] - c_last[1])

                if mode == "free" and inert_guard and (not node_i.get("on_table", False)):
                    # bloqueo de movimientos laterales “no plausibles” sin caída
                    dx_max = float(self.params.get("guard_dx_max_px", 12.0))
                    dy_small = float(self.params.get("guard_dy_small_px", 8.0))
                    if dx > dx_max and abs(dy) < dy_small:
                        continue  # no permitimos este match

                if mode == "falling":
                    fy_min = float(self.params.get("fall_y_min_step_px", 10.0))
                    fx_max = float(self.params.get("fall_x_max_step_px", 4.0))
                    if dy < fy_min or dx > fx_max:
                        continue  # caída debe ser predominantemente vertical

                base = cost_iou_dist(pb, db, max_distance=max_d, alpha=alpha, kx=kx)

                # Término relativo cuando 'carried'
                if mode == "carried" and getattr(self, "person_ctx", {"ok":False})["ok"]:
                    cP = self.person_ctx["c"]
                    r_ref = node_i.get("r_ref", np.zeros(2, dtype=float))
                    rel_sig = float(self.params.get("rel_sigma_px", 20.0))
                    lam = float(self.params.get("rel_cost_lambda", 0.30))
                    rel_err = np.linalg.norm((c_det - (cP + r_ref))) / max(1e-6, rel_sig)
                    base += lam * min(rel_err, 1.5)

                cost[i, j] = base * region_penalty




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
        alpha = float(self.params.get("cost_alpha", 0.5))      # 0.35 si quieres priorizar distancia
        max_d = float(self.params.get("cost_max_d", 500.0))     # sube si hay “saltos”
        kx    = float(self.params.get("cost_kx", 1.0))          # >1 para dar más peso al eje X si te interesa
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

            if node.get("state","Tentative") == "Tentative" and node["hits"] >= min_hits:
                node["state"] = "Confirmed"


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

            # [CNTR-H4] congelación si está quieto sobre la mesa
            self._maybe_freeze_track(tid, node, b)
            
            
            # ===== [CNTR-H5] Máquina de estados =====
            pc = getattr(self, "person_ctx", {"ok":False})
            # 5a) Refresco de r_ref si carried
            if node.get("mode","free") == "carried" and pc["ok"]:
                c_det = centroid_xyxy(b)
                r_new = c_det - pc["c"]
                # EMA
                node["r_ref"] = 0.7 * node.get("r_ref", r_new) + 0.3 * r_new

            # 5b) carried -> free (si se rompe la coherencia relativa varios frames)
            if node.get("mode","free") == "carried":
                ok = pc["ok"]
                exit_k = int(self.params.get("carry_exit_k", 3))
                exit_d = float(self.params.get("carry_exit_dist_px", 40.0))
                attach_d = float(self.params.get("attach_dist_px", 120.0))
                c_det = centroid_xyxy(b)
                if ok:
                    err = np.linalg.norm((c_det - (pc["c"] + node.get("r_ref", np.zeros(2)))))  # error relativo
                    far = (np.linalg.norm(c_det - pc["c"]) > 1.5*attach_d)
                    bad = (err > exit_d) or far
                else:
                    bad = True
                node["carried_exit_cnt"] = node.get("carried_exit_cnt", 0) + (1 if bad else 0)
                if not bad:
                    node["carried_exit_cnt"] = 0
                if node["carried_exit_cnt"] >= exit_k:
                    node["mode"] = "free"
                    node["carried_exit_cnt"] = 0

            # 5c) free -> falling (det_hist con detección real)
            hist = node.get("det_hist", [])
            c_det = centroid_xyxy(b)
            hist.append((frame_index, float(c_det[0]), float(c_det[1])))
            node["det_hist"] = hist[-8:]  # acota memoria
            if node.get("mode","free") != "falling":
                K = int(self.params.get("fall_k", 4))
                if len(node["det_hist"]) >= K:
                    xs = [h[1] for h in node["det_hist"][-K:]]
                    ys = [h[2] for h in node["det_hist"][-K:]]
                    dxs = np.diff(xs); dys = np.diff(ys)
                    vy = np.mean(dys) if len(dys)>0 else 0.0
                    # aprox aceleración en Y
                    ay = 0.0
                    if len(dys) >= 2:
                        ay = np.mean(np.diff(dys))
                    cond_y = all(dy_i >= float(self.params.get("fall_y_min_step_px",10.0)) for dy_i in dys)
                    cond_x = all(abs(dx_i) <= float(self.params.get("fall_x_max_step_px",4.0)) for dx_i in dxs)
                    cond_v = (vy >= float(self.params.get("fall_vy_min_px",18.0)))
                    cond_a = (ay >= float(self.params.get("fall_acc_min_px",3.0)))
                    if cond_y and cond_x and (cond_v or cond_a):
                        node["mode"] = "falling"

            # 5d) falling -> placed_offtable (congelar fuera de mesa)
            if node.get("mode") == "falling":
                # si sale de la mesa y deja de moverse rápido en Y, congela
                off_board = not node.get("on_table", False)
                # mira últimas 3 diferencias en Y
                if len(node.get("det_hist", [])) >= 3:
                    ys = [h[2] for h in node["det_hist"][-3:]]
                    dys = np.diff(ys)
                    slow = all(abs(dy_i) <= 3.0 for dy_i in dys)
                else:
                    slow = False
                if off_board and slow and bool(self.params.get("freeze_offtable_after_fall", True)):
                    node["mode"] = "placed_offtable"
                    node["frozen"] = True
                    node["freeze_bbox"] = list(map(float, b))
                    kf.x[4:8] = 0.0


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
                    # considerar Confirmed y Tentative para evitar duplicados en llegada
                    if node0.get("frozen", False):
                        near = True  # nunca crear encima de un congelado
                    else:
                        b0 = node0["kf"].bbox()
                        near = (euclid_centroid_dist(b0, det["bbox"]) <= rg or iou_xyxy(b0, det["bbox"]) >= iou_thr)
                    if near:
                        skip_create = True
                        break

                    b0 = node0["kf"].bbox()
                    if euclid_centroid_dist(b0, det["bbox"]) <= rg or iou_xyxy(b0, det["bbox"]) >= iou_thr:
                        skip_create = True
                        break
                if skip_create:
                    continue
            # --- FIN birth guard ---

            tid = self._new_tid()
            kf = BoxKF8(det["bbox"], dt=dt)
            
            uv = self._centroid_uv(det["bbox"])
            self.tid2region[tid] = self._pick_region_for_uv(uv) if self.regions_uv else None
            
            # Decidir modo inicial
            pc = getattr(self, "person_ctx", {"ok":False})
            c0 = centroid_xyxy(kf.bbox())
            on_table_birth = bbox_in_poly(kf.bbox(), TABLE_POLY, method="centroid")
            attach_d = float(self.params.get("attach_dist_px", 120.0))
            if on_table_birth:
                init_mode = "placed"
            elif pc["ok"] and (np.linalg.norm(c0 - pc["c"]) <= attach_d):
                init_mode = "carried"
            else:
                init_mode = "free"

            self.tracks[tid] = {
                "kf": kf, "misses": 0, "hits": 1, "state": "Tentative",
                "board_lat": False,
                "still_count": 1,
                "last_corr_c": centroid_xyxy(kf.bbox()),
                "frozen": (init_mode == "placed"),
                "mode": init_mode,
                "inert_guard": bool(self.params.get("inert_guard", True)),
                "r_ref": (c0 - pc["c"]) if (init_mode=="carried" and pc["ok"]) else np.zeros(2, dtype=float),
                "carried_exit_cnt": 0,
                "det_hist": []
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

            # [CNTR-H7] refresca last_corr_c para que el gating use algo reciente
            self.tracks[tid]["last_corr_c"] = centroid_xyxy(bpred)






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







    # ===== EXPORTACIÓN (8 ficheros por clase) =====
    def export_wide_csvs_and_plots(self, base_prefix:str):
        """
        Genera para esta clase (p.ej. base_prefix='ID_04'):
          - *_prediction_trajectory_cam1.csv
          - *_prediction_trajectory_line_cam1.png
          - *_prediction_trajectory_RTS_cam1.csv
          - *_prediction_trajectory_RTS_line_cam1.png
          - *_correction_trajectory_cam1.csv
          - *_correction_trajectory_line_cam1.png
          - *_correction_trajectory_RTS_cam1.csv
          - *_correction_trajectory_RTS_line_cam1.png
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
        pred_csv = os.path.join(OUTPUT_DIR, f"{base_prefix}_prediction_trajectory_cam1.csv")
        corr_csv = os.path.join(OUTPUT_DIR, f"{base_prefix}_correction_trajectory_cam1.csv")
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
                _plot_table_poly(ax, TABLE_POLY, edgecolor='orange', linewidth=1.8, facecolor='none', linestyle='-',
                                alpha=0.9, annotate=False, zorder=0)
                
                # Dibujar slots UV de dinner_plate
                if base_prefix == "ID_27":
                    for name, box in UV_REGIONS[27]:
                        poly_img = uvrect_to_imgpoly(box)
                        ax.plot(np.r_[poly_img[:,0], poly_img[0,0]],
                                np.r_[poly_img[:,1], poly_img[0,1]],
                                linestyle='--', linewidth=1.2)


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
                jpg_out = os.path.splitext(png_out)[0] + ".jpg"
                savefig_force(jpg_out, bbox_inches="tight", dpi=150)


                plt.close()
                print(f"[OK] {png_out}")
            except Exception as e:
                print(f"[WARN] plot_wide {csv_in}: {e}")

        plot_wide(pred_csv,
                  os.path.join(OUTPUT_DIR, f"{base_prefix}_prediction_trajectory_line_cam1.png"),
                  f"{base_prefix} — prediction (cx,cy)")
        plot_wide(corr_csv,
                  os.path.join(OUTPUT_DIR, f"{base_prefix}_correction_trajectory_line_cam1.png"),
                  f"{base_prefix} — correction (cx,cy)")

        # RTS por centroide (columna por tid) + plot
        def rts_wide(csv_in, csv_out, png_out, title, q_proc=5e-4, r_meas=4.0):
            try:
                with open(csv_in, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    rows = list(reader)
                    if not rows: return
                    frames = [int(float(r["frame_index"])) for r in rows]
                    cols = reader.fieldnames or []
                    tids_local = [c[:-3] for c in cols if c.endswith("_cx")]
                    headers = ["frame_index"] + [f"{tid}_cx" for tid in tids_local] + [f"{tid}_cy" for tid in tids_local]
                    ensure_dir(csv_out)
                    with open(csv_out, "w", newline="", encoding="utf-8") as fo:
                        w = csv.writer(fo); w.writerow(headers)
                        # suavizados + serie para plot
                        series = defaultdict(lambda: {"x": [], "y": []})
                        # construir fila a fila (frames ordenados)
                        frames_sorted = sorted(frames)
                        out_rows = {fr: [fr] + [""]*len(tids_local) + [""]*len(tids_local) for fr in frames_sorted}

                        for idx, tid in enumerate(tids_local):
                            cx_key = f"{tid}_cx"; cy_key = f"{tid}_cy"
                            f_list, x_list, y_list = [], [], []
                            for r in rows:
                                if r.get(cx_key,"") != "" and r.get(cy_key,"") != "":
                                    f_list.append(int(float(r["frame_index"])))
                                    x_list.append(float(r[cx_key])); y_list.append(float(r[cy_key]))
                            if len(f_list) >= 2:
                                xs_s, ys_s = _rts_xy_series(f_list, x_list, y_list, q_proc=q_proc, r_meas=r_meas)
                                order = np.argsort(f_list)
                                f_sorted = np.array(f_list)[order]
                                xs_sorted = np.array(xs_s)[order]
                                ys_sorted = np.array(ys_s)[order]
                                for fr, x_s, y_s in zip(f_sorted, xs_sorted, ys_sorted):
                                    row = out_rows.get(fr)
                                    if row is not None:
                                        row[1 + idx] = x_s  # bloque cx
                                        row[1 + len(tids_local) + idx] = y_s  # bloque cy
                                series[tid]["x"] = xs_sorted.tolist()
                                series[tid]["y"] = ys_sorted.tolist()
                        # volcar
                        for fr in frames_sorted:
                            w.writerow(out_rows[fr])
                    print(f"[OK] {csv_out}")

                    plt.figure()
                    ax = plt.gca()
                    _plot_table_poly(ax, TABLE_POLY, edgecolor='orange', linewidth=1.8, facecolor='none', linestyle='-',
                                    alpha=0.9, annotate=False, zorder=0)
                    if PLOTS_MATCH_IMAGE_Y:
                        ax.invert_yaxis()


                    for tid, d in series.items():
                        if d["x"] and d["y"]:
                            plt.plot(d["x"], d["y"], linewidth=1.2, label=tid)
                    plt.title(title + " (RTS)"); plt.xlabel("cx (px)"); plt.ylabel("cy (px)")
                    plt.gca().set_aspect("equal", adjustable="box")
                    plt.grid(True, linestyle="--", alpha=0.3)
                    if len(series) > 0: plt.legend(fontsize=8, ncol=2)
                    
                    ensure_dir(png_out)
                    savefig_force(png_out, bbox_inches="tight", dpi=150)
                    jpg_out = os.path.splitext(png_out)[0] + ".jpg"
                    savefig_force(jpg_out, bbox_inches="tight", dpi=150)


                    plt.close()
                    print(f"[OK] {png_out}")
            except Exception as e:
                print(f"[WARN] rts_wide {csv_in}: {e}")

        rts_wide(pred_csv,
                 os.path.join(OUTPUT_DIR, f"{base_prefix}_prediction_trajectory_RTS_cam1.csv"),
                 os.path.join(OUTPUT_DIR, f"{base_prefix}_prediction_trajectory_RTS_line_cam1.png"),
                 f"{base_prefix} — prediction RTS")
        rts_wide(corr_csv,
                 os.path.join(OUTPUT_DIR, f"{base_prefix}_correction_trajectory_RTS_cam1.csv"),
                 os.path.join(OUTPUT_DIR, f"{base_prefix}_correction_trajectory_RTS_line_cam1.png"),
                 f"{base_prefix} — correction RTS")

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
        iou_thr = float(self.params.get("merge_iou_thr", 0.55))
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
        jpg_out = os.path.splitext(png_out)[0] + ".jpg"
        savefig_force(jpg_out, bbox_inches="tight", dpi=150)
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
        jpg_out = os.path.splitext(png_out)[0] + ".jpg"
        savefig_force(jpg_out, bbox_inches="tight", dpi=150)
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
    overlay = image_rgb.copy()
    poly_conf1 = CONFLICT_POLY.astype(np.int32)
    poly_conf2 = DRAWER_CONFLICT_POLY.astype(np.int32)
    cv2.fillPoly(overlay, [poly_conf1], color=(128, 128, 128))
    cv2.fillPoly(overlay, [poly_conf2], color=(128, 128, 128))
    alpha = 0.45
    image_rgb = cv2.addWeighted(overlay, alpha, image_rgb, 1.0 - alpha, 0.0)
    cv2.polylines(image_rgb, [poly_conf1], isClosed=True, color=(160,160,160), thickness=2)
    cv2.polylines(image_rgb, [poly_conf2], isClosed=True, color=(160,160,160), thickness=2)
  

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
    
    # mostrar slots UV para 27
    for _, box in UV_REGIONS.get(27, []):
        poly = uvrect_to_imgpoly(box).astype(np.int32)
        cv2.polylines(image_rgb, [poly], isClosed=True, color=(0,165,255), thickness=2, lineType=cv2.LINE_AA)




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
            thr = float(CLASS_PARAMS[cid].get("nms_iou_thr", 0.55))
            dets_c = nms_iou_dicts(dets_raw, iou_thr=thr)  # conserva "_src"
        else:
            dets_c = dets_raw

                # === Contexto de persona para lógica carried/free/falling ===
        p_ctx = {"ok": False}
        if "ID_00" in ACTIVE_TRACKERS and ("ID_00" in TRACK_META):
            meta0 = TRACK_META["ID_00"]
            kf0 = ACTIVE_TRACKERS["ID_00"].kf
            st = kf0.statePost.flatten()
            cP = np.array([float(st[0]), float(st[1])], dtype=float)
            vP = np.array([float(st[2]), float(st[3])], dtype=float)
            p_ctx = {
                "ok": True,
                "c": cP,
                "v": vP,
                "misses": int(meta0.get("misses", 0)),
                "confirmed": (meta0.get("state") == "Confirmed")
            }
        cot.person_ctx = p_ctx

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



    # 5) Crear gestores por clase (objetos de mesa)
    class_trackers = {cid: ClassObjectTracker(cid, CLASS_PARAMS[cid]) for cid in OBJECT_CLASS_IDS}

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
    route_json_OD   = "C:/TFGRepos/tfg_kalmanFilter/DATA/EYEFUL/EYEFULDB-labeling/pred_JSON/C013_AMC-20230414/TAB-101748/cam1_KZ1/20230414-101748-C013_AMC-TAB-0000-cam1_KZ1-OD.json"
    route_json_imag = "C:/TFGRepos/tfg_kalmanFilter/DATA/EYEFUL/EYEFULDB-DIST-INSERT/C013_AMC-20230414/TAB-101748/cam1_KZ1/rgb-l"
    k_inicial = 0
    k_final   = 4500
    n_k       = 10
    pause     = 0.000000001
    #K para vasos : 2700 -3500


    frame_indices = list(range(k_inicial, k_final+1, n_k))
    print("Frames to be analyzed:", frame_indices)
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
