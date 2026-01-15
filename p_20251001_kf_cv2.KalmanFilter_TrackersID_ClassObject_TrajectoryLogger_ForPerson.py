import os
import cv2
import csv
import json
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon  # <--- NUEVO
import numpy as np
from scipy.optimize import linear_sum_assignment        #Algoritmo Húngaro para resolver la asignación óptima

TRACK_META = {}  # track_id -> {"class_id": int, "misses": int} Diccionario global para guardar la clase y ausencias consecutivas

# --- Initial Configuration ---
class_labels = {
   "person": 0,
#    "chair": 1, 
#    "table": 2, 
#    "cutlery": 3, 
    "plate": 4, 
#    "glass": 5,
#    "shoe": 6, 
#    "jug": 7, 
#    "bowl": 8, 
#    "broom": 9, 
#    "dustbin": 10, 
#    "dustpan": 11,
#    "napkin": 12, 
#    "socks": 13, 
#    "tablecloth": 14, 
#    "cupboard": 15, 
#    "drawer": 16,
#    "bra": 17, 
#    "ladle": 18, 
#    "mop": 19, 
#    "mop_bucket": 20, 
#    "panties": 21,
#    "pants": 22, 
#    "hand": 23, 
#    "head": 24, 
#    "face": 25, 
#    "soup_plate": 26,
#    "dinner_plate": 27, 
#    "spoon": 28, 
#    "knife": 29, 
#    "fork": 30
}

CLASS_CONFIG = {                    #Límites de capacidad por clase
    0: {"name": "person", "max_detections": 1},                                     #FIXME: Antes a 1, probar si es por esto
#    1: {"name": "chair", "max_detections": 4},
#    2: {"name": "table", "max_detections": 1},
#    3: {"name": "cutlery", "max_detections": 4},
    4: {"name": "plate", "max_detections": 4},
#    5: {"name": "glass", "max_detections": 4},
#    7: {"name": "jug", "max_detections": 1},
#    8: {"name": "bowl", "max_detections": 4},
#    12: {"name": "napkin", "max_detections": 4},
#    14: {"name": "tablecloth", "max_detections": 1},
#    26: {"name": "soup_plate", "max_detections": 4},
#    27: {"name": "dinner_plate", "max_detections": 4},
#    28: {"name": "spoon", "max_detections": 4},
#    29: {"name": "knife", "max_detections": 4},
#    30: {"name": "fork", "max_detections": 4},
}


MAX_MISSED = {      #Política de tolerancia de ausencias
    #Número de frames que puede sobrevivir un tracker sin ser emparejado con una detección real antes de ser eliminado
    0: 100000,  # person                                                #FIXME: Mirar si cambiando esto puedo hacer que se detecte siempre a la misma persona
    4: 1000,  # plate (ajusta si activas chairs)                      #FIXME: Hacerlo igual para todas las clases que me interese
}

def active_tracks_of_class(class_id):               #Devuelve los track_id activos cuya class_id coincide en ACTIVE_TRACKERS y TRACK_META
    return [tid for tid, tr in ACTIVE_TRACKERS.items()
            if TRACK_META.get(tid, {}).get("class_id") == class_id]


# =========================
# SALIDA Y TABLERO
# =========================

# Carpeta de salida para este experimento
OUTPUT_DIR = "trajectories_cam1_TAB_p_20251001"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Que las gráficas tengan el eje Y como la imagen
PLOTS_MATCH_IMAGE_Y = True

# Polígono del tablero (coords de imagen)
TABLE_POLY = np.array([
    [770.0, 576.3],     #-> V0
    [1054.1, 383.6],    #-> V1
    [1259.7, 435.7],    #-> V2
    [996.3, 680.5]      #-> V3
], dtype=np.float32)

# Prefijos por clase para nombrar ficheros
CLASS_ID_PREFIX = {
    0: "ID_00",  # person
    4: "ID_04",  # plate
}

def draw_table_edges(image_rgb,
                     poly_np=TABLE_POLY,
                     color=(0, 255, 255),
                     thickness=2):
    """Dibuja el contorno del tablero TABLE_POLY en la imagen (OpenCV)."""
    if poly_np is None or len(poly_np) < 2:
        return image_rgb
    img = image_rgb.copy()
    poly_i32 = np.asarray(poly_np, dtype=np.int32)
    cv2.polylines(img, [poly_i32], isClosed=True, color=color,
                  thickness=thickness, lineType=cv2.LINE_AA)
    return img


def _plot_table_poly(ax,
                     poly_np=TABLE_POLY,
                     edgecolor='orange',
                     linewidth=1.8,
                     facecolor='none',
                     linestyle='-',
                     alpha=0.9,
                     annotate=False,
                     zorder=0):
    """Dibuja TABLE_POLY en el eje ax (para las gráficas 2D)."""
    if poly_np is None or len(poly_np) < 3:
        return
    poly = np.asarray(poly_np, dtype=float)
    patch = MplPolygon(poly, closed=True,
                       edgecolor=edgecolor,
                       facecolor=facecolor,
                       linestyle=linestyle,
                       linewidth=linewidth,
                       alpha=alpha,
                       zorder=zorder)
    ax.add_patch(patch)
    if annotate:
        for i, (x, y) in enumerate(poly):
            ax.text(x, y, f"V{i}", fontsize=8, color=edgecolor,
                    ha='left', va='bottom', alpha=alpha, zorder=zorder+1)




# === NUEVO: logger de trayectorias para 'person' ===

class TrajectoryLogger:                                                                 #FIXME: Añadir un TrajectoryLogger para el resto de class_id que me interesen
    def __init__(self, class_labels, outfile="fichero_person.csv",
                 decimals=2, overwrite=False):
        assert "person" in class_labels, "class_labels debe incluir 'person'" # ¿Existe "person" en class_labels?
        self.person_cid = class_labels["person"]
        self.outfile = outfile
        self.decimals = int(decimals)

        # overwrite: borra o crea de cero cada ejecución
        if overwrite and os.path.exists(self.outfile):
            os.remove(self.outfile)

        need_header = not os.path.exists(self.outfile) or os.path.getsize(self.outfile) == 0
        if need_header:
            with open(self.outfile, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(["frame_index", "track_id", "cx", "cy", "vx", "vy"])


    def _fmt(self, v):
        # Redondea números a decimals (None o "" se dejan en blanco)
        if v == "" or v is None:
            return ""
        return round(float(v), self.decimals)

    def log_if_person(self, frame_index: int, class_id: int, state_vec, track_id=None):  #FIXME: Añadir un log_if_para el resto de class_id que me interesen
        if class_id != self.person_cid:
            return                          #Si class_id no es una persona, retorna.
        x  = self._fmt(state_vec[0])        #Si class_id SÍ es una persona, extrae [x,y,vx,vy]
        y  = self._fmt(state_vec[1])
        vx = self._fmt(state_vec[2]) if len(state_vec) >= 4 else ""
        vy = self._fmt(state_vec[3]) if len(state_vec) >= 4 else ""
        with open(self.outfile, "a", newline="", encoding="utf-8") as f:
            row = [int(frame_index), track_id if track_id else "", x, y, vx, vy]
            csv.writer(f).writerow(row)





# ========= NUEVO: contadores por clase para IDs persistentes tipo ID_A_B =========
CLASS_COUNTERS = {cid: 0 for cid in class_labels.values()}             #Inicia a 0 un contador para cada class_id activo

def generate_track_id(class_id: int) -> str:                    #Incrementa el contador de esa clase y devuelve un ID persistente tipo ID_A_B
    """Genera un ID persistente por pista: ID_A_B (A=class_id, B=contador por clase para que un mismo objeto conserve su etiqueta a través de los frames)."""
    CLASS_COUNTERS[class_id] += 1
    return f"ID_{class_id}_{CLASS_COUNTERS[class_id]}"

# --- KALMAN: Clase envoltorio para el Filtro de Kalman de OpenCV ---
class KalmanTracker:                                                                           #Filtro de Kalman: Modelo de Estado con medición
    """
    Un Filtro de Kalman por objeto.
    Estado: [x, y, vx, vy], Medición: [x, y].
    """
    def get_state(self):                                                                       #TODO: Devuelve el estado posterior plano 
        """Devuelve el estado POSTERIOR (tras correct): [x, y, vx, vy]."""
        return self.kf.statePost.flatten()
    def __init__(self, initial_pos):
        self.kf = cv2.KalmanFilter(4, 2)                                                       #Crea el filtro de Kalman con 4 estados [x,y, vx,vy] y dos salidas [x,y]
        self.kf.measurementMatrix = np.array([[1, 0, 0, 0],
                                              [0, 1, 0, 0]], np.float32)                       #Matriz de salida #TODO: Revisar si es C
        dt = 1.0  # 1 frame
        self.kf.transitionMatrix = np.array([[1, 0, dt, 0],                                    #Matriz de transición de estados #TODO: Revisar si es G
                                             [0, 1, 0, dt],
                                             [0, 0, 1, 0],                      
                                             [0, 0, 0, 1]], np.float32)                        #Modelo de posición - velocidad constante (dt=1)
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03                           #Matriz de covarianza del ruido del proceso #TODO: Revisar si es Q
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.5                        #Matriz de covarianza del ruido de medición #TODO: Revisar si es P
        self.kf.statePost = np.array([initial_pos[0], initial_pos[1], 0, 0], np.float32)       #Estado inicial [x0, y0, 0, 0]
        self.kf.errorCovPost = np.eye(4, dtype=np.float32)                                     #Incertidumbre inicial #TODO: Mirar qué valor inicial tiene

    def predict(self):                                                         
        """Devuelve la posición predicha [x, y]."""                              
        prediction = self.kf.predict()                                           #Etapa de predicción #TODO: Revisar si es [x,y]^-
        return prediction[0:2].flatten()

    def update(self, measurement):
        """Corrige el filtro con una nueva medición [x, y]."""
        self.kf.correct(np.array(measurement, np.float32).reshape(2, 1))         #Etapa de corrección #TODO: Revisar si es [x,y]^+


# --- Trackers activos ---
# Mapeo por ID persistente de pista (ID_A_B) -> objeto tracker
ACTIVE_TRACKERS = {}                

NUM_CLASSES = len(class_labels)
COLOR_MAP = plt.get_cmap('hsv', NUM_CLASSES)
CLASS_COLORS = {}
palette = plt.get_cmap('hsv', len(class_labels))
for k, (name, cid) in enumerate(class_labels.items()):
    CLASS_COLORS[cid] = tuple(int(c * 255) for c in palette(k)[:3])
CLASS_COLORS['Unknown'] = (128, 128, 128)


# --- Helper and Analysis Functions ---

def get_class_name_by_id(class_id):                                     #Busca el nombre en class_labels; si no, unkown #FIXME:  Incluir más nombres 
    for name, idx in class_labels.items():
        if idx == class_id:
            return name
    return "Unknown"

def create_centroid(bounding_box):                                      #Crea el centroide 
    x1, y1, x2, y2 = bounding_box
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2])

def position_analysis(bbox):                                            #Devuelve (centroid, módulo) #TODO: Entender módulo = norm(centroid)
    centroid = create_centroid(bbox)
    module = np.linalg.norm(centroid)
    return centroid, module

def calculate_speed(current_centroid, former_centroid, current_frame, former_frame):
    delta_position = current_centroid - former_centroid
    delta_frames = current_frame - former_frame                         #Calcula velocidad
    if delta_frames == 0:
        return np.array([0.0, 0.0])
    return delta_position / delta_frames

# ========= ACTUALIZADO: no asigna 'id' global, sino 'det_id' por frame =========
def process_object_detections(od_list, frame_index):                                    #Enriquecimiento de cada detección:     #TODO: Entenderlo bien
    """
    Enriquecimiento por detección:
      - centroid, module
      - det_id: ID temporal por detección y frame (frame-index)
    El ID persistente de tracking (obj['id']) se asigna en la inicialización de pistas
    y se propaga en el emparejamiento.
    """
    for i, obj in enumerate(od_list):
        bbox = obj.get('bbox', [])
        if len(bbox) == 4:
            centroid, module = position_analysis(bbox)
            obj['centroid'] = centroid
            obj['module'] = module
            obj['det_id'] = f"{frame_index}-{i}"  # ID temporal de detección
    return od_list

# ========= ACTUALIZADO: empareja por det_id y devuelve mapping posterior_det_id -> objeto_actual =========
def find_optimal_pairings(peers_to_match, candidates, max_distance=150000000000000000000000000000000000000000.0):                                      #FIXME: PROBAR CON OTROS (ANTES ESTABA A 150)--> PREGUNTAR COMO MEJORARLO
                                                                                                                    
    """
    peers_to_match: lista de objetos del frame posterior (cada uno con 'centroid' y 'det_id')                   
    candidates   : lista de objetos del frame actual   (cada uno con 'centroid' y 'det_id')
    return: dict { posterior_det_id : candidate_obj }
    """
    if not peers_to_match or not candidates:
        return {}

    num_peers = len(peers_to_match)
    num_candidates = len(candidates)
    cost_matrix = np.zeros((num_peers, num_candidates), dtype=np.float32)                                       #Matriz de costes = distancias entre centroides entre post y actual

    for i in range(num_peers):
        for j in range(num_candidates):
            dist = np.linalg.norm(peers_to_match[i]['centroid'] - candidates[j]['centroid'])
            cost_matrix[i, j] = dist

    peer_indices, candidate_indices = linear_sum_assignment(cost_matrix)                                        #Algoritmo húngaro para minimizar la distancia
    
    pairings = {}
    for pi, cj in zip(peer_indices, candidate_indices):
        if cost_matrix[pi, cj] < max_distance:                                                                  #Acepta emparejamientos solo si distancia < max_distancia
            posterior_obj = peers_to_match[pi]                                                                  #FIXME: Probar a ponderar la máxima distancia en función de qué objeto estemos hablando
            candidate_obj = candidates[cj]
            pairings[posterior_obj['det_id']] = candidate_obj                                                   #Diccionario que mapea posterior_det_id -> candidate_obj (del frame actual)
    return pairings

# --- Tracking con Kalman ---
def track_objects_forward(current_frame_objects, posterior_frame_objects, current_frame_idx, posterior_frame_idx,traj_logger: TrajectoryLogger):
    """
    Predice con Kalman, asocia con Húngaro y:
      - hereda ID persistente (obj['id']) si hay match,
      - o crea nueva pista con ID_A_B si no la hay.
    """
    global ACTIVE_TRACKERS

    # 1) Predicción de todas las pistas activas (para poder dibujar si quieres)
    predictions = {}  # track_id -> [x,y] predicho
    for track_id, tracker in ACTIVE_TRACKERS.items():
        predictions[track_id] = tracker.predict()

    # 2) Asociación por clase (evita mezclar 'person' con 'plate', etc.)
    new_active_trackers = {}

    for class_id in class_labels.values():                                                                      #Anális por clase de objeto 
        # objetos del frame actual y posterior de esa clase
        curr_objs = [o for o in current_frame_objects if o.get('objectClass') == class_id]                      #Extracción de los objetos "actuales" de esa clase
        post_objs = [o for o in posterior_frame_objects if o.get('objectClass') == class_id]                    #Extracción de los objetos "posteriores" de esa clase
        if not post_objs:                                                                                       #FIXME: Creo que el tracker no puede seguir a la persona hasta el final porque 
                                                                                                                #si no detecta nada en el posterior, no retiene el valor y aumenta la incertidumbre 
                                                                                                                # un poquito hasta que se consigue emparejar
            continue
        # Entre dos frames consecutivos, asocia detecciones por clase usando la asignación óptima de coste mínimo, con coste = distancia entre centroides y umbral de distancia
        matched = find_optimal_pairings(post_objs, curr_objs, max_distance=150.0)

        for post_obj in post_objs:
            # ¿Tiene pareja en el frame actual?
            matched_curr = matched.get(post_obj['det_id'])


            if matched_curr and 'id' in matched_curr and matched_curr['id'] in ACTIVE_TRACKERS:                 #Si una detección posterior empareja con una actual (con ID Persistente) 
                # === Continuación de una pista existente ===
                """Si una detección posterior empareja con una actual que ya tenía un ID Persistente (ID_class_counter), hereda ese ID y actualiza su Kalman"""
                track_id = matched_curr['id']                                                                   #hereda el ID persistente del actual
                tracker = ACTIVE_TRACKERS[track_id]                                                             #TODO: Mirar qué hace esta línea de código

                # Registrar predicción (si quieres dibujarla)
                post_obj['predicted_pos'] = predictions.get(track_id)                                           #FIXME: Intentar dibujar la trayectoria de trayectoria predicha

                # Corrección con la medición del frame posterior
                tracker.update(post_obj['centroid'])                                                            #FIXME: Intentar dibujar la trayectoria de trayectoria corregida
                TRACK_META[track_id]["misses"] = 0                                                              #Reseteamos misses porque hemos conseguido emparejar


                # >>> NUEVO: registrar estado posterior (final) SOLO para 'person'
                state_post = tracker.get_state()   # [x, y, vx, vy]
                traj_logger.log_if_person(posterior_frame_idx, class_id, state_post, track_id)                  #FIXME: Hacerlo para todos los objetos que me interesen
                                                                                                                #TODO: Entender lo que es un log
                # Info de movimiento
                post_obj['former_centroid'] = matched_curr['centroid']                                          #Calcula el former_centroid y luego velocidad
                post_obj['speed'] = calculate_speed(
                    post_obj['centroid'], matched_curr['centroid'],
                    posterior_frame_idx, current_frame_idx
                )

                # Heredar el ID persistente
                post_obj['id'] = track_id                                                                       #Copia ID persistente 

                # Mantener tracker activo para el siguiente ciclo
                new_active_trackers[track_id] = tracker                                                         #Mantiene el tracker dentro de new_active_trackers

            else:                                                                                               #Si no emparejó o no hay vista previa 
                # === Nueva pista (no hubo pareja) ===
                """Si no hay pareja válida, inicializa una pista nueva con un ID persistente"""                 #FIXME: Ver si puedo retener la posicion anterior cuando hay oclusión
                # === NUEVO: control de capacidad por clase (max_detections) ===
                cap = CLASS_CONFIG.get(class_id, {}).get("max_detections", 9999)                                #TODO: Entender esta linea
                current_ids = active_tracks_of_class(class_id)

                if len(current_ids) >= cap:
                    # Política: reemplazar la pista más "perdida" si está suficientemente perdida               #TODO: Entender esta funcionalidad
                    candidates = sorted(
                        current_ids,
                        key=lambda t: TRACK_META.get(t, {}).get("misses", 0),
                        reverse=True
                    )
                    worst = candidates[0] if candidates else None
                    if worst is not None and TRACK_META.get(worst, {}).get("misses", 0) >= (MAX_MISSED.get(class_id, 5) // 2):      #TODO: Entender todo el bucle else
                        # liberar hueco
                        ACTIVE_TRACKERS.pop(worst, None)
                        TRACK_META.pop(worst, None)
                        new_active_trackers.pop(worst, None)   # <— añade esta línea
                    else:
                        # capacidad llena y nadie suficientemente perdido -> no creamos nueva pista
                        continue
                track_id = generate_track_id(class_id)
                tracker = KalmanTracker(post_obj['centroid'])
                post_obj['id'] = track_id
                TRACK_META[track_id] = {"class_id": class_id, "misses": 0}


                # >>> NUEVO: registrar estado inicial (ya es statePost) SOLO para 'person'
                state_post = tracker.get_state()   # [x, y, vx, vy] ~ [x, y, 0, 0]
                traj_logger.log_if_person(posterior_frame_idx, class_id, state_post,track_id)
                new_active_trackers[track_id] = tracker

        # === NUEVO: mantener vivas las pistas de esta clase que no fueron emparejadas ===                  #TODO: Entender esta parte del bloque
        used_ids_this_class = {
            tid for tid in new_active_trackers.keys()
            if TRACK_META.get(tid, {}).get("class_id") == class_id
        }

        for tid, tr in list(ACTIVE_TRACKERS.items()):
            meta = TRACK_META.get(tid)
            if not meta or meta["class_id"] != class_id:
                continue
            if tid not in used_ids_this_class:
                meta["misses"] += 1
                if meta["misses"] <= MAX_MISSED.get(class_id, 5):
                    # Mantener la pista viva solo con predicción (sin update)
                    new_active_trackers[tid] = tr
                else:
                    # Demasiadas ausencias: eliminar definitivamente
                    TRACK_META.pop(tid, None)
    # 3) Reemplazamos el conjunto de pistas activas
    ACTIVE_TRACKERS = new_active_trackers


# --- Visualization and Main Loop ---

def print_info_frame(info_frame, frame_index):                                                               #Imprime resumen por cada frame
    od_frame_index = info_frame.get("od", [])
    print(f"\n🟦 Frame index: {frame_index} — Detected {len(od_frame_index)} object(s):")
    class_counts = {}
    for obj in od_frame_index:
        class_name = get_class_name_by_id(obj.get("objectClass"))
        class_counts[class_name] = class_counts.get(class_name, 0) + 1
    print(" Object counts by class:  ")
    for class_name, count in class_counts.items():
        print(f"  - {class_name}: {count}")
    print("\n Object details:")
    for obj in od_frame_index:
        obj_class_id = obj.get("objectClass", -1)
        obj_class_name = get_class_name_by_id(obj_class_id)
        bbox = obj.get("bbox", [])
        conf = obj.get("conf", 0)
        centroid = obj.get("centroid", np.array([np.nan, np.nan]))
        module = obj.get("module", np.nan)
        speed = obj.get("speed", np.array([np.nan, np.nan]))
        track_id = obj.get("id", "N/A")
        info_str = (
            f"  🔹 Class: {obj_class_id:>2} ({obj_class_name}) - TrackID: {track_id}\n"
            f"     BBox: {bbox}\n"
            f"     Confidence: {conf:.2f}\n"
            f"     Centroid: [{centroid[0]:.1f}, {centroid[1]:.1f}]\n"
            f"     Module: {module:.1f}\n"
            f"     Speed (px/fr): [{speed[0]:.1f}, {speed[1]:.1f}]"
        )
        print(info_str)

def draw_interface(image_rgb, od_frame_index_sorted):                                                   #TODO: Entender lo que dibujo 
    """Dibuja bboxes, centroides, trayectorias y predicciones de Kalman."""                             #FIXME: Dibujar otros objetos, no solo persona
    for obj in od_frame_index_sorted:                                                                   #FIXME: Dibujar trayectoria predicha y corregida
        bbox = obj.get('bbox', [])
        if len(bbox) == 4:
            x1, y1, x2, y2 = [int(coord) for coord in bbox]
            box_color = CLASS_COLORS.get(obj.get('objectClass'), CLASS_COLORS['Unknown'])
            cv2.rectangle(image_rgb, (x1, y1), (x2, y2), box_color, 2)

        # Centroide + ID persistente
        if 'centroid' in obj:
            cx, cy = int(obj['centroid'][0]), int(obj['centroid'][1])
            cv2.circle(image_rgb, (cx, cy), 7, (255, 0, 0), -1) # Centroide real
            cv2.putText(image_rgb, obj.get('id', ''), (cx + 10, cy - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Trayectoria (anterior->actual)
        if 'former_centroid' in obj:
            fcx, fcy = int(obj['former_centroid'][0]), int(obj['former_centroid'][1])
            ccx, ccy = int(obj['centroid'][0]), int(obj['centroid'][1])
            cv2.line(image_rgb, (fcx, fcy), (ccx, ccy), (255, 255, 0), 2)

        # Predicción de Kalman + etiqueta
        if 'predicted_pos' in obj and obj['predicted_pos'] is not None:
            px, py = int(obj['predicted_pos'][0]), int(obj['predicted_pos'][1])
            cv2.circle(image_rgb, (px, py), 7, (255, 0, 255), -1) # Predicción
            cv2.putText(image_rgb, obj.get('id', ''), (px + 10, py - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            # Línea error predicción-medición
            ccx, ccy = int(obj['centroid'][0]), int(obj['centroid'][1])
            cv2.line(image_rgb, (px, py), (ccx, ccy), (255, 165, 0), 1)


    # --- NUEVO: dibujar el tablero en el overlay ---
    image_rgb = draw_table_edges(image_rgb, TABLE_POLY, color=(0, 255, 255), thickness=2)


    return image_rgb


def export_tracks(all_frame_data, frame_indices):
    """
    Construye trayectorias por clase y TrackID:
      - CSV ancho por clase: ID_XX_trajectory_cam1.csv
      - PNG 2D por clase:   ID_XX_trajectory_line_cam1.png
    """
    # cid -> { track_id(str) -> [(frame_index, cx, cy), ...] }
    tracks_by_class = {}

    for frame_index in frame_indices:
        if not (0 <= frame_index < len(all_frame_data)):
            continue
        od_list = all_frame_data[frame_index].get("od", [])
        for obj in od_list:
            track_id = obj.get("id")
            if not track_id:
                continue
            cx_cy = obj.get("centroid")
            if cx_cy is None or len(cx_cy) != 2:
                continue
            cid = obj.get("objectClass", -1)
            if cid not in class_labels.values():
                continue

            cx, cy = float(cx_cy[0]), float(cx_cy[1])
            tracks_by_class.setdefault(cid, {}).setdefault(track_id, []).append(
                (int(frame_index), cx, cy)
            )

    if not tracks_by_class:
        print("[INFO] export_tracks: no se han encontrado tracks con 'id'.")
        return

    for cid, tracks in tracks_by_class.items():
        # Ordenar puntos de cada track por frame
        for tid in tracks:
            tracks[tid].sort(key=lambda t: t[0])

        # Construir mapa frame -> {track_id: (cx,cy)}
        frames_map = {}
        for tid, pts in tracks.items():
            for fr, cx, cy in pts:
                frames_map.setdefault(fr, {})[tid] = (cx, cy)

        frames_sorted = sorted(frames_map.keys())
        track_ids = sorted(tracks.keys())

        base_prefix = CLASS_ID_PREFIX.get(cid, f"ID_{cid:02d}")

        # === CSV ancho ===
        csv_path = os.path.join(OUTPUT_DIR, f"{base_prefix}_trajectory_cam1.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            headers = ["frame_index"]
            for tid in track_ids:
                headers += [f"{tid}_cx", f"{tid}_cy"]
            writer.writerow(headers)

            for fr in frames_sorted:
                row = [fr]
                row_tracks = frames_map.get(fr, {})
                for tid in track_ids:
                    if tid in row_tracks:
                        cx, cy = row_tracks[tid]
                        row += [cx, cy]
                    else:
                        row += ["", ""]
                writer.writerow(row)

        print(f"[OK] CSV clase {cid}: {csv_path}")

        # === PNG 2D ===
        png_path = os.path.join(OUTPUT_DIR, f"{base_prefix}_trajectory_line_cam1.png")
        try:
            plt.figure()
            ax = plt.gca()

            # Tablero de referencia
            _plot_table_poly(ax, TABLE_POLY,
                             edgecolor='orange',
                             linewidth=1.8,
                             facecolor='none',
                             linestyle='-',
                             alpha=0.9,
                             annotate=False,
                             zorder=0)

            for tid in track_ids:
                xs = [p[1] for p in tracks[tid]]
                ys = [p[2] for p in tracks[tid]]
                if xs and ys:
                    plt.plot(xs, ys, linewidth=1.5, label=tid)

            if PLOTS_MATCH_IMAGE_Y:
                ax.invert_yaxis()

            plt.title(f"{base_prefix} — tracks (cx,cy)")
            plt.xlabel("cx (px)")
            plt.ylabel("cy (px)")
            plt.gca().set_aspect("equal", adjustable="box")
            plt.grid(True, linestyle="--", alpha=0.3)
            if len(track_ids) > 0:
                plt.legend(fontsize=8, ncol=2)

            plt.savefig(png_path, bbox_inches="tight", dpi=150)
            plt.close()
            print(f"[OK] PNG clase {cid}: {png_path}")
        except Exception as e:
            print(f"[WARN] export_tracks plot (class {cid}): {e}")




def build_image(frame_index, path_imgs):
    image_file = f"{frame_index:06d}.png"
    image_path = os.path.join(path_imgs, image_file)
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load image at {image_path}")
    return image


# --- Main orchestration ---
def process_and_visualize(ruta_json, frame_indices, path_imgs, pause):                              #Orquestador #TODO: Entender esto
    try:                                                                                            #Valida estructura frames
        with open(ruta_json, 'r') as archivo:
            datos = json.load(archivo)
    except FileNotFoundError:
        print(f"Error: JSON file not found at {ruta_json}")
        return
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from {ruta_json}")
        return

    all_frame_data = datos.get("frames", [])
    if not all_frame_data:
        print("Error: JSON file does not contain a 'frames' list.")
        return

    # --- PASO 1: Pre-procesamiento ---                                                             #Preprocesa todos los frames con process_object_detections
    print("--- PASO 1: Pre-processing all frames ---")
    for i in range(len(all_frame_data)):
        info_frame = all_frame_data[i]
        od_list = info_frame.get("od", [])
        info_frame["od"] = process_object_detections(od_list, i)
    print("--- Pre-processing complete ---")
    # === CREA EL LOGGER AQUÍ ===                                                                   
    traj_logger = TrajectoryLogger(                                                             #Crea el trajectory Logger
        class_labels,
        outfile="fichero_person.csv",
        decimals=2,
        overwrite=True                                                                          # limpia el CSV en cada run
    )
    # --- PASO 1.5: Inicialización de trackers para el primer fotograma solicitado ---
    global ACTIVE_TRACKERS, CLASS_COUNTERS
    ACTIVE_TRACKERS = {}                                                                        # reset de ACTIVE_TRACKERS
    # (Opcional) resetear contadores por clase si quieres IDs empezando en 1 cada ejecución
    CLASS_COUNTERS = {cid: 0 for cid in class_labels.values()}                                  # reset de CLASS_COUNTERS

    first_frame_idx = frame_indices[0]                                                          # inicializa pistas en el primer frame solcitado
    if 0 <= first_frame_idx < len(all_frame_data):
        first_od = all_frame_data[first_frame_idx].get('od', [])
        for obj in first_od:                                                                    # Por cada detección válida
            class_id = obj.get('objectClass', -1)
            if class_id in class_labels.values():                                                   # (Si la detección es válida)
                track_id = generate_track_id(class_id)                                                  #Crea track_id
                obj['id'] = track_id                                                                            #TODO: Entender la diferencia entre ACTIVE_TRACKERS Y TRACKERS_META
                ACTIVE_TRACKERS[track_id] = KalmanTracker(obj['centroid'])                              #Genera los trackers activos:Reproduce el algoritmo de KalmanTracker
                TRACK_META[track_id] = {"class_id": class_id, "misses": 0}                              #Genera TRACK_META
                if class_id == class_labels["person"]:                                                  #Solo si es persona: log estado inicial
                    state_post = ACTIVE_TRACKERS[track_id].get_state()                                  #TODO: Entender logger
                    traj_logger.log_if_person(first_frame_idx, class_id, state_post, track_id)


    
    
    # --- PASO 2: Cálculo de tracking hacia adelante ---
    print("\n--- PASO 2: Calculating forward tracking for all frames ---")                              
    for i in range(len(frame_indices) - 1):                                                             #Para cada par de k_actual y k_posterior consecutivo de frame_indices
        current_frame_idx = frame_indices[i]                                                             #Llama a track_objects_forward para propagar IDs y actualizar trackers
        posterior_frame_idx = frame_indices[i + 1]                                                             
        if not (0 <= current_frame_idx < len(all_frame_data)
                and 0 <= posterior_frame_idx < len(all_frame_data)):
            continue

        current_frame_objects = all_frame_data[current_frame_idx].get('od', [])
        posterior_frame_objects = all_frame_data[posterior_frame_idx].get('od', [])

        # Propaga IDs persistentes y actualiza trackers
        track_objects_forward(current_frame_objects, posterior_frame_objects,
                              current_frame_idx, posterior_frame_idx, traj_logger)
    print("--- Tracking calculation complete ---")

    # --- PASO 3: Visualización                                                                         #Visualización de cada frame_idx
    print("\n--- PASO 3: Visualizing results ---")
    plt.ion()
    fig = plt.figure(figsize=(12, 8))

    for frame_index in frame_indices:
        if not (0 <= frame_index < len(all_frame_data)):
            print(f"Error: Frame {frame_index} is out of range.")
            continue

        info_frame = all_frame_data[frame_index]
        od_frame_list = info_frame.get("od", [])

        print_info_frame(info_frame, frame_index)                                                       #Imprime info

        image = build_image(frame_index, path_imgs)
        if image is None:
            continue

        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)                                              #Carga imagen 
        image_with_drawings = draw_interface(image_rgb, od_frame_list)

        # --- NUEVO: guardar frame overlay en disco ---
        frames_dir = os.path.join(OUTPUT_DIR, "frames_overlay")
        os.makedirs(frames_dir, exist_ok=True)
        out_path = os.path.join(frames_dir, f"{frame_index:06d}.png")
        overlay_bgr = cv2.cvtColor(image_with_drawings, cv2.COLOR_RGB2BGR)
        cv2.imwrite(out_path, overlay_bgr)

        plt.clf()
        plt.imshow(image_with_drawings)                                                                 #Dibuja Bboxes
        plt.axis('off')
        plt.title(f"Frame number: {frame_index}", fontsize=10, color='black')
        plt.draw()
        plt.pause(pause)                                                                                #Refresca matplotlib con pause
    
    # Al terminar la visualización, exportar trayectorias a CSV + PNG
    export_tracks(all_frame_data, frame_indices)


    plt.ioff()
    print("\n--- Analysis Complete ---")
    plt.show()


# --- Main Execution Block ---
if __name__ == '__main__':
    # --- Parameters ---
    route_json_OD = "C:/TFGRepos/tfg_kalmanFilter/DATA/EYEFUL/EYEFULDB-labeling/pred_JSON/C013_AMC-20230414/TAB-101748/cam1_KZ1/20230414-101748-C013_AMC-TAB-0000-cam1_KZ1-OD.json"
    route_json_imag = "C:/TFGRepos/tfg_kalmanFilter/DATA/EYEFUL/EYEFULDB-DIST-INSERT/C013_AMC-20230414/TAB-101748/cam1_KZ1/rgb-l"
    k_inicial = 0000
    k_final = 4500
    n_k = 10                                   #FIXME: Antes a 10, me salian 9 personas
    pause = 0.0001

    frame_indices = list(range(k_inicial, k_final + 1, n_k))
    print("Frames to be analyzed:", frame_indices)

    process_and_visualize(route_json_OD, frame_indices, route_json_imag, pause)
