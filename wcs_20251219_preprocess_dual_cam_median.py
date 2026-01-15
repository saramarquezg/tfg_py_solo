import os
import glob
import csv
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from collections import defaultdict

# ================= CONFIGURACIÓN GENERAL =================
# Rutas de entrada
DIR_CAM1 = r"C:\TFGRepos\tfg_kalmanFilter\wcs_trajectories_cam1_TAB_p_20251130\WCS_trajectories_cam1"
DIR_CAM2 = r"C:\TFGRepos\tfg_kalmanFilter\wcs_trajectories_cam2_TAB_p_20251130\WCS_trajectories_cam2"

# Nombre de la carpeta de salida
OUT_FOLDER_NAME = "smooth_20251219_interp_v2"

# Umbral de salto máximo para interpolar (15cm)
JUMP_THRESHOLD_MM = 150.0 

# Clases EXCLUIDAS (Persona y Mantel)
NO_SMOOTH_CLASSES = [0, 14]

# Rotación visual
VISUAL_ROTATION_X = -90

# Coordenadas WCS de la mesa (Referencia común)
TABLE_WCS_COORDS = np.array([
    [1930.34, 754.42, 2997.97],
    [2784.19, 704.66, 2941.59],
    [2745.45, 757.86, 1597.57],
    [1938.32, 774.46, 1719.19]
])
# =========================================================

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def rotate_points_around_x(points, angle_deg):
    if points is None or len(points) == 0:
        return points
    points = np.asarray(points)
    theta = np.radians(angle_deg)
    c, s = np.cos(theta), np.sin(theta)
    Rx = np.array([[1, 0, 0], 
                   [0, c, -s], 
                   [0, s, c]])
    return np.dot(points, Rx.T)

def apply_linear_interpolation_filter(rows, threshold_mm=150.0):
    """
    Detecta saltos > threshold_mm y traza una línea recta entre puntos válidos.
    """
    if not rows: return []
    
    n_points = len(rows)
    coords = np.array([[r['Xw'], r['Yw'], r['Zw']] for r in rows])
    
    # Array de salida (copia inicial)
    smoothed_coords = coords.copy()
    
    # Índices válidos (anclas)
    valid_indices = [0]
    last_valid_idx = 0
    
    # Paso 1: Detectar anclas
    for i in range(1, n_points):
        curr = coords[i]
        prev = coords[last_valid_idx]
        dist = np.linalg.norm(curr - prev)
        
        if dist <= threshold_mm:
            valid_indices.append(i)
            last_valid_idx = i
            
    # Asegurar punto final
    if valid_indices[-1] != n_points - 1:
        valid_indices.append(n_points - 1)
        smoothed_coords[n_points - 1] = coords[valid_indices[-2]]

    # Paso 2: Interpolar
    for k in range(len(valid_indices) - 1):
        idx_start = valid_indices[k]
        idx_end = valid_indices[k+1]
        
        if idx_end == idx_start + 1: continue
            
        p_start = smoothed_coords[idx_start]
        p_end = smoothed_coords[idx_end]
        steps = idx_end - idx_start
        step_vector = (p_end - p_start) / steps
        
        for j in range(1, steps):
            smoothed_coords[idx_start + j] = p_start + (step_vector * j)
            
    # Reconstruir filas
    smoothed_rows = []
    for i, r in enumerate(rows):
        new_row = r.copy()
        new_row['Xw'] = smoothed_coords[i, 0]
        new_row['Yw'] = smoothed_coords[i, 1]
        new_row['Zw'] = smoothed_coords[i, 2]
        smoothed_rows.append(new_row)
        
    return smoothed_rows

def plot_table_reference(ax):
    """
    Dibuja la mesa con superficie, aristas y VÉRTICES explícitos.
    """
    if TABLE_WCS_COORDS is not None:
        # Rotar para visualización
        t_rot = rotate_points_around_x(TABLE_WCS_COORDS, VISUAL_ROTATION_X)
        
        # 1. Superficie (cian semitransparente)
        verts = [t_rot]
        ax.add_collection3d(Poly3DCollection(verts, alpha=0.1, facecolor='cyan', edgecolor='gray'))
        
        # 2. Borde discontinuo
        loop = np.vstack([t_rot, t_rot[0]])
        ax.plot(loop[:,0], loop[:,1], loop[:,2], 'k--', linewidth=0.8, alpha=0.5)
        
        # 3. Vértices (Puntos Rojos Grandes)
        ax.scatter(t_rot[:,0], t_rot[:,1], t_rot[:,2], c='red', s=25, marker='o', label='Mesa Vértices')
        
        # 4. Etiquetas de texto (V0, V1...)
        for i, (x, y, z) in enumerate(t_rot):
            ax.text(x, y, z, f" V{i}", color='black', fontsize=9, fontweight='bold')

def get_class_id_from_filename(filename):
    try:
        parts = filename.split('_')
        if len(parts) >= 2 and parts[0] == "ID" and parts[1].isdigit():
            return int(parts[1]), f"{parts[0]}_{parts[1]}"
    except: pass
    return -1, "UNK_CLASS"

def process_file(csv_path, output_root_dir, cam_name):
    filename = os.path.basename(csv_path)
    class_id, class_folder_name = get_class_id_from_filename(filename)
        
    rows = []
    fieldnames = []
    try:
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames
            for row in reader:
                clean_row = {
                    'frame_index': int(float(row['frame_index'])),
                    'Xw': float(row['Xw']), 'Yw': float(row['Yw']), 'Zw': float(row['Zw']),
                    'Var_X': row.get('Var_X', '10.0'), 'Var_Y': row.get('Var_Y', '10.0'), 'Var_Z': row.get('Var_Z', '225.0')
                }
                rows.append(clean_row)
    except Exception as e:
        print(f"[ERROR] {filename}: {e}")
        return None, None, None

    if not rows: return None, None, None
    rows.sort(key=lambda x: x['frame_index'])

    # Aplicar Filtro (Interpolación)
    is_singleton = (class_id in NO_SMOOTH_CLASSES)
    if is_singleton:
        smoothed_rows = rows
        plot_label = "Original (No Filter)"
    else:
        smoothed_rows = apply_linear_interpolation_filter(rows, threshold_mm=JUMP_THRESHOLD_MM)
        plot_label = f"Linear Interp (thresh={JUMP_THRESHOLD_MM})"
    
    # Guardar en subcarpeta ID_XX
    class_out_dir = os.path.join(output_root_dir, class_folder_name)
    ensure_dir(class_out_dir)
    
    out_csv_path = os.path.join(class_out_dir, filename)
    with open(out_csv_path, 'w', newline='', encoding='utf-8') as f:
        fieldnames_out = ['frame_index', 'Xw', 'Yw', 'Zw', 'Var_X', 'Var_Y', 'Var_Z']
        writer = csv.DictWriter(f, fieldnames=fieldnames_out)
        writer.writeheader()
        for r in smoothed_rows:
            # Formatear a string para consistencia
            row_out = r.copy()
            row_out['Xw'] = f"{r['Xw']:.3f}"; row_out['Yw'] = f"{r['Yw']:.3f}"; row_out['Zw'] = f"{r['Zw']:.3f}"
            writer.writerow(row_out)

    # Plot Individual con Mesa y Vértices
    raw_pts = np.array([[r['Xw'], r['Yw'], r['Zw']] for r in rows])
    smooth_pts = np.array([[r['Xw'], r['Yw'], r['Zw']] for r in smoothed_rows])
    
    raw_rot = rotate_points_around_x(raw_pts, VISUAL_ROTATION_X)
    smooth_rot = rotate_points_around_x(smooth_pts, VISUAL_ROTATION_X)
    
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    plot_table_reference(ax) # <-- Aquí pinta la mesa con vértices
    
    if is_singleton:
        ax.plot(raw_rot[:,0], raw_rot[:,1], raw_rot[:,2], c='green', linewidth=2, label=plot_label)
    else:
        ax.plot(raw_rot[:,0], raw_rot[:,1], raw_rot[:,2], c='red', alpha=0.15, linewidth=1, label='Original')
        ax.plot(smooth_rot[:,0], smooth_rot[:,1], smooth_rot[:,2], c='blue', linewidth=2, label=plot_label)
    
    tid_full = filename.replace(f"_correction_WCS_{cam_name}.csv", "")
    ax.set_title(f"{cam_name.upper()} - {tid_full}")
    ax.legend()
    ax.view_init(30, -45)
    
    plt.savefig(os.path.join(class_out_dir, filename.replace(".csv", ".png")), bbox_inches='tight', dpi=100)
    plt.close(fig)
    
    return class_folder_name, tid_full, smooth_pts

def generate_summary_plots(data_by_class, output_root_dir, cam_name):
    print(f"   Generando resúmenes para {cam_name}...")
    for class_folder, tracks in data_by_class.items():
        if not tracks: continue
        
        try: cid = int(class_folder.split('_')[1])
        except: cid = -1

        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        plot_table_reference(ax) # <-- Mesa con vértices en el resumen también
        
        cmap = plt.get_cmap('tab10')
        for i, (tid, points) in enumerate(tracks):
            rot_pts = rotate_points_around_x(points, VISUAL_ROTATION_X)
            color = cmap(i % 10)
            ax.plot(rot_pts[:,0], rot_pts[:,1], rot_pts[:,2], linewidth=2, label=tid, color=color)
            ax.scatter(rot_pts[0,0], rot_pts[0,1], rot_pts[0,2], color=color, marker='o', s=20)
            ax.scatter(rot_pts[-1,0], rot_pts[-1,1], rot_pts[-1,2], color=color, marker='x', s=20)

        is_skipped = (cid in NO_SMOOTH_CLASSES)
        note = "(Original)" if is_skipped else "(Linear Interp)"
        
        ax.set_title(f"{cam_name.upper()} - Resumen {class_folder} {note}")
        ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
        ax.view_init(30, -45)
        ax.legend()
        
        # Guardar en la raíz de output_dir
        out_path = os.path.join(output_root_dir, f"ALL_TRACKS_{class_folder}_{cam_name.upper()}.png")
        plt.savefig(out_path, bbox_inches='tight', dpi=100)
        plt.close(fig)

def process_camera_folder(input_dir, cam_name):
    print(f"\n=== PROCESANDO {cam_name.upper()} (Interpolation + Table Vertex) ===")
    
    output_dir = os.path.join(input_dir, OUT_FOLDER_NAME)
    ensure_dir(output_dir)
    
    pattern = os.path.join(input_dir, f"*_correction_WCS_{cam_name}.csv")
    files = glob.glob(pattern)
    
    if not files:
        print(f"[WARN] No CSVs en {input_dir}")
        return

    summary_data = defaultdict(list)
    
    for i, f in enumerate(files):
        if i % 10 == 0: print(f"   Procesando... {i}/{len(files)}", end="\r")
        class_folder, tid, pts = process_file(f, output_dir, cam_name)
        if class_folder:
            summary_data[class_folder].append((tid, pts))
            
    generate_summary_plots(summary_data, output_dir, cam_name)
    print(f"   {cam_name} completado.")

def main():
    process_camera_folder(DIR_CAM1, "cam1")
    process_camera_folder(DIR_CAM2, "cam2")
    print(f"\n[FIN] Procesamiento completado en: {OUT_FOLDER_NAME}")

if __name__ == "__main__":
    main()