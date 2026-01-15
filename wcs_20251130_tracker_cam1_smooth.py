import os
import glob
import csv
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from collections import defaultdict

# ================= CONFIGURACIÓN CAM 1 =================
INPUT_DIR = r"C:\TFGRepos\tfg_kalmanFilter\wcs_trajectories_cam1_TAB_p_20251130\WCS_trajectories_cam1"
OUTPUT_DIR = os.path.join(INPUT_DIR, "smooth")

# Umbral de salto máximo en mm (15cm)
JUMP_THRESHOLD_MM = 150.0 

# Rotación visual
VISUAL_ROTATION_X = -90

# Coordenadas WCS de la mesa (HARDCODED de tu JSON "table_master")
# Usamos estas para pintar la referencia en los plots.
TABLE_WCS_COORDS = np.array([
    [1930.34, 754.42, 2997.97],
    [2784.19, 704.66, 2941.59],
    [2745.45, 757.86, 1597.57],
    [1938.32, 774.46, 1719.19]
])
# =======================================================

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

def filter_trajectory_hold(data):
    """
    Recorre la trayectoria. Si la distancia entre P[i] y P[i-1] > THRESHOLD,
    P[i] se convierte en P[i-1].
    """
    if not data: return []
    
    smoothed = []
    smoothed.append(data[0]) 
    
    for i in range(1, len(data)):
        curr = np.array([data[i]['Xw'], data[i]['Yw'], data[i]['Zw']])
        prev = np.array([smoothed[-1]['Xw'], smoothed[-1]['Yw'], smoothed[-1]['Zw']])
        
        dist = np.linalg.norm(curr - prev)
        
        if dist > JUMP_THRESHOLD_MM:
            # DETECTADO SALTO BRUSCO -> MANTENER ANTERIOR
            fixed_point = smoothed[-1].copy()
            fixed_point['frame_index'] = data[i]['frame_index']
            smoothed.append(fixed_point)
        else:
            smoothed.append(data[i])
    return smoothed

def plot_table_reference(ax):
    """Dibuja la mesa en el eje 3D dado."""
    if TABLE_WCS_COORDS is not None:
        # Rotar mesa para que coincida con la visualización
        t_rot = rotate_points_around_x(TABLE_WCS_COORDS, VISUAL_ROTATION_X)
        
        # Polígono semitransparente
        verts = [t_rot]
        ax.add_collection3d(Poly3DCollection(verts, alpha=0.1, facecolor='cyan', edgecolor='gray'))
        
        # Borde discontinuo
        loop = np.vstack([t_rot, t_rot[0]])
        ax.plot(loop[:,0], loop[:,1], loop[:,2], 'k--', linewidth=0.8, alpha=0.5)
        
        # Vértices
        # ax.scatter(t_rot[:,0], t_rot[:,1], t_rot[:,2], c='k', s=10)

def process_file(csv_path):
    filename = os.path.basename(csv_path)
    
    # Extraer ID de clase para agrupar (Ej: ID_05_prediction... -> ID_05)
    parts = filename.split('_')
    if len(parts) >= 2 and parts[0] == "ID":
        class_folder_name = f"{parts[0]}_{parts[1]}" # ID_05
    else:
        class_folder_name = "UNK_CLASS"
        
    print(f"Procesando CAM1: {filename} -> {class_folder_name}")
    
    # 1. Leer CSV
    rows = []
    fieldnames = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        for row in reader:
            clean_row = {
                'frame_index': int(float(row['frame_index'])),
                'Xw': float(row['Xw']),
                'Yw': float(row['Yw']),
                'Zw': float(row['Zw']),
                'Var_X': row['Var_X'], 
                'Var_Y': row['Var_Y'],
                'Var_Z': row['Var_Z']
            }
            rows.append(clean_row)
            
    if not rows: return None, None, None

    # 2. Aplicar filtro
    rows.sort(key=lambda x: x['frame_index'])
    smoothed_rows = filter_trajectory_hold(rows)
    
    # 3. Guardar CSV Suavizado en subcarpeta
    class_out_dir = os.path.join(OUTPUT_DIR, class_folder_name)
    ensure_dir(class_out_dir)
    
    out_csv_path = os.path.join(class_out_dir, filename)
    with open(out_csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in smoothed_rows:
            row_to_write = {
                'frame_index': r['frame_index'],
                'Xw': f"{r['Xw']:.3f}",
                'Yw': f"{r['Yw']:.3f}",
                'Zw': f"{r['Zw']:.3f}",
                'Var_X': r['Var_X'],
                'Var_Y': r['Var_Y'],
                'Var_Z': r['Var_Z']
            }
            writer.writerow(row_to_write)

    # 4. Generar Plot 3D Individual
    raw_pts = np.array([[r['Xw'], r['Yw'], r['Zw']] for r in rows])
    smooth_pts = np.array([[r['Xw'], r['Yw'], r['Zw']] for r in smoothed_rows])
    
    raw_rot = rotate_points_around_x(raw_pts, VISUAL_ROTATION_X)
    smooth_rot = rotate_points_around_x(smooth_pts, VISUAL_ROTATION_X)
    
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Pintar Mesa
    plot_table_reference(ax)
    
    # Pintar trayectorias
    ax.plot(raw_rot[:,0], raw_rot[:,1], raw_rot[:,2], c='red', alpha=0.3, linewidth=1, label='Original')
    ax.plot(smooth_rot[:,0], smooth_rot[:,1], smooth_rot[:,2], c='blue', linewidth=2, label='Smoothed')
    
    tid_full = filename.replace("_correction_WCS_cam1.csv", "")
    ax.set_title(f"CAM1 - {tid_full}")
    ax.legend()
    ax.view_init(30, -45)
    
    out_png_path = os.path.join(class_out_dir, filename.replace(".csv", ".png"))
    plt.savefig(out_png_path, bbox_inches='tight', dpi=100)
    plt.close(fig)
    
    # Devolver datos para el plot acumulado
    return class_folder_name, tid_full, smooth_pts

def generate_summary_plots(data_by_class):
    """Genera una imagen por clase con todos sus tracks."""
    print("\nGenerando gráficas resumen...")
    
    for class_id, tracks in data_by_class.items():
        if not tracks: continue
        
        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        plot_table_reference(ax)
        
        # Mapa de colores
        cmap = plt.get_cmap('tab10')
        
        for i, (tid, points) in enumerate(tracks):
            rot_pts = rotate_points_around_x(points, VISUAL_ROTATION_X)
            color = cmap(i % 10)
            ax.plot(rot_pts[:,0], rot_pts[:,1], rot_pts[:,2], 
                    linewidth=2, label=tid, color=color)
            # Marcar inicio y fin
            ax.scatter(rot_pts[0,0], rot_pts[0,1], rot_pts[0,2], color=color, marker='o', s=20)
            ax.scatter(rot_pts[-1,0], rot_pts[-1,1], rot_pts[-1,2], color=color, marker='x', s=20)

        ax.set_title(f"CAM1 - Resumen {class_id}")
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.view_init(30, -45)
        ax.legend()
        
        out_path = os.path.join(OUTPUT_DIR, f"ALL_TRACKS_{class_id}_CAM1.png")
        plt.savefig(out_path, bbox_inches='tight', dpi=100)
        plt.close(fig)
        print(f" -> Guardado resumen: {out_path}")

def main():
    ensure_dir(OUTPUT_DIR)
    pattern = os.path.join(INPUT_DIR, "*_correction_WCS_cam1.csv")
    files = glob.glob(pattern)
    
    if not files:
        print("No se encontraron archivos CSV en:", INPUT_DIR)
        return

    # Estructura para acumular datos: { "ID_05": [ (tid, pts_array), ... ] }
    summary_data = defaultdict(list)

    for f in files:
        cls_name, tid, pts = process_file(f)
        if cls_name:
            summary_data[cls_name].append((tid, pts))
            
    # Generar plots resumen
    generate_summary_plots(summary_data)
        
    print(f"\n[FIN] Procesado CAM1 completado. Estructura creada en: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()