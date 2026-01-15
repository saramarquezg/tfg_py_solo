import os
import glob
import csv
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from collections import defaultdict

# ================= CONFIGURACIÓN CAM 2 =================
INPUT_DIR = r"C:\TFGRepos\tfg_kalmanFilter\wcs_trajectories_cam2_TAB_p_20251130\WCS_trajectories_cam2"
OUTPUT_DIR = os.path.join(INPUT_DIR, "smooth")

JUMP_THRESHOLD_MM = 150.0 
VISUAL_ROTATION_X = -90

# Coordenadas WCS de la mesa (Mismas que Cam1, es el sistema común)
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
    if not data: return []
    smoothed = []
    smoothed.append(data[0]) 
    for i in range(1, len(data)):
        curr = np.array([data[i]['Xw'], data[i]['Yw'], data[i]['Zw']])
        prev = np.array([smoothed[-1]['Xw'], smoothed[-1]['Yw'], smoothed[-1]['Zw']])
        dist = np.linalg.norm(curr - prev)
        if dist > JUMP_THRESHOLD_MM:
            fixed_point = smoothed[-1].copy()
            fixed_point['frame_index'] = data[i]['frame_index']
            smoothed.append(fixed_point)
        else:
            smoothed.append(data[i])
    return smoothed

def plot_table_reference(ax):
    if TABLE_WCS_COORDS is not None:
        t_rot = rotate_points_around_x(TABLE_WCS_COORDS, VISUAL_ROTATION_X)
        verts = [t_rot]
        ax.add_collection3d(Poly3DCollection(verts, alpha=0.1, facecolor='orange', edgecolor='gray'))
        loop = np.vstack([t_rot, t_rot[0]])
        ax.plot(loop[:,0], loop[:,1], loop[:,2], 'k--', linewidth=0.8, alpha=0.5)

def process_file(csv_path):
    filename = os.path.basename(csv_path)
    
    parts = filename.split('_')
    if len(parts) >= 2 and parts[0] == "ID":
        class_folder_name = f"{parts[0]}_{parts[1]}"
    else:
        class_folder_name = "UNK_CLASS"
        
    print(f"Procesando CAM2: {filename} -> {class_folder_name}")
    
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

    rows.sort(key=lambda x: x['frame_index'])
    smoothed_rows = filter_trajectory_hold(rows)
    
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

    raw_pts = np.array([[r['Xw'], r['Yw'], r['Zw']] for r in rows])
    smooth_pts = np.array([[r['Xw'], r['Yw'], r['Zw']] for r in smoothed_rows])
    
    raw_rot = rotate_points_around_x(raw_pts, VISUAL_ROTATION_X)
    smooth_rot = rotate_points_around_x(smooth_pts, VISUAL_ROTATION_X)
    
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    plot_table_reference(ax)
    
    ax.plot(raw_rot[:,0], raw_rot[:,1], raw_rot[:,2], c='red', alpha=0.3, linewidth=1, label='Original')
    ax.plot(smooth_rot[:,0], smooth_rot[:,1], smooth_rot[:,2], c='green', linewidth=2, label='Smoothed')
    
    tid_full = filename.replace("_correction_WCS_cam2.csv", "")
    ax.set_title(f"CAM2 - {tid_full}")
    ax.legend()
    ax.view_init(30, -45)
    
    out_png_path = os.path.join(class_out_dir, filename.replace(".csv", ".png"))
    plt.savefig(out_png_path, bbox_inches='tight', dpi=100)
    plt.close(fig)
    
    return class_folder_name, tid_full, smooth_pts

def generate_summary_plots(data_by_class):
    print("\nGenerando gráficas resumen CAM2...")
    for class_id, tracks in data_by_class.items():
        if not tracks: continue
        
        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')
        plot_table_reference(ax)
        
        cmap = plt.get_cmap('tab10')
        for i, (tid, points) in enumerate(tracks):
            rot_pts = rotate_points_around_x(points, VISUAL_ROTATION_X)
            color = cmap(i % 10)
            ax.plot(rot_pts[:,0], rot_pts[:,1], rot_pts[:,2], linewidth=2, label=tid, color=color)
            ax.scatter(rot_pts[0,0], rot_pts[0,1], rot_pts[0,2], color=color, marker='o', s=20)
            ax.scatter(rot_pts[-1,0], rot_pts[-1,1], rot_pts[-1,2], color=color, marker='x', s=20)

        ax.set_title(f"CAM2 - Resumen {class_id}")
        ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
        ax.view_init(30, -45)
        ax.legend()
        
        out_path = os.path.join(OUTPUT_DIR, f"ALL_TRACKS_{class_id}_CAM2.png")
        plt.savefig(out_path, bbox_inches='tight', dpi=100)
        plt.close(fig)
        print(f" -> Guardado: {out_path}")

def main():
    ensure_dir(OUTPUT_DIR)
    pattern = os.path.join(INPUT_DIR, "*_correction_WCS_cam2.csv")
    files = glob.glob(pattern)
    
    if not files:
        print("No se encontraron archivos CSV en:", INPUT_DIR)
        return

    summary_data = defaultdict(list)
    for f in files:
        cls_name, tid, pts = process_file(f)
        if cls_name:
            summary_data[cls_name].append((tid, pts))
            
    generate_summary_plots(summary_data)
    print(f"\n[FIN] Procesado CAM2 completado. Estructura creada en: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()