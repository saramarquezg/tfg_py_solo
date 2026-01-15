import os
import glob
import csv
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from collections import defaultdict

# ================= CONFIGURACIÓN GENERAL =================
# Rutas de entrada (Ajusta si tus carpetas reales son distintas)
DIR_CAM1 = r"C:\TFGRepos\tfg_kalmanFilter\wcs_trajectories_cam1_TAB_p_20251130\WCS_trajectories_cam1"
DIR_CAM2 = r"C:\TFGRepos\tfg_kalmanFilter\wcs_trajectories_cam2_TAB_p_20251130\WCS_trajectories_cam2"

# Nombre de la carpeta de salida (se creará dentro de cada DIR_CAMx)
OUT_FOLDER_NAME = "smooth_20251217"

# Parámetros del Filtro de Mediana
# KERNEL_SIZE: Debe ser impar (ej. 3, 5, 7). 
# 5 es un buen balance: elimina picos de hasta 2 frames de duración.
MEDIAN_KERNEL_SIZE = 5 

# Rotación visual para las gráficas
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

def apply_median_filter_3d(rows, kernel_size=5):
    """
    Aplica un filtro de mediana móvil a las coordenadas X, Y, Z.
    Elimina picos de ruido (saltos bruscos) preservando los bordes del movimiento.
    """
    if not rows: return []
    
    # Extraer arrays numpy para operar rápido
    coords = np.array([[r['Xw'], r['Yw'], r['Zw']] for r in rows])
    n_points = len(coords)
    
    if n_points < kernel_size:
        return rows # No hay suficientes datos para filtrar
        
    # Preparar array suavizado
    smoothed_coords = np.zeros_like(coords)
    pad = kernel_size // 2
    
    # Padding de borde (repetir el primer/último valor) para no reducir el tamaño
    coords_padded = np.pad(coords, ((pad, pad), (0, 0)), mode='edge')
    
    # Aplicar ventana deslizante
    for i in range(n_points):
        window = coords_padded[i : i + kernel_size]
        # La mediana se calcula componente a componente (X, Y, Z por separado)
        smoothed_coords[i] = np.median(window, axis=0)
        
    # Reconstruir lista de diccionarios con los valores suavizados
    smoothed_rows = []
    for i, r in enumerate(rows):
        new_row = r.copy()
        new_row['Xw'] = smoothed_coords[i, 0]
        new_row['Yw'] = smoothed_coords[i, 1]
        new_row['Zw'] = smoothed_coords[i, 2]
        smoothed_rows.append(new_row)
        
    return smoothed_rows

def plot_table_reference(ax):
    """Dibuja la mesa de referencia en el plot 3D."""
    if TABLE_WCS_COORDS is not None:
        t_rot = rotate_points_around_x(TABLE_WCS_COORDS, VISUAL_ROTATION_X)
        verts = [t_rot]
        ax.add_collection3d(Poly3DCollection(verts, alpha=0.1, facecolor='cyan', edgecolor='gray'))
        loop = np.vstack([t_rot, t_rot[0]])
        ax.plot(loop[:,0], loop[:,1], loop[:,2], 'k--', linewidth=0.8, alpha=0.5)

def process_file(csv_path, output_root_dir, cam_name):
    filename = os.path.basename(csv_path)
    
    # Identificar clase (ID_XX)
    parts = filename.split('_')
    if len(parts) >= 2 and parts[0] == "ID":
        class_folder_name = f"{parts[0]}_{parts[1]}"
    else:
        class_folder_name = "UNK_CLASS"
        
    # 1. Leer CSV
    rows = []
    fieldnames = []
    try:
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
    except Exception as e:
        print(f"[ERROR] Leyendo {filename}: {e}")
        return None, None, None

    if not rows: return None, None, None

    # Ordenar por frame
    rows.sort(key=lambda x: x['frame_index'])

    # 2. APLICAR FILTRO DE MEDIANA
    smoothed_rows = apply_median_filter_3d(rows, kernel_size=MEDIAN_KERNEL_SIZE)
    
    # 3. Guardar CSV Suavizado en subcarpeta (smooth_20251217/ID_XX/)
    class_out_dir = os.path.join(output_root_dir, class_folder_name)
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

    # 4. Generar Plot 3D Individual (Raw vs Smooth)
    raw_pts = np.array([[r['Xw'], r['Yw'], r['Zw']] for r in rows])
    smooth_pts = np.array([[r['Xw'], r['Yw'], r['Zw']] for r in smoothed_rows])
    
    raw_rot = rotate_points_around_x(raw_pts, VISUAL_ROTATION_X)
    smooth_rot = rotate_points_around_x(smooth_pts, VISUAL_ROTATION_X)
    
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    plot_table_reference(ax)
    
    ax.plot(raw_rot[:,0], raw_rot[:,1], raw_rot[:,2], c='red', alpha=0.25, linewidth=1, label='Original')
    ax.plot(smooth_rot[:,0], smooth_rot[:,1], smooth_rot[:,2], c='blue', linewidth=2, label=f'Median Filter (k={MEDIAN_KERNEL_SIZE})')
    
    tid_full = filename.replace(f"_correction_WCS_{cam_name}.csv", "")
    ax.set_title(f"{cam_name.upper()} - {tid_full}")
    ax.legend()
    ax.view_init(30, -45)
    
    out_png_path = os.path.join(class_out_dir, filename.replace(".csv", ".png"))
    plt.savefig(out_png_path, bbox_inches='tight', dpi=100)
    plt.close(fig)
    
    return class_folder_name, tid_full, smooth_pts

def generate_summary_plots(data_by_class, output_root_dir, cam_name):
    """Genera una imagen por clase con todos sus tracks."""
    print(f"   Generando resúmenes para {cam_name}...")
    
    for class_id, tracks in data_by_class.items():
        if not tracks: continue
        
        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        plot_table_reference(ax)
        
        cmap = plt.get_cmap('tab10')
        
        for i, (tid, points) in enumerate(tracks):
            rot_pts = rotate_points_around_x(points, VISUAL_ROTATION_X)
            color = cmap(i % 10)
            ax.plot(rot_pts[:,0], rot_pts[:,1], rot_pts[:,2], 
                    linewidth=2, label=tid, color=color)
            # Marcar inicio y fin
            ax.scatter(rot_pts[0,0], rot_pts[0,1], rot_pts[0,2], color=color, marker='o', s=20)
            ax.scatter(rot_pts[-1,0], rot_pts[-1,1], rot_pts[-1,2], color=color, marker='x', s=20)

        ax.set_title(f"{cam_name.upper()} - Resumen {class_id} (Suavizado)")
        ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
        ax.view_init(30, -45)
        ax.legend()
        
        out_path = os.path.join(output_root_dir, f"ALL_TRACKS_{class_id}_{cam_name.upper()}.png")
        plt.savefig(out_path, bbox_inches='tight', dpi=100)
        plt.close(fig)

def process_camera_folder(input_dir, cam_name):
    print(f"\n=== PROCESANDO {cam_name.upper()} ===")
    print(f"Entrada: {input_dir}")
    
    output_dir = os.path.join(input_dir, OUT_FOLDER_NAME)
    ensure_dir(output_dir)
    print(f"Salida:  {output_dir}")
    
    # Buscar CSVs de corrección
    pattern = os.path.join(input_dir, f"*_correction_WCS_{cam_name}.csv")
    files = glob.glob(pattern)
    
    if not files:
        print(f"[WARN] No se encontraron archivos CSV para {cam_name}")
        return

    summary_data = defaultdict(list)
    
    for i, f in enumerate(files):
        print(f"[{i+1}/{len(files)}] {os.path.basename(f)}", end="\r")
        cls_name, tid, pts = process_file(f, output_dir, cam_name)
        if cls_name:
            summary_data[cls_name].append((tid, pts))
            
    print(f"\n   Archivos procesados. Generando resúmenes...")
    generate_summary_plots(summary_data, output_dir, cam_name)
    print(f"   {cam_name} completado.")

def main():
    # Procesar CAM1
    process_camera_folder(DIR_CAM1, "cam1")
    
    # Procesar CAM2
    process_camera_folder(DIR_CAM2, "cam2")
    
    print("\n[FIN] Procesamiento dual completado.")

if __name__ == "__main__":
    main()