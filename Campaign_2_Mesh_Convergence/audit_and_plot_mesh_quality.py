#!/usr/bin/env python3
# ==============================================================================
# 0_Model_Preprocessing: Transverse Mesh Quality Audit & Visualization Suite
# Evaluates In-Plane Aspect Ratios, Corner Angles, Element Morphology,
# and Generates Publication-Quality Heatmaps and Statistical Benchmarks.
# ==============================================================================

import os
import glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import matplotlib.colors as mcolors

# Set aesthetic styling
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 0.8

def compute_2d_element_metrics(coords):
    """
    Computes in-plane aspect ratio, corner angles, and area for a 2D polygon.
    coords: (N, 2) array of vertex coordinates ordered around perimeter.
    """
    n = len(coords)
    edges = [coords[(i + 1) % n] - coords[i] for i in range(n)]
    lengths = [np.linalg.norm(e) for e in edges]
    min_len = min(lengths)
    max_len = max(lengths)
    ar = max_len / (min_len + 1e-12)

    # Shoelace formula for signed area
    area2 = sum(coords[i, 0] * coords[(i + 1) % n, 1] - coords[(i + 1) % n, 0] * coords[i, 1] for i in range(n))
    if area2 < 0:
        coords = coords[::-1]  # Ensure CCW orientation

    angles = []
    for i in range(n):
        p_prev = coords[(i - 1) % n]
        p_curr = coords[i]
        p_next = coords[(i + 1) % n]
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        norm_prod = np.linalg.norm(v1) * np.linalg.norm(v2)
        if norm_prod > 1e-12:
            cos_ang = np.clip(np.dot(v1, v2) / norm_prod, -1.0, 1.0)
            ang = np.degrees(np.arccos(cos_ang))
        else:
            ang = 90.0
        angles.append(ang)

    ideal_ang = 90.0 if n == 4 else 60.0
    max_dev = max(abs(a - ideal_ang) for a in angles)
    return {
        'ar': ar,
        'min_angle': min(angles),
        'max_angle': max(angles),
        'max_dev': max_dev,
        'area': abs(area2) * 0.5,
        'centroid': np.mean(coords, axis=0),
        'coords': coords,
        'n_nodes': n
    }

def parse_inp_file(filepath):
    """
    Parses an Abaqus .inp file and extracts:
    - 2D transverse elements on slice X = 0
    - Node coordinates (converted to micrometers)
    - Fiber vs Matrix material classification
    - Element geometry and quality metrics
    """
    is_circular = os.path.basename(filepath).startswith(('Circular', 'Circ'))
    scale = 1000.0 if is_circular else 1.0  # mm -> um for circular

    nodes_x0 = set()
    node_coords = {}
    
    # 1. Parse Nodes
    with open(filepath, 'r') as fp:
        in_node = False
        for line in fp:
            line_s = line.strip()
            if line_s.startswith('*Node'):
                in_node = True
                continue
            elif line_s.startswith('*'):
                if in_node:
                    break
            if in_node:
                p = line_s.split(',')
                if len(p) >= 4:
                    try:
                        nid = int(p[0])
                        x = float(p[1])
                        if abs(x) < 1e-4:  # Slice X = 0
                            nodes_x0.add(nid)
                            node_coords[nid] = (float(p[2]) * scale, float(p[3]) * scale)
                    except ValueError:
                        pass

    # 2. Parse Elsets and Solid Sections to map Element ID -> Material
    elset_elems = {}
    elset_material = {}
    current_elset = None
    is_generate = False
    
    with open(filepath, 'r') as fp:
        in_elset = False
        for line in fp:
            line_s = line.strip()
            if line_s.startswith('*Elset,'):
                in_elset = True
                parts = [p.strip() for p in line_s.split(',')]
                elset_name = None
                is_generate = 'generate' in line_s.lower()
                for p in parts:
                    if p.lower().startswith('elset='):
                        elset_name = p.split('=')[1].strip()
                current_elset = elset_name
                if current_elset not in elset_elems:
                    elset_elems[current_elset] = []
                continue
            elif line_s.startswith('*Solid Section,'):
                in_elset = False
                parts = [p.strip() for p in line_s.split(',')]
                elset_name = None
                mat_name = None
                for p in parts:
                    if p.lower().startswith('elset='):
                        elset_name = p.split('=')[1].strip()
                    elif p.lower().startswith('material='):
                        mat_name = p.split('=')[1].strip()
                if elset_name and mat_name:
                    elset_material[elset_name] = mat_name
                continue
            elif line_s.startswith('*'):
                in_elset = False
                continue

            if in_elset and current_elset:
                p = [int(x) for x in line_s.split(',') if x.strip()]
                if is_generate and len(p) == 3:
                    elset_elems[current_elset].extend(range(p[0], p[1] + 1, p[2]))
                else:
                    elset_elems[current_elset].extend(p)

    elem_material = {}
    for elset_name, mat in elset_material.items():
        if elset_name in elset_elems:
            for eid in elset_elems[elset_name]:
                elem_material[eid] = 'Fiber' if 'fiber' in mat.lower() else 'Matrix'

    # Special fallback for non-circular models where MATRIX_ELEMENTS is explicit
    if 'MATRIX_ELEMENTS' in elset_elems:
        for eid in elset_elems['MATRIX_ELEMENTS']:
            elem_material[eid] = 'Matrix'

    # 3. Parse Elements & filter those on slice X = 0
    slice0_elements = []
    with open(filepath, 'r') as fp:
        in_elem = False
        elem_type = 'C3D8R'
        for line in fp:
            line_s = line.strip()
            if line_s.startswith('*Element,'):
                in_elem = True
                elem_type = 'C3D6' if 'C3D6' in line_s else 'C3D8R'
                continue
            elif line_s.startswith('*'):
                if in_elem and not line_s.startswith('**'):
                    in_elem = False
            if in_elem:
                p = line_s.split(',')
                try:
                    eid = int(p[0])
                    nids = [int(x) for x in p[1:] if x.strip()]
                    face = None
                    if elem_type == 'C3D8R':
                        f1, f2 = nids[:4], nids[4:]
                        if all(n in nodes_x0 for n in f1):
                            face = f1
                        elif all(n in nodes_x0 for n in f2):
                            face = f2
                    elif elem_type == 'C3D6':
                        f1, f2 = nids[:3], nids[3:]
                        if all(n in nodes_x0 for n in f1):
                            face = f1
                        elif all(n in nodes_x0 for n in f2):
                            face = f2

                    if face:
                        pts = np.array([node_coords[n] for n in face])
                        metrics = compute_2d_element_metrics(pts)
                        mat = elem_material.get(eid, 'Fiber')
                        metrics['eid'] = eid
                        metrics['elem_type'] = elem_type
                        metrics['material'] = mat
                        slice0_elements.append(metrics)
                except ValueError:
                    pass

    return {
        'filepath': filepath,
        'model_name': os.path.basename(filepath).replace('.inp', ''),
        'elements': slice0_elements,
        'node_coords': node_coords
    }

def run_mesh_quality_audit():
    print("=" * 80)
    print(" AUDITING TRANSVERSE MESH QUALITY ACROSS ALL 12 MODELS (Phi=10.0, Beta=12.0)")
    print("=" * 80)

    # 8 distinct representative configurations
    rep_configs = [
        ('Circ_Squa_P10_0_B12_0.inp', 'Circular Square', 'Circular', 'Square'),
        ('Circ_Hexa_Y_P10_0_B12_0.inp', 'Circular Hexagonal (Y)', 'Circular', 'Hexagonal Y'),
        ('Circ_Hexa_Z_P10_0_B12_0.inp', 'Circular Hexagonal (Z)', 'Circular', 'Hexagonal Z'),
        ('Circ_Diam_P10_0_B12_0.inp', 'Circular Diamond', 'Circular', 'Diamond'),
        ('Tria_Tria_Y_P10_0_B12_0.inp', 'Triangular - Triangular', 'Triangular', 'Triangular'),
        ('Tria_Hexa_Y_P10_0_B12_0.inp', 'Triangular - Hexagonal', 'Triangular', 'Hexagonal'),
        ('Tril_Hexa_Y_P10_0_B12_0.inp', 'Trilobal - Hexagonal', 'Trilobal', 'Hexagonal'),
        ('Tril_Tria_Y_P10_0_B12_0.inp', 'Trilobal - Triangular', 'Trilobal', 'Triangular'),
    ]

    # Full list of 12 models for complete CSV reporting
    all_models = [
        'Circ_Squa_P10_0_B12_0.inp',
        'Circ_Hexa_Y_P10_0_B12_0.inp',
        'Circ_Hexa_Z_P10_0_B12_0.inp',
        'Circ_Diam_P10_0_B12_0.inp',
        'Tria_Tria_Y_P10_0_B12_0.inp',
        'Tria_Tria_Z_P10_0_B12_0.inp',
        'Tria_Hexa_Y_P10_0_B12_0.inp',
        'Tria_Hexa_Z_P10_0_B12_0.inp',
        'Tril_Hexa_Y_P10_0_B12_0.inp',
        'Tril_Hexa_Z_P10_0_B12_0.inp',
        'Tril_Tria_Y_P10_0_B12_0.inp',
        'Tril_Tria_Z_P10_0_B12_0.inp'
    ]

    # Parse representative models
    parsed_rep = []
    for fname, title, shape, packing in rep_configs:
        print(f"Parsing {fname}...")
        res = parse_inp_file(fname)
        res['title'] = title
        res['shape'] = shape
        res['packing'] = packing
        parsed_rep.append(res)

    # Parse all models for CSV
    all_model_stats = []
    for fname in all_models:
        print(f"Extracting stats for {fname}...")
        res = parse_inp_file(fname)
        elems = res['elements']
        ars = [e['ar'] for e in elems]
        min_angs = [e['min_angle'] for e in elems]
        max_angs = [e['max_angle'] for e in elems]
        devs = [e['max_dev'] for e in elems]
        quads = sum(1 for e in elems if e['n_nodes'] == 4)
        trias = sum(1 for e in elems if e['n_nodes'] == 3)
        fiber_elems = sum(1 for e in elems if e['material'] == 'Fiber')
        matrix_elems = sum(1 for e in elems if e['material'] == 'Matrix')
        total_area = sum(e['area'] for e in elems)

        stats = {
            'model_name': res['model_name'],
            'total_2d_elems': len(elems),
            'quad_count': quads,
            'tria_count': trias,
            'quad_pct': (quads / len(elems)) * 100.0 if elems else 0.0,
            'fiber_elems': fiber_elems,
            'matrix_elems': matrix_elems,
            'mean_ar': np.mean(ars),
            'median_ar': np.median(ars),
            'p95_ar': np.percentile(ars, 95),
            'max_ar': np.max(ars),
            'ar_gt_3_pct': np.mean([1 if x > 3.0 else 0 for x in ars]) * 100.0,
            'ar_gt_5_pct': np.mean([1 if x > 5.0 else 0 for x in ars]) * 100.0,
            'min_angle': np.min(min_angs),
            'mean_min_angle': np.mean(min_angs),
            'max_angle': np.max(max_angs),
            'mean_max_angle': np.mean(max_angs),
            'mean_dev': np.mean(devs),
            'max_dev': np.max(devs),
            'total_area_um2': total_area
        }
        all_model_stats.append(stats)

    # Save CSV
    csv_path = 'mesh_quality_summary.csv'
    import csv
    with open(csv_path, 'w', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=all_model_stats[0].keys())
        writer.writeheader()
        writer.writerows(all_model_stats)
    print(f"\n[OK] Mesh statistics saved to {csv_path}")

    # =========================================================================
    # PLOT 1: UNIT CELL CROSS-SECTIONS (Fiber vs Matrix Discretization)
    # =========================================================================
    print("Generating Figure 1: Unit Cell Cross-Sections & Phase Mesh...")
    fig1, axes1 = plt.subplots(2, 4, figsize=(22, 11), dpi=300)
    fig1.patch.set_facecolor('#FFFFFF')

    # Color palette
    c_fiber = '#1F4E79'   # Deep Navy Blue
    c_matrix = '#E8D4B4'  # Warm Buff / Amber

    for idx, (ax, data) in enumerate(zip(axes1.flatten(), parsed_rep)):
        ax.set_facecolor('#FAFAFA')
        elems = data['elements']

        polys_fiber = [e['coords'] for e in elems if e['material'] == 'Fiber']
        polys_matrix = [e['coords'] for e in elems if e['material'] == 'Matrix']

        # Add Matrix elements
        if polys_matrix:
            pc_m = PolyCollection(polys_matrix, facecolors=c_matrix, edgecolors='#444444', linewidths=0.25, alpha=0.95)
            ax.add_collection(pc_m)
        # Add Fiber elements
        if polys_fiber:
            pc_f = PolyCollection(polys_fiber, facecolors=c_fiber, edgecolors='#222222', linewidths=0.25, alpha=0.95)
            ax.add_collection(pc_f)

        ax.autoscale()
        ax.set_aspect('equal')
        
        # Grid and labels
        ax.grid(True, linestyle=':', alpha=0.4, color='#888888')
        ax.set_title(f"{data['title']}\n({len(elems):,} elements | {data['elements'][0]['n_nodes']}N quads)", 
                     fontsize=12, fontweight='bold', pad=8, color='#1A2530')
        ax.set_xlabel(r'Y [$\mu$m]', fontsize=10, labelpad=4)
        ax.set_ylabel(r'Z [$\mu$m]', fontsize=10, labelpad=4)
        ax.tick_params(labelsize=9)

    # Custom legend for Figure 1
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=c_fiber, edgecolor='#222222', label='Fiber Phase (Carbon Fiber)'),
        Patch(facecolor=c_matrix, edgecolor='#444444', label='Matrix Phase (Epoxy)')
    ]
    fig1.subplots_adjust(top=0.87, bottom=0.08, hspace=0.30, wspace=0.20)
    fig1.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, 0.93), 
                ncol=2, frameon=True, fontsize=12, facecolor='#F0F4F8', edgecolor='#CCCCCC')

    plt.suptitle(r"Transverse Cross-Section Meshes & Phase Distribution" + "\n" + r"Unified Rev4 Discretization (0.32 $\mu$m matrix seeding) at ($\Phi=10.0^\circ, \beta=12.0^\circ$)", 
                 fontsize=16, fontweight='bold', y=0.98, color='#112233')
    fig1.savefig('Figure1_Cross_Section_Meshes.png', bbox_inches='tight')
    plt.close(fig1)
    print("  -> Saved Figure1_Cross_Section_Meshes.png")

    # =========================================================================
    # PLOT 2: IN-PLANE ASPECT RATIO HEATMAPS (AR = max_edge / min_edge)
    # =========================================================================
    print("Generating Figure 2: In-Plane Aspect Ratio Heatmaps...")
    fig2, axes2 = plt.subplots(2, 4, figsize=(22, 11), dpi=300)
    fig2.patch.set_facecolor('#FFFFFF')

    cmap_ar = plt.cm.plasma
    norm_ar = mcolors.Normalize(vmin=1.0, vmax=4.0)

    for idx, (ax, data) in enumerate(zip(axes2.flatten(), parsed_rep)):
        ax.set_facecolor('#F5F5F5')
        elems = data['elements']
        polys = [e['coords'] for e in elems]
        ars = np.array([e['ar'] for e in elems])

        pc = PolyCollection(polys, array=ars, cmap=cmap_ar, norm=norm_ar, edgecolors='#333333', linewidths=0.2)
        ax.add_collection(pc)
        ax.autoscale()
        ax.set_aspect('equal')
        ax.grid(True, linestyle=':', alpha=0.4)

        mean_ar = np.mean(ars)
        max_ar = np.max(ars)
        p95_ar = np.percentile(ars, 95)
        ax.set_title(f"{data['title']}\nMean: {mean_ar:.2f} | 95%: {p95_ar:.2f} | Max: {max_ar:.2f}", 
                     fontsize=11, fontweight='bold', pad=8, color='#1A2530')
        ax.set_xlabel(r'Y [$\mu$m]', fontsize=10, labelpad=4)
        ax.set_ylabel(r'Z [$\mu$m]', fontsize=10, labelpad=4)
        ax.tick_params(labelsize=9)

    fig2.subplots_adjust(bottom=0.10, top=0.86, hspace=0.32, wspace=0.20)
    cbar_ax2 = fig2.add_axes([0.15, 0.035, 0.70, 0.022])
    cbar2 = fig2.colorbar(matplotlib.cm.ScalarMappable(norm=norm_ar, cmap=cmap_ar), 
                          cax=cbar_ax2, orientation='horizontal')
    cbar2.set_label(r'In-Plane Aspect Ratio ($AR_{\mathrm{trans}} = l_{\max} / l_{\min}$)  [Ideal = 1.0, High Quality $\leq$ 3.0, Elongated $\geq$ 4.0]', 
                    fontsize=12, fontweight='bold', labelpad=6)
    cbar2.ax.tick_params(labelsize=10)

    plt.suptitle(r"Transverse In-Plane Aspect Ratio Heatmaps ($AR_{\mathrm{trans}}$)" + "\n" + r"Visualizing Element Stretching & Distortion across Model Families at ($\Phi=10.0^\circ, \beta=12.0^\circ$)", 
                 fontsize=16, fontweight='bold', y=0.97, color='#112233')
    fig2.savefig('Figure2_Aspect_Ratio_Heatmaps.png', bbox_inches='tight')
    plt.close(fig2)
    print("  -> Saved Figure2_Aspect_Ratio_Heatmaps.png")

    # =========================================================================
    # PLOT 3: MINIMUM CORNER ANGLE HEATMAPS (Skew & Distortion)
    # =========================================================================
    print("Generating Figure 3: Corner Angle Heatmaps...")
    fig3, axes3 = plt.subplots(2, 4, figsize=(22, 11), dpi=300)
    fig3.patch.set_facecolor('#FFFFFF')

    # Color norm: 30° to 90° (Red/Orange = Acute skew, Blue/Green = Ideal orthogonal 90°)
    cmap_ang = plt.cm.viridis
    norm_ang = mcolors.Normalize(vmin=30.0, vmax=90.0)

    for idx, (ax, data) in enumerate(zip(axes3.flatten(), parsed_rep)):
        ax.set_facecolor('#F5F5F5')
        elems = data['elements']
        polys = [e['coords'] for e in elems]
        min_angs = np.array([e['min_angle'] for e in elems])

        pc = PolyCollection(polys, array=min_angs, cmap=cmap_ang, norm=norm_ang, edgecolors='#333333', linewidths=0.2)
        ax.add_collection(pc)
        ax.autoscale()
        ax.set_aspect('equal')
        ax.grid(True, linestyle=':', alpha=0.4)

        mean_min_ang = np.mean(min_angs)
        worst_min_ang = np.min(min_angs)
        ax.set_title(f"{data['title']}\n" + r"Mean Min: " + f"{mean_min_ang:.1f}" + r"$^\circ$ | Worst Min: " + f"{worst_min_ang:.1f}" + r"$^\circ$", 
                     fontsize=11, fontweight='bold', pad=8, color='#1A2530')
        ax.set_xlabel(r'Y [$\mu$m]', fontsize=10, labelpad=4)
        ax.set_ylabel(r'Z [$\mu$m]', fontsize=10, labelpad=4)
        ax.tick_params(labelsize=9)

    fig3.subplots_adjust(bottom=0.10, top=0.86, hspace=0.32, wspace=0.20)
    cbar_ax3 = fig3.add_axes([0.15, 0.035, 0.70, 0.022])
    cbar3 = fig3.colorbar(matplotlib.cm.ScalarMappable(norm=norm_ang, cmap=cmap_ang), 
                          cax=cbar_ax3, orientation='horizontal')
    cbar3.set_label(r'Minimum Corner Angle $\theta_{\min}$ [Degrees]  [Ideal Quad = 90$^\circ$, Safe FEA Window $\geq 30^\circ$, Critical Skew $< 20^\circ$]', 
                    fontsize=12, fontweight='bold', labelpad=6)
    cbar3.ax.tick_params(labelsize=10)

    plt.suptitle(r"Transverse Corner Angle Distribution ($\min \theta_i$)" + "\n" + r"Element Skew & Interior Angle Verification across Model Families at ($\Phi=10.0^\circ, \beta=12.0^\circ$)", 
                 fontsize=16, fontweight='bold', y=0.97, color='#112233')
    fig3.savefig('Figure3_Corner_Angle_Heatmaps.png', bbox_inches='tight')
    plt.close(fig3)
    print("  -> Saved Figure3_Corner_Angle_Heatmaps.png")

    # =========================================================================
    # PLOT 4: STATISTICAL DASHBOARD (Comprehensive Quality Benchmark)
    # =========================================================================
    print("Generating Figure 4: Mesh Quality Benchmark Dashboard...")
    fig4, ((ax4a, ax4b), (ax4c, ax4d)) = plt.subplots(2, 2, figsize=(18, 12), dpi=300)
    fig4.patch.set_facecolor('#FFFFFF')

    labels = [d['title'] for d in parsed_rep]
    y_pos = np.arange(len(labels))

    rep_stats = [s for s in all_model_stats if any(d['model_name'] == s['model_name'] for d in parsed_rep)]

    # 4A: Aspect Ratio Metrics
    mean_ars = [s['mean_ar'] for s in rep_stats]
    p95_ars = [s['p95_ar'] for s in rep_stats]
    max_ars = [s['max_ar'] for s in rep_stats]

    w = 0.25
    ax4a.barh(y_pos - w, mean_ars, height=w, label='Mean AR', color='#2E86AB', edgecolor='#1A4A60')
    ax4a.barh(y_pos, p95_ars, height=w, label='95th Percentile AR', color='#F6AE2D', edgecolor='#A56E10')
    ax4a.barh(y_pos + w, max_ars, height=w, label='Maximum AR', color='#F26419', edgecolor='#99380B')
    ax4a.set_yticks(y_pos)
    ax4a.set_yticklabels(labels, fontsize=10, fontweight='bold')
    ax4a.set_xlabel(r'Aspect Ratio ($AR_{\mathrm{trans}}$)', fontsize=11, fontweight='bold')
    ax4a.set_title('A) Transverse Aspect Ratio Distribution (Mean, 95%, Max)', fontsize=13, fontweight='bold', color='#1A2530')
    ax4a.grid(True, linestyle=':', alpha=0.5, axis='x')
    ax4a.legend(loc='lower right', frameon=True, fontsize=10)
    ax4a.axvline(3.0, color='green', linestyle='--', linewidth=1.2, alpha=0.7, label=r'Target AR $\leq$ 3.0')
    ax4a.axvline(5.0, color='red', linestyle='--', linewidth=1.2, alpha=0.7, label=r'Limit AR $\leq$ 5.0')
    ax4a.invert_yaxis()

    # 4B: Corner Angles
    min_angs_all = [s['min_angle'] for s in rep_stats]
    mean_min_angs = [s['mean_min_angle'] for s in rep_stats]

    ax4b.barh(y_pos - w/2, mean_min_angs, height=w, label='Mean Minimum Angle', color='#3BB273', edgecolor='#236A44')
    ax4b.barh(y_pos + w/2, min_angs_all, height=w, label='Worst Minimum Angle', color='#E15554', edgecolor='#8E2F2E')
    ax4b.set_yticks(y_pos)
    ax4b.set_yticklabels(labels, fontsize=10, fontweight='bold')
    ax4b.set_xlabel('Corner Angle [Degrees]', fontsize=11, fontweight='bold')
    ax4b.set_title('B) Corner Angle Verification (Mean Min vs Worst Min)', fontsize=13, fontweight='bold', color='#1A2530')
    ax4b.grid(True, linestyle=':', alpha=0.5, axis='x')
    ax4b.legend(loc='lower right', frameon=True, fontsize=10)
    ax4b.axvline(90.0, color='#2E86AB', linestyle=':', linewidth=1.5, label='Ideal 90°')
    ax4b.axvline(30.0, color='red', linestyle='--', linewidth=1.2, alpha=0.7, label=r'Safe FEA Window $\geq 30^\circ$')
    ax4b.invert_yaxis()

    # 4C: Quad vs Triangle Element Proportion
    quad_pcts = [s['quad_pct'] for s in rep_stats]
    tria_pcts = [100.0 - q for q in quad_pcts]

    ax4c.bar(y_pos, quad_pcts, label='Structured Quads (C3D8R)', color='#477998', edgecolor='#233D4D')
    ax4c.bar(y_pos, tria_pcts, bottom=quad_pcts, label='Transition Triangles (C3D6)', color='#F64740', edgecolor='#8B1E19')
    ax4c.set_xticks(y_pos)
    ax4c.set_xticklabels(labels, rotation=35, ha='right', fontsize=9, fontweight='bold')
    ax4c.set_ylabel('Element Formulation Proportion [%]', fontsize=11, fontweight='bold')
    ax4c.set_title('C) Transverse Discretization Formulation (Quad Dominance)', fontsize=13, fontweight='bold', color='#1A2530')
    ax4c.set_ylim(85, 101)  # Focus on the 85-100% range
    ax4c.grid(True, linestyle=':', alpha=0.5, axis='y')
    ax4c.legend(loc='lower left', frameon=True, fontsize=10)
    for i, q in enumerate(quad_pcts):
        ax4c.text(i, q - 3.0, f"{q:.1f}%", ha='center', va='center', color='white', fontweight='bold', fontsize=9)

    # 4D: Total Mesh Density (2D cross-section elements & Phase ratio)
    fiber_counts = [s['fiber_elems'] for s in rep_stats]
    matrix_counts = [s['matrix_elems'] for s in rep_stats]

    ax4d.bar(y_pos, fiber_counts, label='Fiber Phase Elements', color='#1F4E79', edgecolor='#0F2840')
    ax4d.bar(y_pos, matrix_counts, bottom=fiber_counts, label='Matrix Phase Elements', color='#E8D4B4', edgecolor='#A58F6C')
    ax4d.set_xticks(y_pos)
    ax4d.set_xticklabels(labels, rotation=35, ha='right', fontsize=9, fontweight='bold')
    ax4d.set_ylabel('Number of Transverse Elements', fontsize=11, fontweight='bold')
    ax4d.set_title('D) Transverse Mesh Density & Phase Breakdown', fontsize=13, fontweight='bold', color='#1A2530')
    ax4d.grid(True, linestyle=':', alpha=0.5, axis='y')
    ax4d.legend(loc='upper left', frameon=True, fontsize=10)
    for i, s in enumerate(rep_stats):
        tot = s['total_2d_elems']
        ax4d.text(i, tot + 50, f"{tot:,}", ha='center', va='bottom', color='#1A2530', fontweight='bold', fontsize=9)

    plt.suptitle(r"Comprehensive Mesh Quality & Discretization Benchmark" + "\n" + r"Evaluating All 7 Model Families under Unified Rev4 Seeding at ($\Phi=10.0^\circ, \beta=12.0^\circ$)", 
                 fontsize=16, fontweight='bold', y=0.99, color='#112233')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig4.savefig('Figure4_Mesh_Quality_Benchmark.png', bbox_inches='tight')
    plt.close(fig4)
    print("  -> Saved Figure4_Mesh_Quality_Benchmark.png")

    print("\n" + "=" * 80)
    print(" AUDIT COMPLETE: ALL FIGURES AND CSV SUMMARY GENERATED SUCCESSFULLY!")
    print("=" * 80)

if __name__ == '__main__':
    run_mesh_quality_audit()
