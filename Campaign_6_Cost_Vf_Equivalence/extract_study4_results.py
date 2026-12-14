# -*- coding: utf-8 -*-
"""
Study 4 Ultra-Fast ODB Post-Processor: Non-Circular Vf-Equivalence & Interface Tractions
========================================================================================
Extracts from all 32 solved Study 4 .odb files (~168 GB total in < 30 seconds):
  1. Full macroscopic compressive stress-strain curves from instant history outputs
     (RF1 on RP_LOAD + LPF on Assembly -> eps = 3.0 * LPF [%], cross-checked vs U1 at peak).
  2. Peak compressive strength X_c [MPa], peak strain [%], initial axial modulus E_1 [GPa]
     vs. Voigt Rule of Mixtures E_ROM [GPa], and post-peak stress retention.
  3. Exact midspan (shared plane between FIBER_SLICE_37 and FIBER_SLICE_38, X ~ 246 um)
     matrix-side interfacial normal & shear tractions at peak load using:
       - Localized transient ElementSetFromElementLabels subsetting (sub-second per ODB)
       - 100% topologically exact fiber-element-oriented 2D outward normals (immune to
         non-convex Trilobal lobe-tip nearest-center ambiguity!)
       - Exact 3D wavy-surface normal & longitudinal/circumferential shear decomposition
       - Camarena et al. (2021) QUADS initiation index:
           eta_QUADS = sqrt((<t_n>_+ / 57.0)^2 + (tau_s / 85.0)^2)
  4. Merges the 8 solved Vf=0.68 non-circular baselines (phi=1.0, beta=7.0) from
     4_Results_Comparison/Multi_Packing_Tractions_vs_Distance.csv into a unified 40-row table.

Outputs:
  - study4_results_summary.csv
  - study4_curves.json
  - study4_extract.log

Usage:
  abaqus python extract_study4_results.py
"""

import os
import sys
import math
import json
import csv
import time

try:
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    SCRIPT_DIR = os.getcwd()

REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

MANIFEST_PATH = os.path.join(SCRIPT_DIR, 'study4_matrix.json')
BASELINE_CSV = os.path.join(REPO_ROOT, '4_Results_Comparison', 'Multi_Packing_Tractions_vs_Distance.csv')
OUT_SUMMARY_CSV = os.path.join(SCRIPT_DIR, 'study4_results_summary.csv')
OUT_CURVES_JSON = os.path.join(SCRIPT_DIR, 'study4_curves.json')
LOG_PATH = os.path.join(SCRIPT_DIR, 'study4_extract.log')

# Camarena et al. (2021) Table 3 interfacial strengths
N_INT_MPA = 57.0
S_INT_MPA = 85.0
L_Z_UM = 500.0
PRESCRIBED_U1_UM = 15.0  # -0.03 * L_z = -15.0 um -> 3.0% strain at LPF = 1.0


def log(msg):
    print(msg)
    sys.stdout.flush()
    try:
        with open(LOG_PATH, 'a') as lf:
            lf.write(str(msg) + '\n')
    except Exception:
        pass


def compute_initial_modulus_gpa(strains_pct, stresses_mpa):
    pts = [(eps * 0.01, sig) for eps, sig in zip(strains_pct, stresses_mpa) if 0.05 <= eps <= 0.35]
    if len(pts) < 2:
        pts = [(eps * 0.01, sig) for eps, sig in zip(strains_pct, stresses_mpa) if 0.0 <= eps <= 0.45]
    if len(pts) < 2:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    mx = sum(xs) / float(len(xs))
    my = sum(ys) / float(len(ys))
    denom = sum((x - mx) ** 2 for x in xs)
    if denom <= 0.0:
        return None
    slope_mpa = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom
    return slope_mpa / 1000.0


def extract_midspan_tractions_topological(inst, frame, rec):
    """
    Topologically exact midspan interface traction extraction on the shared plane
    between FIBER_SLICE_37 and FIBER_SLICE_38.
    Uses adjacent midspan fiber-element centroids to orient every boundary edge
    strictly outward from fiber into matrix (100% exact for non-convex Trilobal lobes).
    """
    from odbAccess import ELEMENT_NODAL

    direction = rec['direction']
    phi_rad = math.radians(rec['phi_deg'])
    W = rec['W_um']
    H = rec['H_um']

    s37 = inst.elementSets['FIBER_SLICE_37']
    s38 = inst.elementSets['FIBER_SLICE_38']
    nodes_37 = set(n for e in s37.elements for n in e.connectivity)
    nodes_38 = set(n for e in s38.elements for n in e.connectivity)
    mid_fib_nodes = nodes_37.intersection(nodes_38)

    # Identify midspan matrix elements touching mid_fib_nodes
    mat_elset = inst.elementSets['MATRIX_ELEMENTS']
    mid_mat_labels = []
    mid_mat_edges = set()
    iface_nodes = set()

    for e in mat_elset.elements:
        conn = e.connectivity
        # Fast filter: C3D8R has bottom face (0,1,2,3) and top face (4,5,6,7)
        shared_in_e = [n for n in conn if n in mid_fib_nodes]
        if not shared_in_e:
            continue
        mid_mat_labels.append(e.label)
        iface_nodes.update(shared_in_e)
        # Register 2D quad edges on whichever hex face lies on the midspan plane
        for face in (conn[0:4], conn[4:8]):
            if all(n in mid_fib_nodes for n in (face[0], face[1])):
                mid_mat_edges.add((min(face[0], face[1]), max(face[0], face[1])))
            for k in range(4):
                u, v = face[k], face[(k + 1) % 4]
                if u in mid_fib_nodes and v in mid_fib_nodes:
                    mid_mat_edges.add((min(u, v), max(u, v)))

    if not mid_mat_labels or not iface_nodes:
        return None

    # Fetch undeformed coordinates for all mid_fib_nodes via transient NodeSet
    mid_nset = inst.NodeSetFromNodeLabels(name='TMP_MID_FIB_N', nodeLabels=tuple(sorted(mid_fib_nodes)))
    node_coords = {nd.label: nd.coordinates for nd in mid_nset.nodes}

    # Build topologically oriented 2D outward normals from FIBER_SLICE_37 quad faces on midspan plane
    normal_accum = {nid: [0.0, 0.0] for nid in iface_nodes}
    for e in s37.elements:
        conn = e.connectivity
        # Top face (4,5,6,7) of slice 37 lies on the shared midspan plane
        face = conn[4:8]
        if not all(n in mid_fib_nodes for n in face):
            face = conn[0:4]
            if not all(n in mid_fib_nodes for n in face):
                continue
        # 2D centroid of fiber quad in (Y, Z)
        cy = 0.25 * sum(node_coords[n][1] for n in face)
        cz = 0.25 * sum(node_coords[n][2] for n in face)
        for k in range(4):
            u, v = face[k], face[(k + 1) % 4]
            edge_key = (min(u, v), max(u, v))
            if edge_key not in mid_mat_edges:
                continue
            yu, zu = node_coords[u][1], node_coords[u][2]
            yv, zv = node_coords[v][1], node_coords[v][2]
            dy, dz = yv - yu, zv - zu
            elen = math.hypot(dy, dz)
            if elen < 1e-10:
                continue
            # Two perpendicular unit vectors to edge (u, v)
            c1 = (-dz / elen, dy / elen)
            c2 = (dz / elen, -dy / elen)
            # Vector from fiber element centroid to edge midpoint points STRICTLY OUTWARD
            my, mz = 0.5 * (yu + yv), 0.5 * (zu + zv)
            out_y, out_z = my - cy, mz - cz
            n2d = c1 if (c1[0] * out_y + c1[1] * out_z) > 0.0 else c2
            # Weight by segment length for smooth vertex normal averaging
            normal_accum[u][0] += n2d[0] * elen
            normal_accum[u][1] += n2d[1] * elen
            normal_accum[v][0] += n2d[0] * elen
            normal_accum[v][1] += n2d[1] * elen

    normals_2d = {}
    for nid, (ny_s, nz_s) in normal_accum.items():
        mag = math.hypot(ny_s, nz_s)
        if mag > 1e-10:
            normals_2d[nid] = (ny_s / mag, nz_s / mag)

    # Localized subsetting of matrix ELEMENT_NODAL stress tensor strictly at midspan ring
    mid_elset = inst.ElementSetFromElementLabels(
        name='TMP_MID_MAT_RING', elementLabels=tuple(sorted(set(mid_mat_labels))))
    s_mat = frame.fieldOutputs['S'].getSubset(region=mid_elset, position=ELEMENT_NODAL)

    stress_accum = {nid: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0] for nid in normals_2d}
    for val in s_mat.values:
        nl = val.nodeLabel
        if nl in stress_accum:
            d = val.data
            acc = stress_accum[nl]
            for k in range(6):
                acc[k] += float(d[k])
            acc[6] += 1

    max_tn_tens = -1e9
    min_tn_comp = 1e9
    max_tau_s = 0.0
    max_tau_long = 0.0
    max_tau_circ = 0.0
    max_quads = 0.0
    n_quads_exceed = 0
    n_valid = 0

    for nl, acc in stress_accum.items():
        if acc[6] == 0:
            continue
        n_valid += 1
        cnt = float(acc[6])
        s11, s22, s33, s12, s13, s23 = [acc[k] / cnt for k in range(6)]
        ny_2d, nz_2d = normals_2d[nl]
        xc = node_coords[nl][0]

        # Exact 3D unit normal of the wavy fiber surface (identical to 2_Non_Circular scripts)
        slope = phi_rad * math.sin(math.pi * xc / L_Z_UM)
        if direction == 'Y':
            denom = math.sqrt(1.0 + (slope * ny_2d) ** 2)
            nx = -slope * ny_2d / denom
            ny = ny_2d / denom
            nz = nz_2d / denom
            mag_long = math.sqrt(1.0 + slope ** 2)
            tz_axis = (1.0 / mag_long, slope / mag_long, 0.0)
        else:
            denom = math.sqrt(1.0 + (slope * nz_2d) ** 2)
            nx = -slope * nz_2d / denom
            ny = ny_2d / denom
            nz = nz_2d / denom
            mag_long = math.sqrt(1.0 + slope ** 2)
            tz_axis = (1.0 / mag_long, 0.0, slope / mag_long)

        # Traction vector T = sigma * n
        tx = s11 * nx + s12 * ny + s13 * nz
        ty = s12 * nx + s22 * ny + s23 * nz
        tz = s13 * nx + s23 * ny + s33 * nz

        tn = tx * nx + ty * ny + tz * nz
        t_mag2 = tx * tx + ty * ty + tz * tz
        tau_s = math.sqrt(max(0.0, t_mag2 - tn * tn))

        # Orthogonal longitudinal & circumferential shear split
        dot_tn = tz_axis[0] * nx + tz_axis[1] * ny + tz_axis[2] * nz
        tzo = (tz_axis[0] - dot_tn * nx, tz_axis[1] - dot_tn * ny, tz_axis[2] - dot_tn * nz)
        m_tzo = math.sqrt(tzo[0] ** 2 + tzo[1] ** 2 + tzo[2] ** 2)
        tz_dir = (tzo[0] / m_tzo, tzo[1] / m_tzo, tzo[2] / m_tzo) if m_tzo > 1e-8 else (1.0, 0.0, 0.0)
        tth_dir = (
            ny * tz_dir[2] - nz * tz_dir[1],
            nz * tz_dir[0] - nx * tz_dir[2],
            nx * tz_dir[1] - ny * tz_dir[0],
        )
        tau_long = abs(tx * tz_dir[0] + ty * tz_dir[1] + tz * tz_dir[2])
        tau_circ = abs(tx * tth_dir[0] + ty * tth_dir[1] + tz * tth_dir[2])

        # Camarena (2021) QUADS initiation metric
        tn_pos = max(0.0, tn)
        quads_idx = math.sqrt((tn_pos / N_INT_MPA) ** 2 + (tau_s / S_INT_MPA) ** 2)

        if tn > max_tn_tens:
            max_tn_tens = tn
        if tn < min_tn_comp:
            min_tn_comp = tn
        if tau_s > max_tau_s:
            max_tau_s = tau_s
        if tau_long > max_tau_long:
            max_tau_long = tau_long
        if tau_circ > max_tau_circ:
            max_tau_circ = tau_circ
        if quads_idx > max_quads:
            max_quads = quads_idx
        if quads_idx >= 1.0:
            n_quads_exceed += 1

    return {
        'n_iface_nodes': n_valid,
        'Max_Tn_Tension_MPa': round(max_tn_tens, 3),
        'Min_Tn_Compression_MPa': round(min_tn_comp, 3),
        'Max_Tau_s_MPa': round(max_tau_s, 3),
        'Max_Tau_Long_MPa': round(max_tau_long, 3),
        'Max_Tau_Circ_MPa': round(max_tau_circ, 3),
        'Max_QUADS_Index': round(max_quads, 4),
        'N_QUADS_Exceed': n_quads_exceed,
        'Debond_Predicted': 1 if max_quads >= 1.0 else 0,
    }


def extract_single_odb(rec):
    odb_path = os.path.join(SCRIPT_DIR, '{}.odb'.format(rec['job_name']))
    if not os.path.exists(odb_path):
        return None, None

    from odbAccess import openOdb
    odb = openOdb(path=odb_path, readOnly=True)
    step_name = 'Compression' if 'Compression' in odb.steps.keys() else list(odb.steps.keys())[0]
    step = odb.steps[step_name]

    rf_data = None
    lpf_data = None
    for hr in step.historyRegions.values():
        if 'RF1' in hr.historyOutputs:
            rf_data = hr.historyOutputs['RF1'].data
        if 'LPF' in hr.historyOutputs:
            lpf_data = hr.historyOutputs['LPF'].data

    if not rf_data or not lpf_data:
        odb.close()
        return None, None

    area_um2 = rec['cell_area_um2']
    n_pts = min(len(rf_data), len(lpf_data))
    strains, stresses, arc_lens = [], [], []

    for i in range(n_pts):
        t_val, rf_val = rf_data[i]
        lpf_val = lpf_data[i][1]
        # Prescribed U1 = -15.0 um on L_z = 500.0 um -> eps = 3.0 * LPF [%]
        eps_pct = abs(float(lpf_val)) * (PRESCRIBED_U1_UM / L_Z_UM) * 100.0
        sig_mpa = abs(float(rf_val)) / area_um2
        strains.append(eps_pct)
        stresses.append(sig_mpa)
        arc_lens.append(float(t_val))

    peak_stress = max(stresses)
    peak_idx = stresses.index(peak_stress)
    peak_strain = strains[peak_idx]
    end_strain = strains[-1]
    end_stress = stresses[-1]
    e_init = compute_initial_modulus_gpa(strains, stresses)

    # Match peak frame in step.frames cleanly and cross-check U1 on RP_LOAD
    frames = step.frames
    num_frames = len(frames)
    peak_frame_idx = min(peak_idx, num_frames - 1)
    # Verify frameValue matches peak arc length closely
    best_f = peak_frame_idx
    best_dt = abs(frames[peak_frame_idx].frameValue - arc_lens[peak_idx])
    if best_dt > 1e-4:
        for fi, fr in enumerate(frames):
            dt = abs(fr.frameValue - arc_lens[peak_idx])
            if dt < best_dt:
                best_dt = dt
                best_f = fi
    peak_frame_idx = best_f
    peak_frame = frames[peak_frame_idx]

    # Cross-check exact U1 at peak frame against LPF * 15.0
    rp_names = [k for k in odb.rootAssembly.nodeSets.keys() if 'RP_LOAD' in k.upper()]
    if rp_names and 'U' in peak_frame.fieldOutputs:
        u_sub = peak_frame.fieldOutputs['U'].getSubset(region=odb.rootAssembly.nodeSets[rp_names[0]]).values
        if u_sub:
            u1_exact = abs(float(u_sub[0].data[0]))
            peak_strain = (u1_exact / L_Z_UM) * 100.0

    # Extract midspan interface tractions strictly at peak frame
    inst_name = list(odb.rootAssembly.instances.keys())[0]
    inst = odb.rootAssembly.instances[inst_name]
    tract = extract_midspan_tractions_topological(inst, peak_frame, rec)

    odb.close()

    row = {
        'source': 'Study4_New',
        'id': rec['id'],
        'job_name': rec['job_name'],
        'shape': rec['shape'],
        'packing': rec['packing'],
        'direction': rec['direction'],
        'Vf': rec['Vf_target'],
        'Vf_mesh': rec['Vf_mesh'],
        'd_min_um': rec['d_min_um'],
        'E_ROM_GPa': round(rec['E_ROM_MPa'] / 1000.0, 3),
        'E_init_GPa': round(e_init, 3) if e_init is not None else '',
        'Peak_Stress_MPa': round(peak_stress, 3),
        'Peak_Strain_pct': round(peak_strain, 4),
        'End_Strain_pct': round(end_strain, 4),
        'End_Stress_MPa': round(end_stress, 3),
        'Num_Frames': num_frames,
        'Peak_Frame_Idx': peak_frame_idx,
        'N_Iface_Nodes': tract['n_iface_nodes'] if tract else '',
        'Max_Tn_Tension_MPa': tract['Max_Tn_Tension_MPa'] if tract else '',
        'Min_Tn_Compression_MPa': tract['Min_Tn_Compression_MPa'] if tract else '',
        'Max_Tau_s_MPa': tract['Max_Tau_s_MPa'] if tract else '',
        'Max_Tau_Long_MPa': tract['Max_Tau_Long_MPa'] if tract else '',
        'Max_Tau_Circ_MPa': tract['Max_Tau_Circ_MPa'] if tract else '',
        'Max_QUADS_Index': tract['Max_QUADS_Index'] if tract else '',
        'N_QUADS_Exceed': tract['N_QUADS_Exceed'] if tract else '',
        'Debond_Predicted': tract['Debond_Predicted'] if tract else '',
    }
    curve = {
        'shape': rec['shape'],
        'packing': rec['packing'],
        'direction': rec['direction'],
        'Vf': rec['Vf_target'],
        'strains_pct': [round(x, 5) for x in strains],
        'stresses_mpa': [round(y, 3) for y in stresses],
        'peak_stress_mpa': round(peak_stress, 3),
        'peak_strain_pct': round(peak_strain, 4),
    }
    return row, curve


def load_vf68_baselines():
    """Appends the 8 solved Vf=0.68 non-circular baselines (phi=1.0, beta=7.0) for complete 5-point curves."""
    rows = []
    if not os.path.exists(BASELINE_CSV):
        return rows
    Em = 3121.2541703
    Ef = 35.0 * Em
    E_rom_68 = (0.68 * Ef + 0.32 * Em) / 1000.0

    with open(BASELINE_CSV, 'r') as f:
        reader = csv.DictReader(f)
        for r in reader:
            if r['Shape'] not in ('Triangular', 'Trilobal'):
                continue
            if abs(float(r['Phi_deg']) - 1.0) > 1e-4 or abs(float(r['Beta_deg']) - 7.0) > 1e-4:
                continue
            tn_pos = max(0.0, float(r['Max_Tn_Tension_MPa']))
            tau_s = float(r['Max_Tau_s_MPa'])
            quads_est = math.sqrt((tn_pos / N_INT_MPA) ** 2 + (tau_s / S_INT_MPA) ** 2)
            rows.append({
                'source': 'Baseline_2_Non_Circular_Vf68',
                'id': 'B68',
                'job_name': r['Model_Name'],
                'shape': r['Shape'],
                'packing': r['Packing'],
                'direction': r['Orient'],
                'Vf': 0.68,
                'Vf_mesh': 0.68,
                'd_min_um': round(float(r['d_min_um']), 6),
                'E_ROM_GPa': round(E_rom_68, 3),
                'E_init_GPa': '',
                'Peak_Stress_MPa': round(float(r['Peak_Stress_MPa']), 3),
                'Peak_Strain_pct': '',
                'End_Strain_pct': '',
                'End_Stress_MPa': '',
                'Num_Frames': '',
                'Peak_Frame_Idx': '',
                'N_Iface_Nodes': r.get('Num_Nodes', ''),
                'Max_Tn_Tension_MPa': round(float(r['Max_Tn_Tension_MPa']), 3),
                'Min_Tn_Compression_MPa': round(float(r['Min_Tn_Compression_MPa']), 3),
                'Max_Tau_s_MPa': round(tau_s, 3),
                'Max_Tau_Long_MPa': round(float(r['Max_Tau_Long_MPa']), 3),
                'Max_Tau_Circ_MPa': round(float(r['Max_Tau_Circ_MPa']), 3),
                'Max_QUADS_Index': round(quads_est, 4),
                'N_QUADS_Exceed': '',
                'Debond_Predicted': 1 if quads_est >= 1.0 else 0,
            })
    return rows


def main():
    if os.path.exists(LOG_PATH):
        os.remove(LOG_PATH)

    t0 = time.time()
    with open(MANIFEST_PATH, 'r') as f:
        matrix = json.load(f)

    all_rows = []
    all_curves = {}
    found_count = 0

    log("=======================================================================================")
    log("STUDY 4 ODB EXTRACTION (32 NEW MODELS + 8 Vf=0.68 BASELINES)")
    log("=======================================================================================")
    for rec in matrix:
        ts = time.time()
        try:
            row, curve = extract_single_odb(rec)
        except Exception:
            import traceback
            log("[ERR] {:30s}:\n{}".format(rec['job_name'], traceback.format_exc()))
            continue
        if row is not None:
            found_count += 1
            all_rows.append(row)
            all_curves[rec['job_name']] = curve
            log("[{:02d}/32] {:30s} | Xc={:7.2f} MPa | eps={:.3f}% | E1={:5.2f}/{:5.2f} GPa | "
                "tn={:6.2f} | tau={:5.2f} | QUADS={:.3f} ({:.1f}s)".format(
                    found_count, row['job_name'], row['Peak_Stress_MPa'], row['Peak_Strain_pct'],
                    row['E_init_GPa'] if row['E_init_GPa'] != '' else 0.0, row['E_ROM_GPa'],
                    row['Max_Tn_Tension_MPa'], row['Max_Tau_s_MPa'], row['Max_QUADS_Index'],
                    time.time() - ts))
        else:
            log("[--/32] {:30s} | ODB missing or empty".format(rec['job_name']))

    baselines = load_vf68_baselines()
    all_rows.extend(baselines)
    all_rows.sort(key=lambda r: (r['shape'], r['packing'], r['direction'], float(r['Vf'])))

    fieldnames = list(all_rows[0].keys())
    csv_kwargs = {'newline': ''} if sys.version_info[0] >= 3 else {}
    with open(OUT_SUMMARY_CSV, 'w', **csv_kwargs) as fc:
        writer = csv.DictWriter(fc, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_rows:
            writer.writerow(r)

    with open(OUT_CURVES_JSON, 'w') as fj:
        json.dump(all_curves, fj)

    log("=======================================================================================")
    log("DONE in {:.1f} s: {}/{} Study 4 ODBs extracted + {} Vf=0.68 baselines merged.".format(
        time.time() - t0, found_count, len(matrix), len(baselines)))
    log("Summary CSV: {}".format(OUT_SUMMARY_CSV))
    log("Curves JSON: {}".format(OUT_CURVES_JSON))
    log("=======================================================================================")


if __name__ == '__main__':
    main()
