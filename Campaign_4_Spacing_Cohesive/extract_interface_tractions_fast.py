# ==============================================================================
# Fast Interfacial Traction Extraction Across All Available ODBs
# Usage: SMAPython extract_interface_tractions_fast.py
# ==============================================================================
import os
import glob
import json
import csv
import math
import time
from odbAccess import openOdb
from abaqusConstants import ELEMENT_NODAL

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else os.getcwd()
if not os.path.exists(os.path.join(SCRIPT_DIR, "01_AR0_48_Gap_0_350_Z_P1_0_B7_0.odb")):
    SCRIPT_DIR = os.path.join(os.getcwd(), "5_Ideation_Sandbox", "1_Inter_Fiber_Distance_Sensitivity")

L_X_UM = 500.0
R_FIBER_UM = 3.6
VF = 0.68
N_INT = 57.0  # MPa (Camarena et al. 2021 Table 3)
S_INT = 85.0  # MPa (Camarena et al. 2021 Table 3)
PHI_RAD = math.radians(1.0)

MODEL_SPECS = {
    '01': {'name': 'Gap 0.350 Z', 'ar': 0.476, 'g_min': 0.350, 'gy': 8.661, 'gz': 0.350, 'g_diag': 1.583, 'orient': 'Z', 'type': 'gap'},
    '02': {'name': 'Gap 0.534 Z', 'ar': 0.499, 'g_min': 0.534, 'gy': 8.284, 'gz': 0.534, 'g_diag': 1.454, 'orient': 'Z', 'type': 'gap'},
    '03': {'name': 'Gap 0.720 Z', 'ar': 0.524, 'g_min': 0.720, 'gy': 7.920, 'gz': 0.720, 'g_diag': 1.334, 'orient': 'Z', 'type': 'gap'},
    '04': {'name': 'Gap 0.920 Z', 'ar': 0.551, 'g_min': 0.920, 'gy': 7.548, 'gz': 0.920, 'g_diag': 1.218, 'orient': 'Z', 'type': 'gap'},
    '05': {'name': 'Gap 1.112 Z', 'ar': 0.577, 'g_min': 1.112, 'gy': 7.207, 'gz': 1.112, 'g_diag': 1.116, 'orient': 'Z', 'type': 'gap'},
    '06': {'name': 'Hexagonal Z', 'ar': 0.577, 'g_min': 1.115, 'gy': 7.202, 'gz': 1.115, 'g_diag': 1.115, 'orient': 'Z', 'type': 'ar'},
    '07': {'name': 'Morph 1.50 Z', 'ar': 0.667, 'g_min': 0.854, 'gy': 6.202, 'gz': 1.735, 'g_diag': 0.854, 'orient': 'Z', 'type': 'ar'},
    '08': {'name': 'Morph 1.25 Z', 'ar': 0.800, 'g_min': 0.634, 'gy': 5.035, 'gz': 2.588, 'g_diag': 0.634, 'orient': 'Z', 'type': 'ar'},
    '09': {'name': 'Square',      'ar': 1.000, 'g_min': 0.538, 'gy': 0.538, 'gz': 0.538, 'g_diag': 3.743, 'orient': 'Iso', 'type': 'square'},
    '10': {'name': 'Diamond',     'ar': 1.000, 'g_min': 0.538, 'gy': 3.743, 'gz': 3.743, 'g_diag': 0.538, 'orient': 'Iso', 'type': 'diamond'},
    '11': {'name': 'Morph 1.25 Y', 'ar': 1.250, 'g_min': 0.634, 'gy': 2.588, 'gz': 5.035, 'g_diag': 0.634, 'orient': 'Y', 'type': 'ar'},
    '12': {'name': 'Morph 1.50 Y', 'ar': 1.500, 'g_min': 0.854, 'gy': 1.735, 'gz': 6.202, 'g_diag': 0.854, 'orient': 'Y', 'type': 'ar'},
    '13': {'name': 'Hexagonal Y', 'ar': 1.732, 'g_min': 1.115, 'gy': 1.115, 'gz': 7.202, 'g_diag': 1.115, 'orient': 'Y', 'type': 'ar'},
    '14': {'name': 'Gap 1.112 Y', 'ar': 1.733, 'g_min': 1.112, 'gy': 1.112, 'gz': 7.207, 'g_diag': 1.116, 'orient': 'Y', 'type': 'gap'},
    '15': {'name': 'Gap 0.920 Y', 'ar': 1.816, 'g_min': 0.920, 'gy': 0.920, 'gz': 7.548, 'g_diag': 1.218, 'orient': 'Y', 'type': 'gap'},
    '16': {'name': 'Gap 0.720 Y', 'ar': 1.909, 'g_min': 0.720, 'gy': 0.720, 'gz': 7.920, 'g_diag': 1.334, 'orient': 'Y', 'type': 'gap'},
    '17': {'name': 'Gap 0.534 Y', 'ar': 2.002, 'g_min': 0.534, 'gy': 0.534, 'gz': 8.284, 'g_diag': 1.454, 'orient': 'Y', 'type': 'gap'},
    '18': {'name': 'Gap 0.350 Y', 'ar': 2.101, 'g_min': 0.350, 'gy': 0.350, 'gz': 8.661, 'g_diag': 1.583, 'orient': 'Y', 'type': 'gap'},
}

odbs = sorted(glob.glob(os.path.join(SCRIPT_DIR, "[0-1][0-9]_AR*.odb")))
print("Processing {} ODBs...".format(len(odbs)))

summary_rows = []
circumferential_data = {}

def get_tractions_for_frame(frame, interface_set, central_inodes_set, node_normals, node_dict):
    s_sub = frame.fieldOutputs['S'].getSubset(region=interface_set, position=ELEMENT_NODAL)
    nodal_s = {nid: [0.0]*6 for nid in central_inodes_set}
    nodal_cnt = {nid: 0 for nid in central_inodes_set}

    for val in s_sub.values:
        nid = val.nodeLabel
        if nid in nodal_s:
            d = val.data
            for k in range(6): nodal_s[nid][k] += d[k]
            nodal_cnt[nid] += 1

    max_ts = 0.0
    max_tn = 0.0
    max_d_init = 0.0
    yielded_count = 0
    midspan_pts = []

    for nid in central_inodes_set:
        cnt = nodal_cnt[nid]
        if cnt == 0: continue
        s11, s22, s33, s12, s13, s23 = [v / float(cnt) for v in nodal_s[nid]]
        nx, ny, nz = node_normals[nid]

        tx = s11*nx + s12*ny + s13*nz
        ty = s12*nx + s22*ny + s23*nz
        tz = s13*nx + s23*ny + s33*nz

        tn = tx*nx + ty*ny + tz*nz
        t_total_sq = tx**2 + ty**2 + tz**2
        ts = math.sqrt(max(0.0, t_total_sq - tn**2))

        if ts > max_ts: max_ts = ts
        if tn > max_tn: max_tn = tn

        tension = max(0.0, tn)
        d_init = (tension / N_INT)**2 + (ts / S_INT)**2
        if d_init > max_d_init: max_d_init = d_init
        if d_init >= 1.0: yielded_count += 1

        # Midspan slice X ~ 250 um
        x_c, y_c, z_c = node_dict[nid]
        if abs(x_c - 250.0) < 3.0:
            y_w = L_X_UM * (PHI_RAD / math.pi) * (1.0 - math.cos(math.pi * x_c / L_X_UM))
            theta_deg = math.degrees(math.atan2(z_c, y_c - y_w)) % 360.0
            midspan_pts.append({
                'theta_deg': round(theta_deg, 2),
                'tn': round(tn, 2),
                'ts': round(ts, 2),
                'd_init': round(d_init, 3)
            })

    return max_ts, max_tn, max_d_init, yielded_count, midspan_pts

for odb_path in odbs:
    t_start = time.time()
    base = os.path.splitext(os.path.basename(odb_path))[0]
    idx_str = base[:2]
    spec = MODEL_SPECS.get(idx_str, None)
    if not spec: continue

    # Area
    if spec['type'] == 'square':
        area_mm2 = (math.pi * (R_FIBER_UM*1e-3)**2) / VF
    else:
        area_mm2 = (2.0 * math.pi * (R_FIBER_UM*1e-3)**2) / VF

    odb = openOdb(odb_path, readOnly=True)
    inst = list(odb.rootAssembly.instances.values())[0]
    step = odb.steps['Compression_Step']

    # Node dictionary
    scale_coord = 1000.0
    node_dict = {n.label: (float(n.coordinates[0])*scale_coord,
                           float(n.coordinates[1])*scale_coord,
                           float(n.coordinates[2])*scale_coord) for n in inst.nodes}

    fib_labels = [e.label for e in inst.elements if 'FIBER' in e.sectionCategory.name.upper()]
    mat_labels = [e.label for e in inst.elements if 'MATRIX' in e.sectionCategory.name.upper()]
    fib_set = inst.ElementSetFromElementLabels(name='AUTO_FIBER', elementLabels=fib_labels)
    mat_set = inst.ElementSetFromElementLabels(name='AUTO_MATRIX', elementLabels=mat_labels)

    fnodes = set()
    for e in fib_set.elements: fnodes.update(e.connectivity)
    mnodes = set()
    for e in mat_set.elements: mnodes.update(e.connectivity)
    inodes = sorted(list(fnodes.intersection(mnodes)))

    # Central fiber interface nodes
    central_inodes = []
    node_normals = {}
    for nid in inodes:
        x, y, z = node_dict[nid]
        y_w = L_X_UM * (PHI_RAD / math.pi) * (1.0 - math.cos(math.pi * x / L_X_UM))
        dy = y - y_w
        dz = z
        rad = math.sqrt(dy**2 + dz**2)
        if rad < 4.5:
            central_inodes.append(nid)
            node_normals[nid] = (0.0, dy/(rad + 1e-12), dz/(rad + 1e-12))

    central_inodes_set = set(central_inodes)

    # Matrix elements touching central interface
    interface_mat_elems = [e.label for e in mat_set.elements if any(nid in central_inodes_set for nid in e.connectivity)]
    interface_set = inst.ElementSetFromElementLabels(name='IFACE_MAT', elementLabels=interface_mat_elems)

    # History stress
    rf1_history = None
    lpf_history = None
    for hr in step.historyRegions.values():
        if 'RF1' in hr.historyOutputs: rf1_history = hr.historyOutputs['RF1'].data
        if 'LPF' in hr.historyOutputs: lpf_history = hr.historyOutputs['LPF'].data

    # Map frame index to macro stress
    n_frames = len(step.frames)
    frame_stresses = []
    for f_idx in range(n_frames):
        if rf1_history and f_idx < len(rf1_history):
            rf_val = abs(rf1_history[f_idx][1])
            lpf_val = lpf_history[f_idx][1] if lpf_history and f_idx < len(lpf_history) else 1.0
            # Only consider positive LPF forward branch for peak finding
            frame_stresses.append((f_idx, rf_val / area_mm2, lpf_val))
        else:
            frame_stresses.append((f_idx, 0.0, 1.0))

    # Find forward peak
    pos_frames = [p for p in frame_stresses if p[2] > 0]
    if pos_frames:
        peak_tuple = max(pos_frames, key=lambda x: x[1])
        peak_f_idx = peak_tuple[0]
        peak_stress = peak_tuple[1]
    else:
        peak_f_idx = n_frames - 1
        peak_stress = frame_stresses[-1][1]

    # Extract Peak Frame Tractions
    peak_frame = step.frames[peak_f_idx]
    max_ts_peak, max_tn_peak, max_d_peak, yielded_peak, midspan_peak = get_tractions_for_frame(
        peak_frame, interface_set, central_inodes_set, node_normals, node_dict
    )
    pct_yielded_peak = (yielded_peak / float(len(central_inodes))) * 100.0

    # Find Debonding Onset Frame (bisection / search before peak)
    debond_f_idx = None
    debond_stress = None
    debond_mode = "None"

    # Step-search backwards from peak or forwards
    search_indices = list(range(0, peak_f_idx + 1, max(1, peak_f_idx // 15)))
    if peak_f_idx not in search_indices: search_indices.append(peak_f_idx)
    
    first_yield_f = None
    for s_idx in search_indices:
        _, _, d_val, y_cnt, _ = get_tractions_for_frame(
            step.frames[s_idx], interface_set, central_inodes_set, node_normals, node_dict
        )
        if d_val >= 1.0:
            first_yield_f = s_idx
            break

    if first_yield_f is not None:
        # Refine locally
        low = search_indices[max(0, search_indices.index(first_yield_f) - 1)]
        high = first_yield_f
        for f_cand in range(low, high + 1):
            ts_c, tn_c, d_c, _, _ = get_tractions_for_frame(
                step.frames[f_cand], interface_set, central_inodes_set, node_normals, node_dict
            )
            if d_c >= 1.0:
                debond_f_idx = f_cand
                debond_stress = frame_stresses[f_cand][1]
                # Determine mode
                if (max(0.0, tn_c)/N_INT)**2 > (ts_c/S_INT)**2:
                    debond_mode = "Peeling (tn)"
                else:
                    debond_mode = "Shear (ts)"
                break

    odb.close()
    dt = time.time() - t_start

    print("Model #{:2s} | {:<16s} | Peak Stress: {:6.1f} MPa | ts,max: {:4.1f} MPa | tn,max: {:4.1f} MPa | Debond: {:6.1f} MPa ({}) [{:.1f}s]".format(
          idx_str, spec['name'], peak_stress, max_ts_peak, max_tn_peak,
          debond_stress if debond_stress else 0.0, debond_mode, dt))

    summary_rows.append({
        'model_id': idx_str,
        'model_name': base,
        'spec_name': spec['name'],
        'aspect_ratio': spec['ar'],
        'orient': spec['orient'],
        'type': spec['type'],
        'g_min': spec['g_min'],
        'g_y': spec['gy'],
        'g_z': spec['gz'],
        'g_diag': spec['g_diag'],
        'peak_stress_MPa': round(peak_stress, 1),
        'peak_frame': peak_f_idx,
        'debond_stress_MPa': round(debond_stress, 1) if debond_stress is not None else 0.0,
        'debond_frame': debond_f_idx if debond_f_idx is not None else -1,
        'debond_ratio_pct': round((debond_stress/peak_stress)*100.0, 1) if debond_stress else 100.0,
        'debond_mode': debond_mode,
        'max_ts_peak_MPa': round(max_ts_peak, 1),
        'max_tn_peak_MPa': round(max_tn_peak, 1),
        'pct_yielded_peak': round(pct_yielded_peak, 1)
    })

    circumferential_data[idx_str] = {
        'name': spec['name'],
        'aspect_ratio': spec['ar'],
        'g_min': spec['g_min'],
        'orient': spec['orient'],
        'profile': sorted(midspan_peak, key=lambda p: p['theta_deg'])
    }

# Save CSV
csv_path = os.path.join(SCRIPT_DIR, "gap_sensitivity_summary.csv")
with open(csv_path, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=[
        'model_id', 'model_name', 'spec_name', 'aspect_ratio', 'orient', 'type',
        'g_min', 'g_y', 'g_z', 'g_diag', 'peak_stress_MPa', 'peak_frame',
        'debond_stress_MPa', 'debond_frame', 'debond_ratio_pct', 'debond_mode',
        'max_ts_peak_MPa', 'max_tn_peak_MPa', 'pct_yielded_peak'
    ])
    writer.writeheader()
    writer.writerows(summary_rows)

print("\n[SUCCESS] Saved comprehensive summary to: {}".format(csv_path))

# Save JSON
json_path = os.path.join(SCRIPT_DIR, "gap_circumferential_profiles.json")
with open(json_path, 'w') as f:
    json.dump(circumferential_data, f, indent=2)

print("[SUCCESS] Saved circumferential profiles to: {}".format(json_path))

