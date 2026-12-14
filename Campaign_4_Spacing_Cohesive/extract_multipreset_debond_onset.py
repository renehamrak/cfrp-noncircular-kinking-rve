# ==============================================================================
# Multi-Preset Interfacial QUADS Debonding Onset Extraction (Campaign 4, 18 ODBs)
# Evaluates exact frame-by-frame QUADS initiation across all 4 distinct viewer presets:
#   - Camarena et al. (2021):  N_int = 57.0 MPa, S_int = 85.0 MPa
#   - AS-4 Treated:            N_int = 45.0 MPa, S_int = 50.0 MPa
#   - AU-4 SFFT:               N_int = 45.0 MPa, S_int = 37.2 MPa
#   - AU-4 Untreated:          N_int = 45.0 MPa, S_int = 23.4 MPa
#
# Usage: abaqus python extract_multipreset_debond_onset.py
# ==============================================================================
import os
import glob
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
PHI_RAD = math.radians(1.0)

PRESETS = [
    ("camarena",      57.0, 85.0),
    ("as4_treated",   45.0, 50.0),
    ("au4_sfft",      45.0, 37.2),
    ("au4_untreated", 45.0, 23.4),
]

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


def eval_frame_presets(frame, interface_set, central_inodes_set, node_normals):
    s_sub = frame.fieldOutputs['S'].getSubset(region=interface_set, position=ELEMENT_NODAL)
    nodal_s = {nid: [0.0] * 6 for nid in central_inodes_set}
    nodal_cnt = {nid: 0 for nid in central_inodes_set}

    for val in s_sub.values:
        nid = val.nodeLabel
        if nid in nodal_s:
            d = val.data
            s_acc = nodal_s[nid]
            s_acc[0] += d[0]
            s_acc[1] += d[1]
            s_acc[2] += d[2]
            s_acc[3] += d[3]
            s_acc[4] += d[4]
            s_acc[5] += d[5]
            nodal_cnt[nid] += 1

    # Track max QUADS index and dominant mode at critical node for each preset
    res = {tag: (0.0, "None") for (tag, _, _) in PRESETS}

    for nid in central_inodes_set:
        cnt = nodal_cnt[nid]
        if cnt == 0:
            continue
        inv_c = 1.0 / float(cnt)
        s_acc = nodal_s[nid]
        s11 = s_acc[0] * inv_c
        s22 = s_acc[1] * inv_c
        s33 = s_acc[2] * inv_c
        s12 = s_acc[3] * inv_c
        s13 = s_acc[4] * inv_c
        s23 = s_acc[5] * inv_c

        nx, ny, nz = node_normals[nid]
        tx = s11 * nx + s12 * ny + s13 * nz
        ty = s12 * nx + s22 * ny + s23 * nz
        tz = s13 * nx + s23 * ny + s33 * nz

        tn = tx * nx + ty * ny + tz * nz
        t_tot_sq = tx * tx + ty * ty + tz * tz
        ts = math.sqrt(max(0.0, t_tot_sq - tn * tn))
        tn_pos = tn if tn > 0.0 else 0.0

        for (tag, n_int, s_int) in PRESETS:
            qn = (tn_pos / n_int) ** 2
            qs = (ts / s_int) ** 2
            q_tot = qn + qs
            if q_tot > res[tag][0]:
                mode = "Peeling" if qn > qs else "Shear"
                res[tag] = (q_tot, mode)

    return res


def main():
    odbs = sorted(glob.glob(os.path.join(SCRIPT_DIR, "[0-1][0-9]_AR*.odb")))
    print("Processing {} ODBs across {} presets...".format(len(odbs), len(PRESETS)))

    rows = []
    for odb_path in odbs:
        t0 = time.time()
        base = os.path.splitext(os.path.basename(odb_path))[0]
        idx_str = base[:2]
        spec = MODEL_SPECS.get(idx_str)
        if not spec:
            continue

        if spec['type'] == 'square':
            area_mm2 = (math.pi * (R_FIBER_UM * 1e-3) ** 2) / VF
        else:
            area_mm2 = (2.0 * math.pi * (R_FIBER_UM * 1e-3) ** 2) / VF

        odb = openOdb(odb_path, readOnly=True)
        inst = list(odb.rootAssembly.instances.values())[0]
        step = odb.steps['Compression_Step']

        scale_coord = 1000.0
        node_dict = {
            n.label: (float(n.coordinates[0]) * scale_coord,
                      float(n.coordinates[1]) * scale_coord,
                      float(n.coordinates[2]) * scale_coord)
            for n in inst.nodes
        }

        fib_labels = [e.label for e in inst.elements if 'FIBER' in e.sectionCategory.name.upper()]
        mat_labels = [e.label for e in inst.elements if 'MATRIX' in e.sectionCategory.name.upper()]
        fib_set = inst.ElementSetFromElementLabels(name='AUTO_FIBER', elementLabels=fib_labels)
        mat_set = inst.ElementSetFromElementLabels(name='AUTO_MATRIX', elementLabels=mat_labels)

        fnodes = set()
        for e in fib_set.elements:
            fnodes.update(e.connectivity)
        mnodes = set()
        for e in mat_set.elements:
            mnodes.update(e.connectivity)
        inodes = sorted(list(fnodes.intersection(mnodes)))

        central_inodes = []
        node_normals = {}
        for nid in inodes:
            x, y, z = node_dict[nid]
            y_w = L_X_UM * (PHI_RAD / math.pi) * (1.0 - math.cos(math.pi * x / L_X_UM))
            dy = y - y_w
            dz = z
            rad = math.sqrt(dy * dy + dz * dz)
            if rad < 4.5:
                central_inodes.append(nid)
                node_normals[nid] = (0.0, dy / (rad + 1e-12), dz / (rad + 1e-12))

        central_inodes_set = set(central_inodes)
        interface_mat_elems = [
            e.label for e in mat_set.elements
            if any(nid in central_inodes_set for nid in e.connectivity)
        ]
        interface_set = inst.ElementSetFromElementLabels(name='IFACE_MAT', elementLabels=interface_mat_elems)

        rf1_history = None
        lpf_history = None
        for hr in step.historyRegions.values():
            if 'RF1' in hr.historyOutputs:
                rf1_history = hr.historyOutputs['RF1'].data
            if 'LPF' in hr.historyOutputs:
                lpf_history = hr.historyOutputs['LPF'].data

        n_frames = len(step.frames)
        frame_stresses = []
        for f_idx in range(n_frames):
            if rf1_history and f_idx < len(rf1_history):
                rf_val = abs(rf1_history[f_idx][1])
                lpf_val = lpf_history[f_idx][1] if lpf_history and f_idx < len(lpf_history) else 1.0
                frame_stresses.append((f_idx, rf_val / area_mm2, lpf_val))
            else:
                frame_stresses.append((f_idx, 0.0, 1.0))

        pos_frames = [p for p in frame_stresses if p[2] > 0]
        if pos_frames:
            peak_tuple = max(pos_frames, key=lambda x: x[1])
            peak_f_idx = peak_tuple[0]
            peak_stress = peak_tuple[1]
        else:
            peak_f_idx = n_frames - 1
            peak_stress = frame_stresses[-1][1]

        # Single forward pass from frame 0 to peak_f_idx for all presets
        onset_frame = {tag: -1 for (tag, _, _) in PRESETS}
        onset_stress_disc = {tag: 0.0 for (tag, _, _) in PRESETS}
        onset_stress_interp = {tag: 0.0 for (tag, _, _) in PRESETS}
        onset_mode = {tag: "None" for (tag, _, _) in PRESETS}
        prev_q = {tag: 0.0 for (tag, _, _) in PRESETS}
        prev_s = 0.0

        for f_idx in range(1, peak_f_idx + 1):
            cur_s = frame_stresses[f_idx][1]
            res = eval_frame_presets(step.frames[f_idx], interface_set, central_inodes_set, node_normals)
            for (tag, _, _) in PRESETS:
                q_val, mode = res[tag]
                if onset_frame[tag] == -1 and q_val >= 1.0:
                    onset_frame[tag] = f_idx
                    onset_stress_disc[tag] = cur_s
                    # Linear interpolation in sqrt(QUADS) (traction-linear) between prev and current frame
                    r_prev = math.sqrt(max(0.0, prev_q[tag]))
                    r_cur = math.sqrt(max(0.0, q_val))
                    if r_cur > r_prev + 1e-12:
                        frac = (1.0 - r_prev) / (r_cur - r_prev)
                        frac = max(0.0, min(1.0, frac))
                        onset_stress_interp[tag] = prev_s + frac * (cur_s - prev_s)
                    else:
                        onset_stress_interp[tag] = cur_s
                    onset_mode[tag] = mode
                prev_q[tag] = q_val
            prev_s = cur_s

        odb.close()
        dt = time.time() - t0

        row = {
            'model_id': idx_str,
            'spec_name': spec['name'],
            'aspect_ratio': spec['ar'],
            'orient': spec['orient'],
            'g_y': spec['gy'],
            'g_z': spec['gz'],
            'peak_stress_MPa': round(peak_stress, 1),
            'peak_frame': peak_f_idx,
        }
        for (tag, _, _) in PRESETS:
            row['{}_frame'.format(tag)] = onset_frame[tag]
            row['{}_disc_MPa'.format(tag)] = round(onset_stress_disc[tag], 1)
            row['{}_interp_MPa'.format(tag)] = round(onset_stress_interp[tag], 1)
            row['{}_mode'.format(tag)] = onset_mode[tag]
        rows.append(row)

        print("#{:2s} {:<13s} | Pk {:6.1f} | Cam57/85: {:6.1f} ({:<7s}) | AS4 45/50: {:6.1f} ({:<7s}) | SFFT 45/37.2: {:6.1f} ({:<7s}) | AU4 45/23.4: {:6.1f} ({:<7s}) [{:.1f}s]".format(
            idx_str, spec['name'], peak_stress,
            row['camarena_disc_MPa'], row['camarena_mode'],
            row['as4_treated_disc_MPa'], row['as4_treated_mode'],
            row['au4_sfft_disc_MPa'], row['au4_sfft_mode'],
            row['au4_untreated_disc_MPa'], row['au4_untreated_mode'], dt
        ))

    out_csv = os.path.join(SCRIPT_DIR, "gap_sensitivity_multipreset_debond.csv")
    fieldnames = ['model_id', 'spec_name', 'aspect_ratio', 'orient', 'g_y', 'g_z', 'peak_stress_MPa', 'peak_frame']
    for (tag, _, _) in PRESETS:
        fieldnames += ['{}_frame'.format(tag), '{}_disc_MPa'.format(tag), '{}_interp_MPa'.format(tag), '{}_mode'.format(tag)]
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print("\n[SAVED] {}".format(out_csv))


if __name__ == "__main__":
    main()
