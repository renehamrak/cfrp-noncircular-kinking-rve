# ==============================================================================
# Study 1 Enhancement: Mixed-Mode BK Fracture Mechanics & Process-Zone Screening
#
# Purpose:
#   Augments the Study 1 (1_Inter_Fiber_Distance_Sensitivity) virtual QUADS
#   initiation criterion with Camarena et al. (2021) linear Benzeggagh-Kenane
#   (BK) softening physics evaluated on the already-solved bonded ODBs:
#     1. Pointwise QUADS initiation (N_int = 57 MPa, S_int = 85 MPa)
#     2. Local mode-mixity shear fraction phi_s = ts^2 / (tn+^2 + ts^2) and
#        mixed-mode BK fracture toughness Gc_BK = GIc + (GIIc - GIc) * phi_s^eta
#     3. Effective mixed-mode strength tm0, linear softening failure separation
#        delta_f = 2 * Gc_BK / tm0, and cohesive process zone length
#        l_cz = Ep_m * Gc_BK / tm0^2
#     4. Process-zone-filtered onset (longitudinal window average over l_cz)
#        and peak supercritical damage extent (area %, axial span, span / l_cz)
#
# Output:
#   bk_fracture_screening_summary.csv
#
# Usage:
#   abaqus python extract_bk_fracture_screening.py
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

# Matrix elastic constants for cohesive length scale l_cz = Ep_m * Gc / tm0^2
E_M_MPA = 3121.2541703
NU_M = 0.347
EP_M_MPA = E_M_MPA / (1.0 - NU_M**2)

# Camarena et al. (2021, Table 3) cohesive initiation & linear BK evolution
N_INT = 57.0      # MPa
S_INT = 85.0      # MPa
G_IC = 0.007      # N/mm = 7.0 J/m^2
G_IIC = 0.080     # N/mm = 80.0 J/m^2
BK_ETA = 1.20

MODEL_SPECS = {
    '01': {'name': 'Gap 0.350 Z',  'ar': 0.476, 'g_min': 0.350, 'gy': 8.661, 'gz': 0.350, 'orient': 'Z',   'type': 'gap'},
    '02': {'name': 'Gap 0.534 Z',  'ar': 0.499, 'g_min': 0.534, 'gy': 8.284, 'gz': 0.534, 'orient': 'Z',   'type': 'gap'},
    '03': {'name': 'Gap 0.720 Z',  'ar': 0.524, 'g_min': 0.720, 'gy': 7.920, 'gz': 0.720, 'orient': 'Z',   'type': 'gap'},
    '04': {'name': 'Gap 0.920 Z',  'ar': 0.551, 'g_min': 0.920, 'gy': 7.548, 'gz': 0.920, 'orient': 'Z',   'type': 'gap'},
    '05': {'name': 'Gap 1.112 Z',  'ar': 0.577, 'g_min': 1.112, 'gy': 7.207, 'gz': 1.112, 'orient': 'Z',   'type': 'gap'},
    '06': {'name': 'Hexagonal Z',  'ar': 0.577, 'g_min': 1.115, 'gy': 7.202, 'gz': 1.115, 'orient': 'Z',   'type': 'ar'},
    '07': {'name': 'Morph 1.50 Z', 'ar': 0.667, 'g_min': 0.854, 'gy': 6.202, 'gz': 1.735, 'orient': 'Z',   'type': 'ar'},
    '08': {'name': 'Morph 1.25 Z', 'ar': 0.800, 'g_min': 0.634, 'gy': 5.035, 'gz': 2.588, 'orient': 'Z',   'type': 'ar'},
    '09': {'name': 'Square',       'ar': 1.000, 'g_min': 0.538, 'gy': 0.538, 'gz': 0.538, 'orient': 'Iso', 'type': 'square'},
    '10': {'name': 'Diamond',      'ar': 1.000, 'g_min': 0.538, 'gy': 3.743, 'gz': 3.743, 'orient': 'Iso', 'type': 'diamond'},
    '11': {'name': 'Morph 1.25 Y', 'ar': 1.250, 'g_min': 0.634, 'gy': 2.588, 'gz': 5.035, 'orient': 'Y',   'type': 'ar'},
    '12': {'name': 'Morph 1.50 Y', 'ar': 1.500, 'g_min': 0.854, 'gy': 1.735, 'gz': 6.202, 'orient': 'Y',   'type': 'ar'},
    '13': {'name': 'Hexagonal Y',  'ar': 1.732, 'g_min': 1.115, 'gy': 1.115, 'gz': 7.202, 'orient': 'Y',   'type': 'ar'},
    '14': {'name': 'Gap 1.112 Y',  'ar': 1.733, 'g_min': 1.112, 'gy': 1.112, 'gz': 7.207, 'orient': 'Y',   'type': 'gap'},
    '15': {'name': 'Gap 0.920 Y',  'ar': 1.816, 'g_min': 0.920, 'gy': 0.920, 'gz': 7.548, 'orient': 'Y',   'type': 'gap'},
    '16': {'name': 'Gap 0.720 Y',  'ar': 1.909, 'g_min': 0.720, 'gy': 0.720, 'gz': 7.920, 'orient': 'Y',   'type': 'gap'},
    '17': {'name': 'Gap 0.534 Y',  'ar': 2.002, 'g_min': 0.534, 'gy': 0.534, 'gz': 8.284, 'orient': 'Y',   'type': 'gap'},
    '18': {'name': 'Gap 0.350 Y',  'ar': 2.101, 'g_min': 0.350, 'gy': 0.350, 'gz': 8.661, 'orient': 'Y',   'type': 'gap'},
}


def evaluate_frame_bk(frame, interface_set, central_nids, node_normals, node_coords, node_theta_bin):
    """Computes pointwise QUADS and mixed-mode BK fracture metrics on one frame."""
    s_sub = frame.fieldOutputs['S'].getSubset(region=interface_set, position=ELEMENT_NODAL)
    nodal_s = {nid: [0.0]*6 for nid in central_nids}
    nodal_cnt = {nid: 0 for nid in central_nids}

    for val in s_sub.values:
        nid = val.nodeLabel
        if nid in nodal_s:
            d = val.data
            for k in range(6):
                nodal_s[nid][k] += float(d[k])
            nodal_cnt[nid] += 1

    max_qd = 0.0
    max_tn = -1e9
    max_ts = 0.0
    hits = []           # (nid, x_um, qd, phi_s, gc_nmm, tm0_mpa, delta_f_um, l_cz_um)
    bin_nodes = {}      # theta_bin -> list of (x_um, qd, l_cz_um)

    for nid in central_nids:
        cnt = nodal_cnt[nid]
        if cnt == 0:
            continue
        s11, s22, s33, s12, s13, s23 = [v / float(cnt) for v in nodal_s[nid]]
        nx, ny, nz = node_normals[nid]

        tx = s11*nx + s12*ny + s13*nz
        ty = s12*nx + s22*ny + s23*nz
        tz = s13*nx + s23*ny + s33*nz

        tn = tx*nx + ty*ny + tz*nz
        t_tot_sq = tx*tx + ty*ty + tz*tz
        ts = math.sqrt(max(0.0, t_tot_sq - tn*tn))
        tn_plus = max(0.0, tn)

        if tn > max_tn:
            max_tn = tn
        if ts > max_ts:
            max_ts = ts

        qd = (tn_plus / N_INT)**2 + (ts / S_INT)**2
        if qd > max_qd:
            max_qd = qd

        phi_s = (ts*ts) / (tn_plus*tn_plus + ts*ts + 1e-12)
        gc_nmm = G_IC + (G_IIC - G_IC) * (phi_s ** BK_ETA)
        if qd > 1e-9:
            tm0 = math.sqrt(tn_plus*tn_plus + ts*ts) / math.sqrt(qd)
        else:
            tm0 = S_INT
        delta_f_um = (2.0 * gc_nmm / tm0) * 1000.0
        l_cz_um = (EP_M_MPA * gc_nmm / (tm0 * tm0)) * 1000.0

        x_um = node_coords[nid][0]
        b = node_theta_bin[nid]
        if b not in bin_nodes:
            bin_nodes[b] = []
        bin_nodes[b].append((x_um, qd, l_cz_um))

        if qd >= 1.0:
            hits.append((nid, x_um, qd, phi_s, gc_nmm, tm0, delta_f_um, l_cz_um))

    # Process-zone-filtered onset check:
    # Average d_quad over an axial moving window [x_i - l_cz/2, x_i + l_cz/2] inside each meridian bin
    max_qd_cz_avg = 0.0
    cz_filtered_hit = False
    for b, pts in bin_nodes.items():
        pts.sort(key=lambda z: z[0])
        xs = [p[0] for p in pts]
        qds = [p[1] for p in pts]
        lczs = [p[2] for p in pts]
        n_pts = len(pts)
        for i in range(n_pts):
            if qds[i] < 0.7:
                continue
            half_w = 0.5 * lczs[i]
            xc = xs[i]
            win_vals = [qds[j] for j in range(n_pts) if abs(xs[j] - xc) <= half_w]
            if len(win_vals) >= 2:
                avg_qd = sum(win_vals) / float(len(win_vals))
                if avg_qd > max_qd_cz_avg:
                    max_qd_cz_avg = avg_qd
                if avg_qd >= 1.0:
                    cz_filtered_hit = True

    if hits:
        xs_h = [h[1] for h in hits]
        span_um = max(xs_h) - min(xs_h)
        mean_phi_s = sum(h[3] for h in hits) / float(len(hits))
        mean_gc_jm2 = (sum(h[4] for h in hits) / float(len(hits))) * 1000.0
        mean_df_um = sum(h[6] for h in hits) / float(len(hits))
        mean_lcz_um = sum(h[7] for h in hits) / float(len(hits))
        # Also evaluate minimum Gc (most peeling-brittle point among hits)
        min_gc_jm2 = min(h[4] for h in hits) * 1000.0
        span_to_lcz = span_um / mean_lcz_um if mean_lcz_um > 0 else 0.0
        pct_area = (100.0 * len(hits)) / float(len(central_nids))
        # BK propagation severity index: damaged area % amplified by shear/mixed brittleness G_IIc / Gc_BK
        bk_severity = pct_area * (80.0 / mean_gc_jm2)
    else:
        span_um = 0.0
        mean_phi_s = (max_ts**2) / (max(0.0, max_tn)**2 + max_ts**2 + 1e-12)
        mean_gc_jm2 = (G_IC + (G_IIC - G_IC) * (mean_phi_s ** BK_ETA)) * 1000.0
        mean_df_um = 0.0
        mean_lcz_um = (EP_M_MPA * (mean_gc_jm2 * 1e-3) / (S_INT**2)) * 1000.0
        min_gc_jm2 = mean_gc_jm2
        span_to_lcz = 0.0
        pct_area = 0.0
        bk_severity = 0.0

    return {
        'max_qd': max_qd,
        'max_qd_cz_avg': max_qd_cz_avg,
        'cz_filtered_hit': cz_filtered_hit,
        'max_tn': max_tn,
        'max_ts': max_ts,
        'n_hits': len(hits),
        'pct_area': pct_area,
        'span_um': span_um,
        'mean_phi_s': mean_phi_s,
        'mean_gc_jm2': mean_gc_jm2,
        'min_gc_jm2': min_gc_jm2,
        'mean_df_um': mean_df_um,
        'mean_lcz_um': mean_lcz_um,
        'span_to_lcz': span_to_lcz,
        'bk_severity': bk_severity,
    }


def main():
    odbs = sorted(glob.glob(os.path.join(SCRIPT_DIR, "[0-1][0-9]_AR*.odb")))
    print("Running Mixed-Mode BK Fracture Screening on %d ODBs..." % len(odbs))

    rows = []
    for odb_path in odbs:
        t0 = time.time()
        base = os.path.splitext(os.path.basename(odb_path))[0]
        idx_str = base[:2]
        spec = MODEL_SPECS.get(idx_str)
        if not spec:
            continue

        if spec['type'] == 'square':
            area_mm2 = (math.pi * (R_FIBER_UM * 1e-3)**2) / VF
        else:
            area_mm2 = (2.0 * math.pi * (R_FIBER_UM * 1e-3)**2) / VF

        odb = openOdb(odb_path, readOnly=True)
        inst = list(odb.rootAssembly.instances.values())[0]
        step = odb.steps['Compression_Step']

        node_coords = {
            n.label: (float(n.coordinates[0])*1000.0, float(n.coordinates[1])*1000.0, float(n.coordinates[2])*1000.0)
            for n in inst.nodes
        }

        fib_labels = [e.label for e in inst.elements if 'FIBER' in e.sectionCategory.name.upper()]
        mat_labels = [e.label for e in inst.elements if 'MATRIX' in e.sectionCategory.name.upper()]
        fib_set = inst.ElementSetFromElementLabels(name='BK_FIB', elementLabels=fib_labels)
        mat_set = inst.ElementSetFromElementLabels(name='BK_MAT', elementLabels=mat_labels)

        fnodes = set()
        for e in fib_set.elements:
            fnodes.update(e.connectivity)
        mnodes = set()
        for e in mat_set.elements:
            mnodes.update(e.connectivity)
        shared = sorted(list(fnodes.intersection(mnodes)))

        central_nids = set()
        node_normals = {}
        node_theta_bin = {}
        for nid in shared:
            x, y, z = node_coords[nid]
            yw = L_X_UM * (PHI_RAD / math.pi) * (1.0 - math.cos(math.pi * x / L_X_UM))
            dy = y - yw
            rad = math.hypot(dy, z)
            if rad < 4.5:
                central_nids.add(nid)
                node_normals[nid] = (0.0, dy / (rad + 1e-12), z / (rad + 1e-12))
                th = math.degrees(math.atan2(z, dy)) % 360.0
                node_theta_bin[nid] = int(th // 10.0)

        iface_elems = [e.label for e in mat_set.elements if any(n in central_nids for n in e.connectivity)]
        iface_set = inst.ElementSetFromElementLabels(name='BK_IFACE_MAT', elementLabels=iface_elems)

        rf1_hist, lpf_hist = None, None
        for hr in step.historyRegions.values():
            if 'RF1' in hr.historyOutputs:
                rf1_hist = hr.historyOutputs['RF1'].data
            if 'LPF' in hr.historyOutputs:
                lpf_hist = hr.historyOutputs['LPF'].data

        frame_stresses = []
        for f_idx in range(len(step.frames)):
            rf_val = abs(rf1_hist[f_idx][1]) if rf1_hist and f_idx < len(rf1_hist) else 0.0
            lpf_val = lpf_hist[f_idx][1] if lpf_hist and f_idx < len(lpf_hist) else 1.0
            frame_stresses.append((f_idx, rf_val / area_mm2, lpf_val))

        pos_frames = [p for p in frame_stresses if p[2] > 0]
        pk_tuple = max(pos_frames, key=lambda p: p[1])
        pk_f = pk_tuple[0]
        pk_sig = pk_tuple[1]

        pk_res = evaluate_frame_bk(step.frames[pk_f], iface_set, central_nids, node_normals, node_coords, node_theta_bin)

        onset_pt_sig = 0.0
        onset_cz_sig = 0.0
        onset_gc_jm2 = pk_res['mean_gc_jm2']
        onset_lcz_um = pk_res['mean_lcz_um']

        if pk_res['max_qd'] >= 1.0:
            # Scan backwards/forwards across pre-peak frames to catch exact pointwise & process-zone onsets
            for fi in range(1, pk_f + 1):
                if frame_stresses[fi][1] < 0.4 * pk_sig:
                    continue
                res_i = evaluate_frame_bk(step.frames[fi], iface_set, central_nids, node_normals, node_coords, node_theta_bin)
                if onset_pt_sig == 0.0 and res_i['max_qd'] >= 1.0:
                    onset_pt_sig = frame_stresses[fi][1]
                if onset_cz_sig == 0.0 and res_i['cz_filtered_hit']:
                    onset_cz_sig = frame_stresses[fi][1]
                    onset_gc_jm2 = res_i['mean_gc_jm2']
                    onset_lcz_um = res_i['mean_lcz_um']
                if onset_pt_sig > 0.0 and onset_cz_sig > 0.0:
                    break

        odb.close()
        dt = time.time() - t0
        print("Model #%s %-12s | Peak=%6.1f | PT_onset=%6.1f | CZ_onset=%6.1f | Gc_BK=%4.1f J/m2 | Span=%5.1f um (%.1f*lcz) | Sev=%.2f [%.1fs]" % (
            idx_str, spec['name'], pk_sig, onset_pt_sig, onset_cz_sig,
            pk_res['mean_gc_jm2'], pk_res['span_um'], pk_res['span_to_lcz'], pk_res['bk_severity'], dt
        ))

        rows.append({
            'model_id': idx_str,
            'spec_name': spec['name'],
            'orient': spec['orient'],
            'aspect_ratio': spec['ar'],
            'g_y': spec['gy'],
            'g_z': spec['gz'],
            'peak_stress_MPa': round(pk_sig, 1),
            'pt_quad_onset_MPa': round(onset_pt_sig, 1),
            'cz_bk_onset_MPa': round(onset_cz_sig, 1),
            'cz_onset_ratio_pct': round((onset_cz_sig / pk_sig) * 100.0, 1) if onset_cz_sig > 0 else 100.0,
            'peak_max_qd': round(pk_res['max_qd'], 3),
            'peak_max_qd_cz_avg': round(pk_res['max_qd_cz_avg'], 3),
            'peak_tn_MPa': round(pk_res['max_tn'], 1),
            'peak_ts_MPa': round(pk_res['max_ts'], 1),
            'peak_pct_area': round(pk_res['pct_area'], 2),
            'peak_span_um': round(pk_res['span_um'], 1),
            'mean_phi_shear': round(pk_res['mean_phi_s'], 3),
            'mean_Gc_BK_Jm2': round(pk_res['mean_gc_jm2'], 1),
            'min_Gc_BK_Jm2': round(pk_res['min_gc_jm2'], 1),
            'mean_delta_f_um': round(pk_res['mean_df_um'], 3),
            'mean_l_cz_um': round(pk_res['mean_lcz_um'], 2),
            'span_over_l_cz': round(pk_res['span_to_lcz'], 1),
            'bk_severity_index': round(pk_res['bk_severity'], 2),
        })

    out_csv = os.path.join(SCRIPT_DIR, "bk_fracture_screening_summary.csv")
    with open(out_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("\n[SUCCESS] Saved BK fracture screening summary to: %s" % out_csv)


if __name__ == '__main__':
    main()
