# ==============================================================================
# Spatial Midspan Traction Extractor (Central + 4 Corner Quarter-Fibers)
#
# Extracts peak-load ELEMENT_NODAL matrix-side Cauchy tractions (tn, ts) along a
# single kink-aligned midspan cross-section (X_mid ~ 250 um) across ALL interface
# nodes (central fiber + 4 corner quarter-fibers) for all 18 Study 1 models.
#
# Output:
#   midspan_spatial_tractions.json
#
# Usage:
#   abaqus python extract_midspan_spatial_maps.py
# ==============================================================================
import os
import glob
import json
import math
import time
from odbAccess import openOdb
from abaqusConstants import ELEMENT_NODAL

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else os.getcwd()
if not os.path.exists(os.path.join(SCRIPT_DIR, "01_AR0_48_Gap_0_350_Z_P1_0_B7_0.odb")):
    SCRIPT_DIR = os.path.join(os.getcwd(), "5_Ideation_Sandbox", "1_Inter_Fiber_Distance_Sensitivity")

L_X_UM = 500.0
R_UM = 3.6
VF = 0.68
PHI_RAD = math.radians(1.0)
BETA_RAD = math.radians(7.0)

MODEL_SPECS = {
    '01': {'name': 'Gap 0.350 Z',  'ar': 0.476, 'gy': 8.661, 'gz': 0.350, 'orient': 'Z',   'type': 'gap',     'debond_MPa': 0.0},
    '02': {'name': 'Gap 0.534 Z',  'ar': 0.499, 'gy': 8.284, 'gz': 0.534, 'orient': 'Z',   'type': 'gap',     'debond_MPa': 0.0},
    '03': {'name': 'Gap 0.720 Z',  'ar': 0.524, 'gy': 7.920, 'gz': 0.720, 'orient': 'Z',   'type': 'gap',     'debond_MPa': 0.0},
    '04': {'name': 'Gap 0.920 Z',  'ar': 0.551, 'gy': 7.548, 'gz': 0.920, 'orient': 'Z',   'type': 'gap',     'debond_MPa': 0.0},
    '05': {'name': 'Gap 1.112 Z',  'ar': 0.577, 'gy': 7.207, 'gz': 1.112, 'orient': 'Z',   'type': 'gap',     'debond_MPa': 0.0},
    '06': {'name': 'Hexagonal Z',  'ar': 0.577, 'gy': 7.202, 'gz': 1.115, 'orient': 'Z',   'type': 'ar',      'debond_MPa': 0.0},
    '07': {'name': 'Morph 1.50 Z', 'ar': 0.667, 'gy': 6.202, 'gz': 1.735, 'orient': 'Z',   'type': 'ar',      'debond_MPa': 0.0},
    '08': {'name': 'Morph 1.25 Z', 'ar': 0.800, 'gy': 5.035, 'gz': 2.588, 'orient': 'Z',   'type': 'ar',      'debond_MPa': 0.0},
    '09': {'name': 'Square',       'ar': 1.000, 'gy': 0.538, 'gz': 0.538, 'orient': 'Iso', 'type': 'square',  'debond_MPa': 1169.6},
    '10': {'name': 'Diamond',      'ar': 1.000, 'gy': 3.743, 'gz': 3.743, 'orient': 'Iso', 'type': 'diamond', 'debond_MPa': 0.0},
    '11': {'name': 'Morph 1.25 Y', 'ar': 1.250, 'gy': 2.588, 'gz': 5.035, 'orient': 'Y',   'type': 'ar',      'debond_MPa': 0.0},
    '12': {'name': 'Morph 1.50 Y', 'ar': 1.500, 'gy': 1.735, 'gz': 6.202, 'orient': 'Y',   'type': 'ar',      'debond_MPa': 0.0},
    '13': {'name': 'Hexagonal Y',  'ar': 1.732, 'gy': 1.115, 'gz': 7.202, 'orient': 'Y',   'type': 'ar',      'debond_MPa': 0.0},
    '14': {'name': 'Gap 1.112 Y',  'ar': 1.733, 'gy': 1.112, 'gz': 7.207, 'orient': 'Y',   'type': 'gap',     'debond_MPa': 0.0},
    '15': {'name': 'Gap 0.920 Y',  'ar': 1.816, 'gy': 0.920, 'gz': 7.548, 'orient': 'Y',   'type': 'gap',     'debond_MPa': 0.0},
    '16': {'name': 'Gap 0.720 Y',  'ar': 1.909, 'gy': 0.720, 'gz': 7.920, 'orient': 'Y',   'type': 'gap',     'debond_MPa': 1095.4},
    '17': {'name': 'Gap 0.534 Y',  'ar': 2.002, 'gy': 0.534, 'gz': 8.284, 'orient': 'Y',   'type': 'gap',     'debond_MPa': 997.8},
    '18': {'name': 'Gap 0.350 Y',  'ar': 2.101, 'gy': 0.350, 'gz': 8.661, 'orient': 'Y',   'type': 'gap',     'debond_MPa': 892.7},
}


def get_y_w_um(x_um):
    return L_X_UM * (PHI_RAD / math.pi) * (1.0 - math.cos(math.pi * x_um / L_X_UM))


def main():
    odbs = sorted(glob.glob(os.path.join(SCRIPT_DIR, "[0-1][0-9]_AR*.odb")))
    print("Extracting midspan spatial maps across %d ODBs..." % len(odbs))

    spatial_db = {}
    for odb_path in odbs:
        t0 = time.time()
        base = os.path.splitext(os.path.basename(odb_path))[0]
        idx_str = base[:2]
        spec = MODEL_SPECS.get(idx_str)
        if not spec:
            continue

        is_square = (spec['type'] == 'square')
        area_mm2 = (math.pi * (R_UM * 1e-3)**2) / VF if is_square else (2.0 * math.pi * (R_UM * 1e-3)**2) / VF

        odb = openOdb(odb_path, readOnly=True)
        inst = list(odb.rootAssembly.instances.values())[0]
        step = odb.steps['Compression_Step']

        node_coords = {
            n.label: (float(n.coordinates[0])*1000.0, float(n.coordinates[1])*1000.0, float(n.coordinates[2])*1000.0)
            for n in inst.nodes
        }

        hy_um = R_UM + spec['gy'] / 2.0
        hz_um = R_UM + spec['gz'] / 2.0

        fib_labels = [e.label for e in inst.elements if 'FIBER' in e.sectionCategory.name.upper()]
        mat_labels = [e.label for e in inst.elements if 'MATRIX' in e.sectionCategory.name.upper()]
        fib_set = inst.ElementSetFromElementLabels(name='SP_FIB', elementLabels=fib_labels)
        mat_set = inst.ElementSetFromElementLabels(name='SP_MAT', elementLabels=mat_labels)

        fnodes = set()
        for e in fib_set.elements:
            fnodes.update(e.connectivity)
        mnodes = set()
        for e in mat_set.elements:
            mnodes.update(e.connectivity)
        shared = sorted(list(fnodes.intersection(mnodes)))

        # Project every shared interface node along the kink plane angle (tan 7 deg) to x_plane_center
        # so we select ONE exact tilted cross-section closest to X = 250.0 um across center + corners
        tan_b = math.tan(BETA_RAD)
        unique_x_planes = sorted(list(set(
            round(node_coords[nid][0] + (node_coords[nid][1] - get_y_w_um(node_coords[nid][0])) * tan_b, 2)
            for nid in shared
            if 235.0 < node_coords[nid][0] < 265.0
        )))
        target_plane_x = min(unique_x_planes, key=lambda xp: abs(xp - 250.0))

        slice_norms = {}
        slice_coords_loc = {}
        for nid in shared:
            x, y, z = node_coords[nid]
            if not (235.0 < x < 265.0):
                continue
            yw = get_y_w_um(x)
            dy_c = y - yw
            xp = x + dy_c * tan_b
            if abs(xp - target_plane_x) > 1.2:
                continue

            rc = math.hypot(dy_c, z)
            if rc < 4.5:
                slice_norms[nid] = (0.0, dy_c / (rc + 1e-12), z / (rc + 1e-12))
                slice_coords_loc[nid] = (z, dy_c, 'center')
            elif not is_square:
                best_c = None
                best_r = 999.0
                for sy in (-1.0, 1.0):
                    for sz in (-1.0, 1.0):
                        dy_k = dy_c - sy * hy_um
                        dz_k = z - sz * hz_um
                        rk = math.hypot(dy_k, dz_k)
                        if rk < best_r:
                            best_r = rk
                            best_c = (dy_k, dz_k, rk)
                if best_r < 4.5:
                    slice_norms[nid] = (0.0, best_c[0] / (best_c[2] + 1e-12), best_c[1] / (best_c[2] + 1e-12))
                    slice_coords_loc[nid] = (z, dy_c, 'corner')

        slice_nids = set(slice_norms.keys())
        iface_elems = [e.label for e in mat_set.elements if any(n in slice_nids for n in e.connectivity)]
        iface_set = inst.ElementSetFromElementLabels(name='SP_IFACE_SLICE', elementLabels=iface_elems)

        rf1_hist, lpf_hist = None, None
        for hr in step.historyRegions.values():
            if 'RF1' in hr.historyOutputs:
                rf1_hist = hr.historyOutputs['RF1'].data
            if 'LPF' in hr.historyOutputs:
                lpf_hist = hr.historyOutputs['LPF'].data

        frame_stresses = []
        for fi in range(len(step.frames)):
            rf_v = abs(rf1_hist[fi][1]) if rf1_hist and fi < len(rf1_hist) else 0.0
            lpf_v = lpf_hist[fi][1] if lpf_hist and fi < len(lpf_hist) else 1.0
            frame_stresses.append((fi, rf_v / area_mm2, lpf_v))

        pos = [p for p in frame_stresses if p[2] > 0]
        pk_f, pk_sig, _ = max(pos, key=lambda p: p[1])

        s_sub = step.frames[pk_f].fieldOutputs['S'].getSubset(region=iface_set, position=ELEMENT_NODAL)
        ns = {nid: [0.0]*6 for nid in slice_nids}
        nc = {nid: 0 for nid in slice_nids}
        for val in s_sub.values:
            nid = val.nodeLabel
            if nid in ns:
                d = val.data
                for k in range(6):
                    ns[nid][k] += float(d[k])
                nc[nid] += 1

        pts = []
        for nid in sorted(slice_nids):
            if nc[nid] == 0:
                continue
            s11, s22, s33, s12, s13, s23 = [v / float(nc[nid]) for v in ns[nid]]
            nx, ny, nz = slice_norms[nid]
            tx = s11*nx + s12*ny + s13*nz
            ty = s12*nx + s22*ny + s23*nz
            tz = s13*nx + s23*ny + s33*nz
            tn = tx*nx + ty*ny + tz*nz
            ts = math.sqrt(max(0.0, tx*tx + ty*ty + tz*tz - tn*tn))
            z_loc, y_loc, ftype = slice_coords_loc[nid]
            pts.append({
                'z': round(z_loc, 4),
                'y': round(y_loc, 4),
                'tn': round(tn, 2),
                'ts': round(ts, 2),
                'type': ftype
            })

        odb.close()
        tns = [p['tn'] for p in pts]
        tss = [p['ts'] for p in pts]
        print("Model #%s %-12s | slice n=%3d | x_plane=%.2f | tn=[%.1f, %.1f] | ts=[%.1f, %.1f] [%.1fs]" % (
            idx_str, spec['name'], len(pts), target_plane_x, min(tns), max(tns), min(tss), max(tss), time.time() - t0))

        spatial_db[idx_str] = {
            'name': spec['name'],
            'ar': spec['ar'],
            'orient': spec['orient'],
            'type': spec['type'],
            'gy': spec['gy'],
            'gz': spec['gz'],
            'hy': round(hy_um, 4),
            'hz': round(hz_um, 4),
            'peak_stress_MPa': round(pk_sig, 1),
            'debond_MPa': spec['debond_MPa'],
            'points': pts
        }

    out_json = os.path.join(SCRIPT_DIR, "midspan_spatial_tractions.json")
    with open(out_json, 'w') as f:
        json.dump(spatial_db, f, indent=2)
    print("\n[SUCCESS] Saved midspan spatial traction maps to: %s" % out_json)


if __name__ == '__main__':
    main()
