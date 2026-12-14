"""
extract_single_circular_odb.py

Extracts 3D fiber-matrix interface mesh coordinates, triangle connectivity,
and increment-by-increment traction fields (t_n, tau_s, tau_long, tau_circ, |t|)
from a Circular Comparison ODB file for interactive 3D WebGL visualization.

Usage:
  abaqus python extract_single_circular_odb.py <odb_path> <model_id> <packing> <config> <phi_deg> <beta_deg> <out_js_path> [max_inc]
"""

import os
import sys
import math
import json
import time
from odbAccess import openOdb, ELEMENT_NODAL

def extract_circular_model(odb_path, model_id, packing, config, phi_deg, beta_deg, out_js_path, max_inc=26):
    t0 = time.time()
    print("="*70)
    print("Extracting Circular Model: {}".format(model_id))
    print("ODB: {}".format(odb_path))
    print("Packing: {}, Config: {}, Phi: {} deg, Beta: {} deg".format(packing, config, phi_deg, beta_deg))
    print("="*70)

    if not os.path.exists(odb_path):
        print("[ERROR] ODB not found: {}".format(odb_path))
        sys.exit(1)

    odb = openOdb(odb_path, readOnly=True)
    inst = None
    for candidate in odb.rootAssembly.instances.values():
        if any('FIBER' in k.upper() for k in candidate.elementSets.keys()):
            inst = candidate
            break
    if inst is None:
        inst = list(odb.rootAssembly.instances.values())[0]

    # Scale circular model coordinates in mm -> scale to um (x1000)
    scale_coord = 1000.0
    node_dict = {n.label: (float(n.coordinates[0])*scale_coord,
                           float(n.coordinates[1])*scale_coord,
                           float(n.coordinates[2])*scale_coord) for n in inst.nodes}

    # Identify true fiber & matrix elements using sectionCategory
    # (Fixes missing corner fibers in Hexagonal models where manual elementSets omitted 2 corners)
    fib_labels = [e.label for e in inst.elements if 'FIBER' in e.sectionCategory.name.upper()]
    mat_labels = [e.label for e in inst.elements if 'MATRIX' in e.sectionCategory.name.upper()]

    if not fib_labels and 'ALL_FIBER' in inst.elementSets:
        fib_labels = [e.label for e in inst.elementSets['ALL_FIBER'].elements]
    if not mat_labels and 'ALL_MATRIX' in inst.elementSets:
        mat_labels = [e.label for e in inst.elementSets['ALL_MATRIX'].elements]

    fib_set = inst.ElementSetFromElementLabels(name='AUTO_TRUE_FIBER', elementLabels=fib_labels)
    mat_set = inst.ElementSetFromElementLabels(name='AUTO_TRUE_MATRIX', elementLabels=mat_labels)

    fnodes = set()
    for e in fib_set.elements: fnodes.update(e.connectivity)
    mnodes = set()
    for e in mat_set.elements: mnodes.update(e.connectivity)
    inodes = sorted(list(fnodes.intersection(mnodes)))
    inode_set = set(inodes)
    node_to_idx = {nid: idx for idx, nid in enumerate(inodes)}

    # Direct label dictionary lookup (Fixes 31,690 node label mismatches in Circ_Squa and others)
    node_coords = {nid: node_dict[nid] for nid in inodes}

    L_x = 500.0 # um
    phi_rad = math.radians(phi_deg)

    # Unit cell bounding box at X=0 to compute cross-sectional area
    x0_nodes = [node_dict[nid] for nid in mnodes if abs(node_dict[nid][0]) < 1.0]
    if x0_nodes:
        y_all = [p[1] for p in x0_nodes]
        z_all = [p[2] for p in x0_nodes]
        w_box = max(y_all) - min(y_all)
        h_box = max(z_all) - min(z_all)
        cell_area_mm2 = (w_box * h_box) * 1e-6
    else:
        # Fallback based on packing
        if packing == 'Square':
            cell_area_mm2 = (math.pi * 3.6**2 / 0.68) * 1e-6
        else:
            cell_area_mm2 = 2.0 * (math.pi * 3.6**2 / 0.68) * 1e-6

    # Quad face normals & triangles
    hex_faces = [
        (0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1),
        (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)
    ]
    wedge_faces = [(0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)]

    node_normals = {nid: [0.0, 0.0, 0.0] for nid in inodes}
    triangles = []

    for e in mat_set.elements:
        c = e.connectivity
        flist = hex_faces if len(c) == 8 else (wedge_faces if len(c) == 6 else [])
        for f_indices in flist:
            fn = [c[idx] for idx in f_indices]
            if all(nid in inode_set for nid in fn):
                i0, i1, i2, i3 = [node_to_idx[nid] for nid in fn]
                triangles.append(i0)
                triangles.append(i1)
                triangles.append(i2)
                triangles.append(i0)
                triangles.append(i2)
                triangles.append(i3)

                p0 = node_coords[fn[0]]
                p1 = node_coords[fn[1]]
                p3 = node_coords[fn[3]]
                v1 = (p1[0]-p0[0], p1[1]-p0[1], p1[2]-p0[2])
                v2 = (p3[0]-p0[0], p3[1]-p0[1], p3[2]-p0[2])
                nx = v1[1]*v2[2] - v1[2]*v2[1]
                ny = v1[2]*v2[0] - v1[0]*v2[2]
                nz = v1[0]*v2[1] - v1[1]*v2[0]
                area = math.sqrt(nx*nx + ny*ny + nz*nz)
                if area > 1e-12:
                    inward_norm = (-nx/area, -ny/area, -nz/area)
                    for nid in fn:
                        node_normals[nid][0] += inward_norm[0] * area
                        node_normals[nid][1] += inward_norm[1] * area
                        node_normals[nid][2] += inward_norm[2] * area

    # Normalize node normals and compute tangent basis
    norm_list = []
    tlong_list = []
    tcirc_list = []

    is_wavy_z = (config == 'Z' or 'Hexa_Z' in model_id)

    for nid in inodes:
        vec = node_normals[nid]
        mag = math.sqrt(vec[0]**2 + vec[1]**2 + vec[2]**2)
        nx, ny, nz = (vec[0]/mag, vec[1]/mag, vec[2]/mag) if mag > 1e-12 else (0.0, 1.0, 0.0)
        norm_list.append((nx, ny, nz))

        xc = node_coords[nid][0]
        slope = phi_rad * math.sin(math.pi * xc / L_x)
        mag_s = math.sqrt(1.0 + slope**2)
        if is_wavy_z:
            tc = (1.0/mag_s, 0.0, slope/mag_s)
        else:
            tc = (1.0/mag_s, slope/mag_s, 0.0)

        dot_tn = tc[0]*nx + tc[1]*ny + tc[2]*nz
        tx_raw = tc[0] - dot_tn*nx
        ty_raw = tc[1] - dot_tn*ny
        tz_raw = tc[2] - dot_tn*nz
        mag_t = math.sqrt(tx_raw**2 + ty_raw**2 + tz_raw**2)
        if mag_t > 1e-6:
            tl = (tx_raw/mag_t, ty_raw/mag_t, tz_raw/mag_t)
        else:
            tl = (1.0, 0.0, 0.0)
        tlong_list.append(tl)

        tc_x = ny*tl[2] - nz*tl[1]
        tc_y = nz*tl[0] - nx*tl[2]
        tc_z = nx*tl[1] - ny*tl[0]
        tcirc_list.append((tc_x, tc_y, tc_z))

    step = list(odb.steps.values())[0]

    # Find peak RF1 from history output
    rp_key = None
    for k in step.historyRegions.keys():
        if 'RF1' in step.historyRegions[k].historyOutputs:
            rp_key = k
            break

    rf1_history = []
    peak_frame_idx = 0
    min_rf1 = 0.0
    if rp_key:
        rf1_history = step.historyRegions[rp_key].historyOutputs['RF1'].data
        for idx, (t, rf) in enumerate(rf1_history):
            if rf < min_rf1:
                min_rf1 = rf
                peak_frame_idx = idx

    peak_macro_stress = abs(min_rf1) / cell_area_mm2 if cell_area_mm2 > 0 else 0.0
    print("Found peak at frame {} (RF1 = {:.4f} N, Peak Macro Stress = {:.1f} MPa)".format(
        peak_frame_idx, min_rf1, peak_macro_stress
    ))

    # Extract increments up to min(total_frames, max(max_inc, peak_frame_idx + 3))
    # But do not exceed max_inc if user requested 0..26
    target_max_frame = min(len(step.frames) - 1, max(max_inc, peak_frame_idx + 3))
    # To keep files lightweight, we extract frames 0, 1, 2, ..., target_max_frame
    frames_to_extract = list(range(target_max_frame + 1))
    print("Extracting {} frames (0 to {})...".format(len(frames_to_extract), target_max_frame))

    increments_data = []

    for f_idx in frames_to_extract:
        frame = step.frames[f_idx]
        t_val = round(frame.frameValue, 5)

        # Match RF1
        rf_val = 0.0
        if f_idx < len(rf1_history):
            rf_val = rf1_history[f_idx][1]
        macro_stress = abs(rf_val) / cell_area_mm2 if cell_area_mm2 > 0 else 0.0

        s_field = frame.fieldOutputs['S']
        s_mat = s_field.getSubset(region=mat_set, position=ELEMENT_NODAL)
        stress_accum = {nid: [0.0]*6 + [0] for nid in inodes}

        for val in s_mat.values:
            nid = val.nodeLabel
            if nid in inode_set:
                d = val.data
                acc = stress_accum[nid]
                acc[0] += d[0]
                acc[1] += d[1]
                acc[2] += d[2]
                acc[3] += d[3]
                acc[4] += d[4]
                acc[5] += d[5]
                acc[6] += 1

        tn_arr = []
        ts_arr = []
        tlong_arr = []
        tcirc_arr = []
        tmag_arr = []

        for idx, nid in enumerate(inodes):
            acc = stress_accum[nid]
            if acc[6] == 0:
                tn_arr.append(0.0); ts_arr.append(0.0); tlong_arr.append(0.0); tcirc_arr.append(0.0); tmag_arr.append(0.0)
                continue
            cnt = float(acc[6])
            s11, s22, s33, s12, s13, s23 = [acc[i]/cnt for i in range(6)]
            nx, ny, nz = norm_list[idx]
            lx, ly, lz = tlong_list[idx]
            cx, cy, cz = tcirc_list[idx]

            tx = s11*nx + s12*ny + s13*nz
            ty = s12*nx + s22*ny + s23*nz
            tz = s13*nx + s23*ny + s33*nz

            tn = tx*nx + ty*ny + tz*nz
            t_long = tx*lx + ty*ly + tz*lz
            t_circ = tx*cx + ty*cy + tz*cz
            ts = math.sqrt(t_long**2 + t_circ**2)
            t_mag = math.sqrt(tx*tx + ty*ty + tz*tz)

            tn_arr.append(round(tn, 2))
            ts_arr.append(round(ts, 2))
            tlong_arr.append(round(t_long, 2))
            tcirc_arr.append(round(t_circ, 2))
            tmag_arr.append(round(t_mag, 2))

        increments_data.append({
            'inc': f_idx,
            'time': t_val,
            'rf1': round(rf_val, 4),
            'macro_stress': round(macro_stress, 1),
            'max_ts': max(ts_arr) if ts_arr else 0.0,
            'max_tn': max(tn_arr) if tn_arr else 0.0,
            'min_tn': min(tn_arr) if tn_arr else 0.0,
            'tn': tn_arr,
            'ts': ts_arr,
            'tlong': tlong_arr,
            'tcirc': tcirc_arr,
            'tmag': tmag_arr
        })

    odb.close()

    xs = [round(node_coords[nid][0], 1) for nid in inodes]
    ys = [round(node_coords[nid][1], 2) for nid in inodes]
    zs = [round(node_coords[nid][2], 2) for nid in inodes]

    model_payload = {
        'model_id': model_id,
        'packing': packing,
        'config': config,
        'phi_deg': phi_deg,
        'beta_deg': beta_deg,
        'peak_frame': peak_frame_idx,
        'peak_macro_stress': round(peak_macro_stress, 1),
        'n_nodes': len(inodes),
        'n_triangles': len(triangles) // 3,
        'x': xs,
        'y': ys,
        'z': zs,
        'triangles': triangles,
        'increments': increments_data
    }

    out_dir = os.path.dirname(out_js_path)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir)

    with open(out_js_path, 'w') as f:
        f.write("window.MODEL_DATA_REGISTRY = window.MODEL_DATA_REGISTRY || {};\n")
        f.write("window.MODEL_DATA_REGISTRY['{}'] = ".format(model_id) + json.dumps(model_payload) + ";\n")
        f.write("window.CURRENT_MODEL_DATA = window.MODEL_DATA_REGISTRY['{}'];\n".format(model_id))

    sz_mb = os.path.getsize(out_js_path) / (1024.0 * 1024.0)
    dt = time.time() - t0
    print("SUCCESS: Extracted {} frames in {:.2f} s. Nodes: {}, Triangles: {}. File: {} ({:.2f} MB)".format(
        len(increments_data), dt, len(inodes), len(triangles)//3, out_js_path, sz_mb
    ))
    return True

if __name__ == '__main__':
    if len(sys.argv) < 8:
        print("Usage: abaqus python extract_single_circular_odb.py <odb_path> <model_id> <packing> <config> <phi_deg> <beta_deg> <out_js_path> [max_inc]")
        sys.exit(1)

    odb_p = sys.argv[1]
    m_id = sys.argv[2]
    pack = sys.argv[3]
    cfg = sys.argv[4]
    p_deg = float(sys.argv[5])
    b_deg = float(sys.argv[6])
    out_js = sys.argv[7]
    m_inc = int(sys.argv[8]) if len(sys.argv) > 8 else 26

    extract_circular_model(odb_p, m_id, pack, cfg, p_deg, b_deg, out_js, m_inc)

