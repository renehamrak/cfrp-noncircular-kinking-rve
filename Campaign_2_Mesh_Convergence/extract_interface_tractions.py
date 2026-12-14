"""
extract_interface_tractions.py

Automated extraction of fiber/matrix interface traction forces and stresses
from Abaqus ODB files for 1D wavy misaligned composite unit cells.

Extracts:
  - Normal traction t_n (tension > 0, compression < 0)
  - Longitudinal shear traction tau_long (axial sliding along fiber wavy path)
  - Circumferential shear traction tau_circ (hoop sliding along perimeter)
  - Total resultant shear traction tau_s = sqrt(tau_long^2 + tau_circ^2)
  - Stress tensor components extrapolated from matrix integration points

Can be run via:
  abaqus python extract_interface_tractions.py [optional_odb_filename]
"""

import os
import sys
import glob
import math
import re
from odbAccess import openOdb, ELEMENT_NODAL

def extract_tractions_for_odb(odb_path, target_slice_ratio=0.5):
    base_name = os.path.basename(odb_path).replace('.odb', '')
    print("="*70)
    print("Processing ODB: {}".format(base_name))
    print("="*70)
    
    try:
        odb = openOdb(path=odb_path, readOnly=True)
    except Exception as e:
        print("[ERROR] Could not open ODB {}: {}".format(odb_path, e))
        return None
        
    inst = None
    for name, candidate in odb.rootAssembly.instances.items():
        if 'FIBER_ELEMENTS' in candidate.elementSets:
            inst = candidate
            break
    if inst is None:
        for name, candidate in odb.rootAssembly.instances.items():
            if len(candidate.elements) > 0:
                inst = candidate
                break
                
    if inst is None:
        print("[ERROR] No valid mesh instance found in {}".format(odb_path))
        odb.close()
        return None
    
    # 1. Verify required sets
    if 'FIBER_ELEMENTS' not in inst.elementSets or 'MATRIX_ELEMENTS' not in inst.elementSets:
        print("[ERROR] Required element sets FIBER_ELEMENTS or MATRIX_ELEMENTS missing in {}".format(odb_path))
        odb.close()
        return None
        
    fiber_elset = inst.elementSets['FIBER_ELEMENTS']
    matrix_elset = inst.elementSets['MATRIX_ELEMENTS']
    
    # Identify interface nodes (shared nodes)
    fiber_nodes = set()
    for e in fiber_elset.elements:
        fiber_nodes.update(e.connectivity)
        
    matrix_nodes = set()
    for e in matrix_elset.elements:
        matrix_nodes.update(e.connectivity)
        
    interface_nodes = fiber_nodes.intersection(matrix_nodes)
    print("  -> Interface nodes: {}".format(len(interface_nodes)))
    
    # Coordinate lookup
    node_coords = {n.label: n.coordinates for n in inst.nodes}
    
    # 2. Reconstruct surface normals via matrix element boundary quad faces
    # Hex face definitions in Abaqus C3D8:
    hex_faces = [
        (0, 1, 2, 3), # Face 1
        (4, 7, 6, 5), # Face 2
        (0, 4, 5, 1), # Face 3
        (1, 5, 6, 2), # Face 4
        (2, 6, 7, 3), # Face 5
        (3, 7, 4, 0)  # Face 6
    ]
    
    node_normals = {nid: [0.0, 0.0, 0.0] for nid in interface_nodes}
    num_faces = 0
    
    for e in matrix_elset.elements:
        c = e.connectivity
        for f_indices in hex_faces:
            fn = [c[idx] for idx in f_indices]
            if all(nid in interface_nodes for nid in fn):
                num_faces += 1
                p0 = node_coords[fn[0]]
                p1 = node_coords[fn[1]]
                p3 = node_coords[fn[3]]
                v1 = (p1[0]-p0[0], p1[1]-p0[1], p1[2]-p0[2])
                v2 = (p3[0]-p0[0], p3[1]-p0[1], p3[2]-p0[2])
                # Outward face normal to matrix element
                nx = v1[1]*v2[2] - v1[2]*v2[1]
                ny = v1[2]*v2[0] - v1[0]*v2[2]
                nz = v1[0]*v2[1] - v1[1]*v2[0]
                area = math.sqrt(nx*nx + ny*ny + nz*nz)
                if area > 1e-12:
                    # Inward to matrix = outward from fiber into matrix
                    inward_norm = (-nx/area, -ny/area, -nz/area)
                    for nid in fn:
                        node_normals[nid][0] += inward_norm[0] * area
                        node_normals[nid][1] += inward_norm[1] * area
                        node_normals[nid][2] += inward_norm[2] * area
                        
    # Model parameters for wavy shift and geometry
    L_z = 500.0
    phi_rad = math.radians(3.0)
    area_t = math.pi * (3.6)**2
    Vf = 0.68
    aspect_ratio = 2.0 / math.sqrt(3.0)
    rve_area = 2.0 * area_t / Vf
    H = math.sqrt(rve_area / aspect_ratio) # 10.1838 um
    W = aspect_ratio * H # 11.7593 um
    x_target = target_slice_ratio * L_z
    
    c_center = (0.0, H/6.0)
    c_left = (-W/2.0, -H/6.0)
    c_right = (W/2.0, -H/6.0)

    # Normalize and orient normals strictly OUTWARD from fiber into matrix
    for nid in interface_nodes:
        vec = node_normals[nid]
        mag = math.sqrt(vec[0]**2 + vec[1]**2 + vec[2]**2)
        if mag > 1e-12:
            nx, ny, nz = vec[0]/mag, vec[1]/mag, vec[2]/mag
        else:
            nx, ny, nz = 0.0, 0.0, 0.0
            
        coords = node_coords[nid]
        x_c, y_c, z_c = coords
        shift_x = L_z * (phi_rad / math.pi) * (1.0 - math.cos(math.pi * x_c / L_z))
        y_loc = y_c - shift_x
        z_loc = z_c
        
        # Determine closest fiber center
        d_center = math.hypot(y_loc - c_center[0], z_loc - c_center[1])
        d_left = math.hypot(y_loc - c_left[0], z_loc - c_left[1])
        d_right = math.hypot(y_loc - c_right[0], z_loc - c_right[1])
        min_d = min(d_center, d_left, d_right)
        
        if min_d == d_center:
            fc = c_center
        elif min_d == d_left:
            fc = c_left
        else:
            fc = c_right
            
        ry = y_loc - fc[0]
        rz = z_loc - fc[1]
        
        # Outward normal into matrix must point away from fiber center
        if (ny * ry + nz * rz) < 0.0:
            nx, ny, nz = -nx, -ny, -nz
        node_normals[nid] = (nx, ny, nz)
            
    print("  -> Interface quad faces: {}".format(num_faces))
    
    # 3. Locate Step & Peak Load Frame
    if 'Compression' not in odb.steps:
        print("[ERROR] Step 'Compression' not found in {}".format(odb_path))
        odb.close()
        return None
        
    step = odb.steps['Compression']
    
    rp_reg = None
    for k in step.historyRegions.keys():
        if 'RF1' in step.historyRegions[k].historyOutputs:
            rp_reg = k
            break
            
    peak_frame_idx = len(step.frames) - 1
    best_rf1 = 0.0
    best_time = 0.0
    
    if rp_reg:
        rf1_data = step.historyRegions[rp_reg].historyOutputs['RF1'].data
        min_rf = 0.0
        for t_val, rf_val in rf1_data:
            if rf_val < min_rf:
                min_rf = rf_val
                best_time = t_val
        best_rf1 = min_rf
        
        min_dt = 1e9
        for f_idx, f in enumerate(step.frames):
            dt = abs(f.frameValue - best_time)
            if dt < min_dt:
                min_dt = dt
                peak_frame_idx = f_idx
        print("  -> Peak Load RF1 = {:.2f} N at time = {:.4f} (Frame {})".format(best_rf1, best_time, peak_frame_idx))
    else:
        print("  -> RF1 history missing. Using final frame (Frame {})".format(peak_frame_idx))
        
    frame = step.frames[peak_frame_idx]
    
    # 4. Stress field extraction from matrix elements (extrapolated to nodes)
    s_field = frame.fieldOutputs['S']
    s_mat_nodal = s_field.getSubset(region=matrix_elset, position=ELEMENT_NODAL)
    
    stress_accum = {nid: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0] for nid in interface_nodes}
    for val in s_mat_nodal.values:
        nid = val.nodeLabel
        if nid in stress_accum:
            d = val.data
            acc = stress_accum[nid]
            for i in range(6):
                acc[i] += d[i]
            acc[6] += 1
            
    # 5. Evaluate Tractions and Decompose into Local Basis
    results_all_nodes = []
    
    beta_rad = math.radians(6.0) # Nominal kink angle for unslanting
    
    for nid in interface_nodes:
        acc = stress_accum[nid]
        count = acc[6]
        if count == 0:
            continue
            
        s11, s22, s33, s12, s13, s23 = [acc[i]/float(count) for i in range(6)]
        nx, ny, nz = node_normals[nid]
        
        # Traction vector t = sigma . n
        tx = s11*nx + s12*ny + s13*nz
        ty = s12*nx + s22*ny + s23*nz
        tz = s13*nx + s23*ny + s33*nz
        
        # Normal traction tn = t . n
        tn = tx*nx + ty*ny + tz*nz
        
        # Total traction magnitude and shear magnitude
        t_mag = math.sqrt(tx*tx + ty*ty + tz*tz)
        ts_sq = max(0.0, t_mag*t_mag - tn*tn)
        ts = math.sqrt(ts_sq)
        
        # Local longitudinal tangent along wavy extrusion
        coords = node_coords[nid] # (X, Y, Z)
        x_c, y_c, z_c = coords
        dY_dX = phi_rad * math.sin(math.pi * x_c / L_z)
        t_long_unnorm = (1.0, dY_dX, 0.0)
        mag_long = math.sqrt(1.0 + dY_dX**2)
        tz_unit = (t_long_unnorm[0]/mag_long, t_long_unnorm[1]/mag_long, 0.0)
        
        # Project t_long tangent orthogonal to normal n: t_z_proj = t_z - (t_z . n) n
        dot_zn = tz_unit[0]*nx + tz_unit[1]*ny + tz_unit[2]*nz
        tz_ortho = (tz_unit[0] - dot_zn*nx, tz_unit[1] - dot_zn*ny, tz_unit[2] - dot_zn*nz)
        mag_tzo = math.sqrt(tz_ortho[0]**2 + tz_ortho[1]**2 + tz_ortho[2]**2)
        if mag_tzo > 1e-6:
            tz_dir = (tz_ortho[0]/mag_tzo, tz_ortho[1]/mag_tzo, tz_ortho[2]/mag_tzo)
        else:
            tz_dir = (1.0, 0.0, 0.0)
            
        # Circumferential tangent t_theta = n x t_z
        ttheta_dir = (
            ny*tz_dir[2] - nz*tz_dir[1],
            nz*tz_dir[0] - nx*tz_dir[2],
            nx*tz_dir[1] - ny*tz_dir[0]
        )
        
        # Resolved shear components
        tau_long = tx*tz_dir[0] + ty*tz_dir[1] + tz*tz_dir[2]
        tau_circ = tx*ttheta_dir[0] + ty*ttheta_dir[1] + tz*ttheta_dir[2]
        
        # Cross-section unshifted local coordinates
        shift_x = L_z * (phi_rad / math.pi) * (1.0 - math.cos(math.pi * x_c / L_z))
        y_loc = y_c - shift_x
        z_loc = z_c
        
        # Classify fiber: Center fiber vs boundary half-fibers by nearest fiber center
        d_center = math.hypot(y_loc - c_center[0], z_loc - c_center[1])
        d_left = math.hypot(y_loc - c_left[0], z_loc - c_left[1])
        d_right = math.hypot(y_loc - c_right[0], z_loc - c_right[1])
        is_center_fiber = (min(d_center, d_left, d_right) == d_center)
        
        theta_deg = (math.degrees(math.atan2(z_loc - c_center[1], y_loc - c_center[0]))) % 360.0 if is_center_fiber else 0.0
        
        # Unslanted slice position
        z_unslanted = x_c + (y_loc + W/2.0) * math.tan(beta_rad)
        
        record = {
            'node_id': nid,
            'is_center_fiber': is_center_fiber,
            'theta_deg': theta_deg,
            't_n': tn,
            'tau_s': ts,
            'tau_long': tau_long,
            'tau_circ': tau_circ,
            't_mag': t_mag,
            'X': x_c,
            'Y': y_c,
            'Z': z_c,
            'Y_loc': y_loc,
            'Z_loc': z_loc,
            'z_unslanted': z_unslanted,
            'S11': s11, 'S22': s22, 'S33': s33,
            'S12': s12, 'S13': s13, 'S23': s23
        }
        results_all_nodes.append(record)
        
    # Find exact unique slice closest to target midspan (X ~ 250 um)
    center_nodes_all = [r for r in results_all_nodes if r['is_center_fiber']]
    unique_slices = sorted(list(set([round(r['z_unslanted'], 1) for r in center_nodes_all])))
    best_slice_val = min(unique_slices, key=lambda val: abs(val - x_target))
    
    midspan_results = [r for r in center_nodes_all if abs(r['z_unslanted'] - best_slice_val) < 0.5]
    midspan_results.sort(key=lambda r: r['theta_deg'])
    print("  -> Extracted {} center-fiber nodes at exact mid-span slice (z_slice = {:.2f} um)".format(len(midspan_results), best_slice_val))
    
    # 6. Save CSV Outputs
    csv_midspan = base_name + '_interface_tractions_midspan.csv'
    with open(csv_midspan, 'w') as f_csv:
        f_csv.write('Theta_deg,t_n_MPa,tau_s_MPa,tau_long_MPa,tau_circ_MPa,t_mag_MPa,X_um,Y_loc_um,Z_loc_um,S11,S22,S33,S12,S13,S23\n')
        for r in midspan_results:
            f_csv.write('{:.2f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.3f},{:.3f},{:.3f},{:.3f},{:.3f},{:.3f},{:.3f},{:.3f},{:.3f}\n'.format(
                r['theta_deg'], r['t_n'], r['tau_s'], r['tau_long'], r['tau_circ'], r['t_mag'],
                r['X'], r['Y_loc'], r['Z_loc'],
                r['S11'], r['S22'], r['S33'], r['S12'], r['S13'], r['S23']
            ))
    print("  -> Saved midspan tractions to: {}".format(csv_midspan))
    
    odb.close()
    
    # Compute summary metrics
    max_tn_tension = max([r['t_n'] for r in midspan_results]) if midspan_results else 0.0
    min_tn_compression = min([r['t_n'] for r in midspan_results]) if midspan_results else 0.0
    max_tau_s = max([r['tau_s'] for r in midspan_results]) if midspan_results else 0.0
    max_tau_long = max([abs(r['tau_long']) for r in midspan_results]) if midspan_results else 0.0
    
    return {
        'model_name': base_name,
        'num_nodes': len(midspan_results),
        'max_tn_tension': max_tn_tension,
        'min_tn_compression': min_tn_compression,
        'max_tau_s': max_tau_s,
        'max_tau_long': max_tau_long,
        'peak_rf1': best_rf1,
        'peak_time': best_time
    }

def main():
    if len(sys.argv) > 1 and sys.argv[1].endswith('.odb'):
        odb_files = [sys.argv[1]]
    else:
        odb_files = sorted(glob.glob('Tril_Tria_Y_*.odb'))
        
    if not odb_files:
        print("[ERROR] No ODB files found matching 'Tril_Tria_Y_*.odb'")
        return
        
    print("\n" + "="*70)
    print(" BATCH INTERFACE TRACTION EXTRACTION ({} ODBs)".format(len(odb_files)))
    print("="*70)
    
    summaries = []
    for odb_path in odb_files:
        summary = extract_tractions_for_odb(odb_path)
        if summary:
            summaries.append(summary)
            
    summary_file = 'interface_tractions_summary.csv'
    with open(summary_file, 'w') as f_sum:
        f_sum.write('Model_Name,Num_Nodes,Peak_RF1_N,Max_Tn_Tension_MPa,Min_Tn_Compression_MPa,Max_Tau_s_MPa,Max_Tau_Long_MPa\n')
        for s in summaries:
            f_sum.write('{},{},{:.2f},{:.3f},{:.3f},{:.3f},{:.3f}\n'.format(
                s['model_name'], s['num_nodes'], s['peak_rf1'],
                s['max_tn_tension'], s['min_tn_compression'],
                s['max_tau_s'], s['max_tau_long']
            ))
    print("\n[SUCCESS] All ODB interface tractions extracted. Master summary saved to: {}".format(summary_file))

if __name__ == '__main__':
    main()
