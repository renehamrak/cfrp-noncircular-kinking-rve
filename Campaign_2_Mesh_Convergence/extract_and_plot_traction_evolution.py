from odbAccess import openOdb, ELEMENT_NODAL
import os
import shutil
import math
import numpy as np
import matplotlib.pyplot as plt

ARTIFACT_DIR = r'C:\Users\reneh\.gemini\antigravity-ide\brain\843e8547-a588-4cce-816d-26ef1385d3d4'

def save_dual(fig, filename):
    fig.savefig(filename, dpi=300, bbox_inches='tight')
    print("Saved: {}".format(os.path.abspath(filename)))
    if os.path.exists(ARTIFACT_DIR):
        dest = os.path.join(ARTIFACT_DIR, filename)
        shutil.copy2(filename, dest)
        print("Saved to artifacts: {}".format(dest))

def run_evolution():
    odb_path = 'Tril_Tria_Y_Phi3_0_B6_0_M0_24_AR5_0.odb'
    print("Opening ODB: {}".format(odb_path))
    odb = openOdb(odb_path, readOnly=True)
    
    inst = odb.rootAssembly.instances.values()[0]
    mat_elset = inst.elementSets['MATRIX_ELEMENTS']
    fib_elset = inst.elementSets['FIBER_ELEMENTS']
    
    # 1. Interface nodes
    fib_nodes = set()
    for e in fib_elset.elements: fib_nodes.update(e.connectivity)
    mat_nodes = set()
    for e in mat_elset.elements: mat_nodes.update(e.connectivity)
    if_nodes = fib_nodes.intersection(mat_nodes)
    node_coords = {n.label: n.coordinates for n in inst.nodes}
    
    # Midspan parameters
    L_z = 500.0
    beta_rad = math.radians(6.0)
    phi_rad = math.radians(3.0)
    area_t = math.pi * (3.6)**2
    Vf = 0.68
    aspect_ratio = 2.0 / math.sqrt(3.0)
    H = math.sqrt((2.0 * area_t / Vf) / aspect_ratio)
    W = aspect_ratio * H
    c_center = (0.0, H/6.0)
    c_left = (-W/2.0, -H/6.0)
    c_right = (W/2.0, -H/6.0)
    
    # Normal vector reconstruction via hex boundary faces
    hex_faces = [
        (0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1),
        (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)
    ]
    node_normals = {nid: [0.0, 0.0, 0.0] for nid in if_nodes}
    for e in mat_elset.elements:
        c = e.connectivity
        for f_indices in hex_faces:
            fn = [c[idx] for idx in f_indices]
            if all(nid in if_nodes for nid in fn):
                p0 = node_coords[fn[0]]
                p1 = node_coords[fn[1]]
                p3 = node_coords[fn[3]]
                v1 = (p1[0]-p0[0], p1[1]-p0[1], p1[2]-p0[2])
                v2 = (p3[0]-p0[0], p3[1]-p0[1], p3[2]-p0[2])
                nx = v1[1]*v2[2] - v1[2]*v2[1]
                ny = v1[2]*v2[0] - v1[0]*v2[2]
                nz = v1[0]*v2[1] - v1[1]*v2[0]
                area_face = math.sqrt(nx*nx + ny*ny + nz*nz)
                if area_face > 1e-12:
                    inward = (-nx/area_face, -ny/area_face, -nz/area_face)
                    for nid in fn:
                        node_normals[nid][0] += inward[0] * area_face
                        node_normals[nid][1] += inward[1] * area_face
                        node_normals[nid][2] += inward[2] * area_face
                        
    # Center fiber midspan nodes
    midspan_center_nodes = {}
    for nid in if_nodes:
        x_c, y_c, z_c = node_coords[nid]
        shift_x = L_z * (phi_rad / math.pi) * (1.0 - math.cos(math.pi * x_c / L_z))
        y_loc = y_c - shift_x
        z_loc = z_c
        z_unsl = x_c + (y_loc + W/2.0) * math.tan(beta_rad)
        
        d_center = math.hypot(y_loc - c_center[0], z_loc - c_center[1])
        d_left = math.hypot(y_loc - c_left[0], z_loc - c_left[1])
        d_right = math.hypot(y_loc - c_right[0], z_loc - c_right[1])
        if min(d_center, d_left, d_right) == d_center and abs(z_unsl - 247.5) < 0.5:
            # Unit outward normal
            vec = node_normals[nid]
            mag = math.sqrt(vec[0]**2 + vec[1]**2 + vec[2]**2)
            if mag > 1e-12:
                nx, ny, nz = vec[0]/mag, vec[1]/mag, vec[2]/mag
            else:
                nx, ny, nz = 0.0, 0.0, 0.0
            ry = y_loc - c_center[0]
            rz = z_loc - c_center[1]
            if (ny * ry + nz * rz) < 0.0:
                nx, ny, nz = -nx, -ny, -nz
            midspan_center_nodes[nid] = (nx, ny, nz)
            
    print("Found %d center fiber midspan nodes" % len(midspan_center_nodes))
    
    # 2. Select representative frames across the simulation:
    # All early frames (1..20), then spaced frames
    step = odb.steps['Compression']
    num_frames = len(step.frames)
    
    # RF1 history
    rf1_history = []
    for r in step.historyRegions.values():
        if 'RF1' in r.historyOutputs:
            rf1_history = r.historyOutputs['RF1'].data; break
            
    # Sample frame indices: 1 to 20, then every 4 frames up to end
    sampled_indices = list(range(1, min(21, num_frames)))
    for idx in range(24, num_frames, 4):
        if idx not in sampled_indices:
            sampled_indices.append(idx)
    if (num_frames - 1) not in sampled_indices:
        sampled_indices.append(num_frames - 1)
        
    print("Sampling %d frames across loading and softening..." % len(sampled_indices))
    
    evolution_data = []
    for f_idx in sampled_indices:
        frame = step.frames[f_idx]
        t_val = frame.frameValue
        
        # Interpolate RF1 at frame value
        rf_val = 0.0
        min_dt = 1e9
        for pt in rf1_history:
            dt = abs(pt[0] - t_val)
            if dt < min_dt:
                min_dt = dt
                rf_val = pt[1]
                
        # Nodal stress
        s_field = frame.fieldOutputs['S']
        s_mat = s_field.getSubset(region=mat_elset, position=ELEMENT_NODAL)
        
        stress_accum = {nid: [0.0]*6 + [0] for nid in midspan_center_nodes}
        for val in s_mat.values:
            nid = val.nodeLabel
            if nid in stress_accum:
                d = val.data
                for i in range(6): stress_accum[nid][i] += d[i]
                stress_accum[nid][6] += 1
                
        ts_list = []
        tn_list = []
        for nid, norm in midspan_center_nodes.items():
            acc = stress_accum[nid]
            if acc[6] == 0: continue
            s11, s22, s33, s12, s13, s23 = [acc[i]/float(acc[6]) for i in range(6)]
            nx, ny, nz = norm
            tx = s11*nx + s12*ny + s13*nz
            ty = s12*nx + s22*ny + s23*nz
            tz = s13*nx + s23*ny + s33*nz
            
            tn = tx*nx + ty*ny + tz*nz
            t_mag = math.sqrt(tx*tx + ty*ty + tz*tz)
            ts = math.sqrt(max(0.0, t_mag*t_mag - tn*tn))
            
            ts_list.append(ts)
            tn_list.append(tn)
            
        if ts_list:
            max_ts = max(ts_list)
            max_tn = max(tn_list)
            min_tn = min(tn_list)
            evolution_data.append({
                'inc': f_idx,
                't_val': t_val,
                'rf1': rf_val,
                'max_ts': max_ts,
                'max_tn': max_tn,
                'min_tn': min_tn
            })
            print("  Frame %3d (t=%.4f): RF1=%.1f kN | max_ts=%.2f MPa | max_tn=%.2f MPa | min_tn=%.2f MPa" %
                  (f_idx, t_val, abs(rf_val)/1000.0, max_ts, max_tn, min_tn))
                  
    odb.close()
    
    # Save CSV
    csv_out = 'traction_evolution_data.csv'
    with open(csv_out, 'w') as f_csv:
        f_csv.write('Increment,FrameTime,RF1_kN,Max_Tau_s_MPa,Max_Tn_MPa,Min_Tn_MPa\n')
        for r in evolution_data:
            f_csv.write('{},{:.4f},{:.3f},{:.3f},{:.3f},{:.3f}\n'.format(
                r['inc'], r['t_val'], abs(r['rf1'])/1000.0, r['max_ts'], r['max_tn'], r['min_tn']
            ))
    print("Saved traction evolution data to: {}".format(csv_out))
    
    # -------------------------------------------------------------
    # PLOTTING
    # -------------------------------------------------------------
    incs = [r['inc'] for r in evolution_data]
    rf1_kn = [abs(r['rf1'])/1000.0 for r in evolution_data]
    ts = [r['max_ts'] for r in evolution_data]
    tn_max = [r['max_tn'] for r in evolution_data]
    tn_min = [r['min_tn'] for r in evolution_data]
    
    peak_idx = rf1_kn.index(max(rf1_kn))
    peak_inc = incs[peak_idx]
    peak_rf = rf1_kn[peak_idx]
    
    plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
    plt.rcParams['font.family'] = 'sans-serif'
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)
    plt.subplots_adjust(wspace=0.25)
    
    # Panel 1: Global Load Progression
    ax1.plot(incs, rf1_kn, 'o-', color='#1f77b4', linewidth=2.2, markersize=5, label=r'Compressive Load $|RF_1|$')
    ax1.axvline(peak_inc, color='red', linestyle='--', linewidth=1.5, label=f'Increment {peak_inc} (Peak Load, {peak_rf:.1f} kN)')
    ax1.plot(peak_inc, peak_rf, 'ro', markersize=9)
    ax1.annotate(f'Peak Load\nInc {peak_inc} ({peak_rf:.1f} kN)', xy=(peak_inc, peak_rf), xytext=(peak_inc + 4, peak_rf - 7),
                 arrowprops=dict(arrowstyle='->', color='red', lw=1.5), fontsize=10, fontweight='bold', color='red')
    ax1.set_xlabel('Riks Increment Number', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Global Compressive Load $|RF_1|$ [kN]', fontsize=11, fontweight='bold')
    ax1.set_title('(a) Macroscopic Load Progression (Rev4)', fontsize=12, fontweight='bold')
    ax1.grid(True, linestyle=':', alpha=0.6)
    ax1.legend(loc='lower right', fontsize=10)
    
    # Panel 2: Interface Tractions Progression
    ax2.plot(incs, ts, 's-', color='#d62728', linewidth=2.0, markersize=5, label=r'Max Shear Traction $\tau_s$')
    ax2.plot(incs, tn_max, '^-', color='#2ca02c', linewidth=2.0, markersize=5, label=r'Max Peeling Tension $t_n$ ($t_n > 0$)')
    ax2.plot(incs, tn_min, 'v-', color='#9467bd', linewidth=1.8, markersize=5, label=r'Max Normal Compression $t_n$ ($t_n < 0$)')
    
    ax2.axvline(peak_inc, color='red', linestyle='--', linewidth=1.5, label=f'Peak Load (Inc {peak_inc})')
    ax2.plot(peak_inc, ts[peak_idx], 'ro', markersize=8)
    ax2.plot(peak_inc, tn_max[peak_idx], 'ro', markersize=8)
    
    # Find peak peeling tension
    max_peel_idx = tn_max.index(max(tn_max))
    max_peel_inc = incs[max_peel_idx]
    max_peel_val = tn_max[max_peel_idx]
    ax2.annotate(f'Peak Peeling Tension\nInc {max_peel_inc} (+{max_peel_val:.1f} MPa)',
                 xy=(max_peel_inc, max_peel_val), xytext=(max_peel_inc + 5, max_peel_val + 6),
                 arrowprops=dict(arrowstyle='->', color='#2ca02c', lw=1.3), fontsize=9.5, fontweight='bold', color='#2ca02c')
                 
    ax2.set_xlabel('Riks Increment Number', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Interface Tractions [MPa]', fontsize=11, fontweight='bold')
    ax2.set_title('(b) Local Interface Tractions Evolution (Rev4)', fontsize=12, fontweight='bold')
    ax2.grid(True, linestyle=':', alpha=0.6)
    ax2.legend(loc='center right', fontsize=9.5)
    
    fig.suptitle(r'Global Load vs Interface Traction Evolution ($h=0.24\,\mu\mathrm{m}$, Baseline Rev4)',
                 fontsize=13, fontweight='bold', y=0.98)
                 
    save_dual(fig, '13_traction_evolution_vs_increments.png')
    plt.close(fig)
    print("\nSUCCESS: 13_traction_evolution_vs_increments.png generated successfully!")

if __name__ == '__main__':
    run_evolution()
