# ==============================================================================
# Postprocess_Merge_Results.py (Kink_Band_Angle_Study_rev2)
# Non-destructive merger for Phi=5.0 and Phi=10.0 high-resolution Beta sweeps.
# Run with: abaqus python Postprocess_Merge_Results.py
# ==============================================================================
from odbAccess import openOdb
from abaqusConstants import *
import math
import sys
import csv
import os

target_sweep_matrix = {
    5.0: [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 20.0, 25.0, 30.0],
    10.0: [0.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 25.0, 30.0]
}

vol_f = 0.60
vol_m = 0.40
r = 0.0072 / 2.0
a = math.sqrt((math.pi * r**2) / vol_f)
area = a * a
L = 0.5       

E_matrix = 3000.0  
nu_m = 0.356        
G_m = E_matrix / (2.0 * (1.0 + nu_m))

E_fiber = 105000.0 
nu_f = 0.263        
G_f = E_fiber / (2.0 * (1.0 + nu_f))

# Using the consistent G_composite formula matching rev2
G_composite = (G_m * G_f) / ((nu_f * G_m) + (nu_m * G_f))

new_data = {}

print("==================================================================")
print(" Scanning and Extracting Data for Available High-Res Models...")
print("==================================================================")

for phi, specific_beta_list in target_sweep_matrix.items():
    for beta in specific_beta_list:
        phi_str = str(phi).replace('.', '_')
        beta_str = str(beta).replace('.', '_')
        
        # Check standard rev2 naming convention first, with fallback to Sim_CircSq
        candidates = [
            'FinalModel_Remeshed_{}deg_Beta{}.odb'.format(phi_str, beta_str),
            'Sim_CircSq_{}deg_Beta{}.odb'.format(phi_str, beta_str)
        ]
        
        odb_name = None
        for c in candidates:
            if os.path.exists(c):
                odb_name = c
                break
                
        tag = 'Phi{}_Beta{}'.format(phi_str, beta_str)
        
        if not odb_name:
            continue
            
        print("  [+] Extracting from: {}".format(odb_name))
        sys.stdout.flush()
        try:
            odb = openOdb(path=odb_name, readOnly=True)
            step = odb.steps['Compression_Step']
            
            rf_data = None
            for reg in step.historyRegions.values():
                if 'RF1' in reg.historyOutputs:
                    rf_data = reg.historyOutputs['RF1'].data
                    break
                    
            if not rf_data:
                print("      -> No RF1 history found in {}. Skipping.".format(odb_name))
                odb.close()
                continue
                
            rp_set_name = [k for k in odb.rootAssembly.nodeSets.keys() if 'RP_LOAD' in k.upper()][0]
            rp_set = odb.rootAssembly.nodeSets[rp_set_name]
            
            inst_name = [k for k in odb.rootAssembly.instances.keys() if 'COMPOSITE' in k.upper()][0]
            inst = odb.rootAssembly.instances[inst_name]
            
            phi_rad = math.radians(phi)
            y_tgt_1 = L * (phi_rad / math.pi) * (1.0 - math.cos(math.pi * 0.20 / L))
            y_tgt_2 = L * (phi_rad / math.pi) * (1.0 - math.cos(math.pi * 0.30 / L))
            
            best_n1, best_n2 = None, None
            min_d1, min_d2 = 999.0, 999.0
            
            for n in inst.nodes:
                x, y, z = n.coordinates
                d1 = math.sqrt((x - 0.20)**2 + (y - y_tgt_1)**2 + z**2)
                if d1 < min_d1: min_d1, best_n1 = d1, n
                d2 = math.sqrt((x - 0.30)**2 + (y - y_tgt_2)**2 + z**2)
                if d2 < min_d2: min_d2, best_n2 = d2, n
                
            tracked_nodes_set = inst.NodeSetFromNodeLabels(name='TRACK_NODES_SET', nodeLabels=(best_n1.label, best_n2.label))
            
            run_results = []
            for i, frame in enumerate(step.frames):
                if i >= len(rf_data): break
                try:
                    lpf = frame.frameValue
                    u1_rp = frame.fieldOutputs['U'].getSubset(region=rp_set).values[0].data[0]
                    strain = abs(u1_rp / L)
                    rf1 = rf_data[i][1]
                    norm_stress = (-rf1 / area) / G_composite
                    
                    u_vals = frame.fieldOutputs['U'].getSubset(region=tracked_nodes_set).values
                    u1_vec, u2_vec = None, None
                    for val in u_vals:
                        if val.nodeLabel == best_n1.label: u1_vec = val.data
                        elif val.nodeLabel == best_n2.label: u2_vec = val.data
                        
                    curr_x1 = best_n1.coordinates[0] + u1_vec[0]
                    curr_y1 = best_n1.coordinates[1] + u1_vec[1]
                    curr_x2 = best_n2.coordinates[0] + u2_vec[0]
                    curr_y2 = best_n2.coordinates[1] + u2_vec[1]
                    
                    angle_rad = math.atan2(curr_y2 - curr_y1, curr_x2 - curr_x1)
                    angle_deg = abs(math.degrees(angle_rad))
                    
                    run_results.append([lpf, strain, norm_stress, angle_deg])
                except Exception:
                    pass
                    
            new_data[tag] = run_results
            odb.close()
            print("      -> Done ({} frames)".format(len(run_results)))
            sys.stdout.flush()
        except Exception as e:
            print("      -> Error processing {}: {}".format(odb_name, e))
            sys.stdout.flush()

if not new_data:
    print("\nNo new completed ODB files found yet to merge.")
    sys.exit(0)

# ==============================================================================
# NON-DESTRUCTIVE CSV MERGE
# ==============================================================================
csv_file = 'Master_Parametric_Sweep_Results.csv'
existing_headers = []
existing_rows = []

if os.path.exists(csv_file):
    with open(csv_file, 'r') as f:
        reader = csv.reader(f)
        try:
            existing_headers = next(reader)
        except StopIteration:
            existing_headers = []
        for row in reader:
            existing_rows.append(row)
    print("\nLoaded existing dataset: {} rows, {} columns".format(len(existing_rows), len(existing_headers)))
else:
    print("\nCreating new dataset file: {}".format(csv_file))

# Build column structure
merged_headers = list(existing_headers)
new_col_indices = {}

for tag in sorted(new_data.keys()):
    cols = ['LPF_'+tag, 'Strain_'+tag, 'NormStress_'+tag, 'FiberAngle_'+tag]
    for c in cols:
        if c not in merged_headers:
            merged_headers.append(c)
            new_col_indices[c] = len(merged_headers) - 1
        else:
            new_col_indices[c] = merged_headers.index(c)

# Determine required number of rows
max_rows = len(existing_rows)
for tag, run_rows in new_data.items():
    if len(run_rows) > max_rows:
        max_rows = len(run_rows)

merged_rows = []
for r_idx in range(max_rows):
    if r_idx < len(existing_rows):
        row = list(existing_rows[r_idx])
        # Pad row with empty strings if header was expanded
        while len(row) < len(merged_headers):
            row.append('')
    else:
        row = [''] * len(merged_headers)
        
    for tag, run_rows in new_data.items():
        if r_idx < len(run_rows):
            vals = run_rows[r_idx] # [lpf, strain, norm_stress, angle]
            cols = ['LPF_'+tag, 'Strain_'+tag, 'NormStress_'+tag, 'FiberAngle_'+tag]
            for c_name, val in zip(cols, vals):
                c_idx = new_col_indices[c_name]
                row[c_idx] = val
                
    merged_rows.append(row)

# Safe atomic write
temp_file = 'Master_Parametric_Sweep_Results_temp.csv'
with open(temp_file, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(merged_headers)
    for r in merged_rows:
        writer.writerow(r)

if os.path.exists(csv_file):
    backup_file = 'Master_Parametric_Sweep_Results_backup.csv'
    if not os.path.exists(backup_file):
        os.rename(csv_file, backup_file)
    else:
        try:
            os.remove(csv_file)
        except:
            pass

os.rename(temp_file, csv_file)
print("SUCCESS: Merged dataset saved with {} rows and {} columns!".format(len(merged_rows), len(merged_headers)))
