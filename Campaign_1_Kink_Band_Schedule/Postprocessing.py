from abaqus import *
from abaqusConstants import *
from odbAccess import openOdb
import math
import sys
import csv
import os

# =========================================================
# 1. PARAMETERS (FULL SWEEP)
# =========================================================
target_sweep_matrix = {
    0.5: [5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0],
    1.0: [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0],
    1.5: [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0],
    2.0: [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0],
    2.5: [0.0, 2.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
    3.0: [0.0, 2.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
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

G_composite = (G_m * G_f) / ((nu_f * G_m) + (nu_m * G_f))

# =========================================================
# 2. DATA EXTRACTION
# =========================================================
all_data = {}
max_incs = 0
headers = []

total_models = sum([len(betas) for betas in target_sweep_matrix.values()])
print("Starting Master Data Extraction for {} Non-Cohesive Models...".format(total_models))

for phi, specific_beta_list in target_sweep_matrix.items():
    for beta in specific_beta_list:
        phi_str = str(phi).replace('.', '_')
        beta_str = str(beta).replace('.', '_')
        odb_name = 'FinalModel_Remeshed_{}deg_Beta{}.odb'.format(phi_str, beta_str)
        
        tag = 'Phi{}_Beta{}'.format(phi_str, beta_str)
        headers.extend(['LPF_'+tag, 'Strain_'+tag, 'NormStress_'+tag, 'FiberAngle_'+tag])
        
        if not os.path.exists(odb_name):
            print("  -> WARNING: {} not found. Skipping.".format(odb_name))
            all_data[tag] = []
            continue
            
        print('Extracting from: {}'.format(odb_name))
        try:
            odb = openOdb(path=odb_name)
            step = odb.steps['Compression_Step']
            
            rf_data = None
            for region in step.historyRegions.values():
                if 'RF1' in region.historyOutputs:
                    rf_data = region.historyOutputs['RF1'].data
                    break
                    
            if not rf_data:
                print("  -> Failed to find RF1 history in {}. Skipping.".format(odb_name))
                odb.close()
                all_data[tag] = []
                continue
            
            rp_set_name = [k for k in odb.rootAssembly.nodeSets.keys() if 'RP_LOAD' in k.upper()][0]
            rp_set = odb.rootAssembly.nodeSets[rp_set_name]
            
            # Target the merged COMPOSITE instance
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
            
            run_results = []
            for i, frame in enumerate(step.frames):
                if i >= len(rf_data): break
                try:
                    lpf = frame.frameValue
                    u1_rp = frame.fieldOutputs['U'].getSubset(region=rp_set).values[0].data[0]
                    strain = abs(u1_rp / L)
                    
                    rf1 = rf_data[i][1]
                    norm_stress = (-rf1 / area) / G_composite
                    
                    u_vals = frame.fieldOutputs['U'].values
                    u1_vec, u2_vec = None, None
                    for val in u_vals:
                        if val.nodeLabel == best_n1.label and val.instance.name == inst_name: u1_vec = val.data
                        elif val.nodeLabel == best_n2.label and val.instance.name == inst_name: u2_vec = val.data
                            
                    curr_x1 = best_n1.coordinates[0] + u1_vec[0]
                    curr_y1 = best_n1.coordinates[1] + u1_vec[1]
                    curr_x2 = best_n2.coordinates[0] + u2_vec[0]
                    curr_y2 = best_n2.coordinates[1] + u2_vec[1]
                    
                    angle_rad = math.atan2(curr_y2 - curr_y1, curr_x2 - curr_x1)
                    angle_deg = abs(math.degrees(angle_rad))
                    
                    run_results.append([lpf, strain, norm_stress, angle_deg])
                except Exception: pass
                    
            all_data[tag] = run_results
            if len(run_results) > max_incs: max_incs = len(run_results)
            odb.close()
        except Exception as e:
            print("  -> Error processing {}: {}".format(odb_name, e))
            all_data[tag] = []

# =========================================================
# 3. WRITE CSV
# =========================================================
mode = 'wb' if sys.version_info[0] < 3 else 'w'
newline_arg = {} if sys.version_info[0] < 3 else {'newline': ''}

with open('Master_Parametric_Sweep_Results.csv', mode, **newline_arg) as f:
    writer = csv.writer(f)
    writer.writerow(headers)
    for i in range(max_incs):
        row = []
        for phi, specific_beta_list in target_sweep_matrix.items():
            for beta in specific_beta_list:
                tag = 'Phi{}_Beta{}'.format(str(phi).replace('.', '_'), str(beta).replace('.', '_'))
                if tag in all_data and i < len(all_data[tag]): row.extend(all_data[tag][i])
                else: row.extend(['', '', '', ''])
        writer.writerow(row)

print("SUCCESS: {} Models extracted and saved to Master_Parametric_Sweep_Results.csv".format(total_models))