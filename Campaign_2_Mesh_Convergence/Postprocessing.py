from abaqusConstants import *
from odbAccess import openOdb
import math
import sys
import csv
import os
import glob
import re

# =========================================================
# 1. PARAMETERS & ANALYTICAL PROPERTIES
# =========================================================
vol_f = 0.68
area_t = math.pi * (3.6)**2
area = 2.0 * area_t / vol_f  # True composite cross-sectional area = 119.7501 um^2
L_z = 500.0       

E_matrix = 3121.2541703  
nu_m = 0.347        
G_m = E_matrix / (2.0 * (1.0 + nu_m))

E_fiber = 35.0 * E_matrix 
nu_f = 0.263        
G_f = E_fiber / (2.0 * (1.0 + nu_f))

# Fixed Inverse Rule of Mixtures for Transverse/In-Plane Shear
G_composite = (G_m * G_f) / ((nu_m * G_f) + (nu_f * G_m))

print("Analytical Properties:")
print("  RVE Cross-Sectional Area : %.4f um^2" % area)
print("  G_composite              : %.4f MPa" % G_composite)

odb_files = sorted(glob.glob('Tril_Tria_Y_*.odb'))
print("Found %d ODB files to postprocess: %s" % (len(odb_files), [os.path.basename(f) for f in odb_files]))

# =========================================================
# 2. DATA EXTRACTION
# =========================================================
all_data = {}
max_incs = 0
headers = []
tags = []
summary_rows = []

for odb_path in odb_files:
    tag = os.path.splitext(os.path.basename(odb_path))[0]
    tags.append(tag)
    headers.extend(['LPF_' + tag, 'Strain_' + tag, 'Stress_' + tag, 'NormStress_' + tag])

for odb_name in odb_files:
    tag = os.path.splitext(os.path.basename(odb_name))[0]
    print('\nExtracting from: {}'.format(odb_name))
    sys.stdout.flush()
    try:
        odb = openOdb(path=odb_name, readOnly=True)
        step = odb.steps['Compression']
        
        rf_data = None
        lpf_data = None
        for region in step.historyRegions.values():
            if 'RF1' in region.historyOutputs and rf_data is None:
                rf_data = region.historyOutputs['RF1'].data
            if 'LPF' in region.historyOutputs and lpf_data is None:
                lpf_data = region.historyOutputs['LPF'].data
                
        if not rf_data or not lpf_data:
            print("  -> Failed to find RF1 or LPF history in {}. Skipping.".format(odb_name))
            odb.close()
            all_data[tag] = []
            continue
            
        num_nodes = sum(len(inst.nodes) for inst in odb.rootAssembly.instances.values())
        num_elements = sum(len(inst.elements) for inst in odb.rootAssembly.instances.values())
        try:
            solving_time_hours = odb.diagnosticData.jobTime.wallclockTime / 3600.0
        except:
            solving_time_hours = 0.0
        
        run_results = []
        curve_rows = []
        peak_stress = 0.0
        peak_strain = 0.0
        peak_force = 0.0
        
        n_pts = min(len(rf_data), len(lpf_data))
        times = [rf_data[i][0] for i in range(n_pts)]
        stresses = []
        strains = []
        
        for i in range(n_pts):
            t_rf, rf1 = rf_data[i]
            t_lpf, lpf_val = lpf_data[i]
            
            u1_rp = lpf_val * -15.0
            strain = abs(u1_rp / L_z)
            
            # UNNORMALIZED STRESS in MPa:
            stress_unnorm = abs(rf1) / area
            # NORMALIZED STRESS:
            norm_stress = stress_unnorm / G_composite
            
            stresses.append(stress_unnorm)
            strains.append(strain)
            
            if stress_unnorm > peak_stress:
                peak_stress = stress_unnorm
                peak_strain = strain
                peak_force = abs(rf1)
            
            run_results.append([lpf_val, strain, stress_unnorm, norm_stress])
            curve_rows.append([lpf_val, u1_rp, rf1, stress_unnorm, strain, norm_stress])
            
        all_data[tag] = run_results
        if len(run_results) > max_incs: max_incs = len(run_results)
        
        # Parabolic interpolation for continuous peak stress
        max_idx = stresses.index(max(stresses))
        if 0 < max_idx < n_pts - 1:
            t0, t1, t2 = times[max_idx-1], times[max_idx], times[max_idx+1]
            y0, y1, y2 = stresses[max_idx-1], stresses[max_idx], stresses[max_idx+1]
            denom = (t0 - t1) * (t0 - t2) * (t1 - t2)
            A = (t2 * (y1 - y0) + t1 * (y0 - y2) + t0 * (y2 - y1)) / denom
            B = (t2**2 * (y0 - y1) + t1**2 * (y2 - y0) + t0**2 * (y1 - y2)) / denom
            C = (t1 * t2 * (t1 - t2) * y0 + t2 * t0 * (t2 - t0) * y1 + t0 * t1 * (t0 - t1) * y2) / denom
            if A < 0:
                t_peak = -B / (2.0 * A)
                peak_cont = A * t_peak**2 + B * t_peak + C
            else:
                peak_cont = peak_stress
        else:
            peak_cont = peak_stress
            
        # Parse Matrix_Seed and AspectRatio from tag
        m_match = re.search(r'_M([0-9]+)_([0-9]+)_', tag)
        m_seed = float(m_match.group(1) + '.' + m_match.group(2)) if m_match else 0.0
        
        ar_match = re.search(r'_AR([0-9]+)_?([0-9]*)', tag)
        ar_val = float(ar_match.group(1) + ('.' + ar_match.group(2) if ar_match.group(2) else '')) if ar_match else 0.0
        
        summary_rows.append({
            'Model_Name': tag,
            'Matrix_Seed': m_seed,
            'AspectRatio': ar_val,
            'Num_Elements': num_elements,
            'Num_Nodes': num_nodes,
            'Peak_Force': peak_force,
            'Area': area,
            'Peak_Stress': peak_stress,
            'Continuous_Peak_Stress': peak_cont,
            'Solving_Time_Hours': solving_time_hours
        })
        
        # Save individual curve CSV
        curve_filename = tag + '_curve.csv'
        with open(curve_filename, 'wb' if sys.version_info[0] == 2 else 'w') as fc:
            cwriter = csv.writer(fc)
            cwriter.writerow(['LPF', 'Displacement_U1', 'Reaction_Force_RF1', 'Compressive_Stress', 'Strain', 'NormStress'])
            for cr in curve_rows:
                cwriter.writerow(cr)
        print("  -> Saved curve to: {}".format(curve_filename))
        print("  -> Extracted %d increments. Peak Stress: %.2f MPa (Cont: %.2f MPa) at %.4f%% strain. Time: %.2f h" % 
              (len(run_results), peak_stress, peak_cont, peak_strain * 100, solving_time_hours))
        sys.stdout.flush()
        odb.close()
    except Exception as e:
        print("  -> Error processing {}: {}".format(odb_name, e))
        sys.stdout.flush()
        all_data[tag] = []

# =========================================================
# 3. WRITE MASTER CSV
# =========================================================
out_filename = 'Master_Trilobal_Triangular_Final_Results.csv'
print("\nWriting combined dataset to: {}".format(out_filename))
sys.stdout.flush()

with open(out_filename, 'wb' if sys.version_info[0] == 2 else 'w') as f:
    writer = csv.writer(f)
    writer.writerow(headers)
    
    for row_idx in range(max_incs):
        row = []
        for tag in tags:
            data = all_data.get(tag, [])
            if row_idx < len(data):
                row.extend(data[row_idx])
            else:
                row.extend(['', '', '', ''])
        writer.writerow(row)

# =========================================================
# 4. WRITE SUMMARY CSV
# =========================================================
summary_file = 'convergence_summary_rev4.csv'
print("Writing convergence summary to: {}".format(summary_file))
with open(summary_file, 'wb' if sys.version_info[0] == 2 else 'w') as fs:
    swriter = csv.writer(fs)
    swriter.writerow(['Model_Name', 'Matrix_Seed', 'AspectRatio', 'Num_Elements', 'Num_Nodes', 'Peak_Force', 'Area', 'Peak_Stress', 'Continuous_Peak_Stress', 'Solving_Time_Hours'])
    for sr in sorted(summary_rows, key=lambda x: (x['AspectRatio'], -x['Matrix_Seed'])):
        swriter.writerow([
            sr['Model_Name'], sr['Matrix_Seed'], sr['AspectRatio'],
            sr['Num_Elements'], sr['Num_Nodes'], sr['Peak_Force'], sr['Area'],
            sr['Peak_Stress'], sr['Continuous_Peak_Stress'], sr['Solving_Time_Hours']
        ])

print("Extraction successfully complete!")
