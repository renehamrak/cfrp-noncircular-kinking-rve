"""
compute_traction_deviations.py

Computes percentage deviations of transverse mesh sizes (m = 0.85, 0.46, 0.32 um)
relative to the converged reference baseline (m = 0.24 um, AR = 5.0) for Rev4:
1. Macroscopic metrics (Peak compressive stress, elements, DOF, solving time).
2. Interfacial traction extrema (min t_n compression, max t_n tension, max tau_s, max tau_long, max abs tau_circ).
3. Continuous profile error metrics (Rel L2 %, NMAE %, NRMSE %, Max absolute deviation)
   across polar angle theta in [0, 360 deg].
"""

import os
import numpy as np
import pandas as pd

folder = r'c:\Users\reneh\Documents\AU (Local)\4th Semester\Rene_Hamrak_Master_Thesis\2_Non_Circular\Sandbox\1D_misalignment\Mesh_convergence_rev4'
models = ['0.85', '0.46', '0.32', '0.24']
model_files = {
    '0.85': 'Tril_Tria_Y_Phi3_0_B6_0_M0_85_AR5_0_interface_tractions_midspan.csv',
    '0.46': 'Tril_Tria_Y_Phi3_0_B6_0_M0_46_AR5_0_interface_tractions_midspan.csv',
    '0.32': 'Tril_Tria_Y_Phi3_0_B6_0_M0_32_AR5_0_interface_tractions_midspan.csv',
    '0.24': 'Tril_Tria_Y_Phi3_0_B6_0_M0_24_AR5_0_interface_tractions_midspan.csv'
}

raw_data = {}
for m in models:
    fpath = os.path.join(folder, model_files[m])
    d = np.genfromtxt(fpath, delimiter=',', skip_header=1)
    s = np.argsort(d[:, 0])
    raw_data[m] = d[s]

# 1. Extrema and Percentage Differences
base_d = raw_data['0.24']
base_ext = {
    'min_tn': np.min(base_d[:, 1]),
    'max_tn': np.max(base_d[:, 1]),
    'range_tn': np.max(base_d[:, 1]) - np.min(base_d[:, 1]),
    'max_ts': np.max(base_d[:, 2]),
    'mean_ts': np.mean(base_d[:, 2]),
    'max_tlong': np.max(base_d[:, 3]),
    'min_tlong': np.min(base_d[:, 3]),
    'max_abs_tcirc': np.max(np.abs(base_d[:, 4]))
}

print("="*80)
print("1. INTERFACE TRACTION EXTREMA & RELATIVE DIFFERENCES wrt BASELINE (m=0.24)")
print("="*80)

extrema_list = []
for m in models:
    d = raw_data[m]
    min_tn = np.min(d[:, 1])
    max_tn = np.max(d[:, 1])
    max_ts = np.max(d[:, 2])
    mean_ts = np.mean(d[:, 2])
    max_tlong = np.max(d[:, 3])
    min_tlong = np.min(d[:, 3])
    max_abs_tcirc = np.max(np.abs(d[:, 4]))
    
    # Deviations wrt baseline
    diff_min_tn_pct = ((min_tn - base_ext['min_tn']) / abs(base_ext['min_tn'])) * 100.0
    diff_max_tn_pct = ((max_tn - base_ext['max_tn']) / abs(base_ext['max_tn'])) * 100.0
    diff_max_ts_pct = ((max_ts - base_ext['max_ts']) / abs(base_ext['max_ts'])) * 100.0
    diff_mean_ts_pct = ((mean_ts - base_ext['mean_ts']) / abs(base_ext['mean_ts'])) * 100.0
    diff_max_tlong_pct = ((max_tlong - base_ext['max_tlong']) / abs(base_ext['max_tlong'])) * 100.0
    diff_max_tcirc_pct = ((max_abs_tcirc - base_ext['max_abs_tcirc']) / abs(base_ext['max_abs_tcirc'])) * 100.0

    extrema_list.append({
        'm_seed': m,
        'Nodes': len(d),
        'Min_Tn_MPa': min_tn,
        'Min_Tn_diff_%': diff_min_tn_pct,
        'Max_Tn_MPa': max_tn,
        'Max_Tn_diff_%': diff_max_tn_pct,
        'Max_Tau_s_MPa': max_ts,
        'Max_Tau_s_diff_%': diff_max_ts_pct,
        'Mean_Tau_s_MPa': mean_ts,
        'Mean_Tau_s_diff_%': diff_mean_ts_pct,
        'Max_Tau_axial_MPa': max_tlong,
        'Max_Tau_axial_diff_%': diff_max_tlong_pct,
        'Max_|Tau_circ|_MPa': max_abs_tcirc,
        'Max_|Tau_circ|_diff_%': diff_max_tcirc_pct
    })

df_ext = pd.DataFrame(extrema_list)
print(df_ext.to_string(index=False))

# 2. Continuous Profile Error Metrics on Common Polar Grid
print("\n" + "="*80)
print("2. CONTINUOUS PROFILE ERROR METRICS ON COMMON POLAR GRID (1000 pts)")
print("="*80)

theta_grid = np.linspace(0, 360, 1000, endpoint=False)

def interp_periodic(th_orig, val_orig, th_eval):
    th_ext = np.concatenate([th_orig - 360.0, th_orig, th_orig + 360.0])
    val_ext = np.concatenate([val_orig, val_orig, val_orig])
    sort_idx = np.argsort(th_ext)
    return np.interp(th_eval, th_ext[sort_idx], val_ext[sort_idx])

fields = [
    ('t_n', 1, 'Normal Traction t_n'),
    ('tau_s', 2, 'Resultant Shear tau_s'),
    ('tau_long', 3, 'Longitudinal Shear tau_axial'),
    ('tau_circ', 4, 'Circumferential Shear tau_theta')
]

grid_profiles = {}
for m in models:
    grid_profiles[m] = {}
    d = raw_data[m]
    for key, col, name in fields:
        grid_profiles[m][key] = interp_periodic(d[:, 0], d[:, col], theta_grid)

profile_errors = []
for m in ['0.85', '0.46', '0.32']:
    for key, col, name in fields:
        y_base = grid_profiles['0.24'][key]
        y_test = grid_profiles[m][key]
        diff = y_test - y_base
        
        mae = np.mean(np.abs(diff))
        rmse = np.sqrt(np.mean(diff**2))
        max_abs_dev = np.max(np.abs(diff))
        
        l2_base = np.sqrt(np.mean(y_base**2))
        rel_l2 = (rmse / l2_base) * 100.0
        
        rng_base = np.max(y_base) - np.min(y_base)
        nmae = (mae / rng_base) * 100.0
        nrmse = (rmse / rng_base) * 100.0
        
        profile_errors.append({
            'Model_m': m,
            'Field': name,
            'MAE_MPa': mae,
            'RMSE_MPa': rmse,
            'Max_Dev_MPa': max_abs_dev,
            'Rel_L2_Error_%': rel_l2,
            'NRMSE_%': nrmse,
            'NMAE_%': nmae
        })

df_prof = pd.DataFrame(profile_errors)
print(df_prof.to_string(index=False))

# 3. Macroscopic Convergence vs Computational Efficiency
print("\n" + "="*80)
print("3. MACROSCOPIC METRICS & COMPUTATIONAL COST")
print("="*80)

macro_data = [
    {'m': '0.85', 'Elements': 44198, 'Nodes': 47736, 'Peak_Stress_MPa': 698.31, 'Solve_Time_h': 0.1581, 'Solve_Time_min': 9.5},
    {'m': '0.46', 'Elements': 64218, 'Nodes': 69264, 'Peak_Stress_MPa': 695.06, 'Solve_Time_h': 0.4892, 'Solve_Time_min': 29.4},
    {'m': '0.32', 'Elements': 91014, 'Nodes': 97578, 'Peak_Stress_MPa': 695.03, 'Solve_Time_h': 0.9264, 'Solve_Time_min': 55.6},
    {'m': '0.24', 'Elements': 156618, 'Nodes': 165984, 'Peak_Stress_MPa': 697.07, 'Solve_Time_h': 2.5114, 'Solve_Time_min': 150.7}
]

base_macro = macro_data[3]
for row in macro_data:
    row['Peak_Stress_diff_%'] = ((row['Peak_Stress_MPa'] - base_macro['Peak_Stress_MPa']) / base_macro['Peak_Stress_MPa']) * 100.0
    row['Elem_Reduction_%'] = ((base_macro['Elements'] - row['Elements']) / base_macro['Elements']) * 100.0
    row['Time_Reduction_%'] = ((base_macro['Solve_Time_h'] - row['Solve_Time_h']) / base_macro['Solve_Time_h']) * 100.0
    row['Speedup_Factor'] = base_macro['Solve_Time_h'] / row['Solve_Time_h']

df_macro = pd.DataFrame(macro_data)
print(df_macro.to_string(index=False))

# Export clean CSV of all deviation metrics
df_prof.to_csv(os.path.join(folder, 'transverse_traction_convergence_deviations.csv'), index=False)
df_ext.to_csv(os.path.join(folder, 'transverse_traction_extrema_deviations.csv'), index=False)
df_macro.to_csv(os.path.join(folder, 'transverse_macro_efficiency_summary.csv'), index=False)
print("\nExported summary CSVs successfully!")

