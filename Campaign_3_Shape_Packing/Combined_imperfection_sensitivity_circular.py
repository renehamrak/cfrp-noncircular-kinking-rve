import os
import re
import pandas as pd
import matplotlib.pyplot as plt

# ===================================================================
# 1. PARAMETERS & FILES
# ===================================================================
target_pairs = [
    (0.5, 16.0),
    (1.0, 7.0),
    (1.5, 7.0),
    (2.0, 6.0),
    (2.5, 6.0),
    (3.0, 6.0),
    (5.0, 7.0),
    (10.0, 12.0)
]

files = {
    'Square': 'Master_Square_Final_Results.csv',
    'Diamond': 'Master_Diamond_Final_Results.csv',
    'Hexagonal': 'Master_Hexagonal_Final_Results.csv'
}

# ===================================================================
# 2. SMART PEAK FINDER
# ===================================================================
def find_peak_info(df, tag, use_unnormalized=True):
    lpf_col = f'LPF_{tag}'
    
    if use_unnormalized and f'Stress_{tag}' in df.columns:
        str_col = f'Stress_{tag}'
    elif f'NormStress_{tag}' in df.columns:
        str_col = f'NormStress_{tag}'
    elif f'Stress_{tag}' in df.columns:
        str_col = f'Stress_{tag}'
    else:
        return None, None
        
    if lpf_col not in df.columns or str_col not in df.columns: 
        return None, None
    
    sub_df = df[[lpf_col, str_col]].dropna()
    if len(sub_df) == 0: 
        return None, None
        
    neg_mask = sub_df[lpf_col] < 0
    if neg_mask.any():
        first_neg_idx = neg_mask.idxmax()
        valid_df = sub_df.loc[:first_neg_idx - 1]
    else:
        valid_df = sub_df
        
    if len(valid_df) == 0: 
        return None, None
    
    peak_idx = valid_df[str_col].idxmax()
    peak_val = valid_df.loc[peak_idx, str_col]
    return peak_val, peak_idx

# ===================================================================
# 3. LOAD DATA & EXTRACT PEAKS
# ===================================================================
print("=" * 70)
print(" STARTING MASTER PEAK EXTRACTION ACROSS CIRCULAR CONFIGURATIONS")
print("=" * 70)

# Detect if unnormalized stress (MPa) is available across datasets
has_unnorm = False
if os.path.exists(files['Square']):
    test_df = pd.read_csv(files['Square'], nrows=2)
    has_unnorm = any(c.startswith('Stress_') for c in test_df.columns)

stress_mode_label = "Unnormalized (MPa)" if has_unnorm else "Normalized (-sigma_11 / G_c)"
print(f"Stress Mode: {stress_mode_label}\n")

peak_stress_mpa = {'Square': {}, 'Diamond': {}, 'Hexagonal_Y': {}, 'Hexagonal_Z': {}}
peak_stress_norm = {'Square': {}, 'Diamond': {}, 'Hexagonal_Y': {}, 'Hexagonal_Z': {}}

# A. Extract Square
if os.path.exists(files['Square']):
    df_sq = pd.read_csv(files['Square'])
    for (phi, beta) in target_pairs:
        tag = f'Phi{str(phi).replace(".", "_")}_Beta{str(beta).replace(".", "_")}'
        v_mpa, _ = find_peak_info(df_sq, tag, use_unnormalized=True)
        v_norm, _ = find_peak_info(df_sq, tag, use_unnormalized=False)
        if v_mpa is not None: peak_stress_mpa['Square'][phi] = v_mpa
        if v_norm is not None: peak_stress_norm['Square'][phi] = v_norm
    print(f"  [Square] Extracted {len(peak_stress_mpa['Square'])} points.")
else:
    print(f"  WARNING: {files['Square']} not found.")

# B. Extract Diamond
if os.path.exists(files['Diamond']):
    df_dia = pd.read_csv(files['Diamond'])
    for (phi, beta) in target_pairs:
        tag = f'Phi{str(phi).replace(".", "_")}_Beta{str(beta).replace(".", "_")}'
        v_mpa, _ = find_peak_info(df_dia, tag, use_unnormalized=True)
        v_norm, _ = find_peak_info(df_dia, tag, use_unnormalized=False)
        if v_mpa is not None: peak_stress_mpa['Diamond'][phi] = v_mpa
        if v_norm is not None: peak_stress_norm['Diamond'][phi] = v_norm
    print(f"  [Diamond] Extracted {len(peak_stress_mpa['Diamond'])} points.")
else:
    print(f"  WARNING: {files['Diamond']} not found.")

# C. Extract Hexagonal (supports Y/Z and fallback XY1/XY2)
if os.path.exists(files['Hexagonal']):
    df_hex = pd.read_csv(files['Hexagonal'])
    cfg_y_tag = 'Y' if any('Strain_Y_' in c for c in df_hex.columns) else 'XY1'
    cfg_z_tag = 'Z' if any('Strain_Z_' in c for c in df_hex.columns) else 'XY2'
    
    for (phi, beta) in target_pairs:
        p_str = f'Phi{str(phi).replace(".", "_")}_Beta{str(beta).replace(".", "_")}'
        
        # Config Y
        tag_y = f'{cfg_y_tag}_{p_str}'
        v_mpa_y, _ = find_peak_info(df_hex, tag_y, use_unnormalized=True)
        v_norm_y, _ = find_peak_info(df_hex, tag_y, use_unnormalized=False)
        if v_mpa_y is not None: peak_stress_mpa['Hexagonal_Y'][phi] = v_mpa_y
        if v_norm_y is not None: peak_stress_norm['Hexagonal_Y'][phi] = v_norm_y
        
        # Config Z
        tag_z = f'{cfg_z_tag}_{p_str}'
        v_mpa_z, _ = find_peak_info(df_hex, tag_z, use_unnormalized=True)
        v_norm_z, _ = find_peak_info(df_hex, tag_z, use_unnormalized=False)
        if v_mpa_z is not None: peak_stress_mpa['Hexagonal_Z'][phi] = v_mpa_z
        if v_norm_z is not None: peak_stress_norm['Hexagonal_Z'][phi] = v_norm_z
        
    print(f"  [Hexagonal] Extracted {len(peak_stress_mpa['Hexagonal_Y'])} points for Config Y ({cfg_y_tag}) and {len(peak_stress_mpa['Hexagonal_Z'])} points for Config Z ({cfg_z_tag}).")
else:
    print(f"  WARNING: {files['Hexagonal']} not found.")

# ===================================================================
# 4. PRINT SUMMARY TABLE
# ===================================================================
print("\n" + "=" * 78)
print(" SUMMARY TABLE: PEAK COMPRESSIVE FAILURE STRESS (MPa)")
print("=" * 78)
print(f"{'Phi (deg)':<10} | {'Square (MPa)':<14} | {'Diamond (MPa)':<14} | {'Hexa Y (MPa)':<14} | {'Hexa Z (MPa)':<14}")
print("-" * 78)
for (phi, _) in target_pairs:
    sq_val = f"{peak_stress_mpa['Square'].get(phi, float('nan')):.2f}"
    dia_val = f"{peak_stress_mpa['Diamond'].get(phi, float('nan')):.2f}"
    hy_val = f"{peak_stress_mpa['Hexagonal_Y'].get(phi, float('nan')):.2f}"
    hz_val = f"{peak_stress_mpa['Hexagonal_Z'].get(phi, float('nan')):.2f}"
    print(f"{phi:<10.1f} | {sq_val:<14} | {dia_val:<14} | {hy_val:<14} | {hz_val:<14}")
print("=" * 78 + "\n")

# ===================================================================
# 5. PLOT COMPARISON (UNNORMALIZED - MPa)
# ===================================================================
plot_configs = [
    ('Square', 'r^-', 'Square Packing'),              
    ('Diamond', 'gd-', 'Diamond Packing'),           
    ('Hexagonal_Y', 'bo-', 'Hexagonal Packing (Config Y)'),  
    ('Hexagonal_Z', 'cs--', 'Hexagonal Packing (Config Z)') 
]

plt.figure(figsize=(10, 6.2))
for key, style, label in plot_configs:
    data = peak_stress_mpa[key]
    if data:
        phi_vals = sorted(data.keys())
        stresses = [data[p] for p in phi_vals]
        plt.plot(phi_vals, stresses, style, linewidth=2.2, markersize=7.5, label=label)

plt.xlabel('Initial Misalignment Angle $\\phi_0$ ($^\\circ$)', fontsize=13)
plt.ylabel('Peak Compressive Stress $-\\sigma_{11}^c$ (MPa)', fontsize=13)
plt.title('Figure 6: Cross-Configuration Imperfection Sensitivity (Circular Packing)', fontsize=13, fontweight='bold')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(fontsize=10.5, frameon=True)
plt.xlim(0, 11)
plt.tight_layout()

# Save standard filename as requested (in MPa)
out_fig_mpa = 'Fig6_Cross_Configuration_Peak_Comparison_NoLabels.png'
plt.savefig(out_fig_mpa, dpi=300)
out_fig_mpa_alt = 'Fig6_Circular_Combined_Imperfection_Sensitivity_MPa.png'
plt.savefig(out_fig_mpa_alt, dpi=300)
plt.close()
print(f"SUCCESS: Unnormalized (MPa) comparison plot saved to:\n  - {out_fig_mpa}\n  - {out_fig_mpa_alt}")

# ===================================================================
# 6. PLOT COMPARISON (NORMALIZED)
# ===================================================================
plt.figure(figsize=(10, 6.2))
for key, style, label in plot_configs:
    data = peak_stress_norm[key]
    if data:
        phi_vals = sorted(data.keys())
        stresses = [data[p] for p in phi_vals]
        plt.plot(phi_vals, stresses, style, linewidth=2.2, markersize=7.5, label=label)

plt.xlabel('Initial Misalignment Angle $\\phi_0$ ($^\\circ$)', fontsize=13)
plt.ylabel('Critical Normalized Stress ($-\\sigma_{11}^c / G_{12}$)', fontsize=13)
plt.title('Figure 6: Normalized Cross-Configuration Imperfection Sensitivity', fontsize=13, fontweight='bold')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(fontsize=10.5, frameon=True)
plt.xlim(0, 11)
plt.tight_layout()

out_fig_norm = 'Fig6_Cross_Configuration_Peak_Comparison_Normalized.png'
plt.savefig(out_fig_norm, dpi=300)
plt.close()
print(f"SUCCESS: Normalized comparison plot saved to:\n  - {out_fig_norm}")