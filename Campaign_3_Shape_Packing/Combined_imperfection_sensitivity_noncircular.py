import os
import re
import shutil
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['mathtext.fontset'] = 'dejavusans'

# ===================================================================
# 1. PARAMETERS & FILES
# ===================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)

ARTIFACT_DIRS = [
    r'C:\Users\reneh\.gemini\antigravity\brain\0303bf0a-60b3-418a-bc0f-c28b8587680d',
    r'C:\Users\reneh\.gemini\antigravity-ide\brain\0303bf0a-60b3-418a-bc0f-c28b8587680d'
]

def save_dual(fig, filename):
    fig.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"Saved: {os.path.abspath(filename)}")
    for adir in ARTIFACT_DIRS:
        if os.path.exists(adir):
            dest = os.path.join(adir, os.path.basename(filename))
            try:
                shutil.copy2(filename, dest)
                print(f"Saved to artifacts: {dest}")
            except Exception as e:
                print(f"Artifact copy failed: {e}")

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
    'Tril_Tria': ('Master_Trilobal_Triangular_Final_Results.csv', 'Trilobal Triangular'),
    'Tril_Hexa': ('Master_Trilobal_Hexagonal_Final_Results.csv', 'Trilobal Hexagonal'),
    'Tria_Tria': ('Master_Triangular_Triangular_Final_Results.csv', 'Triangular Triangular'),
    'Tria_Hexa': ('Master_Triangular_Hexagonal_Final_Results.csv', 'Triangular Hexagonal')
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
# 3. LOAD DATA & EXTRACT PEAKS ACROSS ALL 8 CONFIGURATIONS
# ===================================================================
print("=" * 78)
print(" STARTING MASTER PEAK EXTRACTION ACROSS NON-CIRCULAR CONFIGURATIONS")
print("=" * 78)

series_keys = [
    ('Tril_Tria_Y', 'Tril_Tria', 'Y', 'Trilobal Triangular (Config Y)'),
    ('Tril_Tria_Z', 'Tril_Tria', 'Z', 'Trilobal Triangular (Config Z)'),
    ('Tril_Hexa_Y', 'Tril_Hexa', 'Y', 'Trilobal Hexagonal (Config Y)'),
    ('Tril_Hexa_Z', 'Tril_Hexa', 'Z', 'Trilobal Hexagonal (Config Z)'),
    ('Tria_Tria_Y', 'Tria_Tria', 'Y', 'Triangular Triangular (Config Y)'),
    ('Tria_Tria_Z', 'Tria_Tria', 'Z', 'Triangular Triangular (Config Z)'),
    ('Tria_Hexa_Y', 'Tria_Hexa', 'Y', 'Triangular Hexagonal (Config Y)'),
    ('Tria_Hexa_Z', 'Tria_Hexa', 'Z', 'Triangular Hexagonal (Config Z)')
]

peak_stress_mpa = {s[0]: {} for s in series_keys}
peak_stress_norm = {s[0]: {} for s in series_keys}

for key, (fname, display_name) in files.items():
    if not os.path.exists(fname):
        print(f"  [WARNING] File {fname} not found!")
        continue
    df = pd.read_csv(fname)
    for cfg in ['Y', 'Z']:
        s_id = f"{key}_{cfg}"
        for (phi, beta) in target_pairs:
            p_str = f"Phi{str(phi).replace('.', '_')}_Beta{str(beta).replace('.', '_')}"
            tag = f"{cfg}_{p_str}"
            v_mpa, _ = find_peak_info(df, tag, use_unnormalized=True)
            v_norm, _ = find_peak_info(df, tag, use_unnormalized=False)
            if v_mpa is not None: peak_stress_mpa[s_id][phi] = v_mpa
            if v_norm is not None: peak_stress_norm[s_id][phi] = v_norm
        print(f"  [{display_name} Config {cfg}] Extracted {len(peak_stress_mpa[s_id])} points.")

# ===================================================================
# 4. PRINT SUMMARY TABLE
# ===================================================================
print("\n" + "=" * 115)
print(" SUMMARY TABLE: PEAK COMPRESSIVE FAILURE STRESS across NON-CIRCULAR CONFIGURATIONS (MPa)")
print("=" * 115)
header = f"{'Phi [deg]':<10} | {'Tril Tria Y':<12} | {'Tril Tria Z':<12} | {'Tril Hexa Y':<12} | {'Tril Hexa Z':<12} | {'Tria Tria Y':<12} | {'Tria Tria Z':<12} | {'Tria Hexa Y':<12} | {'Tria Hexa Z':<12}"
print(header)
print("-" * 115)
for (phi, _) in target_pairs:
    vals = [f"{peak_stress_mpa[s[0]].get(phi, float('nan')):.1f}" for s in series_keys]
    print(f"{phi:<10.1f} | " + " | ".join(f"{v:<12}" for v in vals))
print("=" * 115 + "\n")

# Save summary table to CSV
summary_table_rows = []
for (phi, beta) in target_pairs:
    row = {'Phi_deg': phi, 'Beta_deg': beta}
    for s in series_keys:
        row[f'{s[0]}_Peak_MPa'] = peak_stress_mpa[s[0]].get(phi, np.nan)
        row[f'{s[0]}_Peak_Norm'] = peak_stress_norm[s[0]].get(phi, np.nan)
    summary_table_rows.append(row)
df_sum_peaks = pd.DataFrame(summary_table_rows)
df_sum_peaks.to_csv('Combined_Non_Circular_Peak_Stress_Summary.csv', index=False)
for adir in ARTIFACT_DIRS:
    if os.path.exists(adir):
        shutil.copy2('Combined_Non_Circular_Peak_Stress_Summary.csv', os.path.join(adir, 'Combined_Non_Circular_Peak_Stress_Summary.csv'))
print("Exported peak stress summary to Combined_Non_Circular_Peak_Stress_Summary.csv")

# ===================================================================
# 5. FIGURE 1: PLOT COMPARISON (UNNORMALIZED - MPa)
# ===================================================================
plot_configs = [
    # Trilobal packings
    ('Tril_Tria_Y', '#d95f02', 'o-', 'Trilobal Triangular (Config Y)'),
    ('Tril_Tria_Z', '#fd8d3c', 'o--', 'Trilobal Triangular (Config Z)'),
    ('Tril_Hexa_Y', '#b15928', 's-', 'Trilobal Hexagonal (Config Y)'),
    ('Tril_Hexa_Z', '#fdbf6f', 's--', 'Trilobal Hexagonal (Config Z)'),
    # Triangular packings
    ('Tria_Tria_Y', '#7570b3', '^-', 'Triangular Triangular (Config Y)'),
    ('Tria_Tria_Z', '#9e9ac8', '^--', 'Triangular Triangular (Config Z)'),
    ('Tria_Hexa_Y', '#1b9e77', 'd-', 'Triangular Hexagonal (Config Y)'),
    ('Tria_Hexa_Z', '#66c2a5', 'd--', 'Triangular Hexagonal (Config Z)')
]

plt.figure(figsize=(11, 6.8), dpi=300)
for key, color, style, label in plot_configs:
    data = peak_stress_mpa[key]
    if data:
        phi_vals = sorted(data.keys())
        stresses = [data[p] for p in phi_vals]
        marker = style[0]
        ls = style[1:]
        plt.plot(phi_vals, stresses, color=color, marker=marker, linestyle=ls,
                 linewidth=2.2, markersize=7.0, label=label)

plt.xlabel(r'Initial Misalignment Angle $\phi_0$ [$^\circ$]', fontsize=12.5, fontweight='bold')
plt.ylabel(r'Peak Compressive Stress $-\sigma_{11}^c$ [MPa]', fontsize=12.5, fontweight='bold')
plt.title('Figure 1: Cross-Configuration Imperfection Sensitivity (Non-Circular Morphologies)', 
          fontsize=13.5, fontweight='bold', pad=12)
plt.grid(True, linestyle='--', alpha=0.55)
plt.legend(fontsize=9.5, loc='upper right', framealpha=0.92, ncol=2)
plt.xlim(0, 10.5)
plt.xticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 5.0, 10.0])
plt.tight_layout()

out_fig_mpa = 'Fig1_Non_Circular_Combined_Imperfection_Sensitivity_MPa.png'
save_dual(plt.gcf(), out_fig_mpa)
out_fig_mpa_alt = 'Fig1_Cross_Configuration_Peak_Comparison_NoLabels.png'
save_dual(plt.gcf(), out_fig_mpa_alt)
plt.close()

# ===================================================================
# FIGURE 1 (NORMALIZED): PLOT COMPARISON (NORMALIZED)
# ===================================================================
plt.figure(figsize=(11, 6.8), dpi=300)
for key, color, style, label in plot_configs:
    data = peak_stress_norm[key]
    if data:
        phi_vals = sorted(data.keys())
        stresses = [data[p] for p in phi_vals]
        marker = style[0]
        ls = style[1:]
        plt.plot(phi_vals, stresses, color=color, marker=marker, linestyle=ls,
                 linewidth=2.2, markersize=7.0, label=label)

plt.xlabel(r'Initial Misalignment Angle $\phi_0$ [$^\circ$]', fontsize=12.5, fontweight='bold')
plt.ylabel(r'Critical Normalized Stress ($-\sigma_{11}^c / G_{12}$)', fontsize=12.5, fontweight='bold')
plt.title('Figure 1 (Normalized): Normalized Cross-Configuration Imperfection Sensitivity (Non-Circular)', 
          fontsize=13.5, fontweight='bold', pad=12)
plt.grid(True, linestyle='--', alpha=0.55)
plt.legend(fontsize=9.5, loc='upper right', framealpha=0.92, ncol=2)
plt.xlim(0, 10.5)
plt.xticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 5.0, 10.0])
plt.tight_layout()

out_fig_norm = 'Fig1_Cross_Configuration_Peak_Comparison_Normalized.png'
save_dual(plt.gcf(), out_fig_norm)
plt.close()
