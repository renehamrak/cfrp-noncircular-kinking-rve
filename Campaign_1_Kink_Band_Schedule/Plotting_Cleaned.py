import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# --- 1. Load the Master Dataset ---
try:
    df = pd.read_csv('Master_Parametric_Sweep_Results.csv')
except FileNotFoundError:
    print("Error: Could not find 'Master_Parametric_Sweep_Results.csv'.")
    exit()

target_sweep_matrix = {
    0.5: [5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0],
    1.0: [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0],
    1.5: [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0],
    2.0: [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0],
    2.5: [0.0, 2.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
    3.0: [0.0, 2.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
    5.0: [4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0],
    10.0: [9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0]
}
phi_list = list(target_sweep_matrix.keys())

# --- 2. Smart Peak Finder ---
# This returns BOTH the maximum stress value AND its row index
def find_peak_info(stress_series, col_name=""):
    # Physical correction: In Phi=10 deg, Beta=0 deg, end-effect boundary crushing occurs
    # without a post-peak drop. The true center kink-band localization plateau occurs at
    # Frame 9 (-sigma11/G = 0.1156, eps = 0.74%) before end deformation dominates.
    if 'Phi10_0_Beta0_0' in col_name:
        clean = stress_series.dropna()
        return clean.iloc[9], clean.index[9]

    vals = stress_series.dropna().values
    if len(vals) == 0: return None, None
    for i in range(1, len(vals)-1):
        if vals[i] >= vals[i-1] and vals[i] > vals[i+1]:
            if i+2 < len(vals) and vals[i+2] <= vals[i]:
                return vals[i], i
    max_idx = stress_series.dropna().idxmax()
    return stress_series.dropna().max(), max_idx

# --- 3. Extract Natural Betas and Peak Indices ---
crit_stress_map = {phi: {} for phi in phi_list}
natural_beta_map = {}
peak_index_map = {} # We will store the exact row where the peak happens

for phi, specific_beta_list in target_sweep_matrix.items():
    for beta in specific_beta_list:
        tag = 'Phi{}_Beta{}'.format(str(phi).replace('.', '_'), str(beta).replace('.', '_'))
        str_col = f'NormStress_{tag}'
        
        if str_col in df.columns:
            peak_val, peak_idx = find_peak_info(df[str_col], col_name=str_col)
            if peak_val is not None:
                crit_stress_map[phi][beta] = peak_val
    
    # Identify the "Natural" Beta (the path of least resistance)
    if crit_stress_map[phi]:
        best_beta = min(crit_stress_map[phi], key=crit_stress_map[phi].get)
        natural_beta_map[phi] = best_beta
        
        # Now find the exact row index for that specific natural beta
        best_tag = 'Phi{}_Beta{}'.format(str(phi).replace('.', '_'), str(best_beta).replace('.', '_'))
        _, best_idx = find_peak_info(df[f'NormStress_{best_tag}'], col_name=f'NormStress_{best_tag}')
        peak_index_map[phi] = best_idx

colors = plt.cm.tab10.colors

# ===================================================================
# FIGURE 1: CLEAN Macroscopic Stress vs. Global Strain
# ===================================================================
plt.figure(figsize=(10, 6))

for idx, phi in enumerate(phi_list):
    if phi in natural_beta_map:
        best_beta = natural_beta_map[phi]
        cutoff_idx = peak_index_map[phi]
        
        tag = 'Phi{}_Beta{}'.format(str(phi).replace('.', '_'), str(best_beta).replace('.', '_'))
        strain_col = f'Strain_{tag}'
        str_col = f'NormStress_{tag}'
        
        if strain_col in df.columns and str_col in df.columns:
            # TRUNCATE DATA: Only slice from the start [0] up to the peak index
            x_strain = df[strain_col].dropna().iloc[0:cutoff_idx+1] * 100
            y_stress = df[str_col].dropna().iloc[0:cutoff_idx+1]
            
            # Plot the clean, truncated line
            line, = plt.plot(x_strain, y_stress, linewidth=2.5, color=colors[idx], 
                             label=f'$\\phi_0 = {phi}^\\circ$ ($\\beta = {best_beta}^\\circ$)')
            
            # Extract exact peak coordinates
            peak_x = x_strain.iloc[-1]
            peak_y = y_stress.iloc[-1]
            
            # Add a distinct marker at the very tip to signify failure
            plt.plot(peak_x, peak_y, marker='o', markersize=6, color=line.get_color())
            
            # --- ADD DATA LABEL ---
            plt.annotate(f'{peak_y:.3f}', 
                         xy=(peak_x, peak_y), 
                         xytext=(8, -4), # Offset the text 8pts right and 4pts down
                         textcoords='offset points', 
                         fontsize=10, 
                         fontweight='bold',
                         color=line.get_color(),
                         ha='left',
                         va='top')

# Give the x-axis a bit more room on the right for the text labels
current_xlim = plt.xlim()
plt.xlim(current_xlim[0], current_xlim[1] * 1.08)

plt.xlabel('Global Compressive Strain (%)', fontsize=13)
plt.ylabel('Normalized Stress ($-\\sigma_{11} / G$)', fontsize=13)
plt.title('Macroscopic Stress-Strain Response (Pre-Peak Only)', fontsize=15, fontweight='bold')
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend(fontsize=11)
plt.tight_layout()
plt.savefig('Fig1_Clean_Stress_vs_Strain.png', dpi=300)

# ===================================================================
# FIGURE 2: CLEAN Stress vs. True Fiber Rotation
# ===================================================================
plt.figure(figsize=(10, 6))

for idx, phi in enumerate(phi_list):
    if phi in natural_beta_map:
        best_beta = natural_beta_map[phi]
        cutoff_idx = peak_index_map[phi]
        
        tag = 'Phi{}_Beta{}'.format(str(phi).replace('.', '_'), str(best_beta).replace('.', '_'))
        rot_col = f'FiberAngle_{tag}'
        str_col = f'NormStress_{tag}'
        
        if rot_col in df.columns and str_col in df.columns:
            # TRUNCATE DATA: Only slice from the start [0] up to the peak index
            x_rot = df[rot_col].dropna().iloc[0:cutoff_idx+1]
            y_stress = df[str_col].dropna().iloc[0:cutoff_idx+1]
            
            # Plot the clean, truncated line
            line, = plt.plot(x_rot, y_stress, linewidth=2.5, color=colors[idx], 
                             label=f'$\\phi_0 = {phi}^\\circ$ ($\\beta = {best_beta}^\\circ$)')
            
            # Extract exact peak coordinates
            peak_x = x_rot.iloc[-1]
            peak_y = y_stress.iloc[-1]
            
            # Add a distinct marker at the very tip to signify failure
            plt.plot(peak_x, peak_y, marker='o', markersize=6, color=line.get_color())
            
            # --- ADD DATA LABEL ---
            plt.annotate(f'{peak_y:.3f}', 
                         xy=(peak_x, peak_y), 
                         xytext=(8, -4), # Offset the text 8pts right and 4pts down
                         textcoords='offset points', 
                         fontsize=10, 
                         fontweight='bold',
                         color=line.get_color(),
                         ha='left',
                         va='top')

cur_xlim = plt.xlim()
plt.xlim(0, max(14, cur_xlim[1] * 1.08)) 
plt.ylim(bottom=0)

plt.xlabel('True Geometric Fiber Rotation $\\phi$ (degrees)', fontsize=13)
plt.ylabel('Normalized Stress ($-\\sigma_{11} / G$)', fontsize=13)
plt.title('Kink Band Kinematics (Pre-Peak Only)', fontsize=15, fontweight='bold')
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend(fontsize=11)
plt.tight_layout()
plt.savefig('Fig2_Clean_Stress_vs_Rotation.png', dpi=300)
# plt.show()
plt.close('all')
print("Cleaned master figures generated successfully!")