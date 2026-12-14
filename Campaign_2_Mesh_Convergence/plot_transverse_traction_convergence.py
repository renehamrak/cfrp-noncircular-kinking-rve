"""
plot_transverse_traction_convergence.py

Generates a publication-quality 4-panel convergence figure for fiber/matrix
interface tractions with respect to transverse mesh refinement (m_seed = 0.85, 0.46, 0.32, 0.24 um, AR = 5.0, Rev4),
matching the exact design, formatting, and layout of the user's mesh convergence dashboard:

Panel (a): Transverse Mesh Refinement: Interface Normal Traction (Peak Clamping & Tension)
Panel (b): Transverse Mesh Refinement: Interface Shear Tractions (Peak Resultant & Axial Shear, Mean Shear)
Panel (c): Transverse Relative Discretization Error: Normal Traction (% wrt Baseline)
Panel (d): Transverse Relative Discretization Error: Shear Tractions (% wrt Baseline)
"""

import os
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['mathtext.fontset'] = 'dejavusans'

folder = r'c:\Users\reneh\Documents\AU (Local)\4th Semester\Rene_Hamrak_Master_Thesis\2_Non_Circular\Sandbox\1D_misalignment\Mesh_convergence_rev4'
ARTIFACT_DIR = r'C:\Users\reneh\.gemini\antigravity-ide\brain\843e8547-a588-4cce-816d-26ef1385d3d4'

def save_dual(fig, filename):
    fig.savefig(os.path.join(folder, filename), dpi=300, bbox_inches='tight')
    print("Saved: {}".format(os.path.join(folder, filename)))
    
    figures_dir = os.path.join(folder, 'figures')
    if os.path.exists(figures_dir):
        dest_fig = os.path.join(figures_dir, filename)
        shutil.copy2(os.path.join(folder, filename), dest_fig)
        print("Mirrored to figures: {}".format(dest_fig))
        
    if os.path.exists(ARTIFACT_DIR):
        dest_art = os.path.join(ARTIFACT_DIR, filename)
        shutil.copy2(os.path.join(folder, filename), dest_art)
        print("Mirrored to artifacts: {}".format(dest_art))

# Load data
df_ext = pd.read_csv(os.path.join(folder, 'transverse_traction_extrema_deviations.csv'))
df_prof = pd.read_csv(os.path.join(folder, 'transverse_traction_convergence_deviations.csv'))
df_macro = pd.read_csv(os.path.join(folder, 'transverse_macro_efficiency_summary.csv'))

# Merge macro data (elements, solve time) into df_ext
df_ext = df_ext.merge(df_macro[['m', 'Elements', 'Solve_Time_min', 'Speedup_Factor']], left_on='m_seed', right_on='m')
df_ext = df_ext.sort_values('m_seed', ascending=False).reset_index(drop=True)

# Separate profile errors by component
prof_tau_s = df_prof[df_prof['Field'].str.contains('tau_s')].sort_values('Model_m', ascending=False)
prof_tau_ax = df_prof[df_prof['Field'].str.contains('tau_axial')].sort_values('Model_m', ascending=False)
prof_tau_circ = df_prof[df_prof['Field'].str.contains('tau_theta')].sort_values('Model_m', ascending=False)
prof_tn = df_prof[df_prof['Field'].str.contains('t_n')].sort_values('Model_m', ascending=False)

# Add baseline (0.00% error) for clean curve plotting
def add_baseline_row(df_sub):
    row_base = {
        'Model_m': 0.24,
        'Field': df_sub['Field'].iloc[0] if len(df_sub)>0 else '',
        'MAE_MPa': 0.0,
        'RMSE_MPa': 0.0,
        'Max_Dev_MPa': 0.0,
        'Rel_L2_Error_%': 0.0,
        'NRMSE_%': 0.0,
        'NMAE_%': 0.0
    }
    return pd.concat([df_sub, pd.DataFrame([row_base])], ignore_index=True)

prof_tau_s = add_baseline_row(prof_tau_s)
prof_tau_ax = add_baseline_row(prof_tau_ax)
prof_tau_circ = add_baseline_row(prof_tau_circ)
prof_tn = add_baseline_row(prof_tn)

# -----------------------------------------------------------------------------
# CREATE 2x2 FIGURE (MATCHING THE ATTACHED FIGURE DESIGN)
# -----------------------------------------------------------------------------
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16.5, 11.5), dpi=300)
plt.subplots_adjust(hspace=0.28, wspace=0.22, top=0.93, bottom=0.07, left=0.07, right=0.96)

m_vals = df_ext['m_seed'].values
ref_min_tn = df_ext[df_ext['m_seed'] == 0.24]['Min_Tn_MPa'].values[0] # -42.7457
ref_max_ts = df_ext[df_ext['m_seed'] == 0.24]['Max_Tau_s_MPa'].values[0] # 49.8697
ref_max_tax = df_ext[df_ext['m_seed'] == 0.24]['Max_Tau_axial_MPa'].values[0] # 49.6846
ref_mean_ts = df_ext[df_ext['m_seed'] == 0.24]['Mean_Tau_s_MPa'].values[0] # 29.4237

# =============================================================================
# PANEL (a): Normal Interface Traction Convergence
# =============================================================================
# Plot peak compressive normal traction (clamping pressure)
ax1.plot(df_ext['m_seed'], df_ext['Min_Tn_MPa'], marker='o', linestyle='-', linewidth=2.4,
         markersize=8, color='#0052cc', label=r'Peak Compressive Clamping, $\min(t_n)$', zorder=4)

# Plot peak tensile peeling traction
ax1.plot(df_ext['m_seed'], df_ext['Max_Tn_MPa'], marker='^', linestyle='--', linewidth=1.8,
         markersize=7.5, color='#d9534f', label=r'Peak Tensile Peeling, $\max(t_n)$', zorder=4)

# Highlight baseline model (m = 0.24)
ax1.scatter([0.24], [ref_min_tn], s=200, facecolor='none', edgecolor='#d62728', linewidth=2.4, zorder=6,
            label=r'Baseline Model ($m=0.24\ \mu\mathrm{m}$)')

# Highlight chosen model (m = 0.32)
chosen_min_tn = df_ext[df_ext['m_seed'] == 0.32]['Min_Tn_MPa'].values[0]
ax1.scatter([0.32], [chosen_min_tn], s=220, facecolor='#fff3cd', edgecolor='#bcbd22', linewidth=2.4, zorder=5,
            label=r'Selected Optimum ($m=0.32\ \mu\mathrm{m}$)')

# Shaded tolerance bands for clamping pressure (+-5%)
ax1.axhspan(ref_min_tn * 1.05, ref_min_tn * 0.95, color='#2ca02c', alpha=0.12, label=r'$\pm 5.0\%$ Clamping Tolerance Band')
ax1.axhline(ref_min_tn, color='gray', linestyle=':', alpha=0.6, linewidth=1.0)
ax1.axvline(0.24, color='gray', linestyle='-.', alpha=0.6, linewidth=1.0)
ax1.axvline(0.32, color='#bcbd22', linestyle=':', alpha=0.7, linewidth=1.2)

# Annotations for min_tn
for _, row in df_ext.iterrows():
    m = row['m_seed']
    val = row['Min_Tn_MPa']
    elems = int(row['Elements'] / 1000)
    t_min = row['Solve_Time_min']
    
    if m == 0.85:
        lbl = f"{elems}k elems ({t_min:.1f}m)\n{val:.2f} MPa"
        ax1.annotate(lbl, (m, val), textcoords="offset points", xytext=(8, -25), ha='left',
                     fontsize=8.5, fontweight='bold', color='#003366')
    elif m == 0.46:
        lbl = f"{elems}k elems ({t_min:.1f}m)\n{val:.2f} MPa"
        ax1.annotate(lbl, (m, val), textcoords="offset points", xytext=(0, 10), ha='center',
                     fontsize=8.5, fontweight='bold', color='#003366')
    elif m == 0.32:
        lbl = f"{elems}k elems ({t_min:.1f}m)\n{val:.2f} MPa"
        ax1.annotate(lbl, (m, val), textcoords="offset points", xytext=(-6, -26), ha='right',
                     fontsize=8.5, fontweight='bold', color='#856404')
    elif m == 0.24:
        lbl = f"{elems}k elems ({t_min:.1f}m)\n{val:.2f} MPa"
        ax1.annotate(lbl, (m, val), textcoords="offset points", xytext=(-8, 12), ha='right',
                     fontsize=8.5, fontweight='bold', color='#d62728')

# Annotations for max_tn (peeling)
for _, row in df_ext.iterrows():
    m = row['m_seed']
    val = row['Max_Tn_MPa']
    ax1.annotate(f"{val:.2f} MPa", (m, val), textcoords="offset points", xytext=(0, 7), ha='center',
                 fontsize=8.0, color='#a94442')

ax1.set_title(r'(a) Transverse Mesh Refinement: Interface Normal Tractions ($AR = 5.0$, Rev4)', fontsize=12, fontweight='bold', pad=10)
ax1.set_xlabel(r'Matrix Seed Size, $m_{\mathrm{seed}}$ [$\mu\mathrm{m}$] (Refinement $\rightarrow$)', fontsize=11, fontweight='bold')
ax1.set_ylabel(r'Normal Interface Traction $t_n$ [MPa]', fontsize=11, fontweight='bold')
ax1.invert_xaxis()
ax1.set_ylim(-52, 10)
ax1.grid(True, linestyle='--', alpha=0.6)
ax1.legend(loc='lower left', frameon=True, framealpha=0.92, fontsize=8.2)

# =============================================================================
# PANEL (b): Shear Interface Tractions Convergence
# =============================================================================
# Peak Resultant Shear
ax2.plot(df_ext['m_seed'], df_ext['Max_Tau_s_MPa'], marker='s', linestyle='-', linewidth=2.4,
         markersize=8, color='#1b7837', label=r'Peak Resultant Shear, $\max(\tau_s)$', zorder=4)

# Peak Axial Shear
ax2.plot(df_ext['m_seed'], df_ext['Max_Tau_axial_MPa'], marker='D', linestyle='--', linewidth=1.8,
         markersize=6.5, color='#7b1fa2', label=r'Peak Longitudinal Shear, $\max(\tau_{\mathrm{axial}})$', zorder=4)

# Mean Perimeter Shear
ax2.plot(df_ext['m_seed'], df_ext['Mean_Tau_s_MPa'], marker='o', linestyle='-.', linewidth=1.8,
         markersize=7.0, color='#ff7f0e', label=r'Mean Perimeter Shear, $\bar{\tau}_s$', zorder=4)

# Highlight baseline
ax2.scatter([0.24], [ref_max_ts], s=200, facecolor='none', edgecolor='#d62728', linewidth=2.4, zorder=6,
            label=r'Baseline Model ($m=0.24\ \mu\mathrm{m}$)')

# Highlight chosen optimum
chosen_max_ts = df_ext[df_ext['m_seed'] == 0.32]['Max_Tau_s_MPa'].values[0]
ax2.scatter([0.32], [chosen_max_ts], s=220, facecolor='#fff3cd', edgecolor='#bcbd22', linewidth=2.4, zorder=5,
            label=r'Selected Optimum ($m=0.32\ \mu\mathrm{m}$)')

# Shaded band for peak shear (+-1%)
ax2.axhspan(ref_max_ts * 0.99, ref_max_ts * 1.01, color='#2ca02c', alpha=0.12, label=r'$\pm 1.0\%$ Shear Plateau Band')
ax2.axhline(ref_max_ts, color='gray', linestyle=':', alpha=0.6, linewidth=1.0)
ax2.axvline(0.24, color='gray', linestyle='-.', alpha=0.6, linewidth=1.0)
ax2.axvline(0.32, color='#bcbd22', linestyle=':', alpha=0.7, linewidth=1.2)

# Annotations for peak shear
for _, row in df_ext.iterrows():
    m = row['m_seed']
    val = row['Max_Tau_s_MPa']
    elems = int(row['Elements'] / 1000)
    lbl = f"{elems}k elems\n{val:.2f} MPa"
    if m == 0.85:
        ax2.annotate(lbl, (m, val), textcoords="offset points", xytext=(8, -25), ha='left',
                     fontsize=8.5, fontweight='bold', color='#1b5e20')
    elif m == 0.46:
        ax2.annotate(lbl, (m, val), textcoords="offset points", xytext=(0, 10), ha='center',
                     fontsize=8.5, fontweight='bold', color='#1b5e20')
    elif m == 0.32:
        ax2.annotate(lbl, (m, val), textcoords="offset points", xytext=(-6, -25), ha='right',
                     fontsize=8.5, fontweight='bold', color='#856404')
    elif m == 0.24:
        ax2.annotate(lbl, (m, val), textcoords="offset points", xytext=(-8, 10), ha='right',
                     fontsize=8.5, fontweight='bold', color='#d62728')

# Annotations for mean shear
for _, row in df_ext.iterrows():
    m = row['m_seed']
    val = row['Mean_Tau_s_MPa']
    if m == 0.85:
        ax2.annotate(f"Mean: {val:.2f} MPa", (m, val), textcoords="offset points", xytext=(8, -14), ha='left',
                     fontsize=8.0, color='#d95f02')
    else:
        ax2.annotate(f"Mean: {val:.2f} MPa", (m, val), textcoords="offset points", xytext=(0, 7), ha='center',
                     fontsize=8.0, color='#d95f02')

ax2.set_title(r'(b) Transverse Mesh Refinement: Interface Shear Tractions ($AR = 5.0$, Rev4)', fontsize=12, fontweight='bold', pad=10)
ax2.set_xlabel(r'Matrix Seed Size, $m_{\mathrm{seed}}$ [$\mu\mathrm{m}$] (Refinement $\rightarrow$)', fontsize=11, fontweight='bold')
ax2.set_ylabel(r'Interface Shear Traction $\tau$ [MPa]', fontsize=11, fontweight='bold')
ax2.invert_xaxis()
ax2.set_ylim(24, 55)
ax2.grid(True, linestyle='--', alpha=0.6)
ax2.legend(loc='lower left', frameon=True, framealpha=0.92, fontsize=8.2)

# =============================================================================
# PANEL (c): Transverse Relative Discretization Error - Normal Traction
# =============================================================================
# Plot Relative L2 profile error for normal traction
ax3.plot(prof_tn['Model_m'], prof_tn['Rel_L2_Error_%'], marker='o', linestyle='-', linewidth=2.4,
         markersize=8, color='#0052cc', label=r'Continuous Profile $L_2$ Error, $e_{L_2}(t_n)$', zorder=4)

# Plot Peak Compressive clamping error
diff_min_tn = np.abs(df_ext['Min_Tn_diff_%'].values)
ax3.plot(df_ext['m_seed'], diff_min_tn, marker='x', linestyle=':', linewidth=1.5,
         markersize=8, color='#7f7f7f', label=r'Peak Clamping Error, $e(\min t_n)$', zorder=3)

# Highlight baseline
ax3.scatter([0.24], [0.0], s=200, facecolor='none', edgecolor='#d62728', linewidth=2.4, zorder=6,
            label='Baseline Model (Ref: 0.00%)')

# Highlight chosen optimum
chosen_l2_tn = prof_tn[prof_tn['Model_m'] == 0.32]['Rel_L2_Error_%'].values[0] # 7.17%
ax3.scatter([0.32], [chosen_l2_tn], s=220, facecolor='#fff3cd', edgecolor='#bcbd22', linewidth=2.4, zorder=5,
            label=r'Selected Optimum ($m=0.32\ \mu\mathrm{m}$)')

# Shaded convergence zones
ax3.axhspan(0.0, 7.5, color='#2ca02c', alpha=0.14, label='Normal Traction Target Zone (\u2264 7.5%)')
ax3.axhline(5.0, color='#e67e22', linestyle='--', linewidth=1.2, alpha=0.8, label='Strict Criterion (5.0%)')
ax3.axvline(0.24, color='gray', linestyle='-.', alpha=0.6, linewidth=1.0)
ax3.axvline(0.32, color='#bcbd22', linestyle=':', alpha=0.7, linewidth=1.2)

# Annotations for normal error
for _, row in prof_tn.iterrows():
    m = float(row['Model_m'])
    err = float(row['Rel_L2_Error_%'])
    lbl = f"{err:.2f}%" if m != 0.24 else "Ref: 0.00%"
    if abs(m - 0.85) < 1e-3:
        ax3.annotate(lbl, (m, err), textcoords="offset points", xytext=(8, 8), ha='left',
                     fontsize=9.0, fontweight='bold', color='#003366')
    elif abs(m - 0.46) < 1e-3:
        ax3.annotate(lbl, (m, err), textcoords="offset points", xytext=(-6, 10), ha='right',
                     fontsize=9.0, fontweight='bold', color='#003366')
    elif abs(m - 0.32) < 1e-3:
        ax3.annotate(lbl, (m, err), textcoords="offset points", xytext=(-8, 10), ha='right',
                     fontsize=9.0, fontweight='bold', color='#856404')
    elif abs(m - 0.24) < 1e-3:
        ax3.annotate(lbl, (m, err), textcoords="offset points", xytext=(-8, 10), ha='right',
                     fontsize=9.0, fontweight='bold', color='#d62728')

ax3.set_title(r'(c) Transverse Relative Discretization Error: Normal Traction (Ref: $0.24\,\mu\mathrm{m}$, Rev4)', fontsize=12, fontweight='bold', pad=10)
ax3.set_xlabel(r'Matrix Seed Size, $m_{\mathrm{seed}}$ [$\mu\mathrm{m}$] (Refinement $\rightarrow$)', fontsize=11, fontweight='bold')
ax3.set_ylabel(r'Relative Discretization Error, $e_{\mathrm{rel}}$ [%]', fontsize=11, fontweight='bold')
ax3.invert_xaxis()
ax3.set_ylim(-0.8, 22.0)
ax3.grid(True, linestyle='--', alpha=0.6)
ax3.legend(loc='upper right', frameon=True, framealpha=0.92, fontsize=8.2)

# =============================================================================
# PANEL (d): Transverse Relative Discretization Error - Shear Tractions
# =============================================================================
# Plot Relative L2 profile error for Resultant Shear
ax4.plot(prof_tau_s['Model_m'], prof_tau_s['Rel_L2_Error_%'], marker='s', linestyle='-', linewidth=2.5,
         markersize=8, color='#1b7837', label=r'Resultant Shear $L_2$ Error, $e_{L_2}(\tau_s)$', zorder=4)

# Plot Relative L2 profile error for Longitudinal Shear
ax4.plot(prof_tau_ax['Model_m'], prof_tau_ax['Rel_L2_Error_%'], marker='D', linestyle='--', linewidth=1.8,
         markersize=6.5, color='#7b1fa2', label=r'Axial Shear $L_2$ Error, $e_{L_2}(\tau_{\mathrm{axial}})$', zorder=4)

# Plot Circumferential Hoop Shear Error
ax4.plot(prof_tau_circ['Model_m'], prof_tau_circ['Rel_L2_Error_%'], marker='^', linestyle='-.', linewidth=1.6,
         markersize=6.5, color='#d95f02', label=r'Hoop Shear $L_2$ Error, $e_{L_2}(\tau_{\theta})$', zorder=3)

# Highlight baseline
ax4.scatter([0.24], [0.0], s=200, facecolor='none', edgecolor='#d62728', linewidth=2.4, zorder=6,
            label='Baseline Model (Ref: 0.00%)')

# Highlight chosen optimum
chosen_l2_ts = prof_tau_s[prof_tau_s['Model_m'] == 0.32]['Rel_L2_Error_%'].values[0] # 3.85%
ax4.scatter([0.32], [chosen_l2_ts], s=220, facecolor='#fff3cd', edgecolor='#bcbd22', linewidth=2.4, zorder=5,
            label='Selected Optimum ($e_{L2} = 3.85\%$)')

# Shaded convergence zones
ax4.axhspan(0.0, 5.0, color='#2ca02c', alpha=0.14, label='Engineering Convergence Criterion (\u2264 5.0%)')
ax4.axhline(2.5, color='#e67e22', linestyle='--', linewidth=1.2, alpha=0.8, label='Strict Convergence Criterion (2.5%)')
ax4.axvline(0.24, color='gray', linestyle='-.', alpha=0.6, linewidth=1.0)
ax4.axvline(0.32, color='#bcbd22', linestyle=':', alpha=0.7, linewidth=1.2)

# Annotations for shear error
for _, row in prof_tau_s.iterrows():
    m = float(row['Model_m'])
    err = float(row['Rel_L2_Error_%'])
    lbl = f"{err:.2f}%" if abs(m - 0.24) > 1e-3 else "Ref: 0.00%"
    if abs(m - 0.85) < 1e-3:
        ax4.annotate(f"Resultant: {err:.2f}%", (m, err), textcoords="offset points", xytext=(8, 8), ha='left',
                     fontsize=8.8, fontweight='bold', color='#1b5e20')
    elif abs(m - 0.46) < 1e-3:
        ax4.annotate(lbl, (m, err), textcoords="offset points", xytext=(-6, 10), ha='right',
                     fontsize=9.0, fontweight='bold', color='#1b5e20')
    elif abs(m - 0.32) < 1e-3:
        ax4.annotate(f"★ {err:.2f}%\n(MAE: 0.82 MPa)", (m, err), textcoords="offset points", xytext=(-10, 14), ha='right',
                     fontsize=9.0, fontweight='bold', color='#856404')
    elif abs(m - 0.24) < 1e-3:
        ax4.annotate(lbl, (m, err), textcoords="offset points", xytext=(-8, 10), ha='right',
                     fontsize=9.0, fontweight='bold', color='#d62728')

# Annotations for hoop error at 0.85
hoop_085 = prof_tau_circ[prof_tau_circ['Model_m'] == 0.85]['Rel_L2_Error_%'].values[0]
ax4.annotate(f"Hoop: {hoop_085:.2f}%", (0.85, hoop_085), textcoords="offset points", xytext=(8, -4), ha='left',
             fontsize=8.8, fontweight='bold', color='#d95f02')

ax4.set_title(r'(d) Transverse Relative Discretization Error: Shear Tractions (Ref: $0.24\,\mu\mathrm{m}$, Rev4)', fontsize=12, fontweight='bold', pad=10)
ax4.set_xlabel(r'Matrix Seed Size, $m_{\mathrm{seed}}$ [$\mu\mathrm{m}$] (Refinement $\rightarrow$)', fontsize=11, fontweight='bold')
ax4.set_ylabel(r'Relative Discretization Error, $e_{\mathrm{rel}}$ [%]', fontsize=11, fontweight='bold')
ax4.invert_xaxis()
ax4.set_ylim(-3.0, 75.0)
ax4.grid(True, linestyle='--', alpha=0.6)
ax4.legend(loc='upper right', frameon=True, framealpha=0.92, fontsize=8.0)

fig.suptitle('Fiber/Matrix Interface Traction Convergence & Discretization Error Analysis (Transverse Refinement, Rev4)',
             fontsize=14, fontweight='bold', y=0.99)

save_dual(fig, '28_transverse_traction_convergence_analysis.png')
save_dual(fig, 'transverse_traction_convergence_analysis.png')
plt.close(fig)

print("\nSUCCESS: 28_transverse_traction_convergence_analysis.png generated successfully!")
