import os
import shutil
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Set publication style
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 0.8

ARTIFACT_DIR = r'C:\Users\reneh\.gemini\antigravity-ide\brain\843e8547-a588-4cce-816d-26ef1385d3d4'

def save_dual(fig, filename):
    fig.savefig(filename, dpi=300, bbox_inches='tight')
    print("Saved: {}".format(os.path.abspath(filename)))
    if os.path.exists(ARTIFACT_DIR):
        dest = os.path.join(ARTIFACT_DIR, filename)
        shutil.copy2(filename, dest)
        print("Saved to artifacts: {}".format(dest))

def plot_convergence():
    summary_file = 'convergence_summary_rev4.csv'
    if not os.path.exists(summary_file):
        summary_file = 'convergence_summary.csv'
    if not os.path.exists(summary_file):
        print("Error: Summary file not found.")
        return
        
    df = pd.read_csv(summary_file)
    
    y_min_val = df['Peak_Stress'].min()
    y_max_val = df['Peak_Stress'].max()
    y_pad = 0.08 * (y_max_val - y_min_val) if y_max_val > y_min_val else 5.0
    
    # Extract subsets
    df_trans = df[df['AspectRatio'] == 5.0].sort_values(by='Matrix_Seed', ascending=False).copy()
    df_long = df[df['Matrix_Seed'] == 0.24].sort_values(by='AspectRatio', ascending=True).copy()
    
    # True continuous peak column vs discrete column
    y_col = 'Continuous_Peak_Stress' if 'Continuous_Peak_Stress' in df.columns else 'Peak_Stress'
    
    # Reference values:
    # In transverse sweep, finest model in rev4 is M0.24
    ref_trans_cont = df_trans[df_trans['Matrix_Seed'] == 0.24][y_col].values[0]
    ref_trans_disc = df_trans[df_trans['Matrix_Seed'] == 0.24]['Peak_Stress'].values[0]
    
    # In longitudinal sweep, finest model in rev4 is AR2.5
    ref_long_cont = df_long[df_long['AspectRatio'] == 2.5][y_col].values[0]
    ref_long_disc = df_long[df_long['AspectRatio'] == 2.5]['Peak_Stress'].values[0]
    
    # Relative discretization error [%] relative to finest mesh in each sweep
    df_trans['Error_Cont'] = 100.0 * np.abs(df_trans[y_col] - ref_trans_cont) / ref_trans_cont
    df_trans['Error_Disc'] = 100.0 * np.abs(df_trans['Peak_Stress'] - ref_trans_disc) / ref_trans_disc
    
    df_long['Error_Cont'] = 100.0 * np.abs(df_long[y_col] - ref_long_cont) / ref_long_cont
    df_long['Error_Disc'] = 100.0 * np.abs(df_long['Peak_Stress'] - ref_long_disc) / ref_long_disc

    # -------------------------------------------------------------------------
    # PLOT 1: Comprehensive 2x2 Mesh Convergence & Discretization Error
    # -------------------------------------------------------------------------
    fig1, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16.0, 11.0))
    
    # --- (a) Top-Left: Transverse Peak Stress ---
    ax1.plot(df_trans['Matrix_Seed'], df_trans[y_col], marker='o', linestyle='-', linewidth=2.2, markersize=8, color='#1f77b4', label='Continuous Peak (Interpolated)', zorder=4)
    ax1.plot(df_trans['Matrix_Seed'], df_trans['Peak_Stress'], marker='x', linestyle=':', linewidth=1.2, markersize=7, color='#7f7f7f', alpha=0.7, label='Discrete Solver Step', zorder=3)
    
    # Highlight baseline model (0.24 um)
    base_trans = df_trans[df_trans['Matrix_Seed'] == 0.24].iloc[0]
    ax1.scatter([base_trans['Matrix_Seed']], [base_trans[y_col]], s=180, facecolor='none', edgecolor='#d62728', linewidth=2.2, zorder=5, label=r'Baseline Model (0.24 $\mu$m)')
    
    for _, row in df_trans.iterrows():
        val = row[y_col]
        label = f"{int(row['Num_Elements']/1000)}k elems\n{val:.2f} MPa"
        s = row['Matrix_Seed']
        if s == 0.85:
            ax1.annotate(label, (s, val), textcoords="offset points", xytext=(0, 10), ha='center', fontsize=8.8, fontweight='bold', color='#004085')
        elif s == 0.46:
            ax1.annotate(label, (s, val), textcoords="offset points", xytext=(-8, 10), ha='right', fontsize=8.8, fontweight='bold', color='#004085')
        elif s == 0.32:
            ax1.annotate(label, (s, val), textcoords="offset points", xytext=(0, -26), ha='center', fontsize=8.8, fontweight='bold', color='#004085')
        elif s == 0.24:
            ax1.annotate(label, (s, val), textcoords="offset points", xytext=(8, 12), ha='left', fontsize=8.8, fontweight='bold', color='#d62728')
        
    ax1.set_title(r'(a) Transverse Mesh Refinement: Peak Compressive Stress (Constant $AR = 5.0$, Rev4)', fontsize=12, fontweight='bold', pad=10)
    ax1.set_xlabel(r'Matrix Seed Size, $m_{\mathrm{seed}}$ [$\mu$m] (Refinement $\rightarrow$)', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Peak Compressive Stress [MPa]', fontsize=11, fontweight='bold')
    ax1.invert_xaxis()
    ax1.set_ylim(685, 710)
    ax1.axhspan(ref_trans_cont * 0.99, ref_trans_cont * 1.01, color='#2ca02c', alpha=0.12, label=r'$\pm 1.0\%$ Convergence Band')
    ax1.axhline(ref_trans_cont, color='gray', linestyle=':', alpha=0.6, linewidth=1.0)
    ax1.axvline(0.24, color='gray', linestyle='-.', alpha=0.6, linewidth=1.0)
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend(loc='lower left', frameon=True, framealpha=0.92, fontsize=8.5)
    
    # --- (b) Top-Right: Longitudinal Peak Stress ---
    ax2.plot(df_long['AspectRatio'], df_long[y_col], marker='s', linestyle='-', linewidth=2.2, markersize=8, color='#2ca02c', label='Continuous Peak (Interpolated)', zorder=4)
    ax2.plot(df_long['AspectRatio'], df_long['Peak_Stress'], marker='x', linestyle=':', linewidth=1.2, markersize=7, color='#7f7f7f', alpha=0.7, label='Discrete Solver Step', zorder=3)
    
    # Highlight baseline model (AR = 5.0)
    base_long = df_long[df_long['AspectRatio'] == 5.0].iloc[0]
    ax2.scatter([base_long['AspectRatio']], [base_long[y_col]], s=180, facecolor='none', edgecolor='#d62728', linewidth=2.2, zorder=5, label='Baseline Model ($AR = 5.0$)')
    
    for _, row in df_long.iterrows():
        val = row[y_col]
        label = f"{int(row['Num_Elements']/1000)}k elems\n{val:.2f} MPa"
        ar = row['AspectRatio']
        if ar == 2.5:
            ax2.annotate(label, (ar, val), textcoords="offset points", xytext=(0, -26), ha='center', fontsize=8.8, fontweight='bold', color='#1b5e20')
        elif ar == 5.0:
            ax2.annotate(label, (ar, val), textcoords="offset points", xytext=(0, 12), ha='center', fontsize=8.8, fontweight='bold', color='#d62728')
        elif ar == 7.5:
            ax2.annotate(label, (ar, val), textcoords="offset points", xytext=(0, -26), ha='center', fontsize=8.8, fontweight='bold', color='#1b5e20')
        elif ar == 10.0:
            ax2.annotate(label, (ar, val), textcoords="offset points", xytext=(0, 12), ha='center', fontsize=8.8, fontweight='bold', color='#1b5e20')
            
    ax2.set_title(r'(b) Longitudinal Mesh Discretization: Peak Compressive Stress (Constant $m_{\mathrm{seed}} = 0.24\,\mu$m, Rev4)', fontsize=12, fontweight='bold', pad=10)
    ax2.set_xlabel(r'Target Kink-Band Aspect Ratio, $AR_{\mathrm{target}}$ [-] (Refinement $\leftarrow$)', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Peak Compressive Stress [MPa]', fontsize=11, fontweight='bold')
    ax2.set_ylim(685, 710)
    ax2.axhspan(ref_long_cont * 0.99, ref_long_cont * 1.01, color='#2ca02c', alpha=0.12, label=r'$\pm 1.0\%$ Convergence Band')
    ax2.axhline(ref_long_cont, color='gray', linestyle=':', alpha=0.6, linewidth=1.0)
    ax2.axvline(5.0, color='gray', linestyle='-.', alpha=0.6, linewidth=1.0)
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.legend(loc='lower left', frameon=True, framealpha=0.92, fontsize=8.5)
    
    # --- (c) Bottom-Left: Transverse Relative Discretization Error (%) ---
    ax3.plot(df_trans['Matrix_Seed'], df_trans['Error_Cont'], marker='o', linestyle='-', linewidth=2.4, markersize=8, color='#0052cc', label='Continuous Peak Error', zorder=4)
    ax3.plot(df_trans['Matrix_Seed'], df_trans['Error_Disc'], marker='x', linestyle=':', linewidth=1.2, markersize=7, color='#7f7f7f', alpha=0.7, label='Discrete Peak Error', zorder=3)
    
    # Highlight baseline model (0.24 um)
    ax3.scatter([base_trans['Matrix_Seed']], [base_trans['Error_Cont']], s=180, facecolor='none', edgecolor='#d62728', linewidth=2.2, zorder=5, label='Baseline Model (Finest, Ref: 0.00%)')
    
    # Shaded convergence zones
    ax3.axhspan(0.0, 1.0, color='#2ca02c', alpha=0.14, label='Engineering Convergence Criterion (\u2264 1.0%)')
    ax3.axhline(0.5, color='#e67e22', linestyle='--', linewidth=1.2, alpha=0.8, label='Strict Convergence Criterion (0.5%)')
    ax3.axvline(0.24, color='gray', linestyle='-.', alpha=0.6, linewidth=1.0)
    
    for _, row in df_trans.iterrows():
        err = row['Error_Cont']
        s = row['Matrix_Seed']
        label = f"{err:.2f}%" if s != 0.24 else "Ref: 0.00%"
        if s == 0.85:
            ax3.annotate(label, (s, err), textcoords="offset points", xytext=(0, 10), ha='center', fontsize=9.0, fontweight='bold', color='#003366')
        elif s == 0.46:
            ax3.annotate(label, (s, err), textcoords="offset points", xytext=(-6, 10), ha='right', fontsize=9.0, fontweight='bold', color='#003366')
        elif s == 0.32:
            ax3.annotate(label, (s, err), textcoords="offset points", xytext=(-8, 10), ha='right', fontsize=9.0, fontweight='bold', color='#003366')
        elif s == 0.24:
            ax3.annotate(label, (s, err), textcoords="offset points", xytext=(12, 12), ha='left', fontsize=9.0, fontweight='bold', color='#d62728')
            
    ax3.set_title(r'(c) Transverse Relative Discretization Error, $e_{\mathrm{trans}}$ (Ref: $0.24\,\mu$m, 156.6k elems, Rev4)', fontsize=12, fontweight='bold', pad=10)
    ax3.set_xlabel(r'Matrix Seed Size, $m_{\mathrm{seed}}$ [$\mu$m] (Refinement $\rightarrow$)', fontsize=11, fontweight='bold')
    ax3.set_ylabel(r'Relative Discretization Error, $e_{\mathrm{rel}}$ [%]', fontsize=11, fontweight='bold')
    ax3.invert_xaxis()
    ax3.set_ylim(-0.05, 1.25)
    ax3.grid(True, linestyle='--', alpha=0.6)
    ax3.legend(loc='upper left', frameon=True, framealpha=0.92, fontsize=8.5)
    
    # --- (d) Bottom-Right: Longitudinal Relative Discretization Error (%) ---
    ax4.plot(df_long['AspectRatio'], df_long['Error_Cont'], marker='s', linestyle='-', linewidth=2.4, markersize=8, color='#1b7837', label='Continuous Peak Error', zorder=4)
    ax4.plot(df_long['AspectRatio'], df_long['Error_Disc'], marker='x', linestyle=':', linewidth=1.2, markersize=7, color='#7f7f7f', alpha=0.7, label='Discrete Peak Error', zorder=3)
    
    # Highlight baseline model (AR = 5.0)
    ax4.scatter([base_long['AspectRatio']], [base_long['Error_Cont']], s=180, facecolor='none', edgecolor='#d62728', linewidth=2.2, zorder=5, label=f'Baseline Model (Error = {base_long["Error_Cont"]:.2f}%)')
    
    # Shaded convergence zones
    ax4.axhspan(0.0, 1.0, color='#2ca02c', alpha=0.14, label='Engineering Convergence Criterion (\u2264 1.0%)')
    ax4.axhline(0.5, color='#e67e22', linestyle='--', linewidth=1.2, alpha=0.8, label='Strict Convergence Criterion (0.5%)')
    ax4.axvline(5.0, color='gray', linestyle='-.', alpha=0.6, linewidth=1.0)
    
    for _, row in df_long.iterrows():
        err = row['Error_Cont']
        ar = row['AspectRatio']
        label = f"{err:.2f}%" if ar != 2.5 else "Ref: 0.00%"
        if ar == 2.5:
            ax4.annotate(label, (ar, err), textcoords="offset points", xytext=(8, 8), ha='left', fontsize=9.0, fontweight='bold', color='#1b5e20')
        elif ar == 5.0:
            ax4.annotate(label, (ar, err), textcoords="offset points", xytext=(0, 12), ha='center', fontsize=9.0, fontweight='bold', color='#d62728')
        elif ar == 7.5:
            ax4.annotate(label, (ar, err), textcoords="offset points", xytext=(0, 10), ha='center', fontsize=9.0, fontweight='bold', color='#1b5e20')
        elif ar == 10.0:
            ax4.annotate(label, (ar, err), textcoords="offset points", xytext=(0, 10), ha='center', fontsize=9.0, fontweight='bold', color='#1b5e20')
            
    ax4.set_title(r'(d) Longitudinal Relative Discretization Error, $e_{\mathrm{long}}$ (Ref: $AR = 2.5$, 246.1k elems, Rev4)', fontsize=12, fontweight='bold', pad=10)
    ax4.set_xlabel(r'Target Kink-Band Aspect Ratio, $AR_{\mathrm{target}}$ [-] (Refinement $\leftarrow$)', fontsize=11, fontweight='bold')
    ax4.set_ylabel(r'Relative Discretization Error, $e_{\mathrm{rel}}$ [%]', fontsize=11, fontweight='bold')
    ax4.set_ylim(-0.05, 1.25)
    ax4.grid(True, linestyle='--', alpha=0.6)
    ax4.legend(loc='upper right', frameon=True, framealpha=0.92, fontsize=8.5)
    
    fig1.suptitle('Comprehensive Mesh Convergence and Discretization Error Analysis (Rev4 Symmetric)', fontsize=14, fontweight='bold', y=0.99)
    fig1.tight_layout()
    save_dual(fig1, 'mesh_convergence_plot.png')
    plt.close(fig1)

    # -------------------------------------------------------------------------
    # PLOT 1B: Standalone Dedicated 2-Panel Relative Discretization Error Figure
    # -------------------------------------------------------------------------
    fig1b, (ax1b_l, ax1b_r) = plt.subplots(1, 2, figsize=(15.5, 6.2), sharey=True)
    
    # Left: Transverse
    ax1b_l.plot(df_trans['Matrix_Seed'], df_trans['Error_Cont'], marker='o', linestyle='-', linewidth=2.5, markersize=8.5, color='#0052cc', label='Continuous Peak Error', zorder=4)
    ax1b_l.plot(df_trans['Matrix_Seed'], df_trans['Error_Disc'], marker='x', linestyle=':', linewidth=1.4, markersize=7.5, color='#7f7f7f', alpha=0.75, label='Discrete Solver Step Error', zorder=3)
    ax1b_l.scatter([base_trans['Matrix_Seed']], [base_trans['Error_Cont']], s=220, facecolor='none', edgecolor='#d62728', linewidth=2.4, zorder=5, label='Baseline Model (Ref: 0.00%)')
    
    ax1b_l.axhspan(0.0, 1.0, color='#2ca02c', alpha=0.15, label='Engineering Convergence Criterion (\u2264 1.0%)')
    ax1b_l.axhline(0.5, color='#e67e22', linestyle='--', linewidth=1.3, alpha=0.85, label='Strict Convergence Criterion (0.5%)')
    ax1b_l.axvline(0.24, color='gray', linestyle='-.', alpha=0.65, linewidth=1.1)
    
    for _, row in df_trans.iterrows():
        err = row['Error_Cont']
        s = row['Matrix_Seed']
        label = f"{int(row['Num_Elements']/1000)}k elems\n({err:.2f}%)" if s != 0.24 else f"{int(row['Num_Elements']/1000)}k elems\n(Ref: 0.00%)"
        if s == 0.85:
            ax1b_l.annotate(label, (s, err), textcoords="offset points", xytext=(0, 12), ha='center', fontsize=8.8, fontweight='bold', color='#003366')
        elif s == 0.46:
            ax1b_l.annotate(label, (s, err), textcoords="offset points", xytext=(-6, 12), ha='right', fontsize=8.8, fontweight='bold', color='#003366')
        elif s == 0.32:
            ax1b_l.annotate(label, (s, err), textcoords="offset points", xytext=(-10, 12), ha='right', fontsize=8.8, fontweight='bold', color='#003366')
        elif s == 0.24:
            ax1b_l.annotate(label, (s, err), textcoords="offset points", xytext=(14, 12), ha='left', fontsize=8.8, fontweight='bold', color='#d62728')
            
    ax1b_l.set_title(r'Transverse Mesh Refinement Error (Constant $AR = 5.0$, Ref: $0.24\,\mu$m, Rev4)', fontsize=12, fontweight='bold', pad=12)
    ax1b_l.set_xlabel(r'Matrix Seed Size, $m_{\mathrm{seed}}$ [$\mu$m] (Refinement $\rightarrow$)', fontsize=11, fontweight='bold')
    ax1b_l.set_ylabel(r'Relative Discretization Error, $e_{\mathrm{rel}} = \frac{|\sigma_{\mathrm{peak}} - \sigma_{\mathrm{ref}}|}{\sigma_{\mathrm{ref}}} \times 100\%$ [%]', fontsize=11, fontweight='bold')
    ax1b_l.invert_xaxis()
    ax1b_l.set_ylim(-0.05, 1.25)
    ax1b_l.grid(True, linestyle='--', alpha=0.6)
    ax1b_l.legend(loc='upper left', frameon=True, framealpha=0.92, fontsize=8.8)
    
    # Right: Longitudinal
    ax1b_r.plot(df_long['AspectRatio'], df_long['Error_Cont'], marker='s', linestyle='-', linewidth=2.5, markersize=8.5, color='#1b7837', label='Continuous Peak Error', zorder=4)
    ax1b_r.plot(df_long['AspectRatio'], df_long['Error_Disc'], marker='x', linestyle=':', linewidth=1.4, markersize=7.5, color='#7f7f7f', alpha=0.75, label='Discrete Solver Step Error', zorder=3)
    ax1b_r.scatter([base_long['AspectRatio']], [base_long['Error_Cont']], s=220, facecolor='none', edgecolor='#d62728', linewidth=2.4, zorder=5, label=f'Baseline Model (Error = {base_long["Error_Cont"]:.2f}%)')
    
    ax1b_r.axhspan(0.0, 1.0, color='#2ca02c', alpha=0.15, label='Engineering Convergence Criterion (\u2264 1.0%)')
    ax1b_r.axhline(0.5, color='#e67e22', linestyle='--', linewidth=1.3, alpha=0.85, label='Strict Convergence Criterion (0.5%)')
    ax1b_r.axvline(5.0, color='gray', linestyle='-.', alpha=0.65, linewidth=1.1)
    
    for _, row in df_long.iterrows():
        err = row['Error_Cont']
        ar = row['AspectRatio']
        label = f"{int(row['Num_Elements']/1000)}k elems\n({err:.2f}%)" if ar != 2.5 else f"{int(row['Num_Elements']/1000)}k elems\n(Ref: 0.00%)"
        if ar == 2.5:
            ax1b_r.annotate(label, (ar, err), textcoords="offset points", xytext=(8, 8), ha='left', fontsize=8.8, fontweight='bold', color='#1b5e20')
        elif ar == 5.0:
            ax1b_r.annotate(label, (ar, err), textcoords="offset points", xytext=(0, 12), ha='center', fontsize=8.8, fontweight='bold', color='#d62728')
        elif ar == 7.5:
            ax1b_r.annotate(label, (ar, err), textcoords="offset points", xytext=(0, 12), ha='center', fontsize=8.8, fontweight='bold', color='#1b5e20')
        elif ar == 10.0:
            ax1b_r.annotate(label, (ar, err), textcoords="offset points", xytext=(0, 12), ha='center', fontsize=8.8, fontweight='bold', color='#1b5e20')
            
    ax1b_r.set_title(r'Longitudinal Mesh Refinement Error (Constant $m_{\mathrm{seed}} = 0.24\,\mu$m, Ref: $AR = 2.5$, Rev4)', fontsize=12, fontweight='bold', pad=12)
    ax1b_r.set_xlabel(r'Target Kink-Band Aspect Ratio, $AR_{\mathrm{target}}$ [-] (Refinement $\leftarrow$)', fontsize=11, fontweight='bold')
    ax1b_r.set_ylim(-0.05, 1.25)
    ax1b_r.grid(True, linestyle='--', alpha=0.6)
    ax1b_r.legend(loc='upper right', frameon=True, framealpha=0.92, fontsize=8.8)
    
    fig1b.suptitle('Publication Verification: Relative Discretization Error \u2264 0.35% Across All 7 Finite Element Models (Rev4)', fontsize=13.5, fontweight='bold', y=0.98)
    fig1b.tight_layout()
    save_dual(fig1b, 'mesh_convergence_error_plot.png')
    plt.close(fig1b)

    # -------------------------------------------------------------------------
    # PLOT 2: Efficiency (Solving Time vs Peak Stress)
    # -------------------------------------------------------------------------
    if 'Solving_Time_Hours' in df.columns:
        df_time = df[df['Solving_Time_Hours'] > 0.0]
        
        fig2, ax = plt.subplots(figsize=(10.5, 6.2))
        
        for i, row in df_time.iterrows():
            is_trans = (row['AspectRatio'] == 5.0 and row['Matrix_Seed'] != 0.24)
            is_base = (row['AspectRatio'] == 5.0 and row['Matrix_Seed'] == 0.24)
            
            c = '#1f77b4' if is_trans else ('#d95f02' if not is_base else '#2ca02c')
            
            ax.scatter(row['Peak_Stress'], row['Solving_Time_Hours'], color=c, s=110, zorder=4, edgecolor='black', linewidth=0.8)
            label = f"M{row['Matrix_Seed']:.2f} AR{row['AspectRatio']:.1f}\n({row['Solving_Time_Hours']:.2f}h)"
            
            if row['Matrix_Seed'] == 0.85:
                xytext = (10, 4); ha = 'left'
            elif row['Matrix_Seed'] == 0.46:
                xytext = (-12, 10); ha = 'right'
            elif row['Matrix_Seed'] == 0.32:
                xytext = (-10, 8); ha = 'right'
            elif row['Matrix_Seed'] == 0.24 and row['AspectRatio'] == 2.5:
                xytext = (12, 4); ha = 'left'
            elif row['Matrix_Seed'] == 0.24 and row['AspectRatio'] == 5.0:
                xytext = (12, 6); ha = 'left'
            elif row['Matrix_Seed'] == 0.24 and row['AspectRatio'] == 7.5:
                xytext = (-10, -12); ha = 'right'
            elif row['Matrix_Seed'] == 0.24 and row['AspectRatio'] == 10.0:
                xytext = (10, -10); ha = 'left'
            else:
                xytext = (10, 4); ha = 'left'
                
            ax.annotate(label, (row['Peak_Stress'], row['Solving_Time_Hours']),
                        textcoords="offset points", xytext=xytext, ha=ha, fontsize=8.6, fontweight='bold', color='#2b2b2b')
            
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], marker='o', color='w', markerfacecolor='#1f77b4', markersize=9, label='Transverse Study (AR=5.0)'),
            Line2D([0], [0], marker='s', color='w', markerfacecolor='#d95f02', markersize=9, label='Longitudinal Study (M=0.24 um)'),
            Line2D([0], [0], marker='D', color='w', markerfacecolor='#2ca02c', markersize=9, label='Baseline Model (M=0.24 um, AR=5.0)')
        ]
        ax.legend(handles=legend_elements, loc='upper center', frameon=True, framealpha=0.92, fontsize=9.5)
        
        ax.set_title('Mesh Efficiency: Solving Time vs Peak Compressive Stress (Rev4)', fontsize=13, fontweight='bold', pad=12)
        ax.set_xlabel('Peak Compressive Stress [MPa]', fontsize=11, fontweight='bold')
        ax.set_ylabel('Solving Time [Hours]', fontsize=11, fontweight='bold')
        ax.set_xlim(y_min_val - y_pad * 1.5, y_max_val + y_pad * 1.5)
        ax.set_ylim(-0.3, max(df_time['Solving_Time_Hours']) * 1.15)
        ax.grid(True, linestyle='--', alpha=0.6)
        
        fig2.tight_layout()
        save_dual(fig2, 'mesh_efficiency_plot.png')
        plt.close(fig2)
        
        # -------------------------------------------------------------------------
        # PLOT 3: Dual-Axis Split Plots for Transverse (m_seed) and Longitudinal (AR)
        # -------------------------------------------------------------------------
        fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
        
        color_stress = '#1f77b4'
        color_time = '#d62728'
        
        ax3a.set_xlabel(r'Matrix Seed Size, $m_{\mathrm{seed}}$ [$\mu$m] (Refinement $\rightarrow$)', fontsize=11, fontweight='bold')
        ax3a.set_ylabel('Peak Compressive Stress [MPa]', color=color_stress, fontsize=11, fontweight='bold')
        l_stress_a = ax3a.plot(df_trans['Matrix_Seed'], df_trans['Peak_Stress'], marker='o', color=color_stress, linewidth=2.2, markersize=8, label='Peak Stress')
        ax3a.tick_params(axis='y', labelcolor=color_stress)
        ax3a.invert_xaxis()
        ax3a.grid(True, linestyle='--', alpha=0.5)
        
        ax3a_time = ax3a.twinx()
        ax3a_time.set_ylabel('Solving Time [Hours]', color=color_time, fontsize=11, fontweight='bold')
        l_time_a = ax3a_time.plot(df_trans['Matrix_Seed'], df_trans['Solving_Time_Hours'], marker='s', color=color_time, linewidth=2.0, linestyle='--', markersize=7.5, label='Solving Time')
        ax3a_time.tick_params(axis='y', labelcolor=color_time)
        ax3a.set_title(r'Effect of Transverse Mesh Density (Constant $AR=5.0$, Rev4)', fontsize=12, fontweight='bold', pad=10)
        
        ax3b.set_xlabel(r'Target Kink-Band Aspect Ratio, $AR_{\mathrm{target}}$ [-]', fontsize=11, fontweight='bold')
        l_stress_b = ax3b.plot(df_long['AspectRatio'], df_long['Peak_Stress'], marker='o', color=color_stress, linewidth=2.2, markersize=8, label='Peak Stress')
        ax3b.tick_params(axis='y', labelcolor=color_stress)
        ax3b.grid(True, linestyle='--', alpha=0.5)
        
        ax3b_time = ax3b.twinx()
        ax3b_time.set_ylabel('Solving Time [Hours]', color=color_time, fontsize=11, fontweight='bold')
        l_time_b = ax3b_time.plot(df_long['AspectRatio'], df_long['Solving_Time_Hours'], marker='s', color=color_time, linewidth=2.0, linestyle='--', markersize=7.5, label='Solving Time')
        ax3b_time.tick_params(axis='y', labelcolor=color_time)
        ax3b.set_title(r'Effect of Longitudinal Mesh Density (Constant $m_{\mathrm{seed}}=0.24\,\mu$m, Rev4)', fontsize=12, fontweight='bold', pad=10)
        
        max_time = max(df_time['Solving_Time_Hours']) * 1.15
        ax3a_time.set_ylim(0.0, max_time)
        ax3b_time.set_ylim(0.0, max_time)
        ax3a.set_ylim(y_min_val - y_pad, y_max_val + y_pad)
        
        lines_a = l_stress_a + l_time_a
        labels_a = [l.get_label() for l in lines_a]
        ax3a.legend(lines_a, labels_a, loc='upper center', frameon=True, framealpha=0.92, fontsize=9.2)
        
        lines_b = l_stress_b + l_time_b
        labels_b = [l.get_label() for l in lines_b]
        ax3b.legend(lines_b, labels_b, loc='upper center', frameon=True, framealpha=0.92, fontsize=9.2)
        
        fig3.tight_layout()
        save_dual(fig3, 'mesh_efficiency_split_plot.png')
        plt.close(fig3)

        # -------------------------------------------------------------------------
        # PLOT 4: Separate Transverse Mesh Efficiency Plot
        # -------------------------------------------------------------------------
        fig4, ax4 = plt.subplots(figsize=(8, 6))
        ax4.set_xlabel(r'Matrix Seed Size, $m_{\mathrm{seed}}$ [$\mu$m] (Refinement $\rightarrow$)', fontsize=11, fontweight='bold')
        ax4.set_ylabel('Peak Compressive Stress [MPa]', color=color_stress, fontsize=11, fontweight='bold')
        l_stress_4 = ax4.plot(df_trans['Matrix_Seed'], df_trans['Peak_Stress'], marker='o', color=color_stress, linewidth=2.2, markersize=8, label='Peak Stress')
        ax4.tick_params(axis='y', labelcolor=color_stress)
        ax4.set_ylim(y_min_val - y_pad, y_max_val + y_pad)
        ax4.invert_xaxis()
        ax4.grid(True, linestyle='--', alpha=0.5)
        
        ax4_time = ax4.twinx()
        ax4_time.set_ylabel('Solving Time [Hours]', color=color_time, fontsize=11, fontweight='bold')
        l_time_4 = ax4_time.plot(df_trans['Matrix_Seed'], df_trans['Solving_Time_Hours'], marker='s', color=color_time, linewidth=2.0, linestyle='--', markersize=7.5, label='Solving Time')
        ax4_time.tick_params(axis='y', labelcolor=color_time)
        ax4_time.set_ylim(0.0, max_time)
        
        lines_4 = l_stress_4 + l_time_4
        labels_4 = [l.get_label() for l in lines_4]
        ax4.legend(lines_4, labels_4, loc='upper center', frameon=True, framealpha=0.92, fontsize=9.5)
        ax4.set_title(r'Mesh Efficiency: Transverse Density (Constant $AR=5.0$, Rev4)', fontsize=12, fontweight='bold', pad=12)
        
        fig4.tight_layout()
        save_dual(fig4, 'mesh_efficiency_transverse_plot.png')
        plt.close(fig4)

        # -------------------------------------------------------------------------
        # PLOT 5: Separate Longitudinal Mesh Efficiency Plot
        # -------------------------------------------------------------------------
        fig5, ax5 = plt.subplots(figsize=(8, 6))
        ax5.set_xlabel(r'Target Kink-Band Aspect Ratio, $AR_{\mathrm{target}}$ [-]', fontsize=11, fontweight='bold')
        ax5.set_ylabel('Peak Compressive Stress [MPa]', color=color_stress, fontsize=11, fontweight='bold')
        l_stress_5 = ax5.plot(df_long['AspectRatio'], df_long['Peak_Stress'], marker='o', color=color_stress, linewidth=2.2, markersize=8, label='Peak Stress')
        ax5.tick_params(axis='y', labelcolor=color_stress)
        ax5.grid(True, linestyle='--', alpha=0.5)
        
        base_series = df_long[df_long['AspectRatio'] == 5.0]['Peak_Stress']
        sigma_ref = base_series.values[0] if len(base_series) > 0 else df_long['Peak_Stress'].iloc[0]
        tol = 0.001  # ±0.1% convergence tolerance
        y_low = sigma_ref * (1.0 - tol)
        y_high = sigma_ref * (1.0 + tol)
        
        band_5 = ax5.axhspan(y_low, y_high, facecolor='#2ca02c', alpha=0.18, edgecolor='#2ca02c', linestyle='--', linewidth=1.2,
                             label=rf'Convergence Band ($\pm 0.1\%$, {sigma_ref:.3f} MPa)')
        ax5.axhline(sigma_ref, color='#1b5e20', linestyle=':', linewidth=1.0, alpha=0.8)
        
        data_min = min(df_long['Peak_Stress'].min(), y_low)
        data_max = max(df_long['Peak_Stress'].max(), y_high)
        span = data_max - data_min
        ax5.set_ylim(data_min - 0.25 * span, data_max + 0.35 * span)
        
        ax5_time = ax5.twinx()
        ax5_time.set_ylabel('Solving Time [Hours]', color=color_time, fontsize=11, fontweight='bold')
        l_time_5 = ax5_time.plot(df_long['AspectRatio'], df_long['Solving_Time_Hours'], marker='s', color=color_time, linewidth=2.0, linestyle='--', markersize=7.5, label='Solving Time')
        ax5_time.tick_params(axis='y', labelcolor=color_time)
        ax5_time.set_ylim(0.0, max(df_long['Solving_Time_Hours']) * 1.15)
        
        lines_5 = l_stress_5 + l_time_5 + [band_5]
        labels_5 = [l.get_label() for l in lines_5]
        ax5.legend(lines_5, labels_5, loc='upper right', frameon=True, framealpha=0.95, fontsize=9.2)
        ax5.set_title(r'Mesh Efficiency: Longitudinal Density (Constant $m_{\mathrm{seed}}=0.24\,\mu$m, Rev4)', fontsize=12, fontweight='bold', pad=12)
        
        fig5.tight_layout()
        save_dual(fig5, 'mesh_efficiency_longitudinal_plot.png')
        plt.close(fig5)
        
    print("\nSUCCESS: All mesh convergence, relative error, and efficiency plots generated successfully!")

if __name__ == '__main__':
    plot_convergence()
