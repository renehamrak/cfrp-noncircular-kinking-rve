"""
compare_non_circular_packings_tractions.py

Master comparative analysis of fiber/matrix interface tractions across all
8 non-circular composite configurations:
  - Trilobal Triangular (Config Y & Z)
  - Trilobal Hexagonal (Config Y & Z)
  - Triangular Triangular (Config Y & Z)
  - Triangular Hexagonal (Config Y & Z)

Plots Generated:
1. Fig2_Combined_Tractions_Sensitivity_Normal.png:
   Peak interfacial peeling tension (t_n,max) and compressive pinching (|t_n,min|) vs phi_0.
2. Fig3_Combined_Tractions_Sensitivity_Shear.png:
   Peak resultant shear (tau_s,max) and circumferential shear (|tau_circ|_max) vs phi_0.
3. Fig4_Combined_Tractions_Profiles_Phi1_0.png:
   Cartesian profiles of t_n(theta) and tau_s(theta) around circumference at phi_0 = 1.0 deg.
4. Fig5_Combined_Tractions_Profiles_Phi3_0.png:
   Cartesian profiles of t_n(theta) and tau_s(theta) around circumference at phi_0 = 3.0 deg.
5. Fig6_Combined_Tractions_Polar_8Packings_Phi1_0.png:
   8-panel polar comparison showing normal tension/compression lobes and shear tractions at phi_0 = 1.0 deg.
6. Fig7_Combined_Tractions_Polar_8Packings_Phi3_0.png:
   8-panel polar comparison showing normal tension/compression lobes and shear tractions at phi_0 = 3.0 deg.
7. Combined_Non_Circular_Interface_Tractions_Summary.csv:
   Master aggregated table of interfacial tractions across all 64 models.
"""

import os
import shutil
import glob
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['mathtext.fontset'] = 'dejavusans'

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)

ARTIFACT_DIRS = [
    r'C:\Users\reneh\Documents\AU (Local)\4th Semester\Rene_Hamrak_Master_Thesis',
    r'C:\Users\reneh\.gemini\antigravity\brain\0303bf0a-60b3-418a-bc0f-c28b8587680d',
    r'C:\Users\reneh\.gemini\antigravity-ide\brain\0303bf0a-60b3-418a-bc0f-c28b8587680d'
]

def save_dual(fig, filename):
    fig.savefig(filename, dpi=300, bbox_inches='tight')
    print("Saved: {}".format(os.path.abspath(filename)))
    for adir in ARTIFACT_DIRS:
        if os.path.exists(adir):
            dest = os.path.join(adir, os.path.basename(filename))
            try:
                shutil.copy2(filename, dest)
                print("Saved to artifacts: {}".format(dest))
            except Exception as e:
                print("Artifact copy failed: {}".format(e))

def run_comparison():
    base_dir = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
    
    dirs = [
        ('Trilobal Triangular', os.path.join(base_dir, 'Trilobal_Triangular', '2_Comparison_model'), 'Tril_Tria'),
        ('Trilobal Hexagonal', os.path.join(base_dir, 'Trilobal_Hexagonal', '2_Comparison_model'), 'Tril_Hexa'),
        ('Triangular Triangular', os.path.join(base_dir, 'Triangular_Triangular', '2_Comparison_model'), 'Tria_Tria'),
        ('Triangular Hexagonal', os.path.join(base_dir, 'Triangular_Hexagonal', '2_Comparison_model'), 'Tria_Hexa')
    ]
    
    # 1. Collect Summaries
    summaries = []
    for arch_name, arch_dir, prefix in dirs:
        sum_path = os.path.join(arch_dir, 'interface_tractions_summary.csv')
        if os.path.exists(sum_path):
            df = pd.read_csv(sum_path)
            for _, row in df.iterrows():
                cfg = str(row['Config']).strip()
                lbl = "{} (Config {})".format(arch_name, cfg)
                summaries.append({
                    'Packing_Label': lbl,
                    'Architecture': arch_name,
                    'Config': cfg,
                    'Prefix': prefix,
                    'Model_Name': row['Model_Name'],
                    'Phi_deg': float(row['Phi_deg']),
                    'Beta_deg': float(row['Beta_deg']),
                    'Peak_Stress_MPa': float(row['Peak_Stress_MPa']),
                    'Max_Tn_Tension_MPa': float(row['Max_Tn_Tension_MPa']),
                    'Min_Tn_Compression_MPa': float(row['Min_Tn_Compression_MPa']),
                    'Max_Tau_s_MPa': float(row['Max_Tau_s_MPa']),
                    'Max_Tau_Long_MPa': float(row['Max_Tau_Long_MPa']),
                    'Max_Tau_Circ_MPa': float(row['Max_Tau_Circ_MPa'])
                })
        else:
            print("[NOTICE] Summary not found: {}".format(sum_path))
            
    if not summaries:
        print("[ERROR] No summary data available.")
        return
        
    df_all = pd.DataFrame(summaries)
    df_all.sort_values(by=['Packing_Label', 'Phi_deg'], inplace=True)
    
    master_csv = 'Combined_Non_Circular_Interface_Tractions_Summary.csv'
    df_all.to_csv(master_csv, index=False)
    print("Exported master summary to: {}".format(os.path.abspath(master_csv)))
    for adir in ARTIFACT_DIRS:
        if os.path.exists(adir):
            shutil.copy2(master_csv, os.path.join(adir, master_csv))
            
    # Series styles definition
    styles = {
        'Trilobal Triangular (Config Y)': {'color': '#d95f02', 'marker': 'o', 'ls': '-'},
        'Trilobal Triangular (Config Z)': {'color': '#fd8d3c', 'marker': 'o', 'ls': '--'},
        'Trilobal Hexagonal (Config Y)':  {'color': '#b15928', 'marker': 's', 'ls': '-'},
        'Trilobal Hexagonal (Config Z)':  {'color': '#fdbf6f', 'marker': 's', 'ls': '--'},
        'Triangular Triangular (Config Y)': {'color': '#7570b3', 'marker': '^', 'ls': '-'},
        'Triangular Triangular (Config Z)': {'color': '#9e9ac8', 'marker': '^', 'ls': '--'},
        'Triangular Hexagonal (Config Y)':  {'color': '#1b9e77', 'marker': 'd', 'ls': '-'},
        'Triangular Hexagonal (Config Z)':  {'color': '#66c2a5', 'marker': 'd', 'ls': '--'}
    }
    
    # -------------------------------------------------------------
    # Plot 1 (Figure 2): Combined Sensitivity of Normal Peeling Tension & Compression
    # -------------------------------------------------------------
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.2), dpi=300)
    plt.subplots_adjust(wspace=0.22)
    
    for lbl, sub in df_all.groupby('Packing_Label'):
        st = styles.get(lbl, {'color': 'black', 'marker': 'x', 'ls': '-'})
        ax1.plot(sub['Phi_deg'], sub['Max_Tn_Tension_MPa'], label=lbl, 
                 color=st['color'], marker=st['marker'], linestyle=st['ls'], linewidth=2.0, markersize=6.0)
        ax2.plot(sub['Phi_deg'], np.abs(sub['Min_Tn_Compression_MPa']), label=lbl, 
                 color=st['color'], marker=st['marker'], linestyle=st['ls'], linewidth=2.0, markersize=6.0)
                 
    ax1.set_title(r'(a) Maximum Interfacial Peeling Tension $t_{n,\mathrm{max}}$', fontsize=12, fontweight='bold', pad=10)
    ax1.set_xlabel(r'Initial Misalignment Angle $\phi_0$ [$^\circ$]', fontsize=11, fontweight='bold')
    ax1.set_ylabel(r'Peeling Normal Traction $t_{n,\mathrm{max}}$ [MPa]', fontsize=11, fontweight='bold')
    ax1.set_xlim(0, 10.5)
    ax1.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 5.0, 10.0])
    ax1.grid(True, linestyle=':', alpha=0.6)
    ax1.legend(fontsize=8.5, loc='upper right', framealpha=0.92, ncol=1)
    
    ax2.set_title(r'(b) Maximum Interfacial Normal Compression $|t_{n,\mathrm{min}}|$', fontsize=12, fontweight='bold', pad=10)
    ax2.set_xlabel(r'Initial Misalignment Angle $\phi_0$ [$^\circ$]', fontsize=11, fontweight='bold')
    ax2.set_ylabel(r'Normal Compression $|t_{n,\mathrm{min}}|$ [MPa]', fontsize=11, fontweight='bold')
    ax2.set_xlim(0, 10.5)
    ax2.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 5.0, 10.0])
    ax2.grid(True, linestyle=':', alpha=0.6)
    ax2.legend(fontsize=8.5, loc='upper right', framealpha=0.92, ncol=1)
    
    fig1.suptitle('Figure 2: Influence of Non-Circular Architecture on Interfacial Normal Tractions at Peak Compressive Load', 
                  fontsize=13.5, fontweight='bold', y=0.99)
    save_dual(fig1, 'Fig2_Combined_Tractions_Sensitivity_Normal.png')
    plt.close(fig1)
    
    # -------------------------------------------------------------
    # Plot 2 (Figure 3): Combined Sensitivity of Interfacial Shear Tractions
    # -------------------------------------------------------------
    fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(16, 6.2), dpi=300)
    plt.subplots_adjust(wspace=0.22)
    
    for lbl, sub in df_all.groupby('Packing_Label'):
        st = styles.get(lbl, {'color': 'black', 'marker': 'x', 'ls': '-'})
        ax3.plot(sub['Phi_deg'], sub['Max_Tau_s_MPa'], label=lbl, 
                 color=st['color'], marker=st['marker'], linestyle=st['ls'], linewidth=2.0, markersize=6.0)
        ax4.plot(sub['Phi_deg'], sub['Max_Tau_Circ_MPa'], label=lbl, 
                 color=st['color'], marker=st['marker'], linestyle=st['ls'], linewidth=2.0, markersize=6.0)
                 
    ax3.axhline(51.96, color='red', linestyle='-.', linewidth=1.5, label=r'$\tau_y \approx 52$ MPa (Matrix Yield)')
    ax3.set_title(r'(a) Maximum Resultant Shear Traction $\tau_{s,\mathrm{max}}$ (Matrix Yield Saturation)', fontsize=12, fontweight='bold', pad=10)
    ax3.set_xlabel(r'Initial Misalignment Angle $\phi_0$ [$^\circ$]', fontsize=11, fontweight='bold')
    ax3.set_ylabel(r'Resultant Shear Traction $\tau_{s,\mathrm{max}}$ [MPa]', fontsize=11, fontweight='bold')
    ax3.set_xlim(0, 10.5)
    ax3.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 5.0, 10.0])
    ax3.grid(True, linestyle=':', alpha=0.6)
    ax3.legend(fontsize=8.5, loc='lower right', framealpha=0.92, ncol=1)
    
    ax4.set_title(r'(b) Maximum Circumferential Shear Traction $|\tau_{\mathrm{circ}}|_\mathrm{max}$', fontsize=12, fontweight='bold', pad=10)
    ax4.set_xlabel(r'Initial Misalignment Angle $\phi_0$ [$^\circ$]', fontsize=11, fontweight='bold')
    ax4.set_ylabel(r'Circumferential Shear $|\tau_{\mathrm{circ}}|_\mathrm{max}$ [MPa]', fontsize=11, fontweight='bold')
    ax4.set_xlim(0, 10.5)
    ax4.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 5.0, 10.0])
    ax4.grid(True, linestyle=':', alpha=0.6)
    ax4.legend(fontsize=8.5, loc='upper right', framealpha=0.92, ncol=1)
    
    fig2.suptitle('Figure 3: Influence of Non-Circular Architecture on Interfacial Shear Tractions at Peak Compressive Load', 
                  fontsize=13.5, fontweight='bold', y=0.99)
    save_dual(fig2, 'Fig3_Combined_Tractions_Sensitivity_Shear.png')
    plt.close(fig2)
    
    # -------------------------------------------------------------
    # Plot 3: Profile Overlays (Figures 4 and 5) & Polar 8-Packings (Figures 6 and 7)
    # -------------------------------------------------------------
    prof_fig_map = {1.0: ('Fig4', 4), 3.0: ('Fig5', 5)}
    polar_fig_map = {1.0: ('Fig6', 6), 3.0: ('Fig7', 7)}
    
    series_ordered = [
        ('Trilobal Triangular', 'Y', 'Tril_Tria', 'Trilobal Triangular (Config Y)'),
        ('Trilobal Triangular', 'Z', 'Tril_Tria', 'Trilobal Triangular (Config Z)'),
        ('Trilobal Hexagonal', 'Y', 'Tril_Hexa', 'Trilobal Hexagonal (Config Y)'),
        ('Trilobal Hexagonal', 'Z', 'Tril_Hexa', 'Trilobal Hexagonal (Config Z)'),
        ('Triangular Triangular', 'Y', 'Tria_Tria', 'Triangular Triangular (Config Y)'),
        ('Triangular Triangular', 'Z', 'Tria_Tria', 'Triangular Triangular (Config Z)'),
        ('Triangular Hexagonal', 'Y', 'Tria_Hexa', 'Triangular Hexagonal (Config Y)'),
        ('Triangular Hexagonal', 'Z', 'Tria_Hexa', 'Triangular Hexagonal (Config Z)')
    ]
    
    for target_phi in [1.0, 3.0]:
        target_str = str(target_phi).replace('.', '_')
        f_prof_tag, f_prof_num = prof_fig_map[target_phi]
        f_polar_tag, f_polar_num = polar_fig_map[target_phi]
        
        # Locate midspan CSV for each series
        csv_map = {}
        for arch_name, cfg, prefix, full_lbl in series_ordered:
            match_dir = None
            for d_name, d_path, pfx in dirs:
                if d_name == arch_name:
                    match_dir = d_path
                    break
            if match_dir:
                cand = glob.glob(os.path.join(match_dir, '{}_{}_P{}_*interface_tractions_midspan.csv'.format(prefix, cfg, target_str)))
                if cand:
                    csv_map[full_lbl] = cand[0]
                    
        # 1. Cartesian Overlay Plot
        fig_prof, (ax_p_tn, ax_p_ts) = plt.subplots(1, 2, figsize=(16, 6.2), dpi=300)
        plt.subplots_adjust(wspace=0.22)
        ax_p_tn.axhline(0, color='black', linestyle='-', linewidth=0.8, alpha=0.4)
        ax_p_ts.axhline(51.96, color='red', linestyle='-.', linewidth=1.2, alpha=0.7, label=r'$\tau_y \approx 52$ MPa')
        
        for full_lbl in [s[3] for s in series_ordered]:
            if full_lbl not in csv_map: continue
            f_path = csv_map[full_lbl]
            st = styles.get(full_lbl, {'color': 'black', 'marker': 'x', 'ls': '-'})
            data = np.genfromtxt(f_path, delimiter=',', skip_header=1)
            if len(data) == 0: continue
            theta = data[:, 0]
            s_idx = np.argsort(theta)
            theta = theta[s_idx]
            tn = data[s_idx, 1]
            ts = data[s_idx, 2]
            
            ax_p_tn.plot(theta, tn, label=full_lbl, color=st['color'], linestyle=st['ls'], linewidth=2.0)
            ax_p_ts.plot(theta, ts, label=full_lbl, color=st['color'], linestyle=st['ls'], linewidth=2.0)
            
        ax_p_tn.set_title(r'(a) Normal Interface Traction $t_n(\theta)$', fontsize=12, fontweight='bold', pad=10)
        ax_p_tn.set_xlabel(r'Polar Angle $\theta$ around Fiber Center [$^\circ$]', fontsize=11, fontweight='bold')
        ax_p_tn.set_ylabel(r'Normal Traction $t_n$ [MPa]', fontsize=11, fontweight='bold')
        ax_p_tn.set_xlim(0, 360)
        ax_p_tn.set_xticks(np.arange(0, 361, 45))
        ax_p_tn.grid(True, linestyle=':', alpha=0.6)
        ax_p_tn.legend(fontsize=8.5, loc='upper right', framealpha=0.92, ncol=1)
        
        ax_p_ts.set_title(r'(b) Resultant Shear Traction $\tau_s(\theta)$', fontsize=12, fontweight='bold', pad=10)
        ax_p_ts.set_xlabel(r'Polar Angle $\theta$ around Fiber Center [$^\circ$]', fontsize=11, fontweight='bold')
        ax_p_ts.set_ylabel(r'Shear Traction $\tau_s$ [MPa]', fontsize=11, fontweight='bold')
        ax_p_ts.set_xlim(0, 360)
        ax_p_ts.set_xticks(np.arange(0, 361, 45))
        ax_p_ts.grid(True, linestyle=':', alpha=0.6)
        ax_p_ts.legend(fontsize=8.5, loc='upper right', framealpha=0.92, ncol=1)
        
        fig_prof.suptitle('Figure {}: Non-Circular Interfacial Traction Distribution at Peak Compressive Load ($\\phi_0 = {:.1f}^\\circ$)'.format(
            f_prof_num, target_phi), fontsize=13.5, fontweight='bold', y=0.99)
        save_dual(fig_prof, '{}_Combined_Tractions_Profiles_Phi{}.png'.format(f_prof_tag, target_str))
        plt.close(fig_prof)
        
        # 2. 8-Panel Polar Comparison (2 rows x 4 columns)
        fig_pol8 = plt.figure(figsize=(18, 9.2), dpi=300)
        plt.subplots_adjust(wspace=0.32, hspace=0.38, top=0.90, bottom=0.08)
        
        col_archs = ['Trilobal Triangular', 'Trilobal Hexagonal', 'Triangular Triangular', 'Triangular Hexagonal']
        
        for col_idx, arch in enumerate(col_archs):
            for row_idx, cfg in enumerate(['Y', 'Z']):
                sub_idx = row_idx * 4 + col_idx + 1
                ax_polar = fig_pol8.add_subplot(2, 4, sub_idx, projection='polar')
                full_lbl = "{} (Config {})".format(arch, cfg)
                
                if full_lbl in csv_map:
                    f_path = csv_map[full_lbl]
                    data = np.genfromtxt(f_path, delimiter=',', skip_header=1)
                    th_rad = np.radians(data[:, 0])
                    tn_val = data[:, 1]
                    ts_val = data[:, 2]
                    s_i = np.argsort(th_rad)
                    th_rad = np.append(th_rad[s_i], th_rad[s_i][0])
                    tn_val = np.append(tn_val[s_i], tn_val[s_i][0])
                    ts_val = np.append(ts_val[s_i], ts_val[s_i][0])
                    
                    # Peeling tension (positive tn)
                    tn_pos = np.maximum(0.0, tn_val)
                    ax_polar.plot(th_rad, tn_pos, color='#d62728', lw=1.8, label=r'Tension $t_n > 0$')
                    ax_polar.fill(th_rad, tn_pos, color='#d62728', alpha=0.30)
                    
                    # Compressive pinching (negative tn)
                    tn_neg = np.maximum(0.0, -tn_val)
                    ax_polar.plot(th_rad, tn_neg, color='#1f77b4', lw=1.6, linestyle='--', label=r'Comp. $|t_n|$')
                    ax_polar.fill(th_rad, tn_neg, color='#1f77b4', alpha=0.20)
                    
                    # Shear traction
                    ax_polar.plot(th_rad, ts_val, color='#ff7f0e', lw=1.6, linestyle='-.', label=r'$\tau_s$')
                    
                    # Reference circle tau_y
                    c_th = np.linspace(0, 2*np.pi, 200)
                    ax_polar.plot(c_th, [51.96]*len(c_th), color='red', linestyle=':', lw=1.0)
                    
                ax_polar.set_title(full_lbl, fontsize=10.5, fontweight='bold', pad=12)
                ax_polar.grid(True, linestyle=':', alpha=0.6)
                if sub_idx == 1:
                    ax_polar.legend(loc='lower left', bbox_to_anchor=(-0.25, -0.28), fontsize=8.0, framealpha=0.92)
                    
        fig_pol8.suptitle('Figure {}: Polar Mapping of Interfacial Tractions Across 8 Non-Circular Configurations\n(Row 1: Config Y, Row 2: Config Z; $\\phi_0 = {:.1f}^\\circ$, Peak Load)'.format(
            f_polar_num, target_phi), fontsize=13.5, fontweight='bold', y=0.98)
        save_dual(fig_pol8, '{}_Combined_Tractions_Polar_8Packings_Phi{}.png'.format(f_polar_tag, target_str))
        plt.close(fig_pol8)
        
    print("\n[SUCCESS] Cross-packing interface traction comparison complete!")

if __name__ == '__main__':
    run_comparison()
