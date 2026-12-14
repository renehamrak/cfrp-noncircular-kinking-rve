"""
compare_circular_packings_tractions.py

Master comparative analysis of fiber/matrix interface tractions across all
circular fiber packing architectures:
  - Square Packing
  - Diamond Packing
  - Hexagonal Packing (Config Y)
  - Hexagonal Packing (Config Z)

Plots Generated:
1. Fig_Combined_Tractions_Sensitivity_Tension.png:
   Peak interfacial peeling tension (t_n,max) vs imperfection amplitude phi_0 across all 4 packings.
2. Fig_Combined_Tractions_Sensitivity_Shear.png:
   Peak interfacial shear traction (tau_s,max) vs imperfection amplitude phi_0 across all 4 packings.
3. Fig_Combined_Tractions_Profiles_Phi1_0.png & Phi3_0.png:
   Direct Cartesian overlay of t_n(theta) and tau_s(theta) around the circular perimeter for all packings.
4. Fig_Combined_Tractions_Polar_4Packings_Phi1_0.png:
   4-panel polar comparison showing normal tension/compression lobes across all packings.
5. Combined_Circular_Interface_Tractions_Summary.csv:
   Master table with peak stress, peeling tension, compression, and shear values.
"""

import os
import shutil
import glob
import math
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['mathtext.fontset'] = 'dejavusans'

ARTIFACT_DIR = r'C:\Users\reneh\Documents\AU (Local)\4th Semester\Rene_Hamrak_Master_Thesis'
BRAIN_ARTIFACT_DIR = r'C:\Users\reneh\.gemini\antigravity-ide\brain\0303bf0a-60b3-418a-bc0f-c28b8587680d'

def save_dual(fig, filename):
    fig.savefig(filename, dpi=300, bbox_inches='tight')
    print("Saved: {}".format(os.path.abspath(filename)))
    if os.path.exists(BRAIN_ARTIFACT_DIR):
        dest = os.path.join(BRAIN_ARTIFACT_DIR, os.path.basename(filename))
        shutil.copy2(filename, dest)
        print("Saved to artifacts: {}".format(dest))

def run_comparison():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    
    sq_dir = os.path.join(base_dir, 'Circular_Square', '3_Comparison_Model')
    diam_dir = os.path.join(base_dir, 'Circular_Diamond', '3_Comparison_Model')
    hexa_dir = os.path.join(base_dir, 'Circular_Hexagonal', '3_Comparison_Model')
    
    # 1. Collect Summaries
    summaries = []
    
    for p_name, p_dir in [('Square', sq_dir), ('Diamond', diam_dir), ('Hexagonal', hexa_dir)]:
        sum_path = os.path.join(p_dir, 'interface_tractions_summary.csv')
        if os.path.exists(sum_path):
            df = pd.read_csv(sum_path)
            for _, row in df.iterrows():
                cfg = str(row['Orient']).strip()
                if p_name == 'Hexagonal':
                    lbl = 'Hexagonal (Config {})'.format(cfg)
                else:
                    lbl = p_name
                summaries.append({
                    'Packing_Label': lbl,
                    'Packing': p_name,
                    'Orient': cfg,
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
            print("[NOTICE] {} summary not found yet: {}".format(p_name, sum_path))
            
    if not summaries:
        print("[ERROR] No summary data available to compare.")
        return
        
    df_all = pd.DataFrame(summaries)
    df_all.sort_values(by=['Packing_Label', 'Phi_deg'], inplace=True)
    
    master_csv = 'Combined_Circular_Interface_Tractions_Summary.csv'
    df_all.to_csv(master_csv, index=False)
    print("Exported master summary to: {}".format(os.path.abspath(master_csv)))
    if os.path.exists(BRAIN_ARTIFACT_DIR):
        shutil.copy2(master_csv, os.path.join(BRAIN_ARTIFACT_DIR, master_csv))
        
    # Styles for the 4 architectures
    styles = {
        'Square': {'color': '#1f77b4', 'marker': 's', 'ls': '-'},
        'Diamond': {'color': '#2ca02c', 'marker': 'o', 'ls': '--'},
        'Hexagonal (Config Y)': {'color': '#d62728', 'marker': '^', 'ls': '-.'},
        'Hexagonal (Config Z)': {'color': '#9467bd', 'marker': 'v', 'ls': ':'}
    }
    
    # -------------------------------------------------------------
    # Plot 1: Combined Sensitivity of Normal Peeling Tension t_n,max
    # -------------------------------------------------------------
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.0), dpi=300)
    plt.subplots_adjust(wspace=0.22)
    
    for lbl, sub in df_all.groupby('Packing_Label'):
        st = styles.get(lbl, {'color': 'black', 'marker': 'x', 'ls': '-'})
        ax1.plot(sub['Phi_deg'], sub['Max_Tn_Tension_MPa'], label=lbl, 
                 color=st['color'], marker=st['marker'], linestyle=st['ls'], linewidth=2.2, markersize=6.5)
        ax2.plot(sub['Phi_deg'], np.abs(sub['Min_Tn_Compression_MPa']), label=lbl, 
                 color=st['color'], marker=st['marker'], linestyle=st['ls'], linewidth=2.2, markersize=6.5)
                 
    ax1.set_title(r'(a) Maximum Interfacial Peeling Tension $t_{n,\mathrm{max}}$', fontsize=12, fontweight='bold', pad=10)
    ax1.set_xlabel(r'Initial Misalignment Angle $\phi_0$ [$^\circ$]', fontsize=10.5, fontweight='bold')
    ax1.set_ylabel(r'Peeling Normal Traction $t_{n,\mathrm{max}}$ [MPa]', fontsize=10.5, fontweight='bold')
    ax1.set_xlim(0, 10.5)
    ax1.grid(True, linestyle=':', alpha=0.6)
    ax1.legend(fontsize=9, loc='best', framealpha=0.92)
    
    ax2.set_title(r'(b) Maximum Interfacial Normal Compression $|t_{n,\mathrm{min}}|$', fontsize=12, fontweight='bold', pad=10)
    ax2.set_xlabel(r'Initial Misalignment Angle $\phi_0$ [$^\circ$]', fontsize=10.5, fontweight='bold')
    ax2.set_ylabel(r'Normal Compression $|t_{n,\mathrm{min}}|$ [MPa]', fontsize=10.5, fontweight='bold')
    ax2.set_xlim(0, 10.5)
    ax2.grid(True, linestyle=':', alpha=0.6)
    ax2.legend(fontsize=9, loc='best', framealpha=0.92)
    
    fig1.suptitle('Figure 7: Influence of Packing Architecture on Interfacial Normal Tractions at Peak Compressive Load', 
                  fontsize=13.5, fontweight='bold', y=0.99)
    save_dual(fig1, 'Fig7_Combined_Tractions_Sensitivity_Normal.png')
    plt.close(fig1)
    
    # -------------------------------------------------------------
    # Plot 2: Combined Sensitivity of Interfacial Shear Tractions (Figure 8)
    # -------------------------------------------------------------
    fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(15, 6.0), dpi=300)
    plt.subplots_adjust(wspace=0.22)
    
    for lbl, sub in df_all.groupby('Packing_Label'):
        st = styles.get(lbl, {'color': 'black', 'marker': 'x', 'ls': '-'})
        ax3.plot(sub['Phi_deg'], sub['Max_Tau_s_MPa'], label=lbl, 
                 color=st['color'], marker=st['marker'], linestyle=st['ls'], linewidth=2.2, markersize=6.5)
        ax4.plot(sub['Phi_deg'], sub['Max_Tau_Circ_MPa'], label=lbl, 
                 color=st['color'], marker=st['marker'], linestyle=st['ls'], linewidth=2.2, markersize=6.5)
                 
    ax3.set_title(r'(a) Maximum Resultant Shear Traction $\tau_{s,\mathrm{max}}$ (Matrix Yield Saturation)', fontsize=12, fontweight='bold', pad=10)
    ax3.set_xlabel(r'Initial Misalignment Angle $\phi_0$ [$^\circ$]', fontsize=10.5, fontweight='bold')
    ax3.set_ylabel(r'Resultant Shear Traction $\tau_{s,\mathrm{max}}$ [MPa]', fontsize=10.5, fontweight='bold')
    ax3.set_xlim(0, 10.5)
    ax3.set_ylim(35, 55)
    ax3.grid(True, linestyle=':', alpha=0.6)
    ax3.legend(fontsize=9, loc='best', framealpha=0.92)
    
    ax4.set_title(r'(b) Maximum Circumferential Shear Traction $|\tau_{\mathrm{circ}}|_\mathrm{max}$', fontsize=12, fontweight='bold', pad=10)
    ax4.set_xlabel(r'Initial Misalignment Angle $\phi_0$ [$^\circ$]', fontsize=10.5, fontweight='bold')
    ax4.set_ylabel(r'Circumferential Shear $|\tau_{\mathrm{circ}}|_\mathrm{max}$ [MPa]', fontsize=10.5, fontweight='bold')
    ax4.set_xlim(0, 10.5)
    ax4.grid(True, linestyle=':', alpha=0.6)
    ax4.legend(fontsize=9, loc='best', framealpha=0.92)
    
    fig2.suptitle('Figure 8: Influence of Packing Architecture on Interfacial Shear Tractions at Peak Compressive Load', 
                  fontsize=13.5, fontweight='bold', y=0.99)
    save_dual(fig2, 'Fig8_Combined_Tractions_Sensitivity_Shear.png')
    plt.close(fig2)
    
    # -------------------------------------------------------------
    # Plot 3: Profile Overlays (Figures 9 and 10) & Polar 4-Packings (Figures 11 and 12)
    # -------------------------------------------------------------
    prof_fig_map = {1.0: 'Fig9', 3.0: 'Fig10'}
    polar_fig_map = {1.0: 'Fig11', 3.0: 'Fig12'}
    
    for target_phi in [1.0, 3.0]:
        target_str = str(target_phi).replace('.', '_')
        f_prof_num = prof_fig_map.get(target_phi, 'Fig_Prof')
        f_polar_num = polar_fig_map.get(target_phi, 'Fig_Polar')
        
        # Locate matching midspan csv in each folder
        csv_map = {}
        for p_name, p_dir in [('Square', sq_dir), ('Diamond', diam_dir)]:
            cand = glob.glob(os.path.join(p_dir, '*P{}_*interface_tractions_midspan.csv'.format(target_str)))
            if cand: csv_map[p_name] = cand[0]
            
        cand_y = glob.glob(os.path.join(hexa_dir, '*_Hexa_Y_*P{}_*interface_tractions_midspan.csv'.format(target_str)))
        if cand_y: csv_map['Hexagonal (Config Y)'] = cand_y[0]
        
        cand_z = glob.glob(os.path.join(hexa_dir, '*_Hexa_Z_*P{}_*interface_tractions_midspan.csv'.format(target_str)))
        if cand_z: csv_map['Hexagonal (Config Z)'] = cand_z[0]
        
        if not csv_map:
            continue
            
        fig_prof, (ax_p_tn, ax_p_ts) = plt.subplots(1, 2, figsize=(15, 6.0), dpi=300)
        plt.subplots_adjust(wspace=0.22)
        
        ax_p_tn.axhline(0, color='black', linestyle='-', linewidth=0.8, alpha=0.4)
        
        for lbl, f_path in csv_map.items():
            st = styles.get(lbl, {'color': 'black', 'marker': 'x', 'ls': '-'})
            data = np.genfromtxt(f_path, delimiter=',', skip_header=1)
            if len(data) == 0: continue
            theta = data[:, 0]
            s_idx = np.argsort(theta)
            theta = theta[s_idx]
            tn = data[s_idx, 1]
            ts = data[s_idx, 2]
            
            ax_p_tn.plot(theta, tn, label=lbl, color=st['color'], linestyle=st['ls'], linewidth=2.2)
            ax_p_ts.plot(theta, ts, label=lbl, color=st['color'], linestyle=st['ls'], linewidth=2.2)
            
        ax_p_tn.set_title(r'(a) Normal Interface Traction $t_n(\theta)$', fontsize=12, fontweight='bold', pad=10)
        ax_p_tn.set_xlabel(r'Polar Angle $\theta$ around Fiber Center [$^\circ$]', fontsize=10.5, fontweight='bold')
        ax_p_tn.set_ylabel(r'Normal Traction $t_n$ [MPa]', fontsize=10.5, fontweight='bold')
        ax_p_tn.set_xlim(0, 360)
        ax_p_tn.set_xticks(np.arange(0, 361, 45))
        ax_p_tn.grid(True, linestyle=':', alpha=0.6)
        ax_p_tn.legend(fontsize=9, loc='best', framealpha=0.92)
        
        ax_p_ts.set_title(r'(b) Resultant Shear Traction $\tau_s(\theta)$', fontsize=12, fontweight='bold', pad=10)
        ax_p_ts.set_xlabel(r'Polar Angle $\theta$ around Fiber Center [$^\circ$]', fontsize=10.5, fontweight='bold')
        ax_p_ts.set_ylabel(r'Shear Traction $\tau_s$ [MPa]', fontsize=10.5, fontweight='bold')
        ax_p_ts.set_xlim(0, 360)
        ax_p_ts.set_xticks(np.arange(0, 361, 45))
        ax_p_ts.grid(True, linestyle=':', alpha=0.6)
        ax_p_ts.legend(fontsize=9, loc='best', framealpha=0.92)
        
        fig_prof.suptitle('{}: Interfacial Traction Distribution across Packings at Peak Compressive Load ($\\phi_0 = {:.1f}^\\circ$)'.format(
            f_prof_num.replace('Fig', 'Figure '), target_phi), fontsize=13.5, fontweight='bold', y=0.99)
        save_dual(fig_prof, '{}_Combined_Tractions_Profiles_Phi{}.png'.format(f_prof_num, target_str))
        plt.close(fig_prof)

        # -------------------------------------------------------------
        # Plot 4: 4-Panel Polar Comparison at Target Phi
        # -------------------------------------------------------------
        if len(csv_map) == 4:
            fig_pol4 = plt.figure(figsize=(16, 4.5), dpi=300)
            plt.subplots_adjust(wspace=0.35)
            
            p_order = ['Square', 'Diamond', 'Hexagonal (Config Y)', 'Hexagonal (Config Z)']
            for p_idx, p_name in enumerate(p_order):
                if p_name not in csv_map: continue
                ax_polar = fig_pol4.add_subplot(1, 4, p_idx + 1, projection='polar')
                f_path = csv_map[p_name]
                data = np.genfromtxt(f_path, delimiter=',', skip_header=1)
                th_rad = np.radians(data[:, 0])
                tn_val = data[:, 1]
                ts_val = data[:, 2]
                s_i = np.argsort(th_rad)
                th_rad = np.append(th_rad[s_i], th_rad[s_i][0])
                tn_val = np.append(tn_val[s_i], tn_val[s_i][0])
                ts_val = np.append(ts_val[s_i], ts_val[s_i][0])
                
                ax_polar.plot(th_rad, tn_val, color='#1f77b4', lw=1.8, label=r'$t_n$')
                ax_polar.fill_between(th_rad, 0, tn_val, where=(tn_val > 0), color='#d62728', alpha=0.45, label='Tension')
                ax_polar.fill_between(th_rad, 0, tn_val, where=(tn_val <= 0), color='#1f77b4', alpha=0.25, label='Comp.')
                ax_polar.plot(th_rad, ts_val, color='#ff7f0e', lw=1.5, linestyle='--', label=r'$\tau_s$')
                
                ax_polar.set_title(p_name, fontsize=11, fontweight='bold', pad=12)
                ax_polar.grid(True, linestyle=':', alpha=0.6)
                if p_idx == 0:
                    ax_polar.legend(loc='lower left', bbox_to_anchor=(-0.25, -0.25), fontsize=8.2)
                    
            fig_pol4.suptitle('{}: Polar Mapping of Interface Tractions across 4 Packings ($\\phi_0 = {:.1f}^\\circ$, Peak Load)'.format(
                f_polar_num.replace('Fig', 'Figure '), target_phi), fontsize=13, fontweight='bold', y=1.05)
            save_dual(fig_pol4, '{}_Combined_Tractions_Polar_4Packings_Phi{}.png'.format(f_polar_num, target_str))
            plt.close(fig_pol4)
            
    print("\n[SUCCESS] Cross-packing interface traction comparison complete!")
            
    print("\n[SUCCESS] Cross-packing interface traction comparison complete!")

if __name__ == '__main__':
    run_comparison()
