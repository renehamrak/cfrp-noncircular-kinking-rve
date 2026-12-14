# ==============================================================================
# Comprehensive Visualization: Inter-Fiber Gap & Morphological Sensitivity
# Publication-Ready Figures (300 DPI, PNG Only) - Clean, Minimal & Uncluttered
# Calibrated for Imperfection Pair: Phi = 1.0 deg, Beta = 7.0 deg
# Generates:
#   Fig 5: Fig5_Compressive_Stress_Strain_Responses.png
#   Fig 6: Fig6_Compressive_Strength_and_Debonding_Thresholds.png
#   Fig 7: Fig7_Interfacial_Tractions_vs_Aspect_Ratio.png
#   Fig 8: Fig8_Interfacial_Normal_Traction_vs_Directional_Clearances.png
#   Fig 9: Fig9_Interfacial_Mode_Mixity_vs_InPlane_Clearance.png
#   Fig 10: Fig10_Circumferential_Traction_Profiles_at_Midspan.png
# Usage: python plot_comprehensive_gap_sensitivity.py
# ==============================================================================
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else os.getcwd()
CSV_PATH = os.path.join(SCRIPT_DIR, "gap_sensitivity_summary.csv")
JSON_PROFILES_PATH = os.path.join(SCRIPT_DIR, "gap_circumferential_profiles.json")
JSON_SS_PATH = os.path.join(SCRIPT_DIR, "stress_strain_results.json")

def plot_all():
    if not os.path.exists(CSV_PATH):
        print(f"[ERROR] Could not find {CSV_PATH}")
        return

    df = pd.read_csv(CSV_PATH).sort_values(by='aspect_ratio')
    df['mode_mixity'] = df['max_tn_peak_MPa'] / df['max_ts_peak_MPa']
    df['phase_angle_deg'] = np.degrees(np.arctan(df['mode_mixity']))

    print("\n" + "="*80)
    print(" EXTRACTED STUDY MATRIX SUMMARY (18 MODELS - PHI 1.0 DEG, BETA 7.0 DEG):")
    print("="*80)
    print(df[['model_id', 'spec_name', 'aspect_ratio', 'g_min', 'g_y', 'g_z', 'peak_stress_MPa', 'debond_stress_MPa', 'max_ts_peak_MPa', 'max_tn_peak_MPa', 'mode_mixity']].to_string(index=False))

    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    plt.rcParams['font.family'] = 'DejaVu Sans'
    plt.rcParams['mathtext.fontset'] = 'cm'

    # Unified 4-Color Semantic Palette
    col_z = '#2980B9'       # Config Z (Out-of-Plane / Clamped)
    col_y = '#C0392B'       # Config Y (In-Plane / Pinched)
    col_sq = '#27AE60'      # Square
    col_dia = '#8E44AD'     # Diamond

    def get_color(row):
        mid = str(row['model_id']).zfill(2)
        if mid == '09': return col_sq
        if mid == '10': return col_dia
        if row['orient'] == 'Z': return col_z
        return col_y

    colors = [get_color(r) for _, r in df.iterrows()]

    # ==========================================================================
    # FIGURE 5: Macroscopic Compressive Stress-Strain Responses
    # ==========================================================================
    if os.path.exists(JSON_SS_PATH):
        with open(JSON_SS_PATH) as f:
            ss_data = json.load(f)

        fig, ax = plt.subplots(figsize=(12.0, 7.2), dpi=300)
        fig.subplots_adjust(left=0.09, right=0.94, top=0.91, bottom=0.11)

        # 1. Background faint curves for context
        for mid, mdata in sorted(ss_data.items()):
            eps = mdata['strains_pct']
            sig = mdata['stresses_MPa']
            if not eps or not sig: continue
            fwd_eps = [e for e, s in zip(eps, sig) if e >= 0.0]
            fwd_sig = [s for e, s in zip(eps, sig) if e >= 0.0]
            if not fwd_eps: continue

            orient = mdata['orient']
            if mid not in ['01', '06', '09', '10', '13', '18']:
                c_bg = '#AED6F1' if orient == 'Z' else '#F5B7B1'
                ax.plot(fwd_eps, fwd_sig, color=c_bg, lw=1.2, alpha=0.55, zorder=3)

        # 2. Bold Landmark Microstructures
        key_specs = [
            ('01', col_z, '-', 2.4, r'#01: Gap 0.350 Z ($g_Y=8.66\ \mu\mathrm{m},\ \sigma_{\mathrm{peak}}=1165\ \mathrm{MPa}$)'),
            ('06', col_z, '--', 2.2, r'#06: Hexagonal Z ($\lambda = 1/\sqrt{3},\ \sigma_{\mathrm{peak}}=1263\ \mathrm{MPa}$)'),
            ('09', col_sq, '-', 2.6, r'#09: Square (Debond 1170 MPa $\rightarrow \sigma_{\mathrm{peak}}=1170\ \mathrm{MPa}$)'),
            ('10', col_dia, '-', 2.6, r'#10: Diamond (Pure Shear, No Debond, $\sigma_{\mathrm{peak}}=1340\ \mathrm{MPa}$)'),
            ('13', col_y, '--', 2.2, r'#13: Hexagonal Y ($\lambda = \sqrt{3},\ \sigma_{\mathrm{peak}}=1245\ \mathrm{MPa}$)'),
            ('18', col_y, '-', 2.4, r'#18: Gap 0.350 Y (Debond 893 MPa $\rightarrow \sigma_{\mathrm{peak}}=1270\ \mathrm{MPa}$)'),
        ]

        for mid, col_k, ls_k, lw_k, lbl_k in key_specs:
            if mid not in ss_data: continue
            mdata = ss_data[mid]
            eps = mdata['strains_pct']
            sig = mdata['stresses_MPa']
            fwd_eps = [e for e, s in zip(eps, sig) if e >= 0.0]
            fwd_sig = [s for e, s in zip(eps, sig) if e >= 0.0]
            ax.plot(fwd_eps, fwd_sig, color=col_k, lw=lw_k, ls=ls_k, label=lbl_k, zorder=5)

        # Capacity bounds
        ax.axhline(1340, color=col_dia, ls=':', lw=1.3, label=r'Diamond Peak Capacity ($\approx 1340\ \mathrm{MPa}$)')
        ax.axhline(1170, color=col_sq, ls=':', lw=1.3, label=r'Square Lower Bound ($\approx 1170\ \mathrm{MPa}$)')

        # Concise callout on earliest debonding initiation onset (Camarena 57/85)
        ax.annotate(r"$\mathbf{\#18\ Debonding\ Onset}\ (893\ \mathrm{MPa})$",
                    xy=(1.16, 893), xytext=(1.55, 760),
                    arrowprops=dict(arrowstyle='->', color='#C0392B', lw=1.2),
                    fontsize=10.0, fontweight='bold', color='#78281F',
                    bbox=dict(boxstyle='round,pad=0.25', facecolor='#FDEDEC', edgecolor='#C0392B', lw=1.0))

        ax.set_title(r"Figure 5: Macroscopic Compressive Stress-Strain Responses Across All 18 Models ($\phi_0=1.0^\circ, \beta=7.0^\circ$)",
                     fontsize=13.5, fontweight='bold', pad=12, color='#0F172A')
        ax.set_xlabel(r"Nominal Compressive Strain $\varepsilon_{xx}\ [\%]$", fontsize=11.5, fontweight='bold')
        ax.set_ylabel(r"Macroscopic Compressive Stress $\sigma_{xx}\ [\mathrm{MPa}]$", fontsize=11.5, fontweight='bold')
        ax.set_xlim([0.0, 3.0])
        ax.set_ylim([0, 1450])
        ax.tick_params(labelsize=10.5)
        leg = ax.legend(loc='upper left', bbox_to_anchor=(0.03, 0.97), fontsize=9.8,
                        frameon=True, framealpha=1.0, facecolor='white', edgecolor='#BDC3C7')
        leg.set_zorder(50)

        f3_path = os.path.join(SCRIPT_DIR, "Fig5_Compressive_Stress_Strain_Responses.png")
        plt.savefig(f3_path, dpi=300)
        plt.close(fig)
        print(f"[SAVED] {f3_path}")

    # ==========================================================================
    # FIGURE 6: Compressive Strength & Debonding Initiation Thresholds
    # ==========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.5), dpi=300)
    fig.subplots_adjust(left=0.07, right=0.96, top=0.88, bottom=0.12, wspace=0.22)

    # Panel A: Peak Compressive Stress
    ax1.plot(df['aspect_ratio'], df['peak_stress_MPa'], color='#2C3E50', lw=2.2, ls='--', zorder=3)
    ax1.scatter(df['aspect_ratio'], df['peak_stress_MPa'], c=colors, s=110, edgecolor='black', lw=1.2, zorder=5)

    ax1.axvline(1.0, color='#7F8C8D', ls=':', lw=1.2)
    ax1.axvline(1.0 / np.sqrt(3.0), color=col_z, ls=':', lw=1.2)
    ax1.axvline(np.sqrt(3.0), color=col_y, ls=':', lw=1.2)

    ax1.axhline(1339.7, color=col_dia, ls=':', lw=1.2, alpha=0.7)
    ax1.axhline(1170.3, color=col_sq, ls=':', lw=1.2, alpha=0.7)
    ax1.text(1.45, 1345, r"$\mathbf{Diamond\ Capacity:\ } 1340\ \mathrm{MPa}$", color='#6C3483', fontsize=9.5, fontweight='bold', ha='center')
    ax1.text(1.45, 1175, r"$\mathbf{Square\ Lower\ Bound:\ } 1170\ \mathrm{MPa}$", color='#1E8449', fontsize=9.5, fontweight='bold', ha='center')

    ax1.text(0.58, 1150, "Config Z Branch", color=col_z, fontsize=10.0, fontweight='bold', ha='center')
    ax1.text(1.95, 1150, "Config Y Branch", color=col_y, fontsize=10.0, fontweight='bold', ha='center')

    for mid_target in ['01', '06', '08', '09', '10', '13', '18']:
        r = df[df['model_id'] == int(mid_target)].iloc[0]
        if mid_target == '08':
            ox, oy = -14, 8
        elif mid_target == '10':
            ox, oy = 14, 8
        elif mid_target in ['09', '13']:
            ox, oy = 0, -15
        else:
            ox, oy = 0, 10
        ax1.annotate(f"#{mid_target}", (r['aspect_ratio'], r['peak_stress_MPa']),
                     xytext=(ox, oy), textcoords='offset points', ha='center',
                     fontsize=9.8, fontweight='bold', color='#1A252C')

    ax1.set_title(r"$\mathbf{(A)\ Peak\ Compressive\ Strength}\ \sigma_{\mathrm{peak}}(\lambda)$", fontsize=12.5, pad=10)
    ax1.set_xlabel(r"Cell Aspect Ratio $\lambda = W/H$", fontsize=11.2, fontweight='bold')
    ax1.set_ylabel(r"Peak Strength $\sigma_{\mathrm{peak}}\ [\mathrm{MPa}]$", fontsize=11.2, fontweight='bold')
    ax1.set_xlim([0.42, 2.25])
    ax1.set_ylim([1140, 1370])
    ax1.tick_params(labelsize=10.5)

    # Panel B: Debonding Initiation Stress (Camarena 2021: N=57, S=85 MPa)
    deb_df = df[df['debond_stress_MPa'] > 0]
    deb_y_df = deb_df[deb_df['orient'] == 'Y'].sort_values('aspect_ratio')
    no_deb_df = df[df['debond_stress_MPa'] == 0]

    ax2.plot(df['aspect_ratio'], df['peak_stress_MPa'], color='#7F8C8D', lw=1.6, ls=':', label=r'Peak Strength Envelope')
    if len(deb_y_df) > 1:
        ax2.plot(deb_y_df['aspect_ratio'], deb_y_df['debond_stress_MPa'], color='#C0392B', lw=2.2, ls='-', zorder=4)
    ax2.scatter(deb_df['aspect_ratio'], deb_df['debond_stress_MPa'], color='#C0392B', s=120, edgecolor='black', lw=1.3, zorder=5,
                label=r'Debonding $\sigma_{\mathrm{debond}}$ ($N=57, S=85$: $70 - 100\%$ of Peak)')
    ax2.scatter(no_deb_df['aspect_ratio'], no_deb_df['peak_stress_MPa'], color='#27AE60', s=120, marker='^', edgecolor='black', lw=1.3, zorder=5,
                label=r'Debonding Suppressed (100% Bonded)')

    ax2.axvline(1.0, color='#7F8C8D', ls=':', lw=1.2)
    ax2.axvline(1.0 / np.sqrt(3.0), color=col_z, ls=':', lw=1.2)
    ax2.axvline(np.sqrt(3.0), color=col_y, ls=':', lw=1.2)

    # Concise point callouts
    sq_row = df[df['model_id'] == 9].iloc[0]
    ax2.annotate(r"$\mathbf{\#09.\ Square}\ (1170\ \mathrm{MPa})$",
                 xy=(sq_row['aspect_ratio'], sq_row['debond_stress_MPa']), xytext=(1.02, 1020),
                 arrowprops=dict(arrowstyle='->', color='#C0392B', lw=1.2),
                 fontsize=9.8, fontweight='bold', color='#78281F', ha='center')

    dia_row = df[df['model_id'] == 10].iloc[0]
    ax2.annotate(r"$\mathbf{\#10.\ Diamond}$ (No Debond)",
                 xy=(dia_row['aspect_ratio'], dia_row['peak_stress_MPa']), xytext=(0.75, 1345),
                 arrowprops=dict(arrowstyle='->', color='#27AE60', lw=1.2),
                 fontsize=9.8, fontweight='bold', color='#1E8449', ha='center')

    m16_row = df[df['model_id'] == 16].iloc[0]
    ax2.annotate(r"$\mathbf{\#16.\ Gap\ 0.72Y}\ (1095\ \mathrm{MPa})$",
                 xy=(m16_row['aspect_ratio'], m16_row['debond_stress_MPa']), xytext=(1.42, 1135),
                 arrowprops=dict(arrowstyle='->', color='#C0392B', lw=1.2),
                 fontsize=9.6, fontweight='bold', color='#78281F')

    m18_row = df[df['model_id'] == 18].iloc[0]
    ax2.annotate(r"$\mathbf{\#18}\ (893\ \mathrm{MPa})$",
                 xy=(m18_row['aspect_ratio'], m18_row['debond_stress_MPa']), xytext=(1.58, 885),
                 arrowprops=dict(arrowstyle='->', color='#C0392B', lw=1.2),
                 fontsize=9.8, fontweight='bold', color='#78281F')

    ax2.text(0.62, 950, "Config Z & Hex Y (#13):\nDebonding Suppressed\n(100% Bonded)",
             fontsize=9.8, color='#1A5276', ha='center', va='center', fontweight='bold')

    ax2.set_title(r"$\mathbf{(B)\ Debonding\ Initiation\ Stress}\ \sigma_{\mathrm{debond}}(\lambda)$", fontsize=12.5, pad=10)
    ax2.set_xlabel(r"Cell Aspect Ratio $\lambda = W/H$", fontsize=11.2, fontweight='bold')
    ax2.set_ylabel(r"Debonding Stress $\sigma_{\mathrm{debond}}\ [\mathrm{MPa}]$", fontsize=11.2, fontweight='bold')
    ax2.set_xlim([0.42, 2.25])
    ax2.set_ylim([750, 1410])
    ax2.tick_params(labelsize=10.5)
    leg = ax2.legend(loc='lower right', fontsize=10.0, frameon=True, framealpha=1.0, facecolor='white', edgecolor='#BDC3C7')
    leg.set_zorder(50)

    fig.suptitle(r"Figure 6: Compressive Strength & Debonding Thresholds Across All 18 Models ($\phi_0=1.0^\circ, \beta=7.0^\circ$)",
                 fontsize=14.0, fontweight='bold', y=0.98, color='#0F172A')

    f1_path = os.path.join(SCRIPT_DIR, "Fig6_Compressive_Strength_and_Debonding_Thresholds.png")
    plt.savefig(f1_path, dpi=300)
    plt.close(fig)
    print(f"[SAVED] {f1_path}")

    # ==========================================================================
    # FIGURE 7: Interfacial Tractions (tau_s and t_n) vs Aspect Ratio
    # ==========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.5), dpi=300)
    fig.subplots_adjust(left=0.07, right=0.96, top=0.88, bottom=0.12, wspace=0.22)

    # Panel A: Peak Shear Traction tau_s
    ax1.plot(df['aspect_ratio'], df['max_ts_peak_MPa'], color='#8E44AD', lw=2.4, ls='-', zorder=3)
    ax1.scatter(df['aspect_ratio'], df['max_ts_peak_MPa'], c=colors, s=110, edgecolor='black', lw=1.2, zorder=5)
    ax1.axhline(85.0, color='#8E44AD', ls='--', lw=1.6, alpha=0.9, label=r'Shear Strength $S_{\mathrm{int}} = 85\ \mathrm{MPa}$')

    ax1.axvline(1.0, color='#7F8C8D', ls=':', lw=1.2)
    ax1.axvline(1.0 / np.sqrt(3.0), color=col_z, ls=':', lw=1.2)
    ax1.axvline(np.sqrt(3.0), color=col_y, ls=':', lw=1.2)

    # Concise 1-line label
    ax1.text(1.35, 52.0, "Shear Yielding Plateau (~36 - 44 MPa)",
             fontsize=10.0, color='#512E5F', ha='center', va='center', fontweight='bold')

    ax1.set_title(r"$\mathbf{(A)\ Maximum\ Shear\ Traction}\ \tau_{s,\max}\ \mathrm{at\ Peak\ Load}$", fontsize=12.5, pad=10)
    ax1.set_xlabel(r"Cell Aspect Ratio $\lambda = W/H$", fontsize=11.2, fontweight='bold')
    ax1.set_ylabel(r"Shear Traction $\tau_{s,\max}\ [\mathrm{MPa}]$", fontsize=11.2, fontweight='bold')
    ax1.set_xlim([0.42, 2.25])
    ax1.set_ylim([32, 94])
    ax1.tick_params(labelsize=10.5)
    leg1 = ax1.legend(loc='upper left', fontsize=10.0, frameon=True, framealpha=1.0, facecolor='white', edgecolor='#BDC3C7')
    leg1.set_zorder(50)

    # Panel B: Peak Normal Traction t_n (Peeling)
    ax2.plot(df['aspect_ratio'], df['max_tn_peak_MPa'], color='#C0392B', lw=2.4, ls='-', zorder=3)
    ax2.scatter(df['aspect_ratio'], df['max_tn_peak_MPa'], c=colors, s=110, edgecolor='black', lw=1.2, zorder=5)
    ax2.axhline(57.0, color='#C0392B', ls='--', lw=1.6, alpha=0.9, label=r'Normal Strength $N_{\mathrm{int}} = 57\ \mathrm{MPa}$')

    ax2.axvline(1.0, color='#7F8C8D', ls=':', lw=1.2)
    ax2.axvline(1.0 / np.sqrt(3.0), color=col_z, ls=':', lw=1.2)
    ax2.axvline(np.sqrt(3.0), color=col_y, ls=':', lw=1.2)

    # Concise callouts
    ax2.annotate(r"$\mathbf{\#09.\ Square}\ (66.7\ \mathrm{MPa})$",
                 xy=(sq_row['aspect_ratio'], sq_row['max_tn_peak_MPa']), xytext=(0.88, 80),
                 arrowprops=dict(arrowstyle='->', color='#C0392B', lw=1.2),
                 fontsize=10.0, fontweight='bold', color='#78281F')

    ax2.annotate(r"$\mathbf{\#10.\ Diamond}\ (4.3\ \mathrm{MPa})$",
                 xy=(dia_row['aspect_ratio'], dia_row['max_tn_peak_MPa']), xytext=(0.85, 18),
                 arrowprops=dict(arrowstyle='->', color='#8E44AD', lw=1.2),
                 fontsize=10.0, fontweight='bold', color='#6C3483')

    ax2.annotate(r"$\mathbf{\#18}\ (95.5\ \mathrm{MPa})$",
                 xy=(m18_row['aspect_ratio'], m18_row['max_tn_peak_MPa']), xytext=(1.80, 102),
                 arrowprops=dict(arrowstyle='->', color=col_y, lw=1.2),
                 fontsize=10.0, fontweight='bold', color='#78281F')

    ax2.text(0.62, 25, "Config Z (< 12 MPa)",
             fontsize=10.0, color='#1A5276', ha='center', va='center', fontweight='bold')

    ax2.set_title(r"$\mathbf{(B)\ Maximum\ Normal\ Peeling\ Traction}\ t_{n,\max}\ \mathrm{at\ Peak\ Load}$", fontsize=12.5, pad=10)
    ax2.set_xlabel(r"Cell Aspect Ratio $\lambda = W/H$", fontsize=11.2, fontweight='bold')
    ax2.set_ylabel(r"Normal Traction $t_{n,\max}\ [\mathrm{MPa}]$", fontsize=11.2, fontweight='bold')
    ax2.set_xlim([0.42, 2.25])
    ax2.set_ylim([-5, 110])
    ax2.tick_params(labelsize=10.5)
    leg2 = ax2.legend(loc='upper left', fontsize=10.0, frameon=True, framealpha=1.0, facecolor='white', edgecolor='#BDC3C7')
    leg2.set_zorder(50)

    fig.suptitle(r"Figure 7: Interfacial Traction Evolution Across Aspect Ratio $\lambda = W/H$ ($\phi_0=1.0^\circ, \beta=7.0^\circ$)",
                 fontsize=14.0, fontweight='bold', y=0.98, color='#0F172A')

    f2_path = os.path.join(SCRIPT_DIR, "Fig7_Interfacial_Tractions_vs_Aspect_Ratio.png")
    plt.savefig(f2_path, dpi=300)
    plt.close(fig)
    print(f"[SAVED] {f2_path}")

    # ==========================================================================
    # FIGURE 8: Normal Peeling Traction vs Directional Clearances (g_Y vs g_Z)
    # ==========================================================================
    fig, ax = plt.subplots(figsize=(12.0, 7.2), dpi=300)
    fig.subplots_adjust(left=0.08, right=0.94, top=0.91, bottom=0.10)

    df_gy = df.sort_values(by='g_y')
    df_gz = df.sort_values(by='g_z')

    ax.axvspan(0.0, 0.78, color='#FDEDEC', alpha=0.55, zorder=1)
    ax.axvspan(0.78, 3.0, color='#F4ECF7', alpha=0.45, zorder=1)
    ax.axvspan(3.0, 9.2, color='#E8F8F5', alpha=0.55, zorder=1)

    # Explicit, clearly bordered legend swatches (Clean & High Contrast)
    p_peel = mpatches.Patch(facecolor='#FADBD8', edgecolor='#C0392B', linewidth=1.5,
                            label=r'Camarena Debond Regime ($g_Y \leq 0.72\ \mu\mathrm{m}$)')
    p_trans = mpatches.Patch(facecolor='#E8DAEF', edgecolor='#8E44AD', linewidth=1.5,
                             label=r'Transition Regime ($0.72 < g_Y \leq 3.0\ \mu\mathrm{m}$)')
    p_cush = mpatches.Patch(facecolor='#D1F2EB', edgecolor='#16A085', linewidth=1.5,
                            label=r'Soft Cushion Regime ($g_Y > 3.0\ \mu\mathrm{m}$)')

    # Passive Out-of-Plane Clearance g_Z curve
    line_gz, = ax.plot(df_gz['g_z'], df_gz['max_tn_peak_MPa'], color='#2980B9', lw=2.0, ls='--', alpha=0.85,
                       label=r'Passive Clearance $g_Z$ (Plane Strain, $\varepsilon_{zz} = 0$)', zorder=3)
    ax.scatter(df_gz['g_z'], df_gz['max_tn_peak_MPa'], color='#2980B9', marker='D', s=75,
               edgecolor='black', lw=1.2, alpha=0.85, zorder=4)

    # Active In-Plane Clearance g_Y curve
    line_gy, = ax.plot(df_gy['g_y'], df_gy['max_tn_peak_MPa'], color='#C0392B', lw=2.8, ls='-',
                       label=r'Active Clearance $g_Y$ (In-Plane Wavy Shear)', zorder=5)
    ax.scatter(df_gy['g_y'], df_gy['max_tn_peak_MPa'], c=[get_color(r) for _, r in df_gy.iterrows()], s=130,
               edgecolor='black', lw=1.3, zorder=6)

    line_nint = ax.axhline(57.0, color='#C0392B', ls=':', lw=1.8, label=r'Normal Strength $N_{\mathrm{int}} = 57\ \mathrm{MPa}$')
    ax.axvline(0.78, color='#C0392B', ls='--', lw=1.3, alpha=0.85)

    # Concise, well-spaced landmark annotations (No overlapping!)
    ax.annotate(r"$\mathbf{\#18}\ (0.35\ \mu\mathrm{m},\ 95.5\ \mathrm{MPa})$",
                xy=(0.35, 95.5), xytext=(0.20, 104.0),
                arrowprops=dict(arrowstyle='->', color='#C0392B', lw=1.2),
                fontsize=10.0, fontweight='bold', color='#78281F')

    ax.annotate(r"$\mathbf{\#09.\ Square}\ (0.54\ \mu\mathrm{m},\ 66.7\ \mathrm{MPa})$",
                xy=(0.538, 66.7), xytext=(0.80, 74.0),
                arrowprops=dict(arrowstyle='->', color='#27AE60', lw=1.2),
                fontsize=10.0, fontweight='bold', color='#1E8449')

    ax.annotate(r"$\mathbf{\#14.\ Hex\ Y}\ (1.11\ \mu\mathrm{m},\ 42.4\ \mathrm{MPa})$",
                xy=(1.112, 42.4), xytext=(1.35, 52.0),
                arrowprops=dict(arrowstyle='->', color='#C0392B', lw=1.2),
                fontsize=10.0, fontweight='bold', color='#78281F')

    ax.annotate(r"$\mathbf{\#12}\ (1.74\ \mu\mathrm{m},\ 28.4\ \mathrm{MPa})$",
                xy=(1.735, 28.4), xytext=(1.95, 38.0),
                arrowprops=dict(arrowstyle='->', color='#C0392B', lw=1.2),
                fontsize=10.0, fontweight='bold', color='#78281F')

    ax.annotate(r"$\mathbf{\#10.\ Diamond}\ (3.74\ \mu\mathrm{m},\ 4.3\ \mathrm{MPa})$",
                xy=(3.743, 4.3), xytext=(3.40, 22.0),
                arrowprops=dict(arrowstyle='->', color='#8E44AD', lw=1.2),
                fontsize=10.0, fontweight='bold', color='#6C3483')

    ax.annotate(r"$\mathbf{\#01}\ (8.66\ \mu\mathrm{m},\ 7.1\ \mathrm{MPa})$",
                xy=(8.661, 7.1), xytext=(7.10, 20.0),
                arrowprops=dict(arrowstyle='->', color='#2980B9', lw=1.2),
                fontsize=10.0, fontweight='bold', color='#1A5276')

    ax.set_title(r"Figure 8: Interfacial Peeling Traction Governed by Active Clearance ($g_Y$) vs Passive Clearance ($g_Z$)",
                 fontsize=13.5, fontweight='bold', pad=12, color='#0F172A')
    ax.set_xlabel(r"Directional Ligament Clearance $g\ [\mu\mathrm{m}]$", fontsize=11.5, fontweight='bold')
    ax.set_ylabel(r"Maximum Normal Peeling Traction $t_{n,\max}\ [\mathrm{MPa}]$", fontsize=11.5, fontweight='bold')
    ax.set_xlim([0.0, 9.2])
    ax.set_ylim([0, 110])
    ax.tick_params(labelsize=10.5)
    leg = ax.legend(handles=[p_peel, p_trans, p_cush, line_gy, line_gz, line_nint],
                    loc='upper right', fontsize=10.0, frameon=True, framealpha=1.0, facecolor='white', edgecolor='#BDC3C7')
    leg.set_zorder(50)

    f_dir_path = os.path.join(SCRIPT_DIR, "Fig8_Interfacial_Normal_Traction_vs_Directional_Clearances.png")
    plt.savefig(f_dir_path, dpi=300)
    plt.close(fig)
    print(f"[SAVED] {f_dir_path}")

    # ==========================================================================
    # FIGURE 9: Interfacial Mode Mixity (chi = tn/ts) vs In-Plane Clearance
    # ==========================================================================
    fig, ax1 = plt.subplots(figsize=(12.0, 7.2), dpi=300)
    fig.subplots_adjust(left=0.08, right=0.90, top=0.91, bottom=0.10)

    # Shaded Failure Regimes based on chi (without label to prevent faint swatches)
    ax1.axhspan(1.0, 2.6, color='#FDEDEC', alpha=0.55, zorder=1)
    ax1.axhspan(0.5, 1.0, color='#FEF9E7', alpha=0.55, zorder=1)
    ax1.axhspan(0.0, 0.5, color='#E8F8F5', alpha=0.55, zorder=1)

    # Explicit, clearly bordered legend swatches (Clean & High Contrast)
    p_brittle = mpatches.Patch(facecolor='#FADBD8', edgecolor='#C0392B', linewidth=1.5,
                               label=r'Brittle Peeling Dominated ($\chi > 1.0,\ \psi > 45^\circ$)')
    p_mixed = mpatches.Patch(facecolor='#FCF3CF', edgecolor='#D4AC0D', linewidth=1.5,
                             label=r'Mixed-Mode Transition ($0.5 \leq \chi \leq 1.0$)')
    p_shear = mpatches.Patch(facecolor='#D1F2EB', edgecolor='#16A085', linewidth=1.5,
                             label=r'Ductile Shear Dominated ($\chi < 0.5,\ \psi < 26.6^\circ$)')

    # Curve connecting points sorted by g_Y
    line_chi, = ax1.plot(df_gy['g_y'], df_gy['mode_mixity'], color='#8E44AD', lw=2.6, ls='-',
                         label=r'Mode Mixity $\chi = t_{n,\max}/\tau_{s,\max}$', zorder=4)
    ax1.scatter(df_gy['g_y'], df_gy['mode_mixity'], c=[get_color(r) for _, r in df_gy.iterrows()], s=130, edgecolor='black', lw=1.2, zorder=5)

    line_par = ax1.axhline(1.0, color='#C0392B', ls='--', lw=1.6, label=r'Parity Boundary ($\chi = 1.0,\ \psi = 45^\circ$)')
    line_she = ax1.axhline(0.5, color='#1E8449', ls=':', lw=1.6, label=r'Shear Dominance ($\chi = 0.5,\ \psi = 26.6^\circ$)')

    # Concise point callouts
    ax1.annotate(r"$\mathbf{\#18}\ (\chi=2.25)$",
                 xy=(0.35, 2.247), xytext=(0.50, 2.35),
                 arrowprops=dict(arrowstyle='->', color='#C0392B', lw=1.2),
                 fontsize=10.0, fontweight='bold', color='#78281F')

    ax1.annotate(r"$\mathbf{\#09.\ Square}\ (\chi=1.52)$",
                 xy=(0.538, 1.516), xytext=(0.80, 1.62),
                 arrowprops=dict(arrowstyle='->', color='#27AE60', lw=1.2),
                 fontsize=10.0, fontweight='bold', color='#1E8449')

    ax1.annotate(r"$\mathbf{\#14.\ Hex\ Y}\ (\chi=1.04)$",
                 xy=(1.112, 1.042), xytext=(1.35, 1.15),
                 arrowprops=dict(arrowstyle='->', color='#C0392B', lw=1.2),
                 fontsize=10.0, fontweight='bold', color='#78281F')

    ax1.annotate(r"$\mathbf{\#12}\ (\chi=0.65)$",
                 xy=(1.735, 0.654), xytext=(1.95, 0.78),
                 arrowprops=dict(arrowstyle='->', color='#C0392B', lw=1.2),
                 fontsize=10.0, fontweight='bold', color='#78281F')

    ax1.annotate(r"$\mathbf{\#10.\ Diamond}\ (\chi=0.10)$",
                 xy=(3.743, 0.099), xytext=(3.40, 0.40),
                 arrowprops=dict(arrowstyle='->', color='#8E44AD', lw=1.2),
                 fontsize=10.0, fontweight='bold', color='#6C3483')

    ax1.annotate(r"$\mathbf{\#01}\ (\chi=0.20)$",
                 xy=(8.661, 0.197), xytext=(7.30, 0.38),
                 arrowprops=dict(arrowstyle='->', color='#2980B9', lw=1.2),
                 fontsize=10.0, fontweight='bold', color='#1A5276')

    ax1.set_title(r"Figure 9: Interfacial Mode Mixity $\chi = t_{n,\max}/\tau_{s,\max}$ vs Active Clearance $g_Y$",
                  fontsize=13.5, fontweight='bold', pad=12, color='#0F172A')
    ax1.set_xlabel(r"Active In-Plane Matrix Clearance $g_Y\ [\mu\mathrm{m}]$", fontsize=11.5, fontweight='bold')
    ax1.set_ylabel(r"Interfacial Mode Mixity Ratio $\chi = t_{n,\max} / \tau_{s,\max}\ [-]$", fontsize=11.5, fontweight='bold')
    ax1.set_xlim([0.0, 9.2])
    ax1.set_ylim([0.0, 2.6])
    ax1.tick_params(labelsize=10.5)
    leg = ax1.legend(handles=[p_brittle, p_mixed, p_shear, line_chi, line_par, line_she],
                     loc='upper right', fontsize=10.0, frameon=True, framealpha=1.0, facecolor='white', edgecolor='#BDC3C7')
    leg.set_zorder(50)

    ax2_right = ax1.twinx()
    ax2_right.set_ylim([0.0, np.degrees(np.arctan(2.6))])
    ax2_right.set_ylabel(r"Effective Phase Angle $\psi = \arctan(\chi)\ [^\circ]$",
                         fontsize=11.5, fontweight='bold', color='#5B2C6F')
    ax2_right.set_yticks([0, 15, 26.6, 45, 60, 69.0])
    ax2_right.tick_params(axis='y', labelcolor='#5B2C6F', labelsize=10.5)
    ax2_right.grid(False)

    f_chi_path = os.path.join(SCRIPT_DIR, "Fig9_Interfacial_Mode_Mixity_vs_InPlane_Clearance.png")
    plt.savefig(f_chi_path, dpi=300)
    plt.close(fig)
    print(f"[SAVED] {f_chi_path}")

    # ==========================================================================
    # FIGURE 10: Circumferential Traction Profiles at Midspan
    # ==========================================================================
    if os.path.exists(JSON_PROFILES_PATH):
        with open(JSON_PROFILES_PATH) as f:
            circ_data = json.load(f)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.5), dpi=300)
        fig.subplots_adjust(left=0.07, right=0.96, top=0.88, bottom=0.12, wspace=0.22)

        rep_keys = [
            ('01', col_z, '-', 2.2, r'#01: Gap 0.350 Z'),
            ('06', col_z, '--', 1.8, r'#06: Hexagonal Z'),
            ('09', col_sq, '-', 2.4, r'#09: Square'),
            ('10', col_dia, '-', 2.4, r'#10: Diamond'),
            ('13', col_y, '--', 1.8, r'#13: Hexagonal Y'),
            ('18', col_y, '-', 2.2, r'#18: Gap 0.350 Y')
        ]

        for m_id, col_m, ls_m, lw_m, lbl_m in rep_keys:
            if m_id not in circ_data: continue
            entry = circ_data[m_id]
            prof = entry['profile']
            if not prof: continue

            th = [p['theta_deg'] for p in prof]
            ts = [p['ts'] for p in prof]
            tn = [p['tn'] for p in prof]

            ax1.plot(th, ts, color=col_m, lw=lw_m, ls=ls_m, label=lbl_m)
            ax2.plot(th, tn, color=col_m, lw=lw_m, ls=ls_m, label=lbl_m)

        ax1.axhline(85.0, color='#7F8C8D', ls=':', lw=1.3, label=r'$S_{\mathrm{int}} = 85\ \mathrm{MPa}$')
        ax1.set_title(r"$\mathbf{(A)\ Circumferential\ Shear\ Traction}\ \tau_s(\theta)$", fontsize=12.5, pad=10)
        ax1.set_xlabel(r"Circumferential Angle $\theta\ [^\circ]$", fontsize=11.2, fontweight='bold')
        ax1.set_ylabel(r"Shear Traction $\tau_s\ [\mathrm{MPa}]$", fontsize=11.2, fontweight='bold')
        ax1.set_xlim([0, 360])
        ax1.set_ylim([0, 92])
        ax1.set_xticks([0, 45, 90, 135, 180, 225, 270, 315, 360])
        ax1.tick_params(labelsize=10.5)
        leg1 = ax1.legend(loc='upper right', bbox_to_anchor=(0.99, 0.90), fontsize=9.2, frameon=True, framealpha=1.0, facecolor='white', edgecolor='#BDC3C7')
        leg1.set_zorder(50)

        ax2.axhline(57.0, color='#C0392B', ls='--', lw=1.5, label=r'$N_{\mathrm{int}} = 57\ \mathrm{MPa}$')
        ax2.axhline(0.0, color='#7F8C8D', ls='-', lw=0.9)
        ax2.set_title(r"$\mathbf{(B)\ Circumferential\ Normal\ Peeling\ Traction}\ t_n(\theta)$", fontsize=12.5, pad=10)
        ax2.set_xlabel(r"Circumferential Angle $\theta\ [^\circ]$", fontsize=11.2, fontweight='bold')
        ax2.set_ylabel(r"Normal Traction $t_n\ [\mathrm{MPa}]$", fontsize=11.2, fontweight='bold')
        ax2.set_xlim([0, 360])
        ax2.set_ylim([-260, 125])
        ax2.set_xticks([0, 45, 90, 135, 180, 225, 270, 315, 360])
        ax2.tick_params(labelsize=10.5)
        leg2 = ax2.legend(loc='upper right', fontsize=9.8, frameon=True, framealpha=1.0, facecolor='white', edgecolor='#BDC3C7')
        leg2.set_zorder(50)

        # Clean pole indicator labels with vertical dashed lines
        for th_p in [0, 180]:
            ax2.axvline(th_p, color='#C0392B', ls=':', lw=0.8, alpha=0.5)
        for th_f in [90, 270]:
            ax2.axvline(th_f, color='#2980B9', ls=':', lw=0.8, alpha=0.5)

        ax2.text(0, 108, "Top Pole (0°)", fontsize=9.5, ha='center', color='#78281F', fontweight='bold')
        ax2.text(180, 108, "Bottom Pole (180°)", fontsize=9.5, ha='center', color='#78281F', fontweight='bold')
        ax2.text(90, -245, "Flank (90°)", fontsize=9.5, ha='center', color='#1A5276', fontweight='bold')
        ax2.text(270, -245, "Flank (270°)", fontsize=9.5, ha='center', color='#1A5276', fontweight='bold')

        fig.suptitle(r"Figure 10: Circumferential Traction Distributions at Kink Band Midspan ($X = 250\ \mu\mathrm{m}$)",
                     fontsize=14.0, fontweight='bold', y=0.98, color='#0F172A')

        f4_path = os.path.join(SCRIPT_DIR, "Fig10_Circumferential_Traction_Profiles_at_Midspan.png")
        plt.savefig(f4_path, dpi=300)
        plt.close(fig)
        print(f"[SAVED] {f4_path}")

if __name__ == '__main__':
    plot_all()
