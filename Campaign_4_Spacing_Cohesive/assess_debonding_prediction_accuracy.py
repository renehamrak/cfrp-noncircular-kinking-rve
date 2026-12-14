# ==============================================================================
# Accuracy Assessment: Study 1 Virtual Ligament-Based Debonding Predictions
#                      vs. Study 2 Explicit Cohesive Zone Benchmarks
#
# Purpose:
#   1. Compare Study 1 (1_Inter_Fiber_Distance_Sensitivity) virtual debonding
#      predictions as a function of in-plane ligament width g_Y against
#      Study 2 (2_Cohesive_Zone_Benchmarks) explicit cohesive FEA results.
#   2. Separate and quantify two distinct sources of discrepancy:
#        (a) Penalty stiffness compliance bias (K = 1e6 vs Camarena 1e8 N/mm^3)
#        (b) Nodal Cauchy extrapolation bias (ELEMENT_NODAL S*n vs CPRESS)
#   3. Map the g(Vf, r_f) geometric envelope to prepare Study 3 (3_FVF_Sensitivity)
#      so fiber size effects and ligament proximity effects can be decoupled.
#
# Output:
#   Fig4_Study1_vs_Study2_Accuracy_Assessment.png (300 DPI)
# ==============================================================================
import os
import json
import math
import shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else os.getcwd()
STUDY1_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "1_Inter_Fiber_Distance_Sensitivity"))
CSV_STUDY1 = os.path.join(STUDY1_DIR, "gap_sensitivity_summary.csv")
CSV_STUDY2 = os.path.join(SCRIPT_DIR, "cohesive_benchmark_summary.csv")

plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['mathtext.fontset'] = 'dejavusans'


def build_assessment_figure():
    df1 = pd.read_csv(CSV_STUDY1)
    df2 = pd.read_csv(CSV_STUDY2)

    # Exact Study 1 Camarena (N=57 MPa, S=85 MPa) quadratic screening results from ODB evaluation
    camarena_s1 = {
        9:  1169.6,  # Square (gY=0.538)
        13: None,    # Hexagonal Y (gY=1.115, d=0.683)
        14: None,    # Gap 1.112 Y (gY=1.112, d=0.688)
        15: None,    # Gap 0.920 Y (gY=0.920, d=0.875)
        16: 1095.4,  # Gap 0.720 Y (gY=0.720, d=1.268)
        17: 997.8,   # Gap 0.534 Y (gY=0.534, d=1.923)
        18: 892.7,   # Gap 0.350 Y (gY=0.350, d=3.053)
    }

    fig, axes = plt.subplots(1, 3, figsize=(19.5, 6.6), dpi=300)
    fig.subplots_adjust(left=0.055, right=0.975, top=0.84, bottom=0.14, wspace=0.25)

    # ==========================================================================
    # PANEL A: Ligament Width g_Y vs Peak Compressive Strength & Debond Onset
    # ==========================================================================
    ax = axes[0]
    ax.set_facecolor('#FBFBFC')
    ax.grid(True, linestyle='--', alpha=0.5, color='#BDC3C7')

    # Staggered Y sweep (Models 10, 11, 12, 13/14, 15, 16, 17, 18)
    stag_y = df1[df1['model_id'].isin([10, 11, 12, 13, 15, 16, 17, 18])].sort_values('g_y')
    gy_y = stag_y['g_y'].values
    pk_y = stag_y['peak_stress_MPa'].values

    # Config Z (Models 01-08)
    conf_z = df1[df1['orient'] == 'Z'].sort_values('g_y')
    # Square (Model 09)
    sq = df1[df1['model_id'] == 9].iloc[0]

    # Plot Study 1 Bonded Peaks
    ax.plot(gy_y, pk_y, '-o', color='#2C3E50', lw=2.2, markersize=6,
            label=r'Study 1 Bonded Peak: Staggered Y ($\sigma_{\mathrm{peak}}$)')
    ax.scatter(conf_z['g_y'], conf_z['peak_stress_MPa'], color='#7F8C8D', marker='^', s=55, alpha=0.85,
               label='Study 1 Bonded Peak: Config Z (Suppressed)')
    ax.scatter([sq['g_y']], [sq['peak_stress_MPa']], color='#27AE60', marker='s', s=95, edgecolor='black', zorder=7,
               label=r'Study 1 Bonded Square (#09: $1170.3\ \mathrm{MPa}$)')

    # Plot Study 1 Virtual Debonding Curve (Camarena N=57, S=85 MPa)
    cam_g = [0.350, 0.534, 0.720]
    cam_s = [camarena_s1[18], camarena_s1[17], camarena_s1[16]]
    ax.plot(cam_g, cam_s, ':D', color='#2980B9', lw=2.2, markersize=7,
            label=r'Study 1 Virtual Debond ($N=57, S=85\ \mathrm{MPa}$)')
    ax.scatter([sq['g_y']], [camarena_s1[9]], color='#2980B9', marker='D', s=42, edgecolor='white', linewidth=0.7, zorder=8)

    # Overlay Study 2 Cohesive Benchmarks: K=1e8 (verified) and historical K=1e6
    s2_gy = [3.743, 0.538, 0.350]
    s2_pk_k8 = [df2.loc[0, 'cohesive_peak_MPa'], df2.loc[1, 'cohesive_peak_MPa'], df2.loc[2, 'cohesive_peak_MPa']]
    s2_pk_k6 = [1033.4, 965.8, 1020.0]

    ax.scatter(s2_gy, s2_pk_k6, facecolor='none', edgecolor='#7F8C8D', marker='*', s=170, linewidth=1.2, zorder=8,
               label=r'Study 2 Cohesive Peak (Old $K=10^6$, $CSDMG=0$)')
    ax.scatter(s2_gy, s2_pk_k8, color='#8E44AD', marker='*', s=240, edgecolor='black', linewidth=0.9, zorder=10,
               label=r'Study 2 Cohesive Peak ($K=10^8$: $\Delta\sigma \approx 0\%$)')

    # Study 2 Actual Debond Onsets (CSDMG > 0 at K=1e8):
    # #03 Gap 0.350 Y pre-peak 891.9 MPa (f=11); #02 Square post-peak 1116.7 MPa (f=17); #01 Diamond post-peak 860.1 MPa (f=26)
    ax.scatter([0.350], [891.9], color='#C0392B', marker='X', s=135, edgecolor='black', zorder=11,
               label='Study 2 Pre-Peak Debond (#03: 891.9 vs 892.7 Pred.)')
    ax.scatter([0.538, 3.743], [1116.7, 860.1], color='#E74C3C', marker='x', s=95, linewidth=2.2, zorder=11,
               label='Study 2 Post-Peak Onset (#02: 1116.7, #01: 860.1 MPa)')

    # Shaded threshold zones
    ax.axvspan(-0.25, 0.72, color='#FDEDEC', alpha=0.45, zorder=0)
    ax.axvline(0.72, color='#2980B9', ls='-.', lw=1.2, alpha=0.75)
    ax.text(0.24, 1435, 'Camarena\nDebond Zone\n($g_Y \\leq 0.72\\ \\mu$m)', ha='center', va='top',
            fontsize=8.0, fontweight='bold', color='#1B4F72')

    ax.annotate('#03 Pre-Peak Match:\n891.9 vs 892.7 MPa',
                xy=(0.350, 891.9), xytext=(0.95, 765.0),
                arrowprops=dict(arrowstyle='->', color='#922B21', lw=1.3),
                fontsize=7.9, fontweight='bold', color='#78281F',
                bbox=dict(boxstyle='round,pad=0.25', facecolor='#FDEDEC', edgecolor='#C0392B'))

    ax.annotate('Old $K=10^6$ Relief\nRecovered at $K=10^8$',
                xy=(3.743, 1320.0), xytext=(3.05, 1140.0),
                arrowprops=dict(arrowstyle='->', color='#7F8C8D', lw=1.2, ls='--'),
                fontsize=7.8, fontweight='bold', color='#555555', ha='center')

    ax.set_title('(A) Ligament Width $g_Y$ vs. Strength & Debond Onset\nStudy 1 Predictions vs. Study 2 ($K=10^8$ Verified)',
                 fontsize=11.0, fontweight='bold', pad=8)
    ax.set_xlabel(r'In-Plane Matrix Ligament Clearance $g_Y\ [\mu\mathrm{m}]$', fontsize=10.5, fontweight='bold')
    ax.set_ylabel(r'Compressive Stress $\sigma_{xx}\ [\mathrm{MPa}]$', fontsize=10.5, fontweight='bold')
    ax.set_xlim([-0.25, 4.35])
    ax.set_ylim([350, 1470])
    ax.legend(loc='lower right', fontsize=7.0, frameon=True, framealpha=0.95, facecolor='white', edgecolor='#BDC3C7')

    # ==========================================================================
    # PANEL B: Matched-Stress Interfacial Traction Audit (~1000 MPa)
    # ==========================================================================
    ax = axes[1]
    ax.set_facecolor('#FBFBFC')
    ax.grid(True, linestyle='--', alpha=0.5, color='#BDC3C7', axis='y')

    cats = ['Diamond (#10/01)\n$g_Y = 3.74\\ \\mu$m', 'Square (#09/02)\n$g_Y = 0.54\\ \\mu$m', 'Gap 0.35Y (#18/03)\n$g_Y = 0.35\\ \\mu$m']
    # Measured from ODBs at matched ~992-1001 MPa compressive stress:
    tn_s1_bonded = [0.9, 41.2, 63.9]     # Study 1 Bonded ELEMENT_NODAL S*n @ ~1000 MPa
    tn_s2_k8_sol = [1.1, 39.3, 58.5]     # Study 2 (K=1e8) Cohesive ELEMENT_NODAL S*n @ ~1000 MPa
    tn_s2_k8_cp  = [3.5, 35.6, 53.2]     # Study 2 (K=1e8) Central Contact (-CPRESS) @ ~1000 MPa
    tn_s2_k6_cp  = [4.1, 10.9, 14.4]     # Old Study 2 (K=1e6) Contact (-CPRESS) @ Peak
    ts_s1_bonded = [37.8, 35.8, 36.0]    # Study 1 Bonded Shear @ ~1000 MPa
    ts_s2_k8_cs  = [39.4, 38.1, 38.9]    # Study 2 (K=1e8) Contact CSHEAR @ ~1000 MPa

    x = np.arange(len(cats))
    w = 0.20
    b1 = ax.bar(x - 1.5*w, tn_s1_bonded, w, label=r'Study 1 Bonded $t_n$ ($S_{\mathrm{mat}}\cdot n$ @ ~1000 MPa)',
                color='#34495E', edgecolor='black', alpha=0.9)
    b2 = ax.bar(x - 0.5*w, tn_s2_k8_sol, w, label=r'Study 2 ($K=10^8$) $t_n$ ($S_{\mathrm{mat}}\cdot n$ @ ~1000 MPa)',
                color='#E67E22', edgecolor='black', alpha=0.9)
    b3 = ax.bar(x + 0.5*w, tn_s2_k8_cp,  w, label=r'Study 2 ($K=10^8$) Contact $t_n$ ($-\mathrm{CPRESS}$ @ ~1000)',
                color='#2980B9', edgecolor='black', alpha=0.9)
    b4 = ax.bar(x + 1.5*w, tn_s2_k6_cp,  w, label=r'Old Study 2 ($K=10^6$) Contact $t_n$ ($-\mathrm{CPRESS}$)',
                color='#BDC3C7', edgecolor='black', hatch='//', alpha=0.9)

    for bars in [b1, b2, b3, b4]:
        for bar in bars:
            h = bar.get_height()
            if h >= 25.0:
                ax.text(bar.get_x() + bar.get_width()/2.0, h - 2.2, f'{h:.1f}',
                        ha='center', va='top', fontsize=7.0, fontweight='bold', color='white')
            else:
                ax.text(bar.get_x() + bar.get_width()/2.0, h + 1.0, f'{h:.1f}',
                        ha='center', va='bottom', fontsize=7.0, fontweight='bold', color='black')

    # Plot shear tractions as markers on top for context
    ax.plot(x - w, ts_s1_bonded, 's--', color='#16A085', lw=1.4, markersize=5.5,
            label=r'Study 1 Bonded Shear $\tau_s$ (~36-38 MPa)')
    ax.plot(x + w, ts_s2_k8_cs, 'D-', color='#8E44AD', lw=1.4, markersize=5.5,
            label=r'Study 2 ($K=10^8$) Contact Shear $\tau_s$ (~38-39 MPa)')

    ax.axhline(57.0, color='#C0392B', ls='--', lw=1.4, label=r'Camarena Normal Strength $N_{\mathrm{int}} = 57.0\ \mathrm{MPa}$')

    ax.annotate('$K=10^8$ Restores Peeling:\n$14.4 \\to 53.2$ MPa ($-\\mathrm{CPRESS}$)\nResidual Nodal Bias: $+10\\%$',
                xy=(2.0 + 0.5*w, 53.2), xytext=(1.18, 72.5),
                arrowprops=dict(arrowstyle='->', color='#2980B9', lw=1.3),
                fontsize=7.8, fontweight='bold', color='#1B4F72',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#EBF5FB', edgecolor='#2980B9', lw=1.0))

    ax.set_title('(B) Traction Method & Stiffness Audit (@ $\\sigma \\approx 1000$ MPa)\n$K=10^8$ Recovery vs. Old $K=10^6$ Relief',
                 fontsize=11.0, fontweight='bold', pad=8)
    ax.set_ylabel(r'Peak Interfacial Traction $t_n,\ \tau_s\ [\mathrm{MPa}]$', fontsize=10.5, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9.2, fontweight='bold')
    ax.set_ylim([0, 118])
    ax.legend(loc='upper left', fontsize=6.8, frameon=True, framealpha=0.95, facecolor='white', edgecolor='#BDC3C7')

    # ==========================================================================
    # PANEL C: Design Map for Study 3 (3_FVF_Sensitivity): g(Vf, r_f) Coupling
    # ==========================================================================
    ax = axes[2]
    ax.set_facecolor('#FBFBFC')
    ax.grid(True, linestyle='--', alpha=0.5, color='#BDC3C7')

    vf_arr = np.linspace(0.35, 0.78, 200)
    for r_um, ls, lw in [(2.5, ':', 1.8), (3.6, '-', 2.5), (5.0, '--', 1.8)]:
        g_sq = 2.0 * r_um * (np.sqrt(math.pi / (4.0 * vf_arr)) - 1.0)
        g_hex = 2.0 * r_um * (np.sqrt(math.pi / (2.0 * math.sqrt(3.0) * vf_arr)) - 1.0)
        ax.plot(vf_arr * 100.0, g_sq, ls=ls, lw=lw, color='#27AE60',
                label=f'Square ($r_f={r_um:.1f}\\ \\mu$m)' if r_um == 3.6 else f'Square $r_f={r_um:.1f}\\ \\mu$m')
        ax.plot(vf_arr * 100.0, g_hex, ls=ls, lw=lw, color='#2980B9',
                label=f'Hexagonal ($r_f={r_um:.1f}\\ \\mu$m)' if r_um == 3.6 else f'Hex $r_f={r_um:.1f}\\ \\mu$m')

    # Threshold bands from Study 1
    ax.axhspan(0.0, 0.72, color='#FDEDEC', alpha=0.55, zorder=0)
    ax.axhspan(0.72, 1.12, color='#FEF9E7', alpha=0.55, zorder=0)
    ax.axhline(0.72, color='#C0392B', ls='-.', lw=1.3)
    ax.axhline(1.12, color='#E67E22', ls=':', lw=1.3)

    # Current baseline point Vf=68%, r=3.6 um
    ax.scatter([68.0, 68.0], [0.538, 1.115], color=['#27AE60', '#2980B9'], s=90, edgecolor='black', zorder=9)
    ax.annotate('Study 1 & 2 Baseline\n($V_f=68\\%,\\ r_f=3.6\\ \\mu$m)',
                xy=(68.0, 0.538), xytext=(53.5, 0.08),
                arrowprops=dict(arrowstyle='->', color='black', lw=1.2),
                fontsize=7.9, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor='#2C3E50', lw=1.0))

    ax.text(36.2, 0.42, 'Critical Pinching ($g < 0.72\\ \\mu$m)\nPeeling Debond Risk', fontsize=7.8, fontweight='bold', color='#922B21', va='center')
    ax.text(36.2, 0.90, 'Transition ($0.72 < g < 1.12\\ \\mu$m)', fontsize=7.8, fontweight='bold', color='#B7950B', va='center')

    ax.set_title('(C) $V_f$ Sweep Geometry Coupling for Study 3\nInter-Fiber Ligament $g(V_f, r_f)$ Across Fiber Radii',
                 fontsize=11.0, fontweight='bold', pad=8)
    ax.set_xlabel(r'Fiber Volume Fraction $V_f\ [\%]$', fontsize=10.5, fontweight='bold')
    ax.set_ylabel(r'Minimum Ligament Width $g_{\min}\ [\mu\mathrm{m}]$', fontsize=10.5, fontweight='bold')
    ax.set_xlim([35, 78])
    ax.set_ylim([0.0, 4.2])
    ax.legend(loc='upper right', fontsize=7.6, ncol=2, frameon=True, framealpha=0.95, facecolor='white', edgecolor='#BDC3C7')

    plt.suptitle('Figure 4: Accuracy Audit of Study 1 Ligament-Width Debonding Predictions vs. Study 2 Cohesive FEA & Implications for Study 3 ($V_f$ Sweep)',
                 fontsize=13.0, fontweight='bold', y=0.96)

    out_png = os.path.join(SCRIPT_DIR, "Fig4_Study1_vs_Study2_Accuracy_Assessment.png")
    plt.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"[SUCCESS] Saved Figure 4 to: {out_png}")

    artifact_dir = r"C:\Users\reneh\.gemini\antigravity\brain\02c73bc4-8630-4b51-b3d8-724434f2bce2"
    if os.path.exists(artifact_dir):
        shutil.copy2(out_png, os.path.join(artifact_dir, os.path.basename(out_png)))
        print("[COPIED] -> Brain Artifacts")


if __name__ == '__main__':
    build_assessment_figure()
