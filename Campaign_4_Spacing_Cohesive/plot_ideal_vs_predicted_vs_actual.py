# ==============================================================================
# Ideal Peak vs. Predicted Debonding vs. Actual Cohesive FEA Response
#
# Plots the three key quantities on each benchmark configuration:
#   1. Ideal Peak Compressive Stress (Bonded baseline limit load)
#   2. Predicted Debonding Onset (Virtual quadratic initiation criterion)
#   3. Actual Cohesive Response & Debonding Onset (from explicit FEA models)
#
# Generates 300 DPI Publication PNG:
#   Fig_Ideal_vs_Predicted_vs_Actual_Debonding.png
#
# Usage:
#   python plot_ideal_vs_predicted_vs_actual.py
# ==============================================================================
import os
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else os.getcwd()
PARENT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "1_Inter_Fiber_Distance_Sensitivity"))

JSON_COHES = os.path.join(SCRIPT_DIR, "cohesive_benchmark_curves.json")
JSON_BOND = os.path.join(PARENT_DIR, "stress_strain_results.json")

plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['mathtext.fontset'] = 'dejavusans'

def generate_comparison_plot():
    with open(JSON_COHES, 'r') as f:
        cdata = json.load(f)

    with open(JSON_BOND, 'r') as f:
        bdata = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6.2), dpi=300)
    fig.subplots_adjust(left=0.06, right=0.97, top=0.86, bottom=0.14, wspace=0.24)

    cases = [
        {
            'ax': axes[0],
            'b_key': '10',
            'c_key': '01',
            'title': '(A) Diamond Packing (#10, Negative Control)',
            'sub': r'$g_Y = 3.74\ \mu\mathrm{m}$ (Debonding Suppressed)',
            'color': '#8E44AD',
            'ideal_peak': 1339.7,
            'pred_debond': None,
            'act_debond': None,
            'cohes_peak': 1033.4
        },
        {
            'ax': axes[1],
            'b_key': '09',
            'c_key': '02',
            'title': '(B) Square Packing (#09, Intermediate Benchmark)',
            'sub': r'$g_Y = 0.54\ \mu\mathrm{m}$ (Debonding Suppressed by $S_{\mathrm{int}}=85\ \mathrm{MPa}$)',
            'color': '#27AE60',
            'ideal_peak': 1170.3,
            'pred_debond': 1169.6,
            'act_debond': None,
            'cohes_peak': 989.0
        },
        {
            'ax': axes[2],
            'b_key': '18',
            'c_key': '03',
            'title': '(C) Critical Gap 0.350 Y (#18, Severe Pinching)',
            'sub': r'$g_Y = 0.35\ \mu\mathrm{m}$ (Predicted Debond: $1106.2\ \mathrm{MPa}$)',
            'color': '#C0392B',
            'ideal_peak': 1270.2,
            'pred_debond': 1106.2,
            'act_debond': None,
            'cohes_peak': 1020.0
        }
    ]

    for c in cases:
        ax = c['ax']
        col = c['color']
        ax.grid(True, linestyle='--', alpha=0.5, color='#BDC3C7')
        ax.set_facecolor('#FBFBFC')

        # 1. Ideal Bonded Curve
        b_strains = bdata[c['b_key']]['strains_pct']
        b_stresses = bdata[c['b_key']]['stresses_MPa']
        ax.plot(b_strains, b_stresses, color='#34495E', lw=2.2, ls='--',
                label=r'Ideal Bonded ($\sigma_{\mathrm{peak}} = ' + f"{c['ideal_peak']:.1f}" + r'\ \mathrm{MPa}$)')
        b_max_idx = np.argmax(b_stresses)
        ax.scatter([b_strains[b_max_idx]], [c['ideal_peak']], color='#34495E', s=90, marker='s', zorder=6)

        # 2. Predicted Debonding Onset
        if c['pred_debond'] is not None:
            p_deb = c['pred_debond']
            deb_b_idx = min(range(b_max_idx+1), key=lambda i: abs(b_stresses[i] - p_deb))
            deb_b_eps = b_strains[deb_b_idx]
            ratio = (p_deb / c['ideal_peak']) * 100.0
            ax.scatter([deb_b_eps], [p_deb], color='#E67E22', s=130, marker='o', edgecolor='black', zorder=8,
                       label=f'Predicted Debond: {p_deb:.1f} MPa ({ratio:.1f}%)')
            ax.axhline(p_deb, color='#E67E22', ls=':', lw=1.3, alpha=0.7)
            ax.annotate(f'Predicted Debond Onset\n{p_deb:.1f} MPa ({ratio:.1f}% of Ideal)',
                        xy=(deb_b_eps, p_deb), xytext=(deb_b_eps - 0.45, p_deb + 170),
                        arrowprops=dict(arrowstyle='->', color='#E67E22', lw=1.5),
                        fontsize=9.2, fontweight='bold', color='#D35400',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='#FEF9E7', edgecolor='#F39C12', lw=1.2))
        else:
            # Diamond: Predicted suppressed
            ax.text(0.04, 0.58, r'Predicted Debonding:' + '\n' + r'SUPPRESSED (100% Bonded)' + '\n' + r'($t_n = 4.3\ \mathrm{MPa} \ll 45\ \mathrm{MPa}$)',
                    transform=ax.transAxes, fontsize=9.2, fontweight='bold', color='#8E44AD',
                    bbox=dict(boxstyle='round,pad=0.4', facecolor='#F5EEF8', edgecolor='#8E44AD', lw=1.2))

        # 3. Cohesive Curve (Actual Run)
        c_strains = cdata[c['c_key']]['cohesive']['strains']
        c_stresses = cdata[c['c_key']]['cohesive']['stresses']
        ax.plot(c_strains, c_stresses, color=col, lw=2.5, ls='-',
                label=r'Actual Cohesive ($\sigma_{\mathrm{peak}} = ' + f"{c['cohes_peak']:.1f}" + r'\ \mathrm{MPa}$)')
        c_max_idx = np.argmax(c_stresses)
        ax.scatter([c_strains[c_max_idx]], [c['cohes_peak']], color=col, s=100, marker='D', edgecolor='black', zorder=7)

        # 4. Actual Debonding Onset Annotation
        if c['c_key'] == '01':
            ax.text(0.04, 0.44, 'Actual Cohesive Run:\nNO DEBONDING IN COMPRESSION\n($CSDMG = 0.0000$ through peak)',
                    transform=ax.transAxes, fontsize=9.2, fontweight='bold', color='#2C3E50',
                    bbox=dict(boxstyle='round,pad=0.4', facecolor='#EAECEE', edgecolor='#34495E', lw=1.2))
        elif c['c_key'] == '02':
            ax.text(0.04, 0.44, 'Actual Cohesive Run:\nNO DEBONDING IN COMPRESSION\n($CSDMG = 0.0000$, Matrix Yield Limit)',
                    transform=ax.transAxes, fontsize=9.2, fontweight='bold', color='#1E8449',
                    bbox=dict(boxstyle='round,pad=0.4', facecolor='#EAFAF1', edgecolor='#27AE60', lw=1.2))
        elif c['c_key'] == '03':
            ax.text(0.04, 0.44, r'Actual Cohesive Run:' + '\n' + r'NO DEBONDING THROUGH PEAK' + '\n' + r'($CSDMG = 0.0000$ at $\sigma_{\mathrm{peak}} = 1020.0\ \mathrm{MPa}$)',
                    transform=ax.transAxes, fontsize=9.2, fontweight='bold', color='#922B21',
                    bbox=dict(boxstyle='round,pad=0.4', facecolor='#FDEDEC', edgecolor='#C0392B', lw=1.2))

        ax.set_title('%s\n%s' % (c['title'], c['sub']), fontsize=11.5, fontweight='bold', pad=8)
        ax.set_xlabel(r'Nominal Compressive Strain $\varepsilon_{xx}\ [\%]$', fontsize=11, fontweight='bold')
        ax.set_ylabel(r'Compressive Stress $\sigma_{xx}\ [\mathrm{MPa}]$', fontsize=11, fontweight='bold')
        ax.set_xlim([0.0, 2.5])
        ax.set_ylim([0, 1500])
        ax.tick_params(labelsize=10)
        ax.legend(loc='lower right', fontsize=8.6, frameon=True, framealpha=0.95, facecolor='white', edgecolor='#BDC3C7')

    plt.suptitle('Ideal Compressive Capacity vs. Predicted Debonding vs. Actual Cohesive FEA Response',
                 fontsize=13.5, fontweight='bold', y=0.98)

    out_png = os.path.join(SCRIPT_DIR, "Fig_Ideal_vs_Predicted_vs_Actual_Debonding.png")
    plt.savefig(out_png, dpi=300)
    plt.close(fig)
    print("[SUCCESS] Saved comparison plot to: %s" % out_png)

    # Copy to brain artifact directory
    brain_dir = r"C:\Users\reneh\.gemini\antigravity\brain\02c73bc4-8630-4b51-b3d8-724434f2bce2"
    if os.path.exists(brain_dir):
        import shutil
        shutil.copy2(out_png, os.path.join(brain_dir, os.path.basename(out_png)))
        print("[COPIED] -> Brain Artifacts")

if __name__ == '__main__':
    generate_comparison_plot()
