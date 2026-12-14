# ==============================================================================
# Cohesive Benchmark Plotter: Bonded vs. Cohesive Knockdown Suite
# Generates 300 DPI Publication PNG (2x2 Multi-Panel):
#   Fig_Cohesive_Benchmark_Knockdown_Comparison.png
#
# Usage:
#   python plot_cohesive_benchmark_comparison.py
# ==============================================================================
import os
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else os.getcwd()
JSON_PATH = os.path.join(SCRIPT_DIR, "cohesive_benchmark_curves.json")

plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['mathtext.fontset'] = 'dejavusans'

def plot_benchmarks():
    if not os.path.exists(JSON_PATH):
        print("[WARN] Data file %s not found. Run compare_bonded_vs_cohesive.py first." % JSON_PATH)
        return

    with open(JSON_PATH, 'r') as f:
        data = json.load(f)

    fig, axes = plt.subplots(2, 2, figsize=(14, 11), dpi=300)
    fig.subplots_adjust(left=0.08, right=0.96, top=0.93, bottom=0.08, hspace=0.28, wspace=0.24)

    panels = [
        ('01', axes[0, 0], '(A) Diamond Packing (#10, Negative Control)', 'g_Y = 3.74 um (Peeling Suppressed)'),
        ('02', axes[0, 1], '(B) Square Packing (#09, Intermediate Benchmark)', 'g_Y = 0.54 um (Debonds at 76% of Peak)'),
        ('03', axes[1, 0], '(C) Critical Gap 0.350 Y (#18, Premature Debonding)', 'g_Y = 0.35 um (Debonds at 52% of Peak)')
    ]

    for key, ax, title, sub in panels:
        pinfo = data.get(key, None)
        if not pinfo: continue
        col = pinfo['color']
        b = pinfo.get('bonded', None)
        c = pinfo.get('cohesive', None)

        ax.grid(True, linestyle='--', alpha=0.5, color='#BDC3C7')
        ax.set_facecolor('#FBFBFC')

        # Bonded curve
        if b and len(b['strains']) > 0:
            ax.plot(b['strains'], b['stresses'], color='#2C3E50', lw=2.2, ls='--',
                    label=r'Perfect Bond ($\sigma_{\mathrm{peak}}=%.1f\ \mathrm{MPa}$)' % b['peak_stress'])
            b_max_idx = np.argmax(b['stresses'])
            ax.scatter([b['strains'][b_max_idx]], [b['peak_stress']], color='#2C3E50', s=70, zorder=6)

        # Cohesive curve
        if c and len(c['strains']) > 0:
            ax.plot(c['strains'], c['stresses'], color=col, lw=2.5, ls='-',
                    label=r'Cohesive Zone ($\sigma_{\mathrm{peak}}=%.1f\ \mathrm{MPa}$)' % c['peak_stress'])
            c_max_idx = np.argmax(c['stresses'])
            ax.scatter([c['strains'][c_max_idx]], [c['peak_stress']], color=col, s=80, edgecolor='black', zorder=7)

            # Knockdown annotation
            kd = b['peak_stress'] - c['peak_stress']
            kd_pct = (kd / b['peak_stress']) * 100.0
            ax.text(0.96, 0.12, r'$\mathbf{\Delta \sigma_{\mathrm{peak}} = -%.1f\ \mathrm{MPa}}\ (-%.1f\%%)$' % (kd, kd_pct),
                    transform=ax.transAxes, ha='right', fontsize=11, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor='#E74C3C', lw=1.5), zorder=10)
        else:
            ax.text(0.5, 0.45, "[Cohesive ODB Pending Solution]\n(Run .inp on cluster)",
                    transform=ax.transAxes, ha='center', va='center', fontsize=10.5, color='#7F8C8D',
                    bbox=dict(boxstyle='round,pad=0.5', facecolor='white', edgecolor='#BDC3C7'))

        ax.set_title(f"{title}\n{sub}", fontsize=11.5, fontweight='bold', pad=8)
        ax.set_xlabel(r"Nominal Compressive Strain $\varepsilon_{xx}\ [\%]$", fontsize=11, fontweight='bold')
        ax.set_ylabel(r"Compressive Stress $\sigma_{xx}\ [\mathrm{MPa}]$", fontsize=11, fontweight='bold')
        ax.set_xlim([0.0, 2.5])
        ax.set_ylim([0, 1450])
        ax.tick_params(labelsize=10)
        ax.legend(loc='upper left', fontsize=9.5, frameon=True, framealpha=0.95, facecolor='white', edgecolor='#BDC3C7')

    # Panel D: Bar chart summary
    ax_bar = axes[1, 1]
    ax_bar.grid(True, linestyle='--', alpha=0.5, color='#BDC3C7', axis='y')
    ax_bar.set_facecolor('#FBFBFC')

    labels = ['Square\n(AR=1.00)', 'Gap 0.350 Y\n(AR=2.10)', 'Diamond\n(AR=1.00)']
    b_vals = [data['02']['bonded']['peak_stress'], data['03']['bonded']['peak_stress'], data['01']['bonded']['peak_stress']]
    c_vals = [data['02']['cohesive']['peak_stress'], data['03']['cohesive']['peak_stress'], data['01']['cohesive']['peak_stress']]
    kd_vals = [b_vals[i] - c_vals[i] for i in range(3)]
    kd_pcts = [(kd_vals[i] / b_vals[i]) * 100.0 for i in range(3)]

    x = np.arange(len(labels))
    width = 0.35

    rects1 = ax_bar.bar(x - width/2, b_vals, width, label='Perfect Bond', color='#34495E', edgecolor='black', alpha=0.9)
    rects2 = ax_bar.bar(x + width/2, c_vals, width, label='Cohesive Zone', color=['#27AE60', '#C0392B', '#8E44AD'], edgecolor='black', alpha=0.9)

    for i in range(3):
        ax_bar.text(x[i] - width/2, b_vals[i] + 20, f'{b_vals[i]:.0f}', ha='center', va='bottom', fontsize=9.5, fontweight='bold', color='#34495E')
        ax_bar.text(x[i] + width/2, c_vals[i] + 20, f'{c_vals[i]:.0f}', ha='center', va='bottom', fontsize=9.5, fontweight='bold', color=rects2[i].get_facecolor())
        ax_bar.annotate(f'-{kd_vals[i]:.0f} MPa\n(-{kd_pcts[i]:.1f}%)',
                        xy=(x[i], max(b_vals[i], c_vals[i]) + 80),
                        ha='center', va='bottom', fontsize=10, fontweight='bold', color='#C0392B',
                        bbox=dict(boxstyle='round,pad=0.25', facecolor='#FDEDEC', edgecolor='#E74C3C', lw=1.0))

    ax_bar.set_title('(D) Compressive Capacity & Debonding Knockdown\nQuantitative Comparison Across Morphologies', fontsize=11.5, fontweight='bold', pad=8)
    ax_bar.set_ylabel(r'Peak Compressive Strength $\sigma_{\mathrm{peak}}\ [\mathrm{MPa}]$', fontsize=11, fontweight='bold')
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(labels, fontsize=10.5, fontweight='bold')
    ax_bar.set_ylim([0, 1600])
    ax_bar.tick_params(labelsize=10)
    ax_bar.legend(loc='upper left', fontsize=9.5, frameon=True, framealpha=0.95, facecolor='white', edgecolor='#BDC3C7')

    out_png = os.path.join(SCRIPT_DIR, "Fig_Cohesive_Benchmark_Knockdown_Comparison.png")
    plt.savefig(out_png, dpi=300)
    plt.close(fig)
    print("[SAVED] %s" % out_png)

    # Copy to brain artifact directory if exists
    brain_dir = r"C:\Users\reneh\.gemini\antigravity\brain\02c73bc4-8630-4b51-b3d8-724434f2bce2"
    if os.path.exists(brain_dir):
        import shutil
        shutil.copy2(out_png, os.path.join(brain_dir, os.path.basename(out_png)))
        print("[COPIED] -> Brain Artifacts")

if __name__ == '__main__':
    plot_benchmarks()
