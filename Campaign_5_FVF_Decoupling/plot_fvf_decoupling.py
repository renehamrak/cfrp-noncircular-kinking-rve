# ==============================================================================
# Study 3 Plotting Suite: Decoupling Vf Stiffening, Fiber Size (rf), and
#                         Inter-Fiber Ligament Pinching (g)
#
# Reads study3_results_summary.csv produced by extract_fvf_results.py and
# generates decoupling figures across Square & Hexagonal Config Y:
#   1. Fig1_BlockA_Vf_Sweep.png
#   2. Fig2_BlocksBC_Size_and_MatchedGap.png
#
# Usage:
#   python plot_fvf_decoupling.py
# ==============================================================================

import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else os.getcwd()
CSV_PATH = os.path.join(SCRIPT_DIR, 'study3_results_summary.csv')

plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['mathtext.fontset'] = 'dejavusans'

STYLES = {
    'square': {'color': '#27AE60', 'label': 'Square'},
    'hex_y': {'color': '#2980B9', 'label': 'Hexagonal Y'},
}


def has_block(blocks_str, target):
    return target in str(blocks_str).split('+')


def main():
    if not os.path.exists(CSV_PATH):
        raise IOError("Summary CSV not found (run extract_fvf_results.py after solving ODBs): %s" % CSV_PATH)

    df = pd.read_csv(CSV_PATH)
    for col in ['bonded_peak_MPa', 'cohesive_peak_MPa', 'csquadscrt_onset_MPa', 'bonded_E_GPa', 'cohesive_E_GPa', 'E_ROM_GPa']:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    if df['bonded_peak_MPa'].dropna().empty and df['cohesive_peak_MPa'].dropna().empty:
        print("[NOTICE] No solved ODB results found in study3_results_summary.csv yet. Skipping plot.")
        return

    # --- Figure 1: Block A (Vf Sweep at rf = 3.6 um) ---
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.8), dpi=300)
    fig.subplots_adjust(left=0.055, right=0.975, top=0.84, bottom=0.14, wspace=0.25)
    sub_a = df[df['blocks'].apply(lambda s: has_block(s, 'A'))].sort_values('Vf')

    ax = axes[0]
    for pkg, st in STYLES.items():
        p = sub_a[sub_a['packing'] == pkg]
        ax.plot(p['Vf'] * 100.0, p['bonded_E_GPa'], '-o', color=st['color'], lw=2.0, label='%s Bonded' % st['label'])
        ax.plot(p['Vf'] * 100.0, p['cohesive_E_GPa'], '--s', color=st['color'], lw=1.8, alpha=0.85, label='%s Cohesive' % st['label'])
    p_rom = sub_a[sub_a['packing'] == 'square']
    ax.plot(p_rom['Vf'] * 100.0, p_rom['E_ROM_GPa'], ':k', lw=1.6, label='Voigt ROM')
    ax.set_title('(a) Axial Stiffening $E_{xx}$ vs. $V_f$', fontweight='bold')
    ax.set_xlabel(r'Fiber Volume Fraction $V_f$ [%]')
    ax.set_ylabel(r'Initial Axial Modulus $E_{xx}$ [GPa]')
    ax.grid(True, linestyle='--', alpha=0.45)
    ax.legend(fontsize=8, loc='best')

    ax = axes[1]
    for pkg, st in STYLES.items():
        p = sub_a[sub_a['packing'] == pkg]
        ax.plot(p['Vf'] * 100.0, p['bonded_peak_MPa'], '--o', color=st['color'], alpha=0.75, label='%s Bonded' % st['label'])
        ax.plot(p['Vf'] * 100.0, p['cohesive_peak_MPa'], '-s', color=st['color'], lw=2.2, label='%s Cohesive' % st['label'])
        onset = p[p['csquadscrt_onset_MPa'].notna()]
        if not onset.empty:
            ax.plot(onset['Vf'] * 100.0, onset['csquadscrt_onset_MPa'], ':^', color=st['color'], lw=1.6, markersize=7,
                    label='%s CSQUADSCRT=1' % st['label'])
    ax.set_title(r'(b) Peak Strength & Damage Onset ($r_f = 3.6\ \mu\mathrm{m}$)', fontweight='bold')
    ax.set_xlabel(r'Fiber Volume Fraction $V_f$ [%]')
    ax.set_ylabel(r'Axial Stress [MPa]')
    ax.grid(True, linestyle='--', alpha=0.45)
    ax.legend(fontsize=7.5, loc='best')

    ax = axes[2]
    for pkg, st in STYLES.items():
        p = sub_a[sub_a['packing'] == pkg]
        ax.plot(p['Vf'] * 100.0, p['g_y_um'], '-o', color=st['color'], lw=2.2, label=st['label'])
    ax.axhline(0.72, color='#D35400', linestyle='--', lw=1.6, label=r'Peeling Threshold ($g_Y \approx 0.72\ \mu\mathrm{m}$)')
    ax.set_title('(c) In-Plane Ligament Pinching $g_Y(V_f)$', fontweight='bold')
    ax.set_xlabel(r'Fiber Volume Fraction $V_f$ [%]')
    ax.set_ylabel(r'In-Plane Ligament $g_Y$ [$\mu\mathrm{m}$]')
    ax.grid(True, linestyle='--', alpha=0.45)
    ax.legend(fontsize=8, loc='best')

    fig.suptitle(r'Study 3 Block A: $V_f$ Sweep at Fixed Fiber Radius ($r_f = 3.6\ \mu\mathrm{m}$)', fontsize=13, fontweight='bold')
    out1 = os.path.join(SCRIPT_DIR, 'Fig1_BlockA_Vf_Sweep.png')
    fig.savefig(out1, dpi=300)
    plt.close(fig)
    print('[SUCCESS] Saved:', out1)

    # --- Figure 2: Block B (rf Sweep at Vf=0.68) vs Block C (Matched Ligament) ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6), dpi=300)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.84, bottom=0.14, wspace=0.25)

    for ax, blk, title in [
        (axes[0], 'B', r'Block B: Fiber Radius $r_f$ Sweep ($V_f = 68\%$)'),
        (axes[1], 'C', r'Block C: Matched-Ligament Set ($g_{\mathrm{sq}}=0.54,\ g_{\mathrm{hex}}=1.12\ \mu\mathrm{m}$)'),
    ]:
        sub = df[df['blocks'].apply(lambda s: has_block(s, blk))].sort_values('rf_um')
        for pkg, st in STYLES.items():
            p = sub[sub['packing'] == pkg]
            ax.plot(p['rf_um'], p['bonded_peak_MPa'], '--o', color=st['color'], alpha=0.75, label='%s Bonded' % st['label'])
            ax.plot(p['rf_um'], p['cohesive_peak_MPa'], '-s', color=st['color'], lw=2.2, label='%s Cohesive' % st['label'])
        ax.set_title(title, fontweight='bold')
        ax.set_xlabel(r'Fiber Radius $r_f$ [$\mu\mathrm{m}$]')
        ax.set_ylabel(r'Peak Compressive Stress [MPa]')
        ax.grid(True, linestyle='--', alpha=0.45)
        ax.legend(fontsize=8, loc='best')

    fig.suptitle(r'Study 3 Blocks B & C: Decoupling Fiber Size ($r_f$) from Ligament Clearance ($g$)',
                 fontsize=13, fontweight='bold')
    out2 = os.path.join(SCRIPT_DIR, 'Fig2_BlocksBC_Size_and_MatchedGap.png')
    fig.savefig(out2, dpi=300)
    plt.close(fig)
    print('[SUCCESS] Saved:', out2)


if __name__ == '__main__':
    main()
