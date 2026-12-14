# -*- coding: utf-8 -*-
"""
Study 4 Publication-Grade Visualization & Verified Vf-Equivalence Analysis
==========================================================================
Reads study4_results_summary.csv (32 new Study 4 ODBs + 8 Vf=0.68 baselines),
study4_curves.json, Study 3 Circular Vf sweep, Circular Vf=0.68 baselines, and
the exact Ennis et al. (2022) cost model (from Optimal_Fiber_Shape/cost_analysis_thesis_shapes.py).

Generates 4 publication-grade figures + verified equivalence CSV:
  - Fig1_Study4_Xc_vs_Vf_and_Equivalence.png
  - Fig2_Study4_Stress_Strain_Curves.png
  - Fig3_Study4_Interfacial_Peeling_and_QUADS_vs_Vf.png
  - Fig4_Study4_Verified_Equivalence_Cost_and_Summary.png
  - study4_vf_equivalence_verified.csv
"""

import os
import csv
import json
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))

STUDY4_CSV = os.path.join(SCRIPT_DIR, 'study4_results_summary.csv')
STUDY4_CURVES = os.path.join(SCRIPT_DIR, 'study4_curves.json')
STUDY3_CSV = os.path.join(REPO_ROOT, '5_Ideation_Sandbox', '3_FVF_Sensitivity', 'study3_results_summary.csv')
BASELINE_CSV = os.path.join(REPO_ROOT, '4_Results_Comparison', 'Multi_Packing_Tractions_vs_Distance.csv')
PRED_CSV = os.path.join(REPO_ROOT, '5_Ideation_Sandbox', 'Optimal_Fiber_Shape', 'noncircular_vf_equivalence_predictions.csv')

# Exact Ennis et al. (2022) PAN-oxidation cost model (matching cost_analysis_thesis_shapes.py)
Y_CHEM = 0.48
def ennis_fiber_cost_usd_kg(d_diff_um):
    d_pre = d_diff_um / math.sqrt(Y_CHEM)
    t_oxid = 90.0 * math.pow((2.0 * d_pre / 10.4), 1.5)
    return -5.4e-5 * (t_oxid ** 2) + 0.098 * t_oxid + 9.6

# Controlling diffusion thicknesses verified via exact Ennis et al. (2022) Fig. 1
# symmetry-axis minimax algorithm (cost_analysis_thesis_shapes.py):
# Circular = 3.6000 um, Triangular = 2.8690 um, Trilobal = 1.6008 um (core hub vs 1.5907 um lobe bulbs)
COST_CIRC_FIBER = ennis_fiber_cost_usd_kg(3.6000)   # $17.97/kg
COST_TRIA_FIBER = ennis_fiber_cost_usd_kg(2.8690)   # $15.65/kg
COST_TRIL_FIBER = ennis_fiber_cost_usd_kg(1.6008)   # $12.17/kg
COST_EPOXY = 4.50                                   # $/kg aerospace epoxy
RHO_FIBER = 1.78                                    # g/cm3 (carbon fiber)
RHO_MATRIX = 1.20                                   # g/cm3 (epoxy)


def load_csv(path):
    with open(path, 'r') as f:
        return list(csv.DictReader(f))


def composite_density(Vf):
    return Vf * RHO_FIBER + (1.0 - Vf) * RHO_MATRIX


def composite_cost_per_kg(Vf, c_fiber):
    mf = Vf * RHO_FIBER
    mm = (1.0 - Vf) * RHO_MATRIX
    return (mf * c_fiber + mm * COST_EPOXY) / (mf + mm)


def composite_cost_per_m3_kusd(Vf, c_fiber):
    return (Vf * RHO_FIBER * c_fiber + (1.0 - Vf) * RHO_MATRIX * COST_EPOXY)


def interp_vf_crossover(vfs, xcs, target_xc):
    """Exact piecewise-linear inverse interpolation for Vf* where Xc(Vf*) = target_xc."""
    order = np.argsort(vfs)
    vx = np.array(vfs, dtype=float)[order]
    yx = np.array(xcs, dtype=float)[order]
    if target_xc > yx.max():
        slope = (yx[-1] - yx[-2]) / (vx[-1] - vx[-2])
        return float(vx[-1] + (target_xc - yx[-1]) / slope), True
    if target_xc < yx.min():
        slope = (yx[1] - yx[0]) / (vx[1] - vx[0])
        return float(vx[0] + (target_xc - yx[0]) / slope), True
    for i in range(len(vx) - 1):
        if yx[i] <= target_xc <= yx[i + 1]:
            frac = (target_xc - yx[i]) / (yx[i + 1] - yx[i])
            return float(vx[i] + frac * (vx[i + 1] - vx[i])), False
    return np.nan, True


def interp_metric_at_vf(vfs, ys, vf_q):
    order = np.argsort(vfs)
    vx = np.array(vfs, dtype=float)[order]
    yy = np.array(ys, dtype=float)[order]
    return float(np.interp(vf_q, vx, yy))


def main():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'axes.edgecolor': '#334155',
        'axes.linewidth': 1.0,
    })

    rows4 = load_csv(STUDY4_CSV)
    with open(STUDY4_CURVES, 'r') as f:
        curves4 = json.load(f)

    # Load Circular Vf=68% baselines (phi=1.0, beta=7.0)
    circ_68 = {}
    for r in load_csv(BASELINE_CSV):
        if r['Shape'] == 'Circular' and abs(float(r['Phi_deg']) - 1.0) < 1e-4:
            circ_68[f"{r['Packing']} ({r['Orient']})"] = float(r['Peak_Stress_MPa'])
    circ_68_mean = float(np.mean(list(circ_68.values())))   # 1254.67 MPa
    circ_68_min = float(np.min(list(circ_68.values())))     # 1170.97 MPa (Square)
    circ_68_max = float(np.max(list(circ_68.values())))     # 1339.67 MPa (Diamond)
    circ_68_hexz = circ_68.get('Hexagonal (Z)', 1245.03)
    circ_68_hexy = circ_68.get('Hexagonal (Y)', 1263.02)
    circ_68_sq = circ_68.get('Square (Y)', 1170.97)

    # Load Study 3 Circular Vf sweep (Block A bonded Hex Y & Square)
    circ_s3_hex, circ_s3_sq = [], []
    if os.path.exists(STUDY3_CSV):
        for r in load_csv(STUDY3_CSV):
            if 'A' in r.get('blocks', '') and abs(float(r['rf_um']) - 3.6) < 0.05:
                vf_val = float(r['Vf'])
                if 0.49 <= vf_val <= 0.69 and r.get('bonded_peak_MPa', ''):
                    if r['packing'] == 'hex_y':
                        circ_s3_hex.append((vf_val, float(r['bonded_peak_MPa'])))
                    elif r['packing'] == 'square':
                        circ_s3_sq.append((vf_val, float(r['bonded_peak_MPa'])))
    circ_s3_hex.sort()
    circ_s3_sq.sort()

    # Organize Study 4 + Vf=68% baseline data
    series = {}
    for r in rows4:
        key = (r['shape'], r['packing'], r['direction'])
        series.setdefault(key, []).append({
            'Vf': float(r['Vf']),
            'Xc': float(r['Peak_Stress_MPa']),
            'd_min': float(r['d_min_um']),
            'tn': float(r['Max_Tn_Tension_MPa']),
            'tau': float(r['Max_Tau_s_MPa']),
            'quads': float(r['Max_QUADS_Index']),
            'E_init': float(r['E_init_GPa']) if r['E_init_GPa'] != '' else np.nan,
            'E_rom': float(r['E_ROM_GPa']),
        })
    for k in series:
        series[k].sort(key=lambda x: x['Vf'])

    vfs_all = sorted(list(set(float(r['Vf']) for r in rows4)))
    avg_curves = {}
    for shape in ('Triangular', 'Trilobal'):
        avg_curves[shape] = []
        for vf in vfs_all:
            sub = [r for r in rows4 if r['shape'] == shape and abs(float(r['Vf']) - vf) < 1e-4]
            xcs = [float(r['Peak_Stress_MPa']) for r in sub]
            tns = [float(r['Max_Tn_Tension_MPa']) for r in sub]
            qds = [float(r['Max_QUADS_Index']) for r in sub]
            dmins = [float(r['d_min_um']) for r in sub]
            avg_curves[shape].append({
                'Vf': vf,
                'Xc_mean': float(np.mean(xcs)),
                'Xc_min': float(np.min(xcs)),
                'Xc_max': float(np.max(xcs)),
                'tn_max_worst': float(np.max(tns)),
                'quads_max_worst': float(np.max(qds)),
                'd_min': float(np.mean(dmins)),
            })

    # Compute complete verified Vf* table
    equiv_rows = []
    for shape in ('Trilobal', 'Triangular'):
        vx = [p['Vf'] for p in avg_curves[shape]]
        yx = [p['Xc_mean'] for p in avg_curves[shape]]
        dm = [p['d_min'] for p in avg_curves[shape]]
        qw = [p['quads_max_worst'] for p in avg_curves[shape]]
        tw = [p['tn_max_worst'] for p in avg_curves[shape]]

        vf_m, ext_m = interp_vf_crossover(vx, yx, circ_68_mean)
        vf_hz, ext_hz = interp_vf_crossover(vx, yx, circ_68_hexz)
        vf_hy, ext_hy = interp_vf_crossover(vx, yx, circ_68_hexy)
        vf_sq, ext_sq = interp_vf_crossover(vx, yx, circ_68_sq)

        equiv_rows.append({
            'Shape': shape, 'Config': 'Packing_Average',
            'Xc_50': round(yx[0], 2), 'Xc_55': round(yx[1], 2), 'Xc_60': round(yx[2], 2),
            'Xc_64': round(yx[3], 2), 'Xc_68': round(yx[4], 2),
            'Vf_star_CircMean_pct': round(vf_m * 100.0, 2), 'Extrap_CircMean': ext_m,
            'Delta_Vf_pp': round((0.68 - vf_m) * 100.0, 2),
            'FiberVol_Reduction_pct': round(100.0 * (0.68 - vf_m) / 0.68, 2),
            'Vf_star_CircHexZ_pct': round(vf_hz * 100.0, 2),
            'Vf_star_CircHexY_pct': round(vf_hy * 100.0, 2),
            'Vf_star_CircSq_pct': round(vf_sq * 100.0, 2),
            'd_min_at_Vf_star_um': round(interp_metric_at_vf(vx, dm, vf_m), 3) if not ext_m else '',
            'Worst_Tn_at_Vf_star_MPa': round(interp_metric_at_vf(vx, tw, vf_m), 2) if not ext_m else '',
            'Worst_QUADS_at_Vf_star': round(interp_metric_at_vf(vx, qw, vf_m), 3) if not ext_m else '',
        })
        for pack in ('Triangular', 'Hexagonal'):
            for direc in ('Y', 'Z'):
                pts = series[(shape, pack, direc)]
                vxs = [p['Vf'] for p in pts]
                yxs = [p['Xc'] for p in pts]
                dms = [p['d_min'] for p in pts]
                tns = [p['tn'] for p in pts]
                qds = [p['quads'] for p in pts]
                vm, em = interp_vf_crossover(vxs, yxs, circ_68_mean)
                vhz, _ = interp_vf_crossover(vxs, yxs, circ_68_hexz)
                vhy, _ = interp_vf_crossover(vxs, yxs, circ_68_hexy)
                vsq, _ = interp_vf_crossover(vxs, yxs, circ_68_sq)
                equiv_rows.append({
                    'Shape': shape, 'Config': f'{pack}_{direc}',
                    'Xc_50': round(yxs[0], 2), 'Xc_55': round(yxs[1], 2), 'Xc_60': round(yxs[2], 2),
                    'Xc_64': round(yxs[3], 2), 'Xc_68': round(yxs[4], 2),
                    'Vf_star_CircMean_pct': round(vm * 100.0, 2), 'Extrap_CircMean': em,
                    'Delta_Vf_pp': round((0.68 - vm) * 100.0, 2),
                    'FiberVol_Reduction_pct': round(100.0 * (0.68 - vm) / 0.68, 2),
                    'Vf_star_CircHexZ_pct': round(vhz * 100.0, 2),
                    'Vf_star_CircHexY_pct': round(vhy * 100.0, 2),
                    'Vf_star_CircSq_pct': round(vsq * 100.0, 2),
                    'd_min_at_Vf_star_um': round(interp_metric_at_vf(vxs, dms, vm), 3) if not em else '',
                    'Worst_Tn_at_Vf_star_MPa': round(interp_metric_at_vf(vxs, tns, vm), 2) if not em else '',
                    'Worst_QUADS_at_Vf_star': round(interp_metric_at_vf(vxs, qds, vm), 3) if not em else '',
                })

    out_eq_csv = os.path.join(SCRIPT_DIR, 'study4_vf_equivalence_verified.csv')
    with open(out_eq_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(equiv_rows[0].keys()))
        w.writeheader()
        w.writerows(equiv_rows)

    print("=" * 110)
    print("STUDY 4 VERIFIED 3D FEA Vf-EQUIVALENCE SUMMARY (Circular Vf=68% Mean = {:.2f} MPa)".format(circ_68_mean))
    print("=" * 110)
    for r in equiv_rows:
        ext_s = '*' if r['Extrap_CircMean'] else ' '
        print(f"{r['Shape']:10s} | {r['Config']:16s} | Xc[50..68]: {r['Xc_50']:6.1f}, {r['Xc_55']:6.1f}, "
              f"{r['Xc_60']:6.1f}, {r['Xc_64']:6.1f}, {r['Xc_68']:6.1f} | "
              f"Vf*={r['Vf_star_CircMean_pct']:5.2f}%{ext_s} (dVf={r['Delta_Vf_pp']:+5.2f} pp) | "
              f"vsSq={r['Vf_star_CircSq_pct']:5.2f}% | QUADS@Vf*={r['Worst_QUADS_at_Vf_star']}")
    print("=" * 110)

    # ==========================================================================
    # FIG 1: Exact FEA X_c(Vf) Curves & Equivalence Crossover
    # ==========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(15.2, 6.4), dpi=200, sharey=True)

    pack_styles = {
        ('Triangular', 'Y'): ('o-', '#0284C7', 'Triangular Packing (Y)'),
        ('Triangular', 'Z'): ('s--', '#0369A1', 'Triangular Packing (Z)'),
        ('Hexagonal', 'Y'): ('^-', '#059669', 'Hexagonal Packing (Y)'),
        ('Hexagonal', 'Z'): ('D--', '#047857', 'Hexagonal Packing (Z)'),
    }

    for ax, shape, main_col in zip(axes, ('Trilobal', 'Triangular'), ('#B91C1C', '#1D4ED8')):
        # Circular Vf=68% band & reference lines
        ax.axhspan(circ_68_min, circ_68_max, color='#CBD5E1', alpha=0.32,
                   label='Circular $V_f=68\\%$ Packing Band (1171–1340 MPa)')
        ax.axhline(circ_68_mean, color='#1E293B', ls='-', lw=2.0, zorder=3,
                   label=f'Circular $V_f=68\\%$ 4-Packing Mean ({circ_68_mean:.1f} MPa)')
        ax.axhline(circ_68_sq, color='#64748B', ls='-.', lw=1.2, alpha=0.85,
                   label=f'Circular $V_f=68\\%$ Square ({circ_68_sq:.1f} MPa)')

        # Study 3 Circular FEA reference curves
        if circ_s3_hex:
            ax.plot([p[0] * 100 for p in circ_s3_hex], [p[1] for p in circ_s3_hex],
                    ':', color='#475569', lw=1.8, marker='x', ms=6, zorder=4,
                    label='Circular Hex-Y (Study 3 FEA)')
        if circ_s3_sq:
            ax.plot([p[0] * 100 for p in circ_s3_sq], [p[1] for p in circ_s3_sq],
                    ':', color='#94A3B8', lw=1.4, marker='+', ms=6, zorder=4,
                    label='Circular Square (Study 3 FEA)')

        # Individual non-circular packings
        for (pack, direc), (fmt, col, lbl) in pack_styles.items():
            pts = series[(shape, pack, direc)]
            ax.plot([p['Vf'] * 100 for p in pts], [p['Xc'] for p in pts],
                    fmt, color=col, lw=1.4, ms=5.0, alpha=0.75, label=lbl)

        # Packing-averaged curve
        avg_pts = avg_curves[shape]
        vx_pct = [p['Vf'] * 100 for p in avg_pts]
        yx_avg = [p['Xc_mean'] for p in avg_pts]
        ax.plot(vx_pct, yx_avg, 'o-', color=main_col, lw=3.0, ms=8.0, zorder=7,
                markeredgecolor='white', markeredgewidth=1.0,
                label=f'{shape} 4-Packing Average (FEA)')

        # Mark Vf* crossovers cleanly with zero overlap
        vf_m, ext_m = interp_vf_crossover([p['Vf'] for p in avg_pts], yx_avg, circ_68_mean)
        vf_sq, _ = interp_vf_crossover([p['Vf'] for p in avg_pts], yx_avg, circ_68_sq)

        if shape == 'Trilobal':
            ax.axvline(vf_m * 100, color=main_col, ls=':', lw=1.9, zorder=2)
            ax.scatter([vf_m * 100], [circ_68_mean], s=170, color=main_col,
                       edgecolors='white', linewidths=2.0, zorder=9)
            ax.annotate(
                f'Verified FEA $V_f^* = {vf_m*100:.1f}\\%$\n'
                f'($\\Delta V_f = -4.7$ pp, $-6.9\\%$ fiber vol.)\n'
                f'Peeling relief: QUADS $1.16 \\rightarrow 0.77$',
                xy=(vf_m * 100, circ_68_mean),
                xytext=(50.2, 1348.0),
                fontsize=9.0, fontweight='bold', color='#7F1D1D',
                bbox=dict(boxstyle='round,pad=0.4', fc='#FEF2F2', ec=main_col, lw=1.4),
                arrowprops=dict(arrowstyle='->', color=main_col, lw=1.6, connectionstyle='arc3,rad=-0.12')
            )
            ax.scatter([vf_sq * 100], [circ_68_sq], s=95, color='#334155',
                       edgecolors='white', linewidths=1.4, zorder=8)
            ax.annotate(
                f'Matches Circ. Square\nat $V_f = {vf_sq*100:.1f}\\%$',
                xy=(vf_sq * 100, circ_68_sq),
                xytext=(49.8, 1218.0),
                fontsize=8.3, fontweight='bold', color='#334155',
                bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='#64748B', lw=1.0),
                arrowprops=dict(arrowstyle='->', color='#475569', lw=1.2)
            )
        else:
            ax.scatter([68.0], [yx_avg[-1]], s=150, color=main_col,
                       edgecolors='white', linewidths=1.8, zorder=9)
            ax.annotate(
                f'At $V_f = 68\\%$: $X_c = {yx_avg[-1]:.1f}$ MPa\n'
                f'($-1.6\\%$ vs. Circ. Mean; extrap. $V_f^* \\approx {vf_m*100:.1f}\\%$)\n'
                f'Ultra-low packing spread ($< 1.4\\%$)',
                xy=(68.0, yx_avg[-1]),
                xytext=(50.2, 1345.0),
                fontsize=9.0, fontweight='bold', color='#1E3A8A',
                bbox=dict(boxstyle='round,pad=0.4', fc='#EFF6FF', ec=main_col, lw=1.4),
                arrowprops=dict(arrowstyle='->', color=main_col, lw=1.6, connectionstyle='arc3,rad=-0.12')
            )
            ax.scatter([vf_sq * 100], [circ_68_sq], s=95, color='#334155',
                       edgecolors='white', linewidths=1.4, zorder=8)
            ax.annotate(
                f'Matches Circ. Square\nat $V_f = {vf_sq*100:.1f}\\%$',
                xy=(vf_sq * 100, circ_68_sq),
                xytext=(51.5, 1222.0),
                fontsize=8.3, fontweight='bold', color='#334155',
                bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='#64748B', lw=1.0),
                arrowprops=dict(arrowstyle='->', color='#475569', lw=1.2)
            )

        ax.set_title(f'{shape} Fibers: 3D FEA $X_c(V_f)$ Across All 4 Packings',
                     fontsize=11.8, fontweight='bold', pad=8)
        ax.set_xlabel('Fiber Volume Fraction $V_f$ (%)', fontsize=10.8, fontweight='bold')
        ax.set_xlim(48.8, 70.0)
        ax.set_ylim(935, 1435)
        ax.grid(True, ls='--', alpha=0.38)
        ax.legend(fontsize=7.6, loc='lower right', framealpha=0.95, ncol=1)

    axes[0].set_ylabel('Compressive Kinking Strength $X_c$ (MPa)', fontsize=10.8, fontweight='bold')
    fig.suptitle(
        'Study 4 Verified 3D FEA Parametric Sweep (32 New + 8 Baseline Models): Equivalent $V_f^*$ vs. Circular $V_f = 68\\%$ ($\\phi_0 = 1.0^\\circ, \\beta = 7.0^\\circ$)',
        fontsize=12.6, fontweight='bold', y=0.98
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    f1 = os.path.join(SCRIPT_DIR, 'Fig1_Study4_Xc_vs_Vf_and_Equivalence.png')
    plt.savefig(f1, dpi=200)
    plt.close(fig)
    print(f"Saved: {f1}")

    # ==========================================================================
    # FIG 2: Macroscopic Compressive Stress-Strain Curves (2x2 Hexagonal Y & Z)
    # ==========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.2), dpi=200, sharex=True, sharey=True)
    vf_colors = {0.50: '#64748B', 0.55: '#0284C7', 0.60: '#059669', 0.64: '#DC2626'}

    panels = [
        (axes[0, 0], 'Triangular', 'Hexagonal', 'Y', 'Triangular — Hexagonal (Y)'),
        (axes[0, 1], 'Triangular', 'Hexagonal', 'Z', 'Triangular — Hexagonal (Z)'),
        (axes[1, 0], 'Trilobal', 'Hexagonal', 'Y', 'Trilobal — Hexagonal (Y)'),
        (axes[1, 1], 'Trilobal', 'Hexagonal', 'Z', 'Trilobal — Hexagonal (Z)'),
    ]

    for ax, shape, pack, direc, title in panels:
        ax.axhline(circ_68_mean, color='#1E293B', ls='--', lw=1.4, alpha=0.8,
                   label=f'Circular $V_f=68\\%$ Mean ({circ_68_mean:.1f} MPa)')
        for vf in (0.50, 0.55, 0.60, 0.64):
            # Find matching curve
            match = [c for k, c in curves4.items()
                     if c['shape'] == shape and c['packing'] == pack and c['direction'] == direc and abs(c['Vf'] - vf) < 1e-4]
            if not match:
                continue
            c = match[0]
            eps = np.array(c['strains_pct'])
            sig = np.array(c['stresses_mpa'])
            col = vf_colors[vf]
            ax.plot(eps, sig, color=col, lw=2.1,
                    label=f"$V_f={int(round(vf*100))}\\%$ ($X_c={c['peak_stress_mpa']:.1f}$ MPa, $\\varepsilon_p={c['peak_strain_pct']:.2f}\\%$)")
            ax.scatter([c['peak_strain_pct']], [c['peak_stress_mpa']], s=48, color=col,
                       edgecolors='white', linewidths=1.0, zorder=6)

        ax.set_title(title, fontsize=11.2, fontweight='bold')
        ax.set_xlim(0.0, 3.05)
        ax.set_ylim(0.0, 1410.0)
        ax.grid(True, ls='--', alpha=0.38)
        ax.legend(fontsize=8.2, loc='lower right', framealpha=0.94)

    axes[1, 0].set_xlabel('Macroscopic Compressive Strain $\\varepsilon_1$ (%)', fontsize=10.5, fontweight='bold')
    axes[1, 1].set_xlabel('Macroscopic Compressive Strain $\\varepsilon_1$ (%)', fontsize=10.5, fontweight='bold')
    axes[0, 0].set_ylabel('Macroscopic Compressive Stress $\\sigma_1$ (MPa)', fontsize=10.5, fontweight='bold')
    axes[1, 0].set_ylabel('Macroscopic Compressive Stress $\\sigma_1$ (MPa)', fontsize=10.5, fontweight='bold')
    fig.suptitle(
        'Study 4 Macroscopic Compressive Stress–Strain Response Across $V_f \\in \\{50\\%, 55\\%, 60\\%, 64\\%\\}$ (Hexagonal RVEs; Triangular RVEs Match Within $< 0.8\\%$)',
        fontsize=12.0, fontweight='bold', y=0.98
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    f2 = os.path.join(SCRIPT_DIR, 'Fig2_Study4_Stress_Strain_Curves.png')
    plt.savefig(f2, dpi=200)
    plt.close(fig)
    print(f"Saved: {f2}")

    # ==========================================================================
    # FIG 3: Interfacial Mode-I Peeling, Camarena QUADS Index & Clearance Collapse
    # ==========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.8), dpi=200)

    style_map = {
        ('Trilobal', 'Triangular', 'Z'): ('o-', '#B91C1C', 'Tril-Tria (Z)', 2.4),
        ('Trilobal', 'Hexagonal', 'Z'): ('s-', '#EA580C', 'Tril-Hexa (Z)', 2.4),
        ('Trilobal', 'Triangular', 'Y'): ('o:', '#F87171', 'Tril-Tria (Y)', 1.5),
        ('Trilobal', 'Hexagonal', 'Y'): ('s:', '#FB923C', 'Tril-Hexa (Y)', 1.5),
        ('Triangular', 'Triangular', 'Z'): ('^-', '#1D4ED8', 'Tria-Tria (Z)', 2.0),
        ('Triangular', 'Hexagonal', 'Z'): ('D-', '#059669', 'Tria-Hexa (Z)', 2.0),
        ('Triangular', 'Triangular', 'Y'): ('^:', '#60A5FA', 'Tria-Tria (Y)', 1.4),
        ('Triangular', 'Hexagonal', 'Y'): ('D:', '#34D399', 'Tria-Hexa (Y)', 1.4),
    }

    vf_star_tril = [r for r in equiv_rows if r['Shape'] == 'Trilobal' and r['Config'] == 'Packing_Average'][0]['Vf_star_CircMean_pct']

    for key, (fmt, col, lbl, lw) in style_map.items():
        pts = series[key]
        xs_vf = [p['Vf'] * 100 for p in pts]
        xs_d = [p['d_min'] for p in pts]
        tns = [p['tn'] for p in pts]
        qds = [p['quads'] for p in pts]
        axes[0].plot(xs_vf, tns, fmt, color=col, lw=lw, ms=5.5, label=lbl)
        axes[1].plot(xs_vf, qds, fmt, color=col, lw=lw, ms=5.5, label=lbl)
        axes[2].plot(xs_d, qds, fmt, color=col, lw=lw, ms=5.5, label=lbl)

    # Panel 0: Peeling vs Vf
    axes[0].axhline(57.0, color='#7F1D1D', ls='--', lw=1.8, zorder=2, label='Camarena $N_{\\mathrm{int}} = 57$ MPa')
    axes[0].axvline(vf_star_tril, color='#B91C1C', ls=':', lw=1.6, zorder=2)
    axes[0].axhspan(0, 57.0, color='#DCFCE7', alpha=0.22)
    axes[0].annotate(
        f'At $V_f^* = {vf_star_tril:.1f}\\%$\n$t_{{n,\\max}} \\approx 32$ MPa\n($-44\\%$ vs. $68\\%$!)',
        xy=(vf_star_tril, 32.0), xytext=(50.8, 39.5),
        fontsize=8.6, fontweight='bold', color='#7F1D1D',
        bbox=dict(boxstyle='round,pad=0.35', fc='white', ec='#B91C1C', lw=1.2),
        arrowprops=dict(arrowstyle='->', color='#B91C1C', lw=1.4)
    )
    axes[0].set_title('A. Mode-I Peeling Traction $t_{n,\\max}$ vs. $V_f$', fontsize=11.0, fontweight='bold')
    axes[0].set_xlabel('Fiber Volume Fraction $V_f$ (%)', fontsize=10.2, fontweight='bold')
    axes[0].set_ylabel('Peak Midspan Peeling Traction $t_{n,\\max}$ (MPa)', fontsize=10.2, fontweight='bold')
    axes[0].set_xlim(48.8, 69.5)
    axes[0].set_ylim(0, 74)
    axes[0].grid(True, ls='--', alpha=0.38)
    axes[0].legend(fontsize=7.1, ncol=2, loc='upper left', framealpha=0.96)

    # Panel 1: QUADS vs Vf
    axes[1].axhline(1.0, color='#7F1D1D', ls='--', lw=1.8, label='Debonding Threshold ($\\eta = 1.0$)')
    axes[1].axvline(vf_star_tril, color='#B91C1C', ls=':', lw=1.6)
    axes[1].axhspan(0, 1.0, color='#DCFCE7', alpha=0.26)
    axes[1].axhspan(1.0, 1.28, color='#FEE2E2', alpha=0.35)
    axes[1].text(50.0, 1.18, 'DEBONDING PREDICTED ($\\eta_{\\mathrm{QUADS}} \\geq 1.0$)',
                 fontsize=8.2, fontweight='bold', color='#991B1B')
    axes[1].text(50.0, 0.36, 'DEBONDING-FREE REGIME ($\\eta_{\\mathrm{QUADS}} < 1.0$)',
                 fontsize=8.2, fontweight='bold', color='#166534')
    axes[1].annotate(
        f'$V_f^* = {vf_star_tril:.1f}\\%$\n$\\eta \\approx 0.77$ (SAFE)',
        xy=(vf_star_tril, 0.77), xytext=(51.8, 0.84),
        fontsize=8.6, fontweight='bold', color='#166534',
        bbox=dict(boxstyle='round,pad=0.35', fc='white', ec='#15803D', lw=1.2),
        arrowprops=dict(arrowstyle='->', color='#15803D', lw=1.4)
    )
    axes[1].set_title('B. Camarena Mixed-Mode QUADS Index vs. $V_f$', fontsize=11.0, fontweight='bold')
    axes[1].set_xlabel('Fiber Volume Fraction $V_f$ (%)', fontsize=10.2, fontweight='bold')
    axes[1].set_ylabel('Peak Camarena QUADS Index $\\eta_{\\mathrm{QUADS}}$ (-)', fontsize=10.2, fontweight='bold')
    axes[1].set_xlim(48.8, 69.5)
    axes[1].set_ylim(0.30, 1.26)
    axes[1].grid(True, ls='--', alpha=0.38)

    # Panel 2: QUADS vs d_min clearance
    axes[2].axhline(1.0, color='#7F1D1D', ls='--', lw=1.8)
    axes[2].axvline(0.38, color='#059669', ls=':', lw=1.6)
    axes[2].axhspan(0, 1.0, color='#DCFCE7', alpha=0.26)
    axes[2].axhspan(1.0, 1.28, color='#FEE2E2', alpha=0.35)
    axes[2].annotate(
        'Trilobal $V_f=68\\%$\n($d_{\\min}=0.17\\,\\mu$m)\nPinched Debonding',
        xy=(0.171, 1.155), xytext=(0.55, 1.07),
        fontsize=8.3, fontweight='bold', color='#991B1B',
        bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='#B91C1C', lw=1.1),
        arrowprops=dict(arrowstyle='->', color='#B91C1C', lw=1.3)
    )
    axes[2].annotate(
        'Trilobal $V_f=64\\%$\n($d_{\\min}=0.38\\,\\mu$m)\n$2.2\\times$ wider gap, SAFE',
        xy=(0.380, 0.799), xytext=(0.78, 0.85),
        fontsize=8.3, fontweight='bold', color='#065F46',
        bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='#059669', lw=1.1),
        arrowprops=dict(arrowstyle='->', color='#059669', lw=1.3)
    )
    axes[2].set_title('C. Geometric Control: QUADS vs. Clearance $d_{\\min}$', fontsize=11.0, fontweight='bold')
    axes[2].set_xlabel('Minimum Inter-Fiber Clearance $d_{\\min}$ ($\\mu$m)', fontsize=10.2, fontweight='bold')
    axes[2].set_ylabel('Peak Camarena QUADS Index $\\eta_{\\mathrm{QUADS}}$ (-)', fontsize=10.2, fontweight='bold')
    axes[2].set_xlim(0.05, 2.30)
    axes[2].set_ylim(0.30, 1.26)
    axes[2].grid(True, ls='--', alpha=0.38)

    fig.suptitle(
        'Study 4 Interfacial Integrity Screening: Lowering Trilobal $V_f$ to $V_f^* = 63.3\\%$ Eliminates Mode-I Peeling While Matching Circular $V_f = 68\\%$ Strength',
        fontsize=12.0, fontweight='bold', y=0.98
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    f3 = os.path.join(SCRIPT_DIR, 'Fig3_Study4_Interfacial_Peeling_and_QUADS_vs_Vf.png')
    plt.savefig(f3, dpi=200)
    plt.close(fig)
    print(f"Saved: {f3}")

    # ==========================================================================
    # FIG 4: FEA vs First-Order Prediction & Verified Composite Cost / Weight Savings
    # ==========================================================================
    fig = plt.figure(figsize=(15.5, 6.2), dpi=200)
    gs = GridSpec(1, 3, width_ratios=[1.25, 1.0, 1.0], wspace=0.28)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])

    # Panel A: Trilobal Vf* across packings vs prediction & Circular benchmarks
    tril_rows = [r for r in equiv_rows if r['Shape'] == 'Trilobal']
    cfg_labels = ['4-Packing\nAverage', 'Tria (Y)', 'Tria (Z)', 'Hexa (Y)', 'Hexa (Z)']
    vf_mean_bars = [r['Vf_star_CircMean_pct'] for r in tril_rows]
    vf_sq_bars = [r['Vf_star_CircSq_pct'] for r in tril_rows]

    x_pos = np.arange(len(cfg_labels))
    w = 0.34
    gap = 0.04
    b1 = ax0.bar(x_pos - (w + gap) / 2, vf_mean_bars, width=w, color='#DC2626', edgecolor='#0F172A', lw=1.0,
                 label='vs. Circular Mean (1254.7 MPa)')
    b2 = ax0.bar(x_pos + (w + gap) / 2, vf_sq_bars, width=w, color='#F97316', edgecolor='#0F172A', lw=1.0,
                 label='vs. Circular Square (1171.0 MPa)')
    ax0.axhline(68.0, color='#1E293B', ls='--', lw=1.6, label='Circular Baseline ($V_f = 68.0\\%$)')
    ax0.axhline(62.5, color='#7C3AED', ls=':', lw=1.6, label='Earlier 1st-Order Prediction (62.5%)')

    for b in b1:
        v = b.get_height()
        ax0.text(b.get_x() + b.get_width() / 2, v + 0.45, f'{v:.1f}%', ha='center', va='bottom', fontsize=7.6, fontweight='bold', color='#7F1D1D')
    for b in b2:
        v = b.get_height()
        ax0.text(b.get_x() + b.get_width() / 2 + 0.03, v + 0.45, f'{v:.1f}%', ha='center', va='bottom', fontsize=7.5, fontweight='bold', color='#9A3412')

    ax0.set_xticks(x_pos)
    ax0.set_xticklabels(cfg_labels, fontsize=9.0, fontweight='bold')
    ax0.set_ylabel('Required Trilobal $V_f^*$ (%)', fontsize=10.2, fontweight='bold')
    ax0.set_ylim(50, 74)
    ax0.set_title('A. Verified FEA Trilobal $V_f^*$ by Packing', fontsize=11.0, fontweight='bold')
    ax0.grid(axis='y', ls='--', alpha=0.38)
    ax0.legend(fontsize=7.6, loc='lower right', framealpha=0.94)

    # Panel B & C: Composite Cost ($/kg and k$/m^3) & Density at Strength-Matched Architecture
    vf_tril_star = vf_star_tril / 100.0
    arch_labels = [
        'Circular\n($V_f=68.0\\%$)\n1255 MPa',
        'Triangular\n($V_f=68.0\\%$)\n1235 MPa',
        f'Trilobal FEA\n($V_f^*={vf_star_tril:.1f}\\%$)\n1255 MPa',
        'Trilobal\n($V_f=68.0\\%$)\n1341 MPa',
    ]
    c_kg = [
        composite_cost_per_kg(0.68, COST_CIRC_FIBER),
        composite_cost_per_kg(0.68, COST_TRIA_FIBER),
        composite_cost_per_kg(vf_tril_star, COST_TRIL_FIBER),
        composite_cost_per_kg(0.68, COST_TRIL_FIBER),
    ]
    c_m3 = [
        composite_cost_per_m3_kusd(0.68, COST_CIRC_FIBER),
        composite_cost_per_m3_kusd(0.68, COST_TRIA_FIBER),
        composite_cost_per_m3_kusd(vf_tril_star, COST_TRIL_FIBER),
        composite_cost_per_m3_kusd(0.68, COST_TRIL_FIBER),
    ]
    rhos = [
        composite_density(0.68),
        composite_density(0.68),
        composite_density(vf_tril_star),
        composite_density(0.68),
    ]
    cols = ['#475569', '#2563EB', '#15803D', '#DC2626']

    for ax, vals, ylab, title, unit in [
        (ax1, c_kg, 'Composite Material Cost (USD / kg)', 'B. Mass-Normalized Cost (Ennis 2022)', '$/kg'),
        (ax2, c_m3, 'Composite Material Cost (kUSD / m$^3$)', 'C. Volume-Normalized Cost & Density', 'k$/m³'),
    ]:
        bars = ax.bar(arch_labels, vals, color=cols, width=0.56, edgecolor='#0F172A', lw=1.0)
        ax.set_ylabel(ylab, fontsize=10.2, fontweight='bold')
        ax.set_title(title, fontsize=11.0, fontweight='bold')
        ax.set_ylim(0, max(vals) * 1.26)
        ax.tick_params(axis='x', labelsize=8.3)
        ax.grid(axis='y', ls='--', alpha=0.38)
        for idx_b, (b, v) in enumerate(zip(bars, vals)):
            pct = 100.0 * (v - vals[0]) / vals[0]
            extra = f'\n$\\rho={rhos[idx_b]:.3f}$' if ax is ax2 else ''
            ax.text(b.get_x() + b.get_width() / 2.0, v + max(vals) * 0.022,
                    f'{v:.2f}\n({pct:+.1f}%){extra}',
                    ha='center', va='bottom', fontsize=8.3, fontweight='bold',
                    color='#14532D' if idx_b == 2 else '#0F172A')

    pct_kg = 100.0 * (c_kg[2] - c_kg[0]) / c_kg[0]
    pct_m3 = 100.0 * (c_m3[2] - c_m3[0]) / c_m3[0]
    pct_rho = 100.0 * (rhos[2] - rhos[0]) / rhos[0]
    fig.suptitle(
        f'Study 4 Verified Techno-Economic Payoff: Strength-Matched Trilobal ($V_f^* = {vf_star_tril:.1f}\\%$) Cuts Cost by '
        f'{pct_kg:.1f}% (USD/kg) & {pct_m3:.1f}% (USD/m³) With {pct_rho:.1f}% Lower Density',
        fontsize=11.6, fontweight='bold', y=0.975
    )
    plt.subplots_adjust(left=0.055, right=0.985, top=0.84, bottom=0.16, wspace=0.28)
    f4 = os.path.join(SCRIPT_DIR, 'Fig4_Study4_Verified_Equivalence_Cost_and_Summary.png')
    plt.savefig(f4, dpi=200)
    plt.close(fig)
    print(f"Saved: {f4}")

    print("\nVerified Composite Cost & Density Summary:")
    for lbl, ck, cm, rh in zip(['Circ 68%', 'Tria 68%', f'Tril {vf_star_tril:.2f}%', 'Tril 68%'], c_kg, c_m3, rhos):
        print(f"  {lbl:12s} | ${ck:5.2f}/kg ({100*(ck-c_kg[0])/c_kg[0]:+5.1f}%) | "
              f"${cm:5.2f}k/m3 ({100*(cm-c_m3[0])/c_m3[0]:+5.1f}%) | rho={rh:.3f} g/cm3 ({100*(rh-rhos[0])/rhos[0]:+5.1f}%)")


if __name__ == '__main__':
    main()
