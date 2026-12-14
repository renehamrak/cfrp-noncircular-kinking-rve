# -*- coding: utf-8 -*-
"""
Study 4 Extension: Embodied Carbon Footprint & EU Import Carbon-Pricing Cost Analysis
====================================================================================
Minimalist, publication-grade plotting script (designed for LaTeX thesis captions):
  1. Fig5_Study4_Total_Cost_Savings_Summary.png
       Clean 2-panel waterfall: Circular (Vf=68%) -> Strength-Matched Trilobal (Vf*=63.3%)
       (a) Mass-normalized landed EU cost (USD/kg)
       (b) Strength-equivalent structural volume cost (kUSD/m3, capturing less weight)
  2. Fig6_Study4_Carbon_Footprint_and_Sensitivity.png
       Clean 3-panel supporting technical figure:
       (a) Embodied CO2e stage breakdown (kg CO2e/kg)
       (b) All-shape EU landed cost comparison (USD/kg)
       (c) Carbon-price & exporting grid-mix sensitivity
  3. study4_carbon_footprint_eu_cost_summary.csv
"""

import os
import csv
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_FIG_MAIN = os.path.join(SCRIPT_DIR, 'Fig5_Study4_Total_Cost_Savings_Summary.png')
OUT_FIG_SUPP = os.path.join(SCRIPT_DIR, 'Fig6_Study4_Carbon_Footprint_and_Sensitivity.png')
OUT_CSV = os.path.join(SCRIPT_DIR, 'study4_carbon_footprint_eu_cost_summary.csv')

# ==============================================================================
# 1. CONSTANTS & MODEL FUNCTIONS
# ==============================================================================
Y_CHEM = 0.48
RHO_FIBER = 1.78     # g/cm3
RHO_MATRIX = 1.20    # g/cm3
COST_EPOXY = 4.50    # USD/kg

USD_PER_EUR = 1.08
EUR_2026 = 85.0      # EUR/tCO2e (2026 EU ETS)
EUR_2030 = 135.0     # EUR/tCO2e (2030 CBAM consensus)
EUR_HIGH = 200.0     # EUR/tCO2e

GWP_CF_CIRC_BASE = 29.0   # kg CO2e / kg circular PAN CF (central EU-import mix)
GWP_CF_CIRC_CLEAN = 24.8  # kg CO2e / kg (Kawajiri & Sakamoto 2022, clean grid)
GWP_CF_CIRC_COAL = 34.0   # kg CO2e / kg (coal-intensive Asian grid)
F_OXID_SHARE = 0.25       # Oxidation stage share of circular PAN CF GWP
GWP_SHIPPING_CF = 0.25    # kg CO2e / kg fiber (Asia -> EU maritime freight)
GWP_EPOXY = 6.0           # kg CO2e / kg neat epoxy resin

VF_STAR_TRIL = 0.6331     # Verified Study 4 FEA strength-matched Vf* (1254.7 MPa)


def ennis_metrics(d_diff_um):
    d_pre = d_diff_um / math.sqrt(Y_CHEM)
    t_oxid = 90.0 * math.pow((2.0 * d_pre / 10.4), 1.5)
    c_fiber = -5.4e-5 * (t_oxid ** 2) + 0.098 * t_oxid + 9.6
    return t_oxid, c_fiber


# Controlling diffusion thicknesses verified via exact Ennis et al. (2022) Fig. 1
# symmetry-axis minimax algorithm (cost_analysis_thesis_shapes.py):
#   Circular (r=3.6 um):            d_diff = 3.6000 um
#   Triangular (r_c=1.0 um):        d_diff = 2.8690 um
#   Trilobal (S=3, n=5, h=1.348):   d_diff = 1.6008 um (core hub; lobe bulbs = 1.5906 um)
T_OX_CIRC, _ = ennis_metrics(3.6000)


def evaluate_architecture(name, Vf, d_diff, xc_mpa, gwp_cf_circ=GWP_CF_CIRC_BASE, f_oxid=F_OXID_SHARE):
    t_ox, c_fib = ennis_metrics(d_diff)
    ox_ratio = t_ox / T_OX_CIRC

    rho_c = Vf * RHO_FIBER + (1.0 - Vf) * RHO_MATRIX
    wf = (Vf * RHO_FIBER) / rho_c
    wm = 1.0 - wf

    mfg_cost_kg = wf * c_fib + wm * COST_EPOXY
    mfg_cost_m3 = mfg_cost_kg * rho_c

    gwp_cf_fixed = gwp_cf_circ * (1.0 - f_oxid)
    gwp_cf_oxid = gwp_cf_circ * f_oxid * ox_ratio
    gwp_cf_landed = gwp_cf_fixed + gwp_cf_oxid + GWP_SHIPPING_CF

    gwp_comp_fixed = wf * gwp_cf_fixed
    gwp_comp_oxid = wf * gwp_cf_oxid
    gwp_comp_ship = wf * GWP_SHIPPING_CF
    gwp_comp_epoxy = wm * GWP_EPOXY
    gwp_comp_fiber_only = wf * gwp_cf_landed
    gwp_comp_total_kg = gwp_comp_fiber_only + gwp_comp_epoxy
    gwp_comp_total_m3 = gwp_comp_total_kg * rho_c

    def levy(eur_per_t):
        return gwp_comp_total_kg * (eur_per_t * USD_PER_EUR) / 1000.0

    l26, l30, lhi = levy(EUR_2026), levy(EUR_2030), levy(EUR_HIGH)

    return {
        'Architecture': name,
        'Vf_pct': round(Vf * 100.0, 2),
        'Wf_pct': round(wf * 100.0, 2),
        'Fiber_Mass_kg_m3': round(Vf * RHO_FIBER * 1000.0, 1),
        'Total_Mass_kg_m3': round(rho_c * 1000.0, 1),
        'Xc_MPa': round(xc_mpa, 1),
        'rho_g_cm3': round(rho_c, 4),
        't_oxid_min': round(t_ox, 2),
        'Fiber_Cost_USD_kg': round(c_fib, 2),
        'Fiber_GWP_kgCO2_kg': round(gwp_cf_landed, 2),
        'GWP_Comp_Fixed_kgCO2_kg': round(gwp_comp_fixed, 3),
        'GWP_Comp_Oxid_kgCO2_kg': round(gwp_comp_oxid, 3),
        'GWP_Comp_Ship_kgCO2_kg': round(gwp_comp_ship, 3),
        'GWP_Comp_Epoxy_kgCO2_kg': round(gwp_comp_epoxy, 3),
        'GWP_Comp_FiberOnly_kgCO2_kg': round(gwp_comp_fiber_only, 3),
        'GWP_Comp_Total_kgCO2_kg': round(gwp_comp_total_kg, 3),
        'GWP_Comp_Total_tCO2_m3': round(gwp_comp_total_m3, 3),
        'Mfg_Cost_USD_kg': round(mfg_cost_kg, 3),
        'Mfg_Cost_kUSD_m3': round(mfg_cost_m3, 3),
        'EU_Carbon_2026_USD_kg': round(l26, 3),
        'EU_Carbon_2030_USD_kg': round(l30, 3),
        'EU_Carbon_High_USD_kg': round(lhi, 3),
        'EU_Carbon_2026_kUSD_m3': round(l26 * rho_c, 3),
        'EU_Carbon_2030_kUSD_m3': round(l30 * rho_c, 3),
        'Total_Landed_2026_USD_kg': round(mfg_cost_kg + l26, 3),
        'Total_Landed_2030_USD_kg': round(mfg_cost_kg + l30, 3),
        'Total_Landed_High_USD_kg': round(mfg_cost_kg + lhi, 3),
        'Total_Landed_2026_kUSD_m3': round((mfg_cost_kg + l26) * rho_c, 3),
        'Total_Landed_2030_kUSD_m3': round((mfg_cost_kg + l30) * rho_c, 3),
        'Total_Landed_High_kUSD_m3': round((mfg_cost_kg + lhi) * rho_c, 3),
    }


def draw_clean_waterfall(ax, labels, base_val, steps, final_val, step_colors,
                         unit_fmt, ylabel, title, ylim, total_label):
    """Minimalist journal-style waterfall chart — clean numbers, zero text clutter."""
    n = len(labels)
    x = np.arange(n)
    w = 0.54

    bottoms, heights = [0.0], [base_val]
    running = base_val
    for delta in steps:
        running -= delta
        bottoms.append(running)
        heights.append(delta)
    bottoms.append(0.0)
    heights.append(final_val)

    colors = ['#475569'] + step_colors + ['#15803D']
    ax.bar(x, heights, bottom=bottoms, width=w, color=colors, edgecolor='#0F172A', lw=1.1, zorder=3)

    # Dashed step connectors
    levels = [base_val]
    r_lvl = base_val
    for delta in steps:
        r_lvl -= delta
        levels.append(r_lvl)
    for i in range(n - 1):
        ax.plot([x[i] + w / 2.0, x[i + 1] - w / 2.0], [levels[i], levels[i]],
                color='#94A3B8', ls='--', lw=1.0, zorder=2)

    # Clean single-line value labels above bars
    pad = ylim[1] * 0.022
    ax.text(x[0], base_val + pad, unit_fmt(base_val),
            ha='center', va='bottom', fontsize=10.0, fontweight='bold', color='#1E293B')
    for idx_s, delta in enumerate(steps):
        bi = idx_s + 1
        top_y = bottoms[bi] + heights[bi]
        ax.text(x[bi], top_y + pad, f"−{unit_fmt(delta)}",
                ha='center', va='bottom', fontsize=9.8, fontweight='bold',
                color='#991B1B' if idx_s == 0 else '#0F172A')
    ax.text(x[-1], final_val + pad, unit_fmt(final_val),
            ha='center', va='bottom', fontsize=10.0, fontweight='bold', color='#14532D')

    # Clean dimension bracket showing total savings on the right of the final bar
    bx = x[-1] + 0.42
    ax.plot([x[0] + w / 2.0, bx + 0.06], [base_val, base_val], color='#CBD5E1', ls=':', lw=1.2, zorder=1)
    ax.plot([x[-1] + w / 2.0, bx + 0.06], [final_val, final_val], color='#15803D', ls=':', lw=1.2, zorder=1)
    ax.annotate('', xy=(bx, final_val), xytext=(bx, base_val),
                arrowprops=dict(arrowstyle='<->', color='#15803D', lw=1.8, shrinkA=1, shrinkB=1), zorder=5)
    ax.text(bx, base_val + pad * 1.1, total_label,
            ha='right', va='bottom', fontsize=9.8, fontweight='bold', color='#14532D')

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.2, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=10.4, fontweight='bold')
    ax.set_title(title, fontsize=11.4, fontweight='bold', pad=10)
    ax.set_ylim(*ylim)
    ax.set_xlim(-0.55, n - 0.25)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', ls='--', alpha=0.35, zorder=0)


def main():
    archs = [
        evaluate_architecture('Circular (Vf=68.0%)', 0.68, 3.6000, 1254.7),
        evaluate_architecture('Triangular (Vf=68.0%)', 0.68, 2.8690, 1235.2),
        evaluate_architecture('Trilobal FEA (Vf*=63.3%)', VF_STAR_TRIL, 1.6008, 1254.7),
        evaluate_architecture('Trilobal (Vf=68.0%)', 0.68, 1.6008, 1340.6),
    ]
    circ68, tria68, tril63, tril68 = archs

    # Save full CSV for thesis tables
    for a in archs:
        a['GWP_Reduction_kg_pct'] = round(100.0 * (a['GWP_Comp_Total_kgCO2_kg'] - circ68['GWP_Comp_Total_kgCO2_kg']) / circ68['GWP_Comp_Total_kgCO2_kg'], 2)
        a['GWP_Reduction_m3_pct'] = round(100.0 * (a['GWP_Comp_Total_tCO2_m3'] - circ68['GWP_Comp_Total_tCO2_m3']) / circ68['GWP_Comp_Total_tCO2_m3'], 2)
        a['Mfg_Saving_USD_kg'] = round(circ68['Mfg_Cost_USD_kg'] - a['Mfg_Cost_USD_kg'], 3)
        a['Carbon_Saving_2026_USD_kg'] = round(circ68['EU_Carbon_2026_USD_kg'] - a['EU_Carbon_2026_USD_kg'], 3)
        a['Carbon_Saving_2030_USD_kg'] = round(circ68['EU_Carbon_2030_USD_kg'] - a['EU_Carbon_2030_USD_kg'], 3)
        a['Total_Saving_2026_USD_kg'] = round(circ68['Total_Landed_2026_USD_kg'] - a['Total_Landed_2026_USD_kg'], 3)
        a['Total_Saving_2030_USD_kg'] = round(circ68['Total_Landed_2030_USD_kg'] - a['Total_Landed_2030_USD_kg'], 3)
        a['Mfg_Saving_pct'] = round(100.0 * (a['Mfg_Cost_USD_kg'] - circ68['Mfg_Cost_USD_kg']) / circ68['Mfg_Cost_USD_kg'], 2)
        a['Total_Saving_2026_pct_of_Landed'] = round(100.0 * (a['Total_Landed_2026_USD_kg'] - circ68['Total_Landed_2026_USD_kg']) / circ68['Total_Landed_2026_USD_kg'], 2)
        a['Total_Saving_2030_pct_of_Landed'] = round(100.0 * (a['Total_Landed_2030_USD_kg'] - circ68['Total_Landed_2030_USD_kg']) / circ68['Total_Landed_2030_USD_kg'], 2)
        a['Total_Saving_2026_pct_of_BaseMfg'] = round(-100.0 * a['Total_Saving_2026_USD_kg'] / circ68['Mfg_Cost_USD_kg'], 2)
        a['Total_Saving_2030_pct_of_BaseMfg'] = round(-100.0 * a['Total_Saving_2030_USD_kg'] / circ68['Mfg_Cost_USD_kg'], 2)
        a['Total_Saving_2026_kUSD_m3'] = round(circ68['Total_Landed_2026_kUSD_m3'] - a['Total_Landed_2026_kUSD_m3'], 3)
        a['Total_Saving_2030_kUSD_m3'] = round(circ68['Total_Landed_2030_kUSD_m3'] - a['Total_Landed_2030_kUSD_m3'], 3)
        a['Total_Saving_2030_m3_pct_of_BaseMfg'] = round(-100.0 * a['Total_Saving_2030_kUSD_m3'] / circ68['Mfg_Cost_kUSD_m3'], 2)

    with open(OUT_CSV, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(archs[0].keys()))
        w.writeheader()
        w.writerows(archs)

    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'axes.edgecolor': '#334155',
        'axes.linewidth': 1.0,
    })

    # ==========================================================================
    # FIGURE 5 (MAIN): Minimalist 2-Panel Total Cost-Savings Waterfall
    # ==========================================================================
    d_ox_mfg_kg  = circ68['Mfg_Cost_USD_kg'] - tril68['Mfg_Cost_USD_kg']
    d_vf_mfg_kg  = tril68['Mfg_Cost_USD_kg'] - tril63['Mfg_Cost_USD_kg']
    d_co2_tot_kg = circ68['EU_Carbon_2030_USD_kg'] - tril63['EU_Carbon_2030_USD_kg']

    d_ox_mfg_m3  = circ68['Mfg_Cost_kUSD_m3'] - tril68['Mfg_Cost_kUSD_m3']
    d_vf_mfg_m3  = tril68['Mfg_Cost_kUSD_m3'] - tril63['Mfg_Cost_kUSD_m3']
    d_co2_tot_m3 = circ68['EU_Carbon_2030_kUSD_m3'] - tril63['EU_Carbon_2030_kUSD_m3']

    tot_sav_kg = circ68['Total_Landed_2030_USD_kg'] - tril63['Total_Landed_2030_USD_kg']
    tot_sav_m3 = circ68['Total_Landed_2030_kUSD_m3'] - tril63['Total_Landed_2030_kUSD_m3']
    pct_kg = 100.0 * tot_sav_kg / circ68['Total_Landed_2030_USD_kg']
    pct_m3 = 100.0 * tot_sav_m3 / circ68['Total_Landed_2030_kUSD_m3']

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=200, facecolor='white')

    labels_wf = [
        'Circular\n($V_f=68\\%$)',
        'Trilobal\nOxidation',
        'Optimized\n$V_f^*=63.3\\%$',
        'EU Import\nCO₂ Levy',
        'Trilobal\n($V_f^*=63.3\\%$)',
    ]
    step_cols = ['#DC2626', '#2563EB', '#D97706']

    draw_clean_waterfall(
        axes[0], labels_wf,
        base_val=circ68['Total_Landed_2030_USD_kg'],
        steps=[d_ox_mfg_kg, d_vf_mfg_kg, d_co2_tot_kg],
        final_val=tril63['Total_Landed_2030_USD_kg'],
        step_colors=step_cols,
        unit_fmt=lambda v: f"\\${v:.2f}",
        ylabel='EU Landed Composite Cost (USD / kg)',
        title='(a) Mass-Normalized Cost Savings (USD/kg)',
        ylim=(0, 22.0),
        total_label=f"Total: −\\${tot_sav_kg:.2f}/kg (−{pct_kg:.1f}%)"
    )

    draw_clean_waterfall(
        axes[1], labels_wf,
        base_val=circ68['Total_Landed_2030_kUSD_m3'],
        steps=[d_ox_mfg_m3, d_vf_mfg_m3, d_co2_tot_m3],
        final_val=tril63['Total_Landed_2030_kUSD_m3'],
        step_colors=step_cols,
        unit_fmt=lambda v: f"\\${v:.2f}k",
        ylabel='EU Landed Composite Cost (kUSD / m³)',
        title='(b) Structural Volume Cost Savings (Includes −1.7% Weight)',
        ylim=(0, 35.0),
        total_label=f"Total: −\\${tot_sav_m3:.2f}k/m³ (−{pct_m3:.1f}%)"
    )

    plt.tight_layout(w_pad=3.2)
    plt.savefig(OUT_FIG_MAIN, dpi=200)
    plt.close(fig)
    print(f"Saved MAIN figure: {OUT_FIG_MAIN}")

    # ==========================================================================
    # FIGURE 6 (SUPPORTING): Minimalist 3-Panel Technical Details
    # ==========================================================================
    fig = plt.figure(figsize=(15.4, 5.0), dpi=200, facecolor='white')
    gs = GridSpec(1, 3, width_ratios=[1.0, 1.0, 1.15], wspace=0.28,
                  left=0.055, right=0.945, top=0.90, bottom=0.14)
    ax_gwp = fig.add_subplot(gs[0, 0])
    ax_cmp = fig.add_subplot(gs[0, 1])
    ax_sen = fig.add_subplot(gs[0, 2])

    short_x = ['Circ.\n68%', 'Tria.\n68%', 'Tril.\n63.3%', 'Tril.\n68%']
    x = np.arange(len(archs))
    w = 0.54

    # (a) Embodied CO2e Breakdown
    v_fix = np.array([a['GWP_Comp_Fixed_kgCO2_kg'] for a in archs])
    v_ox  = np.array([a['GWP_Comp_Oxid_kgCO2_kg'] for a in archs])
    v_sh  = np.array([a['GWP_Comp_Ship_kgCO2_kg'] for a in archs])
    v_ep  = np.array([a['GWP_Comp_Epoxy_kgCO2_kg'] for a in archs])
    v_tot = v_fix + v_ox + v_sh + v_ep

    ax_gwp.bar(x, v_fix, width=w, color='#334155', edgecolor='#0F172A', lw=0.9, label='Precursor & Carb.')
    ax_gwp.bar(x, v_ox,  width=w, bottom=v_fix, color='#DC2626', edgecolor='#0F172A', lw=0.9, label='Oxidation')
    ax_gwp.bar(x, v_sh,  width=w, bottom=v_fix + v_ox, color='#F59E0B', edgecolor='#0F172A', lw=0.7, label='Shipping')
    ax_gwp.bar(x, v_ep,  width=w, bottom=v_fix + v_ox + v_sh, color='#60A5FA', edgecolor='#0F172A', lw=0.9, label='Epoxy')

    for i in range(len(archs)):
        ax_gwp.text(x[i], v_tot[i] + 0.55, f"{v_tot[i]:.1f}", ha='center', va='bottom',
                    fontsize=9.2, fontweight='bold', color='#14532D' if i == 2 else '#0F172A')

    ax_gwp.set_xticks(x)
    ax_gwp.set_xticklabels(short_x, fontsize=9.0, fontweight='bold')
    ax_gwp.set_ylabel('Embodied CO₂e (kg CO₂e / kg)', fontsize=10.0, fontweight='bold')
    ax_gwp.set_ylim(0, 32.5)
    ax_gwp.set_title('(a) Embodied Carbon Footprint', fontsize=11.0, fontweight='bold', pad=8)
    ax_gwp.spines['top'].set_visible(False)
    ax_gwp.spines['right'].set_visible(False)
    ax_gwp.grid(axis='y', ls='--', alpha=0.35)
    ax_gwp.legend(fontsize=7.8, loc='upper right', frameon=True, framealpha=0.92, ncol=2)

    # (b) All-Shape EU Landed Cost Comparison
    mfg_kg = np.array([a['Mfg_Cost_USD_kg'] for a in archs])
    c26_kg = np.array([a['EU_Carbon_2026_USD_kg'] for a in archs])
    c30_add_kg = np.array([a['EU_Carbon_2030_USD_kg'] - a['EU_Carbon_2026_USD_kg'] for a in archs])
    tot30_kg = mfg_kg + c26_kg + c30_add_kg
    bar_cols = ['#475569', '#2563EB', '#15803D', '#DC2626']

    ax_cmp.bar(x, mfg_kg, width=w, color=bar_cols, edgecolor='#0F172A', lw=0.9, label='Mfg. Cost')
    ax_cmp.bar(x, c26_kg, width=w, bottom=mfg_kg, color='#F59E0B', edgecolor='#0F172A', lw=0.8, hatch='//', label='2026 ETS (€85/t)')
    ax_cmp.bar(x, c30_add_kg, width=w, bottom=mfg_kg + c26_kg, color='#B45309', edgecolor='#0F172A', lw=0.8, hatch='xx', label='2030 CBAM (€135/t)')

    for i in range(len(archs)):
        ax_cmp.text(x[i], tot30_kg[i] + 0.45, f"\\${tot30_kg[i]:.2f}", ha='center', va='bottom',
                    fontsize=9.2, fontweight='bold', color='#14532D' if i == 2 else '#0F172A')

    ax_cmp.set_xticks(x)
    ax_cmp.set_xticklabels(short_x, fontsize=9.0, fontweight='bold')
    ax_cmp.set_ylabel('EU Landed Cost (USD / kg)', fontsize=10.0, fontweight='bold')
    ax_cmp.set_ylim(0, 24.5)
    ax_cmp.set_title('(b) All-Shape Landed Cost', fontsize=11.0, fontweight='bold', pad=8)
    ax_cmp.spines['top'].set_visible(False)
    ax_cmp.spines['right'].set_visible(False)
    ax_cmp.grid(axis='y', ls='--', alpha=0.35)
    ax_cmp.legend(fontsize=7.8, loc='upper right', frameon=True, framealpha=0.92)

    # (c) Carbon-Price & Grid-Mix Sensitivity
    eur_grid = np.linspace(0.0, 220.0, 100)
    usd_grid = eur_grid * USD_PER_EUR
    sav_mfg = circ68['Mfg_Cost_USD_kg'] - tril63['Mfg_Cost_USD_kg']
    sav_26 = circ68['Total_Landed_2026_USD_kg'] - tril63['Total_Landed_2026_USD_kg']

    ax_sen.axhline(sav_mfg, color='#94A3B8', ls=':', lw=1.4, label='Mfg. Only')

    y_clean = y_coal = None
    for lbl, gwp_cf, col, ls in [
        ('Clean Grid (24.8)', GWP_CF_CIRC_CLEAN, '#0284C7', '--'),
        ('Central Mix (29.0)', GWP_CF_CIRC_BASE, '#15803D', '-'),
        ('Coal Grid (34.0)', GWP_CF_CIRC_COAL, '#DC2626', '-.'),
    ]:
        c0 = evaluate_architecture('Circ', 0.68, 3.6000, 1254.7, gwp_cf_circ=gwp_cf)
        c1 = evaluate_architecture('Tril', VF_STAR_TRIL, 1.6008, 1254.7, gwp_cf_circ=gwp_cf)
        dgwp = c0['GWP_Comp_Total_kgCO2_kg'] - c1['GWP_Comp_Total_kgCO2_kg']
        tot_sav = sav_mfg + dgwp * (usd_grid / 1000.0)
        ax_sen.plot(eur_grid, tot_sav, ls=ls, color=col, lw=2.0, label=lbl)
        if gwp_cf == GWP_CF_CIRC_CLEAN:
            y_clean = tot_sav
        if gwp_cf == GWP_CF_CIRC_COAL:
            y_coal = tot_sav

    ax_sen.fill_between(eur_grid, y_clean, y_coal, color='#BBF7D0', alpha=0.22)
    ax_sen.axvline(EUR_2026, color='#D97706', ls='--', lw=1.2)
    ax_sen.axvline(EUR_2030, color='#9A3412', ls='--', lw=1.2)
    ax_sen.text(EUR_2026 + 3, 4.46, '2026', fontsize=8.2, fontweight='bold', color='#B45309')
    ax_sen.text(EUR_2030 + 3, 4.46, '2030', fontsize=8.2, fontweight='bold', color='#9A3412')

    ax_sen.scatter([EUR_2026, EUR_2030], [sav_26, tot_sav_kg], s=50, color='#15803D',
                   edgecolors='white', linewidths=1.3, zorder=6)
    ax_sen.text(EUR_2026 - 6, sav_26 + 0.12, f"\\${sav_26:.2f}", ha='right', fontsize=8.6, fontweight='bold', color='#14532D')
    ax_sen.text(EUR_2030 + 6, tot_sav_kg - 0.14, f"\\${tot_sav_kg:.2f}", ha='left', fontsize=8.6, fontweight='bold', color='#14532D')

    ax_sen_r = ax_sen.twinx()
    y_lo, y_hi = 4.40, 6.25
    ax_sen.set_ylim(y_lo, y_hi)
    ax_sen_r.set_ylim(100.0 * y_lo / circ68['Mfg_Cost_USD_kg'], 100.0 * y_hi / circ68['Mfg_Cost_USD_kg'])
    ax_sen_r.set_ylabel('Saving (% of Base Mfg.)', fontsize=9.6, fontweight='bold', color='#14532D', labelpad=6)
    ax_sen_r.tick_params(axis='y', colors='#14532D', labelsize=8.8)
    ax_sen_r.spines['top'].set_visible(False)

    ax_sen.set_xlim(0, 220)
    ax_sen.set_xlabel('EU Carbon Price (EUR / tCO₂e)', fontsize=10.0, fontweight='bold')
    ax_sen.set_ylabel('Total Saving (USD / kg)', fontsize=10.0, fontweight='bold')
    ax_sen.set_title('(c) Carbon-Price & Grid Sensitivity', fontsize=11.0, fontweight='bold', pad=8)
    ax_sen.spines['top'].set_visible(False)
    ax_sen.grid(True, ls='--', alpha=0.35)
    ax_sen.legend(fontsize=7.6, loc='upper left', frameon=True, framealpha=0.92)

    plt.savefig(OUT_FIG_SUPP, dpi=200)
    plt.close(fig)
    print(f"Saved SUPPORTING figure: {OUT_FIG_SUPP}")


if __name__ == '__main__':
    main()
