"""
synthesize_ideal_composite_conclusions.py

Master Conclusion & Synthesis Plotting Suite for the Ideal Unidirectional Composite.
Integrates ALL verified FEA datasets and parameters established across the thesis:
  1. 96 Main Production Models (4_Results_Comparison/Multi_Packing_Tractions_vs_Distance.csv)
     - Circular (Square, Diamond, Hexagonal Y/Z)
     - Triangular (Triangular Y/Z, Hexagonal Y/Z)
     - Trilobal (Triangular Y/Z, Hexagonal Y/Z)
     - Misalignment sweep: Phi_0 in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 5.0, 10.0] deg at Vf = 0.68
  2. Study 1 (18 Models): Continuous Inter-Fiber Gap & Morphological Transition
     (5_Ideation_Sandbox/1_Inter_Fiber_Distance_Sensitivity/)
  3. Study 2 (3 Explicit Cohesive Benchmarks, K = 1e8 N/mm^3):
     (5_Ideation_Sandbox/2_Cohesive_Zone_Benchmarks/)
  4. Study 3 (40 Models: 20 Bonded + 20 Cohesive): Decoupled Vf x rf x Packing Sensitivity
     (5_Ideation_Sandbox/3_FVF_Sensitivity/)
  5. Manufacturing Economics (Ennis et al. 2022 Oxidation Cost Model, cost_analysis_thesis_shapes.py)
     + Exact Cross-Sectional & Packing Geometry (shared_abaqus_utils.py)

Generates inside 5_Ideation_Sandbox/Optimal_Fiber_Shape/:
  - Fig1_Failure_Drivers_Sensitivity_Hierarchy.png
  - Fig2_Microstructural_Safe_Operating_Windows.png
  - Fig3_MultiObjective_Pareto_Architecture_Selection.png
  - Fig4_Ideal_UD_Composite_Design_Blueprint.png
  - Fig5_Packing_Averaged_Fiber_Shape_Comparison.png
  - ideal_composite_synthesis_metrics.csv
  - packing_averaged_fiber_shape_metrics.csv
"""

import os
import sys
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# ------------------------------------------------------------------------------
# PATHS & GLOBAL CONSTANTS
# ------------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import shared_abaqus_utils as su

PATH_96 = os.path.join(ROOT_DIR, '4_Results_Comparison', 'Multi_Packing_Tractions_vs_Distance.csv')
PATH_S1_GAP = os.path.join(ROOT_DIR, '5_Ideation_Sandbox', '1_Inter_Fiber_Distance_Sensitivity', 'gap_sensitivity_summary.csv')
PATH_S1_BK = os.path.join(ROOT_DIR, '5_Ideation_Sandbox', '1_Inter_Fiber_Distance_Sensitivity', 'bk_fracture_screening_summary.csv')
PATH_S2 = os.path.join(ROOT_DIR, '5_Ideation_Sandbox', '2_Cohesive_Zone_Benchmarks', 'cohesive_benchmark_summary.csv')
PATH_S3_RES = os.path.join(ROOT_DIR, '5_Ideation_Sandbox', '3_FVF_Sensitivity', 'study3_results_summary.csv')
PATH_S3_CORR = os.path.join(ROOT_DIR, '5_Ideation_Sandbox', '3_FVF_Sensitivity', 'study3_correlation_summary.csv')
PATH_S3_DIM = os.path.join(ROOT_DIR, '5_Ideation_Sandbox', '3_FVF_Sensitivity', 'study3_dimensionless_metrics.csv')

# Locked Physics & Interface Constants (Camarena et al. 2021, Table 3 & EpoxyMat.inp)
R_EQ = 3.60                      # um (equivalent circular fiber radius)
AREA_F = math.pi * (R_EQ ** 2)   # 40.71504 um^2
E_M_MPA = 3121.2541703
NU_M = 0.347
EP_M_MPA = E_M_MPA / (1.0 - NU_M ** 2)
TAU_Y0 = 6.194                   # MPa (initial epoxy shear yield)
TAU_Y02 = 27.37                  # MPa (0.2% offset epoxy shear yield)
TAU_YSAT = 90.0 / math.sqrt(3.0) # 51.96 MPa (epoxy plastic shear plateau)
N_INT = 57.0                     # MPa (Camarena Mode-I normal interfacial strength)
S_INT = 85.0                     # MPa (Camarena Mode-II shear interfacial strength)
G_IC = 0.007                     # N/mm (7 J/m^2)
G_IIC = 0.080                    # N/mm (80 J/m^2)
L_CZ_I = (EP_M_MPA * G_IC / (N_INT ** 2)) * 1000.0  # 7.6453 um
G_CRIT_UM = 0.72                 # um (Study 1 & 2 critical in-plane peeling gap)
Y_CHEM = 0.48                    # PAN chemical yield (Ennis et al. 2022)

# Global Matplotlib Style
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Arial'],
    'mathtext.fontset': 'dejavusans',
    'font.size': 10.0,
    'axes.labelsize': 10.5,
    'axes.titlesize': 11.5,
    'xtick.labelsize': 9.5,
    'ytick.labelsize': 9.5,
    'legend.fontsize': 8.5,
    'figure.titlesize': 13.5,
    'axes.edgecolor': '#444444',
    'axes.linewidth': 0.9,
})


# ------------------------------------------------------------------------------
# HELPER FUNCTIONS: EXACT COST & GEOMETRIC CLEARANCE
# ------------------------------------------------------------------------------
def calc_ennis_cost(d_diff):
    d_pre = d_diff / math.sqrt(Y_CHEM)
    t_oxid = 90.0 * ((2.0 * d_pre / 10.4) ** 1.5)
    cost = -5.4e-5 * (t_oxid ** 2) + 0.098 * t_oxid + 9.6
    return d_pre, t_oxid, cost


def get_thesis_shape_economics():
    d_diff_circ = R_EQ
    _, t_circ, c_circ = calc_ennis_cost(d_diff_circ)

    corner_r = 1.0
    c1 = math.sqrt(3.0) / 4.0
    c2 = 3.0 * corner_r
    c3 = math.pi * (corner_r ** 2) - AREA_F
    a_in = (-c2 + math.sqrt(c2 ** 2 - 4.0 * c1 * c3)) / (2.0 * c1)
    d_diff_tri = a_in / (2.0 * math.sqrt(3.0)) + corner_r
    _, t_tri, c_tri = calc_ennis_cost(d_diff_tri)

    d_diff_tril = 1.348 * (1.0 + 3.0 * (2.0 * (0.5 ** 5)))
    _, t_tril, c_tril = calc_ennis_cost(d_diff_tril)

    return {
        'Circular':   {'d_diff': d_diff_circ, 't_oxid': t_circ, 'cost': c_circ, 'I_ratio': 1.00, 'P_ratio': 1.00},
        'Triangular': {'d_diff': d_diff_tri,  't_oxid': t_tri,  'cost': c_tri,  'I_ratio': 1.14, 'P_ratio': 1.14},
        'Trilobal':   {'d_diff': d_diff_tril, 't_oxid': t_tril, 'cost': c_tril, 'I_ratio': 1.52, 'P_ratio': 1.43},
    }


def compute_exact_noncircular_dmin(shape_name, packing_name, vf_val):
    """Exact minimum edge-to-edge inter-fiber clearance d_min(Vf) using thesis polygons."""
    sp = su.get_shape_parameters(shape_name)
    W, H, fibs = su.get_packing_layout(packing_name, shape_name, AREA_F, vf_val)
    c0 = fibs[-1]
    p0 = np.array(su.get_fiber_polygon(shape_name, sp, c0[0], c0[1], c0[2])[:-1])
    dmin = 1e9
    overlapped = False
    for (cx, cy, rot) in fibs:
        for dx in (-W, 0.0, W):
            for dy in (-H, 0.0, H):
                tx, ty = cx + dx, cy + dy
                dist_c = math.hypot(tx - c0[0], ty - c0[1])
                if dist_c < 1e-4 or dist_c > 16.0:
                    continue
                q_pts = su.get_fiber_polygon(shape_name, sp, tx, ty, rot)
                q = np.array(q_pts[:-1])
                if any(su.point_in_polygon(pt[0], pt[1], p0.tolist()) for pt in q[::6]):
                    overlapped = True
                d = float(np.sqrt(((p0[:, None, :] - q[None, :, :]) ** 2).sum(axis=2)).min())
                if d < dmin:
                    dmin = d
    if overlapped:
        return 0.0
    return dmin


def load_all_datasets():
    econ = get_thesis_shape_economics()

    df96 = pd.read_csv(PATH_96)
    df96['QUADS'] = (np.maximum(0.0, df96['Max_Tn_Tension_MPa']) / N_INT) ** 2 + (df96['Max_Tau_s_MPa'] / S_INT) ** 2
    df96['Cost_USD_kg'] = df96['Shape'].map(lambda s: econ[s]['cost'])
    df96['CSCS'] = df96['Peak_Stress_MPa'] / df96['Cost_USD_kg']

    df_s1 = pd.read_csv(PATH_S1_GAP)
    df_bk = pd.read_csv(PATH_S1_BK)
    df_s1 = df_s1.merge(df_bk[['model_id', 'cz_bk_onset_MPa', 'mean_Gc_BK_Jm2', 'peak_max_qd', 'bk_severity_index']],
                        on='model_id', how='left')

    df_s2 = pd.read_csv(PATH_S2)
    df_s3 = pd.read_csv(PATH_S3_RES)
    df_s3['debond_regime'] = df_s3['debond_regime'].fillna('None').replace('', 'None')
    df_s3_corr = pd.read_csv(PATH_S3_CORR)
    df_s3_dim = pd.read_csv(PATH_S3_DIM)

    return df96, df_s1, df_s2, df_s3, df_s3_corr, df_s3_dim, econ


# ------------------------------------------------------------------------------
# FIGURE 1: HIERARCHY OF FAILURE-PROMOTING PARAMETERS
# ------------------------------------------------------------------------------
def make_fig1_failure_drivers(df96, df_s1, df_s3, df_s3_corr):
    fig = plt.figure(figsize=(18.5, 12.2), dpi=300, facecolor='white')
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.04], width_ratios=[1.02, 1.0],
                           hspace=0.35, wspace=0.25, top=0.885, bottom=0.065, left=0.145, right=0.965)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    for ax in (ax_a, ax_b, ax_c, ax_d):
        ax.set_facecolor('#FBFBFC')

    # --- PANEL (a): Quantitative Strength Lever Hierarchy ---
    tril_05 = df96[(df96['Series_Label'] == 'Tril-Hexagonal (Z)') & (df96['Phi_deg'] == 0.5)]['Peak_Stress_MPa'].values[0]
    tril_20 = df96[(df96['Series_Label'] == 'Tril-Hexagonal (Z)') & (df96['Phi_deg'] == 2.0)]['Peak_Stress_MPa'].values[0]
    tril_10 = df96[(df96['Series_Label'] == 'Tril-Hexagonal (Z)') & (df96['Phi_deg'] == 10.0)]['Peak_Stress_MPa'].values[0]
    circ_z_05 = df96[(df96['Series_Label'] == 'Circ-Hexagonal (Z)') & (df96['Phi_deg'] == 0.5)]['Peak_Stress_MPa'].values[0]

    s3_hex_50 = df_s3[(df_s3['packing'] == 'hex_y') & (df_s3['Vf'] == 0.50)]['cohesive_peak_MPa'].values[0]
    s3_hex_75 = df_s3[(df_s3['packing'] == 'hex_y') & (df_s3['Vf'] == 0.75)]['cohesive_peak_MPa'].values[0]

    s1_max = df_s1['peak_stress_MPa'].max()
    s1_min = df_s1['peak_stress_MPa'].min()
    s3_kd_max = df_s3['knockdown_MPa'].max()

    levers = [
        ('Waviness $\\phi_0$\n($0.5^\\circ \\to 10^\\circ$)',           tril_05 - tril_10,   '-83.8%', '#C0392B', '96-Model Suite'),
        ('Waviness $\\phi_0$\n($0.5^\\circ \\to 2.0^\\circ$)',          tril_05 - tril_20,   '-48.9%', '#E74C3C', '96-Model Suite'),
        ('Volume Fraction $V_f$\n($50\\% \\to 75\\%$ Cohesive)',        s3_hex_75 - s3_hex_50, '+38.4%', '#2980B9', 'Study 3'),
        ('Fiber Shape\n(Circ $\\to$ Tril @ $0.5^\\circ$)',              tril_05 - circ_z_05, '+21.9%', '#27AE60', '96-Model Suite'),
        ('Packing ($\\lambda, g_Y$)\n(Gap Z $\\to$ Diam @ $1^\\circ$)', s1_max - s1_min,     '+15.0%', '#8E44AD', 'Study 1'),
        ('Fiber Size $r_f$\n($5.0\\,\\mu\\mathrm{m}$ Cohesive KD)',     s3_kd_max,           '-4.5%',  '#D35400', 'Study 3'),
    ]

    y_pos = np.arange(len(levers))[::-1]
    vals = [x[1] for x in levers]
    cols = [x[3] for x in levers]
    bars = ax_a.barh(y_pos, vals, height=0.58, color=cols, edgecolor='#222222', linewidth=1.1, alpha=0.90)

    for b, item in zip(bars, levers):
        v, pct, src = item[1], item[2], item[4]
        ax_a.text(v + 24, b.get_y() + b.get_height() / 2.0,
                  f"{v:.0f} MPa ({pct}) [{src}]",
                  va='center', ha='left', fontsize=8.6, fontweight='bold', color='#1C2833')

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([x[0] for x in levers], fontsize=9.0, fontweight='bold')
    ax_a.set_xlim(0, 2480)
    ax_a.set_xlabel(r'Compressive Strength Sensitivity Swing $|\Delta X_c|$ [MPa]', fontweight='bold')
    ax_a.set_title('(a) Macroscopic Failure Lever Hierarchy Across All Thesis Studies', fontweight='bold', pad=8)
    ax_a.grid(True, axis='x', linestyle='--', alpha=0.45)

    # --- PANEL (b): Misalignment Imperfection Sensitivity Envelopes ---
    phis = sorted(df96['Phi_deg'].unique())
    shape_styles = {
        'Trilobal':   {'color': '#C0392B', 'marker': 's', 'label': 'Trilobal (Hex & Tria, Y/Z)'},
        'Triangular': {'color': '#27AE60', 'marker': '^', 'label': 'Triangular (Hex & Tria, Y/Z)'},
        'Circular':   {'color': '#1F618D', 'marker': 'o', 'label': 'Circular (Diam, Hex, Square)'},
    }

    ax_b.axvspan(0.35, 1.15, color='#D5F5E3', alpha=0.55, zorder=1)
    ax_b.annotate('Target Alignment\nWindow ($\\phi_0 \\leq 1^\\circ$)',
                  xy=(0.75, 580), xytext=(1.75, 420),
                  arrowprops=dict(arrowstyle='->', color='#196F3D', lw=1.4),
                  ha='left', va='center', fontsize=8.4, fontweight='bold', color='#196F3D',
                  bbox=dict(boxstyle='round,pad=0.28', facecolor='#EAFAF1', edgecolor='#27AE60', alpha=0.94))

    for shape, st in shape_styles.items():
        sub = df96[df96['Shape'] == shape]
        g = sub.groupby('Phi_deg')['Peak_Stress_MPa']
        means = g.mean().reindex(phis)
        mins = g.min().reindex(phis)
        maxs = g.max().reindex(phis)
        ax_b.fill_between(phis, mins, maxs, color=st['color'], alpha=0.16, zorder=2)
        ax_b.plot(phis, means, color=st['color'], marker=st['marker'], lw=2.2, ms=6.2,
                  markeredgecolor='black', markeredgewidth=0.6, label=st['label'], zorder=4)

    diam_10 = df96[(df96['Series_Label'] == 'Circ-Diamond (Y)') & (df96['Phi_deg'] == 1.0)]['Peak_Stress_MPa'].values[0]
    sq_10 = df96[(df96['Series_Label'] == 'Circ-Square (Y)') & (df96['Phi_deg'] == 1.0)]['Peak_Stress_MPa'].values[0]
    ax_b.scatter([1.0], [diam_10], marker='D', s=68, color='#00897B', edgecolor='black', zorder=6, label='Circ-Diamond (Best Circular)')
    ax_b.scatter([1.0], [sq_10], marker='x', s=68, color='#154360', linewidths=2.1, zorder=6, label='Circ-Square (Worst Circular)')

    ax_b.annotate('+20.8% Shape Gain at $\\phi_0 = 0.5^\\circ$\n($I_{\\mathrm{tril}} = 1.52\\,I_{\\mathrm{circ}}$)',
                  xy=(0.5, 1767), xytext=(1.90, 1690),
                  arrowprops=dict(arrowstyle='->', color='#922B21', lw=1.4),
                  fontsize=8.4, fontweight='bold', color='#922B21',
                  bbox=dict(boxstyle='round,pad=0.3', facecolor='#FDEDEC', edgecolor='#C0392B', alpha=0.94))

    ax_b.annotate('Matrix-shear dominated at $\\phi_0 \\geq 3^\\circ$\n(shape envelopes converge)',
                  xy=(5.0, 465), xytext=(5.1, 880),
                  arrowprops=dict(arrowstyle='->', color='#555555', lw=1.3),
                  fontsize=8.3, color='#333333',
                  bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='#AAAAAA', alpha=0.92))

    ax_b.set_xlim(0.25, 10.3)
    ax_b.set_ylim(150, 1910)
    ax_b.set_xlabel(r'Initial Fiber Misalignment Angle $\phi_0$ [deg]', fontweight='bold')
    ax_b.set_ylabel(r'Peak Compressive Strength $X_c$ [MPa]', fontweight='bold')
    ax_b.set_title('(b) Misalignment Sensitivity Envelope ($V_f = 0.68$, 96 Models)', fontweight='bold', pad=8)
    ax_b.grid(True, linestyle='--', alpha=0.45)
    ax_b.legend(loc='upper right', fontsize=8.0, framealpha=0.94)

    # --- PANEL (c): Study 3 Decoupled Partial Attribution ---
    outputs_order = [
        ('cohesive_peak_MPa', 'Cohesive Peak\nStrength $X_c$'),
        ('peak_max_csquadscrt', 'Debonding Proximity\nCSQUADSCRT'),
        ('knockdown_MPa', 'Cohesive Strength\nKnockdown $\\Delta\\sigma$'),
    ]
    preds = [
        ('Vf',     r'$V_f$ (Volume Fraction)', '#2980B9'),
        ('rf_um',  r'$r_f$ (Fiber Radius / Brittleness)', '#D35400'),
        ('g_y_um', r'$g_Y$ (In-Plane Gap)', '#27AE60'),
        ('is_hex', r'Hexagonal vs. Square Packing', '#8E44AD'),
    ]

    pooled = df_s3_corr[df_s3_corr['scope'] == 'pooled']
    x_grp = np.arange(len(outputs_order))
    w = 0.19
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]

    for (p_key, p_lbl, p_col), off in zip(preds, offsets):
        p_vals = []
        for o_key, _ in outputs_order:
            row = pooled[(pooled['output'] == o_key) & (pooled['predictor'] == p_key)]
            p_vals.append(float(row['partial_r'].values[0]))
        bs = ax_c.bar(x_grp + off, p_vals, width=w, color=p_col, edgecolor='#222222', lw=0.9, label=p_lbl, alpha=0.90)
        for b, val in zip(bs, p_vals):
            va = 'bottom' if val >= 0 else 'top'
            dy = 0.032 if val >= 0 else -0.038
            ax_c.text(b.get_x() + b.get_width() / 2.0, val + dy, f"{val:+.2f}",
                      ha='center', va=va, fontsize=7.8, fontweight='bold', color='#1C2833')

    ax_c.axhline(0.0, color='#222222', lw=1.1)
    ax_c.set_xticks(x_grp)
    ax_c.set_xticklabels([x[1] for x in outputs_order], fontsize=9.2, fontweight='bold')
    ax_c.set_ylim(-0.92, 1.18)
    ax_c.set_ylabel(r'Controlled Partial Correlation $r_{\mathrm{partial}}$ [-]', fontweight='bold')
    ax_c.set_title('(c) Decoupled Parameter Attribution (Study 3, $N = 20$ Cohesive Pairs)', fontweight='bold', pad=8)
    ax_c.grid(True, axis='y', linestyle='--', alpha=0.45)
    ax_c.legend(loc='upper right', ncol=2, fontsize=7.8, framealpha=0.94)

    ax_c.text(0.50, 0.03,
              'Key Takeaway: High $V_f$ raises $X_c$ (+0.85) but drives debonding (+0.66).\n'
              'Hex packing suppresses debonding (-0.47); large $r_f$ drives knockdown (+0.57).',
              transform=ax_c.transAxes, ha='center', va='bottom', fontsize=7.9, style='italic', color='#2C3E50',
              bbox=dict(boxstyle='round,pad=0.28', facecolor='#FEF9E7', edgecolor='#F39C12', alpha=0.95))

    # --- PANEL (d): Shear Yield Saturation vs. Mode-I Tensile Peeling Trigger ---
    tn_grid = np.linspace(0.0, N_INT, 200)
    tau_env = S_INT * np.sqrt(np.maximum(0.0, 1.0 - (tn_grid / N_INT) ** 2))
    ax_d.fill_between(tn_grid, 0.0, tau_env, color='#D5F5E3', alpha=0.40, zorder=1, label=r'Camarena Intact Zone ($d_{\mathrm{QUADS}} < 1$)')
    ax_d.plot(tn_grid, tau_env, color='#C0392B', lw=2.3, ls='-', zorder=4, label=r'Camarena Initiation ($N_{\mathrm{int}}=57,\ S_{\mathrm{int}}=85$ MPa)')

    ax_d.axhline(TAU_Y02, color='#555555', lw=1.3, ls='-.', zorder=2)
    ax_d.text(123, TAU_Y02 + 1.4, f'Matrix 0.2% Shear Yield ({TAU_Y02:.1f} MPa)', ha='right', va='bottom', fontsize=8.0, color='#444444')
    ax_d.axhline(TAU_YSAT, color='#7D3C98', lw=1.5, ls='--', zorder=2)
    ax_d.text(123, TAU_YSAT + 1.4, f'Matrix Shear Plateau ({TAU_YSAT:.1f} MPa)', ha='right', va='bottom', fontsize=8.0, fontweight='bold', color='#6C3483')

    for shape, st in shape_styles.items():
        sub = df96[df96['Shape'] == shape]
        ax_d.scatter(np.maximum(0.0, sub['Max_Tn_Tension_MPa']), sub['Max_Tau_s_MPa'],
                     color=st['color'], marker=st['marker'], s=48, edgecolor='black', lw=0.6, alpha=0.85, zorder=5,
                     label=f'96-Suite: {shape} (N={len(sub)})')

    ax_d.scatter(np.maximum(0.0, df_s1['max_tn_peak_MPa']), df_s1['max_ts_peak_MPa'],
                 color='#F39C12', marker='D', s=52, edgecolor='black', lw=0.7, alpha=0.92, zorder=6,
                 label='Study 1 Gap Sweep (N=18)')

    ax_d.annotate('Trilobal Z & Pinched Y / Square\nbreach Mode-I peeling ($t_n > 57$ MPa)\nwhile $\\tau_s$ remains capped $< 54$ MPa!',
                  xy=(96, 48.8), xytext=(62, 72),
                  arrowprops=dict(arrowstyle='->', color='#922B21', lw=1.4),
                  fontsize=8.2, fontweight='bold', color='#922B21',
                  bbox=dict(boxstyle='round,pad=0.3', facecolor='#FDEDEC', edgecolor='#C0392B', alpha=0.94))

    ax_d.set_xlim(-3, 126)
    ax_d.set_ylim(15, 92)
    ax_d.set_xlabel(r'Peak Interfacial Normal Tensile Peeling Traction $t_{n,\max}$ [MPa]', fontweight='bold')
    ax_d.set_ylabel(r'Peak Interfacial Shear Traction $\tau_{s,\max}$ [MPa]', fontweight='bold')
    ax_d.set_title('(d) Universal Failure Mechanics: Shear Yield Cap vs. Mode-I Peeling Breach', fontweight='bold', pad=8)
    ax_d.grid(True, linestyle='--', alpha=0.45)
    ax_d.legend(loc='lower right', fontsize=7.5, ncol=2, framealpha=0.95)

    fig.suptitle('Figure 1: Quantitative Hierarchy of Compressive & Interfacial Failure Drivers Across All Thesis Studies',
                 fontsize=14.2, fontweight='bold', y=0.962)
    fig.text(0.5, 0.924,
             'Unified synthesis of 96 production RVE models (Circular, Triangular, Trilobal), Study 1 (18 gap models), and Study 3 (40 FVF/radius models)',
             ha='center', fontsize=10.5, color='#444444')

    out_path = os.path.join(SCRIPT_DIR, 'Fig1_Failure_Drivers_Sensitivity_Hierarchy.png')
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f'[SAVED] {out_path}')


# ------------------------------------------------------------------------------
# FIGURE 2: MICROSTRUCTURAL SAFE OPERATING WINDOWS
# ------------------------------------------------------------------------------
def make_fig2_safe_operating_windows(df_s1, df_s2, df_s3):
    fig, axes = plt.subplots(1, 3, figsize=(21.0, 7.0), dpi=300, facecolor='white')
    fig.subplots_adjust(left=0.048, right=0.972, top=0.81, bottom=0.14, wspace=0.33)

    for ax in axes:
        ax.set_facecolor('#FBFBFC')

    # --- PANEL (a): Study 1 Packing Morphology Continuum (AR = W/H) ---
    ax1 = axes[0]
    df_cont = df_s1[df_s1['type'] != 'square'].sort_values('aspect_ratio')
    sq_row = df_s1[df_s1['type'] == 'square'].iloc[0]

    ax1.axvspan(0.75, 1.30, color='#D5F5E3', alpha=0.55, zorder=1)
    ax1.axvspan(1.88, 2.18, color='#FADBD8', alpha=0.50, zorder=1)

    l1, = ax1.plot(df_cont['aspect_ratio'], df_cont['peak_stress_MPa'], '-o', color='#1F618D',
                   lw=2.3, ms=5.8, markeredgecolor='black', markeredgewidth=0.6, zorder=4, label=r'Peak Strength $X_c$ [MPa]')
    ax1.scatter([sq_row['aspect_ratio']], [sq_row['peak_stress_MPa']], marker='s', s=92, color='#1F618D',
                edgecolor='#C0392B', linewidths=1.9, zorder=6)

    ax1.annotate('Square ($g_Y=0.54\\,\\mu\\mathrm{m}$)\n$X_c=1170$ MPa, $t_n=67$ MPa',
                 xy=(1.0, 1170.3), xytext=(1.10, 1110),
                 arrowprops=dict(arrowstyle='->', color='#C0392B', lw=1.3),
                 fontsize=7.8, fontweight='bold', color='#922B21',
                 bbox=dict(boxstyle='round,pad=0.22', facecolor='#FDEDEC', edgecolor='#C0392B', alpha=0.94))

    ax1.annotate('Diamond Peak:\n$X_c=1340$ MPa\n$t_n=4.3$ MPa\n$G_c^{\\mathrm{BK}}=79.2\\,\\mathrm{J/m^2}$',
                 xy=(1.0, 1339.7), xytext=(0.45, 1358),
                 arrowprops=dict(arrowstyle='->', color='#196F3D', lw=1.4),
                 fontsize=7.8, fontweight='bold', color='#196F3D',
                 bbox=dict(boxstyle='round,pad=0.25', facecolor='#EAFAF1', edgecolor='#27AE60', alpha=0.95))

    ax1_r = ax1.twinx()
    l2, = ax1_r.plot(df_cont['aspect_ratio'], df_cont['max_tn_peak_MPa'], '--^', color='#C0392B',
                     lw=2.0, ms=5.5, markeredgecolor='black', markeredgewidth=0.5, zorder=5, label=r'Peak Peeling $t_n$ [MPa]')
    ax1_r.scatter([sq_row['aspect_ratio']], [sq_row['max_tn_peak_MPa']], marker='s', s=72, color='#C0392B',
                  edgecolor='black', zorder=6)
    l3 = ax1_r.axhline(N_INT, color='#C0392B', ls=':', lw=1.6, zorder=3, label=r'Camarena $N_{\mathrm{int}}=57$ MPa')

    ax1.axvline(1.0 / math.sqrt(3.0), color='#7F8C8D', ls=':', lw=1.0, alpha=0.7)
    ax1.text(1.0 / math.sqrt(3.0) + 0.025, 1212, 'Hex Z\n(Safe)', fontsize=7.7, color='#555555', fontweight='bold')
    ax1.axvline(math.sqrt(3.0), color='#7F8C8D', ls=':', lw=1.0, alpha=0.7)
    ax1.text(math.sqrt(3.0) - 0.03, 1285, 'Hex Y\n(Safe)', fontsize=7.7, color='#555555', fontweight='bold', ha='right')

    ax1.set_xlim(0.42, 2.18)
    ax1.set_ylim(1080, 1455)
    ax1_r.set_ylim(0, 118)
    ax1.set_xlabel(r'Unit-Cell Aspect Ratio $\lambda = W / H$ (Config Z $\leftarrow$ Iso $\rightarrow$ Config Y)', fontweight='bold')
    ax1.set_ylabel(r'Peak Compressive Strength $X_c$ [MPa]', fontweight='bold', color='#1F618D')
    ax1_r.set_ylabel(r'Peak Normal Peeling Traction $t_n$ [MPa]', fontweight='bold', color='#C0392B')
    ax1.set_title('(a) Packing Morphology Window (Study 1, $V_f = 0.68, \\phi_0 = 1^\\circ$)', fontweight='bold', pad=8)
    ax1.grid(True, linestyle='--', alpha=0.45)

    handles_1 = [
        Patch(facecolor='#D5F5E3', edgecolor='#27AE60', alpha=0.65, label=r'Optimal Staggered ($\lambda\in[0.8,1.25]$)'),
        Patch(facecolor='#FADBD8', edgecolor='#C0392B', alpha=0.60, label=r'Peeling Hazard ($g_Y\leq 0.72\,\mu\mathrm{m}$)'),
        l1, l2, l3
    ]
    ax1.legend(handles=handles_1, loc='upper right', bbox_to_anchor=(0.985, 0.99), fontsize=7.2, framealpha=0.95)

    # --- PANEL (b): Study 3 Vf & Fiber Radius Window ---
    ax2 = axes[1]
    ax2.axvspan(64.5, 69.5, color='#D5F5E3', alpha=0.55, zorder=1)
    ax2.axvspan(69.5, 76.5, color='#FADBD8', alpha=0.45, zorder=1)
    ax2.axvline(69.5, color='#C0392B', ls='--', lw=1.7, zorder=2)

    sq_a = df_s3[(df_s3['packing'] == 'square') & (df_s3['blocks'].str.contains('A'))].sort_values('Vf')
    hx_a = df_s3[(df_s3['packing'] == 'hex_y') & (df_s3['blocks'].str.contains('A'))].sort_values('Vf')

    ax2.plot(hx_a['Vf'] * 100.0, hx_a['cohesive_peak_MPa'], '-o', color='#1E8449', lw=2.3, ms=6.8,
             markeredgecolor='black', markeredgewidth=0.7, zorder=4, label=r'Hexagonal Y Cohesive ($r_f=3.6\,\mu\mathrm{m}$)')
    ax2.plot(sq_a['Vf'] * 100.0, sq_a['cohesive_peak_MPa'], '-s', color='#1F618D', lw=2.3, ms=6.5,
             markeredgecolor='black', markeredgewidth=0.7, zorder=4, label=r'Square Cohesive ($r_f=3.6\,\mu\mathrm{m}$)')

    r25 = df_s3[df_s3['rf_um'] == 2.5]
    r50 = df_s3[df_s3['rf_um'] == 5.0]
    ax2.scatter(r25['Vf'] * 100.0, r25['cohesive_peak_MPa'], marker='v', s=75, color='#3498DB',
                edgecolor='black', lw=0.8, zorder=6, label=r'Small Fiber ($r_f=2.5\,\mu\mathrm{m}$, ductile)')
    ax2.scatter(r50['Vf'] * 100.0, r50['cohesive_peak_MPa'], marker='^', s=85, color='#E67E22',
                edgecolor='black', lw=0.9, zorder=6, label=r'Large Fiber ($r_f=5.0\,\mu\mathrm{m}$, brittle KD)')

    dmg_pts = df_s3[df_s3['debond_regime'].isin(['Pre-Peak', 'At-Peak'])]
    ax2.scatter(dmg_pts['Vf'] * 100.0, dmg_pts['cohesive_peak_MPa'], s=210, facecolors='none',
                edgecolors='#C0392B', linewidths=2.1, zorder=7, label='Pre-/At-Peak Debonding (CSDMG > 0)')

    ax2.text(67.0, 938, 'Optimal $V_f$\nWindow\n(65–69%)', ha='center', va='bottom',
             fontsize=8.2, fontweight='bold', color='#196F3D',
             bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor='#27AE60', alpha=0.94))
    ax2.text(73.1, 938, 'Pre-Peak\nDebonding\nCliff ($\\geq 70\\%$)', ha='center', va='bottom',
             fontsize=8.2, fontweight='bold', color='#922B21',
             bbox=dict(boxstyle='round,pad=0.25', facecolor='#FDEDEC', edgecolor='#C0392B', alpha=0.94))

    r50_sq_b = df_s3[df_s3['name'] == '08_Sq_B_Vf068_R5_00'].iloc[0]
    ax2.annotate('$r_f=5.0\\,\\mu\\mathrm{m}$ Knockdown:\n$-48.8$ MPa ($-4.1\\%$)\n($r_f/\\ell_{\\mathrm{cz},I}=0.65$)',
                 xy=(68.0, r50_sq_b['cohesive_peak_MPa']), xytext=(52.8, 1205),
                 arrowprops=dict(arrowstyle='->', color='#BA4A00', lw=1.3),
                 fontsize=7.9, fontweight='bold', color='#BA4A00',
                 bbox=dict(boxstyle='round,pad=0.25', facecolor='#FEF5E7', edgecolor='#E67E22', alpha=0.95))

    ax2.set_xlim(48.5, 76.5)
    ax2.set_ylim(920, 1445)
    ax2.set_xlabel(r'Fiber Volume Fraction $V_f$ [%]', fontweight='bold')
    ax2.set_ylabel(r'Cohesive Peak Compressive Strength $X_{c,\mathrm{coh}}$ [MPa]', fontweight='bold')
    ax2.set_title('(b) $V_f$ & Fiber Radius Window (Study 3 Cohesive, $K=10^8$)', fontweight='bold', pad=8)
    ax2.grid(True, linestyle='--', alpha=0.45)
    ax2.legend(loc='upper left', fontsize=7.4, framealpha=0.95)

    # --- PANEL (c): Exact Geometric Clearance d_min(Vf) Across ALL Thesis Shapes ---
    ax3 = axes[2]
    vf_arr = np.linspace(0.50, 0.78, 57)

    g_circ_hex = 2.0 * R_EQ * (np.sqrt(math.pi / (2.0 * math.sqrt(3.0) * vf_arr)) - 1.0)
    g_circ_sq = 2.0 * R_EQ * (np.sqrt(math.pi / (4.0 * vf_arr)) - 1.0)

    vf_nc = np.linspace(0.50, 0.78, 29)
    g_tria = np.array([compute_exact_noncircular_dmin('Triangular', 'Hexagonal', float(v)) for v in vf_nc])
    g_tril = np.array([compute_exact_noncircular_dmin('Trilobal', 'Hexagonal', float(v)) for v in vf_nc])

    zero_idx = np.where(g_tril <= 1e-4)[0]
    if len(zero_idx) > 0:
        first_z = zero_idx[0]
        vf_tril_plot = vf_nc[:first_z + 1]
        g_tril_plot = g_tril[:first_z + 1]
    else:
        vf_tril_plot = vf_nc
        g_tril_plot = g_tril

    ax3.axhspan(0.0, G_CRIT_UM, color='#FADBD8', alpha=0.45, zorder=1)
    ax3.axhspan(G_CRIT_UM, 2.85, color='#D5F5E3', alpha=0.35, zorder=1)
    ax3.axhline(G_CRIT_UM, color='#C0392B', ls='--', lw=1.8, zorder=3,
                label=r'Study 1/2 Peeling Limit ($g_{\mathrm{crit}} = 0.72\,\mu\mathrm{m}$)')
    ax3.axvline(68.0, color='#34495E', ls=':', lw=1.4, zorder=2, label=r'Thesis Baseline ($V_f = 68\%$)')
    ax3.axvline(70.0, color='#8E44AD', ls='-.', lw=1.4, zorder=2, label=r'Study 3 Cohesive Ceiling ($V_f \approx 70\%$)')

    ax3.plot(vf_arr * 100.0, g_circ_hex, '-', color='#1F618D', lw=2.3, zorder=4, label='Circular Hexagonal')
    ax3.plot(vf_nc * 100.0, g_tria, '-^', color='#27AE60', lw=2.2, ms=4.8, markevery=3, zorder=5, label='Triangular (Hex / Tria)')
    ax3.plot(vf_arr * 100.0, g_circ_sq, '--', color='#5DADE2', lw=2.1, zorder=4, label='Circular Square')
    ax3.plot(vf_tril_plot * 100.0, g_tril_plot, '-s', color='#C0392B', lw=2.4, ms=5.0, markevery=2, zorder=6, label='Trilobal (Hex / Tria)')

    ax3.scatter([68.0, 68.0, 68.0, 68.0], [1.115, 1.051, 0.538, 0.171],
                color=['#1F618D', '#27AE60', '#5DADE2', '#C0392B'], s=72, edgecolor='black', lw=1.0, zorder=8)

    ax3.annotate('Trilobal crosses $0.72\\,\\mu\\mathrm{m}$ at\n$V_f \\approx 58.2\\%$ & jams at $71.5\\%$!',
                 xy=(58.2, 0.72), xytext=(50.5, 0.14),
                 arrowprops=dict(arrowstyle='->', color='#922B21', lw=1.4),
                 fontsize=7.9, fontweight='bold', color='#922B21',
                 bbox=dict(boxstyle='round,pad=0.25', facecolor='#FDEDEC', edgecolor='#C0392B', alpha=0.95))

    ax3.annotate('Triangular & Circ-Hex\nstay $> 1.05\\,\\mu\\mathrm{m}$ at $68\\%$',
                 xy=(68.0, 1.051), xytext=(50.6, 2.24),
                 arrowprops=dict(arrowstyle='->', color='#196F3D', lw=1.35, connectionstyle='arc3,rad=-0.12'),
                 fontsize=7.9, fontweight='bold', color='#196F3D',
                 bbox=dict(boxstyle='round,pad=0.25', facecolor='#EAFAF1', edgecolor='#27AE60', alpha=0.95))

    ax3.text(50.5, 2.66, r'Peeling-Safe Zone ($d_{\min} > 0.72\,\mu\mathrm{m}$)',
             fontsize=8.1, fontweight='bold', color='#196F3D')

    ax3.set_xlim(49.5, 78.0)
    ax3.set_ylim(0.0, 2.82)
    ax3.set_xlabel(r'Fiber Volume Fraction $V_f$ [%]', fontweight='bold')
    ax3.set_ylabel(r'Minimum Inter-Fiber Matrix Clearance $d_{\min}$ [$\mu\mathrm{m}$]', fontweight='bold')
    ax3.set_title('(c) Geometric Clearance Window Across All Thesis Fiber Shapes', fontweight='bold', pad=8)
    ax3.grid(True, linestyle='--', alpha=0.45)
    ax3.legend(loc='upper right', fontsize=7.3, framealpha=0.95)

    fig.suptitle('Figure 2: Microstructural Safe Operating Windows — Packing, Volume Fraction, Fiber Size & Shape Clearance',
                 fontsize=14.0, fontweight='bold', y=0.955)
    fig.text(0.5, 0.895,
             'Establishing exact geometric boundaries to suppress Mode-I interfacial peeling ($g_Y > 0.72\\,\\mu\\mathrm{m}$), pre-peak debonding ($V_f \\lesssim 69\\%$), and cohesive brittleness ($r_f \\leq 3.6\\,\\mu\\mathrm{m}$)',
             ha='center', fontsize=10.2, color='#444444')

    out_path = os.path.join(SCRIPT_DIR, 'Fig2_Microstructural_Safe_Operating_Windows.png')
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f'[SAVED] {out_path}')


# ------------------------------------------------------------------------------
# FIGURE 3: MULTI-OBJECTIVE PARETO FRONTIER ACROSS ALL 12 THESIS ARCHITECTURES
# ------------------------------------------------------------------------------
def make_fig3_pareto_selection(df96):
    fig, axes = plt.subplots(1, 3, figsize=(21.0, 7.0), dpi=300, facecolor='white')
    fig.subplots_adjust(left=0.048, right=0.978, top=0.81, bottom=0.14, wspace=0.26)

    for ax in axes:
        ax.set_facecolor('#FBFBFC')

    shape_colors = {'Circular': '#1F618D', 'Triangular': '#27AE60', 'Trilobal': '#C0392B'}
    packing_markers = {'Square': 's', 'Diamond': 'D', 'Hexagonal': 'o', 'Triangular': '^'}

    # --- PANEL (a): Peak Strength X_c vs Interfacial Debonding Index QUADS ---
    ax1 = axes[0]
    ax1.axvspan(0.0, 1.0, color='#D5F5E3', alpha=0.48, zorder=1)
    ax1.axvspan(1.0, 5.2, color='#FADBD8', alpha=0.42, zorder=1)
    ax1.axvline(1.0, color='#C0392B', ls='--', lw=1.9, zorder=3)
    ax1.text(0.50, 1835, 'Intact Interface\n($d_{\\mathrm{QUADS}} < 1$)', ha='center', va='top',
             fontsize=8.1, fontweight='bold', color='#196F3D')
    ax1.text(2.45, 1835, 'Pre-Peak Peeling Hazard ($d_{\\mathrm{QUADS}} \\geq 1$)', ha='center', va='top',
             fontsize=8.1, fontweight='bold', color='#922B21')

    sub05 = df96[df96['Phi_deg'] == 0.5]
    sub10 = df96[df96['Phi_deg'] == 1.0]

    for _, r in sub05.iterrows():
        ax1.scatter(r['QUADS'], r['Peak_Stress_MPa'],
                    color=shape_colors[r['Shape']], marker=packing_markers[r['Packing']],
                    s=95, edgecolor='black', lw=1.0, zorder=6)
    for _, r in sub10.iterrows():
        ax1.scatter(r['QUADS'], r['Peak_Stress_MPa'],
                    facecolor='white', edgecolor=shape_colors[r['Shape']],
                    marker=packing_markers[r['Packing']], s=76, lw=1.8, zorder=5)

    pair_bases = [
        ('Circ-Hexagonal (Y)', 'Circ-Hexagonal (Z)', '#1F618D'),
        ('Tria-Hexagonal (Y)', 'Tria-Hexagonal (Z)', '#27AE60'),
        ('Tril-Hexagonal (Y)', 'Tril-Hexagonal (Z)', '#C0392B'),
    ]
    for y_lbl, z_lbl, col in pair_bases:
        ry = sub05[sub05['Series_Label'] == y_lbl].iloc[0]
        rz = sub05[sub05['Series_Label'] == z_lbl].iloc[0]
        ax1.annotate('', xy=(rz['QUADS'], rz['Peak_Stress_MPa']), xytext=(ry['QUADS'], ry['Peak_Stress_MPa']),
                     arrowprops=dict(arrowstyle='->', color=col, lw=1.4, ls=':', alpha=0.85), zorder=4)

    ann_05 = [
        ('Circ-Diamond (Y)',   (0.10, 1388), 'Circ-Diam ($0.5^\\circ$)'),
        ('Circ-Square (Y)',    (2.30, 1515), 'Circ-Square ($0.5^\\circ$)'),
        ('Circ-Hexagonal (Z)', (3.25, 1378), 'Circ-Hex Z ($0.5^\\circ$)'),
        ('Tria-Hexagonal (Z)', (1.12, 1595), 'Triangular Hex/Tria\n(ALL Safe @ $0.5^\\circ$!)'),
        ('Tril-Hexagonal (Y)', (1.58, 1658), 'Tril Y ($0.5^\\circ$)'),
        ('Tril-Hexagonal (Z)', (2.25, 1765), 'Tril Hex Z: 1767 MPa\n(Pinched: $d_{\\min}=0.17\\,\\mu\\mathrm{m}$)'),
    ]
    for lbl, xy_txt, txt in ann_05:
        r = sub05[sub05['Series_Label'] == lbl].iloc[0]
        ax1.annotate(txt, xy=(r['QUADS'], r['Peak_Stress_MPa']), xytext=xy_txt,
                     arrowprops=dict(arrowstyle='->', color='#333333', lw=0.95),
                     fontsize=7.6, fontweight='bold', color='#1C2833',
                     bbox=dict(boxstyle='round,pad=0.22', facecolor='white', edgecolor='#CCCCCC', alpha=0.92))

    r_d10 = sub10[sub10['Series_Label'] == 'Circ-Diamond (Y)'].iloc[0]
    ax1.text(r_d10['QUADS'] + 0.09, r_d10['Peak_Stress_MPa'] + 10, 'Diam ($1^\\circ$)', fontsize=7.5, color='#1F618D', fontweight='bold')
    r_ty10 = sub10[sub10['Series_Label'] == 'Tril-Hexagonal (Y)'].iloc[0]
    ax1.annotate('Tril Y ($1^\\circ$, Safe)', xy=(r_ty10['QUADS'], r_ty10['Peak_Stress_MPa']),
                 xytext=(0.08, 1280), arrowprops=dict(arrowstyle='->', color='#C0392B', lw=0.9),
                 fontsize=7.4, color='#C0392B', fontweight='bold')
    r_sq10 = sub10[sub10['Series_Label'] == 'Circ-Square (Y)'].iloc[0]
    ax1.text(r_sq10['QUADS'] + 0.08, r_sq10['Peak_Stress_MPa'] + 6, 'Square ($1^\\circ$)', fontsize=7.5, color='#1F618D', fontweight='bold')

    ax1.set_xlim(0.0, 5.05)
    ax1.set_ylim(1125, 1855)
    ax1.set_xlabel(r'Interfacial Debonding Index $d_{\mathrm{QUADS}}$ (Camarena 2021) [-]', fontweight='bold')
    ax1.set_ylabel(r'Peak Compressive Strength $X_c$ [MPa]', fontweight='bold')
    ax1.set_title('(a) Strength vs. Debonding Risk ($\\phi_0 = 0.5^\\circ$ Filled, $1.0^\\circ$ Open)', fontweight='bold', pad=8)
    ax1.grid(True, linestyle='--', alpha=0.45)

    leg_a = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#1F618D', markeredgecolor='black', ms=7, label='Circular'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#27AE60', markeredgecolor='black', ms=7, label='Triangular'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#C0392B', markeredgecolor='black', ms=7, label='Trilobal'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#555555', markeredgecolor='black', ms=7, label=r'$\phi_0=0.5^\circ$ (Filled)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='white', markeredgecolor='#555555', markeredgewidth=1.6, ms=7, label=r'$\phi_0=1.0^\circ$ (Open)'),
    ]
    ax1.legend(handles=leg_a, loc='lower right', fontsize=7.4, ncol=2, framealpha=0.95)

    # --- PANEL (b): Cost-Specific Strength (CSCS) vs Worst-Case Orientation Debonding Risk ---
    ax2 = axes[1]
    ax2.axvspan(0.0, 1.0, color='#D5F5E3', alpha=0.48, zorder=1)
    ax2.axvspan(1.0, 5.2, color='#FADBD8', alpha=0.42, zorder=1)
    ax2.axvline(1.0, color='#C0392B', ls='--', lw=1.9, zorder=3)

    families = [
        ('Circ-Square',  'Circular',   'Square',     ['Circ-Square (Y)']),
        ('Circ-Diamond', 'Circular',   'Diamond',    ['Circ-Diamond (Y)']),
        ('Circ-Hex',     'Circular',   'Hexagonal',  ['Circ-Hexagonal (Y)', 'Circ-Hexagonal (Z)']),
        ('Tria-Tria',    'Triangular', 'Triangular', ['Tria-Triangular (Y)', 'Tria-Triangular (Z)']),
        ('Tria-Hex',     'Triangular', 'Hexagonal',  ['Tria-Hexagonal (Y)', 'Tria-Hexagonal (Z)']),
        ('Tril-Tria',    'Trilobal',   'Triangular', ['Tril-Triangular (Y)', 'Tril-Triangular (Z)']),
        ('Tril-Hex',     'Trilobal',   'Hexagonal',  ['Tril-Hexagonal (Y)', 'Tril-Hexagonal (Z)']),
    ]

    for phi_val, is_filled in [(0.5, True), (1.0, False)]:
        sub_p = df96[df96['Phi_deg'] == phi_val]
        for fname, sh, pk, slist in families:
            rows = sub_p[sub_p['Series_Label'].isin(slist)]
            worst_q = float(rows['QUADS'].max())
            mean_cscs = float(rows['CSCS'].mean())
            min_cscs = float(rows['CSCS'].min())
            max_cscs = float(rows['CSCS'].max())
            col = shape_colors[sh]
            mk = packing_markers[pk]
            if max_cscs - min_cscs > 0.2:
                ax2.plot([worst_q, worst_q], [min_cscs, max_cscs], color=col, lw=2.0, alpha=0.65, zorder=4)
            if is_filled:
                ax2.scatter(worst_q, mean_cscs, color=col, marker=mk, s=110, edgecolor='black', lw=1.1, zorder=6)
            else:
                ax2.scatter(worst_q, mean_cscs, facecolor='white', edgecolor=col, marker=mk, s=86, lw=1.9, zorder=5)

    pareto_x = [0.258, 0.828, 4.384]
    pareto_y = [81.25, 100.0, 141.97]
    ax2.plot(pareto_x, pareto_y, '--', color='#2C3E50', lw=1.8, alpha=0.88, zorder=3,
             label=r'$\phi_0=0.5^\circ$ Pareto Frontier')

    ax2.annotate('Best All-Orientation-Safe\nNon-Circular @ $V_f=68\\%$:\nTriangular Hex ($+25\\%$ CSCS)',
                 xy=(0.83, 100.0), xytext=(1.75, 95.0),
                 arrowprops=dict(arrowstyle='->', color='#196F3D', lw=1.4),
                 fontsize=7.9, fontweight='bold', color='#196F3D',
                 bbox=dict(boxstyle='round,pad=0.25', facecolor='#EAFAF1', edgecolor='#27AE60', alpha=0.95))

    ax2.annotate('Highest CSCS ($+78\\%$):\nTrilobal Hex/Tria\n(Needs $V_f \\approx 58\\text{–}62\\%$ or\nhigher $N_{\\mathrm{int}}$ to shift left)',
                 xy=(4.38, 142.0), xytext=(2.25, 118.5),
                 arrowprops=dict(arrowstyle='->', color='#922B21', lw=1.4),
                 fontsize=7.9, fontweight='bold', color='#922B21',
                 bbox=dict(boxstyle='round,pad=0.25', facecolor='#FDEDEC', edgecolor='#C0392B', alpha=0.95))

    ax2.annotate('Circ-Diamond\n(Safest Circular)',
                 xy=(0.26, 81.3), xytext=(0.10, 56.5),
                 arrowprops=dict(arrowstyle='->', color='#1F618D', lw=1.2),
                 fontsize=7.8, fontweight='bold', color='#1F618D',
                 bbox=dict(boxstyle='round,pad=0.22', facecolor='white', edgecolor='#1F618D', alpha=0.94))

    ax2.annotate('Dominated:\nCirc-Square &\nCirc-Hex ($0.5^\\circ$)',
                 xy=(3.22, 80.8), xytext=(2.55, 58.0),
                 arrowprops=dict(arrowstyle='->', color='#555555', lw=1.2),
                 fontsize=7.8, fontweight='bold', color='#444444',
                 bbox=dict(boxstyle='round,pad=0.22', facecolor='#F2F3F4', edgecolor='#7F8C8D', alpha=0.94))

    # Clean gold ideal vector clearly ABOVE the red annotation box
    ax2.annotate('', xy=(0.72, 149.0), xytext=(4.25, 149.0),
                 arrowprops=dict(arrowstyle='->', color='#D4AC0D', lw=2.5, ls='-'), zorder=7)
    ax2.text(2.48, 152.5, 'Ideal Design Vector (Mitigate Lobe Pinching)', ha='center', fontsize=8.1,
             fontweight='bold', color='#9A7D0A')

    ax2.set_xlim(0.0, 5.05)
    ax2.set_ylim(51, 162)
    ax2.set_xlabel(r'Worst-Case Orientation Debonding Index $\max_{Y,Z}(d_{\mathrm{QUADS}})$ [-]', fontweight='bold')
    ax2.set_ylabel(r'Cost-Specific Compressive Strength $X_c / C_s$ [MPa / (USD/kg)]', fontweight='bold')
    ax2.set_title('(b) Cost-Specific Performance vs. Random-Orientation Risk', fontweight='bold', pad=8)
    ax2.grid(True, linestyle='--', alpha=0.45)
    ax2.legend(loc='lower right', fontsize=7.8, framealpha=0.95)

    # --- PANEL (c): Transverse Orientation Anisotropy (Peeling Spread Y vs Z) ---
    ax3 = axes[2]
    aniso_fams = [
        ('Circ\nDiamond*',   'Circ-Diamond (Y)',    'Circ-Diamond (Y)',    True),
        ('Circ\nSquare*',    'Circ-Square (Y)',     'Circ-Square (Y)',     True),
        ('Circ\nHexagonal',  'Circ-Hexagonal (Y)',  'Circ-Hexagonal (Z)',  False),
        ('Tria\nHexagonal',  'Tria-Hexagonal (Y)',  'Tria-Hexagonal (Z)',  False),
        ('Tria\nTriangular', 'Tria-Triangular (Y)', 'Tria-Triangular (Z)', False),
        ('Tril\nHexagonal',  'Tril-Hexagonal (Y)',  'Tril-Hexagonal (Z)',  False),
        ('Tril\nTriangular', 'Tril-Triangular (Y)', 'Tril-Triangular (Z)', False),
    ]

    x_a = np.arange(len(aniso_fams))
    w_a = 0.34
    z10_x, z10_vals = [], []

    ax3.axhspan(0, N_INT, color='#D5F5E3', alpha=0.35, zorder=1)
    ax3.axhspan(N_INT, 140, color='#FADBD8', alpha=0.35, zorder=1)
    ax3.axhline(N_INT, color='#C0392B', ls='--', lw=1.8, zorder=3, label=r'Camarena Peeling Limit ($N_{\mathrm{int}}=57$ MPa)')

    first_iso, first_yz = True, True
    for i, (_, y_s, z_s, is_iso) in enumerate(aniso_fams):
        y05 = float(sub05[sub05['Series_Label'] == y_s]['Max_Tn_Tension_MPa'].values[0])
        z05 = float(sub05[sub05['Series_Label'] == z_s]['Max_Tn_Tension_MPa'].values[0])
        z10 = float(sub10[sub10['Series_Label'] == z_s]['Max_Tn_Tension_MPa'].values[0])

        if is_iso:
            ax3.bar(x_a[i], z05, width=0.44, color='#5DADE2', edgecolor='#1B4F72', lw=1.1, hatch='//', zorder=4,
                    label=r'Single-Orientation Cell* ($\phi_0=0.5^\circ$)' if first_iso else None)
            first_iso = False
            ax3.text(x_a[i], z05 + 2.3, f'{z05:.1f}' if z05 < 10 else f'{z05:.0f}',
                     ha='center', va='bottom', fontsize=8.0, fontweight='bold', color='#1B4F72')
            z10_x.append(x_a[i])
            z10_vals.append(z10)
        else:
            ax3.bar(x_a[i] - w_a / 2.0, y05, width=w_a, color='#85C1E9', edgecolor='#1B4F72', lw=1.0, zorder=4,
                    label=r'Favorable Orient. Y ($\phi_0=0.5^\circ$)' if first_yz else None)
            ax3.bar(x_a[i] + w_a / 2.0, z05, width=w_a, color='#E74C3C', edgecolor='#78281F', lw=1.0, zorder=4,
                    label=r'Severe Orient. Z ($\phi_0=0.5^\circ$)' if first_yz else None)
            first_yz = False
            ax3.text(x_a[i] - w_a / 2.0, y05 + 2.2, f'{y05:.0f}', ha='center', va='bottom', fontsize=7.6, color='#1B4F72')
            ax3.text(x_a[i] + w_a / 2.0, z05 + 2.2, f'{z05:.0f}', ha='center', va='bottom', fontsize=7.9, fontweight='bold', color='#78281F')
            z10_x.append(x_a[i] + w_a / 2.0)
            z10_vals.append(z10)

    ax3.plot(z10_x, z10_vals, 'o--', color='#2C3E50', lw=1.6, ms=6.2, markerfacecolor='gold',
             markeredgecolor='black', zorder=6, label=r'Severe Orient. ($\phi_0=1.0^\circ$)')

    ax3.set_xticks(x_a)
    ax3.set_xticklabels([x[0] for x in aniso_fams], fontsize=8.4, fontweight='bold')
    ax3.set_ylim(0, 140)
    ax3.set_ylabel(r'Peak Tensile Peeling Traction $t_{n,\max}$ [MPa]', fontweight='bold')
    ax3.set_title('(c) Orientation Robustness: Worst-Case Peeling Exposure ($Y$ vs. $Z$)', fontweight='bold', pad=8)
    ax3.grid(True, axis='y', linestyle='--', alpha=0.45)
    ax3.legend(loc='upper left', fontsize=7.4, framealpha=0.95)

    fig.suptitle('Figure 3: Multi-Objective Pareto Trade-Off Across All 12 Thesis Microstructural Architectures ($V_f = 0.68$)',
                 fontsize=14.0, fontweight='bold', y=0.955)
    fig.text(0.5, 0.895,
             'Balancing macroscopic strength ($X_c$), Camarena debonding safety ($d_{\\mathrm{QUADS}} < 1$), transverse orientation robustness, and Ennis (2022) cost efficiency',
             ha='center', fontsize=10.2, color='#444444')

    out_path = os.path.join(SCRIPT_DIR, 'Fig3_MultiObjective_Pareto_Architecture_Selection.png')
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f'[SAVED] {out_path}')


# ------------------------------------------------------------------------------
# FIGURE 4: IDEAL UD COMPOSITE DESIGN BLUEPRINT & MULTI-CRITERIA SCORECARD
# ------------------------------------------------------------------------------
def make_fig4_ideal_blueprint(df96, econ):
    fam_defs = [
        ('Circ-Square',   'Circular',   ['Circ-Square (Y)'],                         0.538),
        ('Circ-Hex',      'Circular',   ['Circ-Hexagonal (Y)', 'Circ-Hexagonal (Z)'], 1.115),
        ('Circ-Diamond*', 'Circular',   ['Circ-Diamond (Y)'],                        0.538),
        ('Tria-Tria',     'Triangular', ['Tria-Triangular (Y)', 'Tria-Triangular (Z)'], 1.051),
        ('Tria-Hex',      'Triangular', ['Tria-Hexagonal (Y)', 'Tria-Hexagonal (Z)'],  1.051),
        ('Tril-Tria',     'Trilobal',   ['Tril-Triangular (Y)', 'Tril-Triangular (Z)'], 0.171),
        ('Tril-Hex',      'Trilobal',   ['Tril-Hexagonal (Y)', 'Tril-Hexagonal (Z)'],  0.170),
    ]

    records = []
    for fname, shape, slist, dmin in fam_defs:
        sub = df96[df96['Series_Label'].isin(slist)]
        p05 = float(sub[sub['Phi_deg'] == 0.5]['Peak_Stress_MPa'].max())
        p05_mean = float(sub[sub['Phi_deg'] == 0.5]['Peak_Stress_MPa'].mean())
        p10_mean = float(sub[sub['Phi_deg'] == 1.0]['Peak_Stress_MPa'].mean())
        p30_mean = float(sub[sub['Phi_deg'] == 3.0]['Peak_Stress_MPa'].mean())
        tn_worst_05 = float(sub[sub['Phi_deg'] == 0.5]['Max_Tn_Tension_MPa'].max())
        tn_worst_10 = float(sub[sub['Phi_deg'] == 1.0]['Max_Tn_Tension_MPa'].max())
        q_worst_05 = float(sub[sub['Phi_deg'] == 0.5]['QUADS'].max())
        q_worst_10 = float(sub[sub['Phi_deg'] == 1.0]['QUADS'].max())
        tau_max = float(sub['Max_Tau_s_MPa'].max())
        cost = econ[shape]['cost']
        cscs_05 = p05_mean / cost
        cscs_10 = p10_mean / cost
        g_eff = 3.743 if fname.startswith('Circ-Diamond') else dmin
        records.append({
            'Family': fname.replace('*', ''), 'Display_Name': fname, 'Shape': shape,
            'd_min_um': dmin, 'g_eff_um': g_eff,
            'Xc_P05_max': p05, 'Xc_P05_mean': p05_mean, 'Xc_P10_mean': p10_mean, 'Xc_P30_mean': p30_mean,
            'Tn_worst_P05': tn_worst_05, 'Tn_worst_P10': tn_worst_10,
            'QUADS_worst_P05': q_worst_05, 'QUADS_worst_P10': q_worst_10,
            'Tau_max_all': tau_max, 'Cost_USD_kg': cost, 'CSCS_P05': cscs_05, 'CSCS_P10': cscs_10
        })

    df_sum = pd.DataFrame(records)
    csv_out = os.path.join(SCRIPT_DIR, 'ideal_composite_synthesis_metrics.csv')
    df_sum.drop(columns=['Display_Name']).to_csv(csv_out, index=False)
    print(f'[SAVED] {csv_out}')

    crit_names = [
        r'Peak Strength $X_c$ ($\phi_0=0.5^\circ$)',
        r'Industrial Strength $X_c$ ($\phi_0=1.0^\circ$)',
        r'High-Waviness $X_c$ ($\phi_0=3.0^\circ$)',
        r'Peeling Safety ($\phi_0=0.5^\circ$, Worst $Y/Z$)',
        r'Peeling Safety ($\phi_0=1.0^\circ$, Worst $Y/Z$)',
        r'Ligament Clearance ($g_{\mathrm{eff}}$ vs $0.72\,\mu\mathrm{m}$)',
        r'Shear Reserve ($S_{\mathrm{int}} - \tau_{s,\max}$)',
        r'Cost Efficiency $\mathrm{CSCS} = X_c / C_s$',
    ]

    score_mat = np.zeros((len(crit_names), len(df_sum)))
    text_mat = [['' for _ in range(len(df_sum))] for _ in range(len(crit_names))]

    for j, r in df_sum.iterrows():
        score_mat[0, j] = np.clip((r['Xc_P05_mean'] - 1440.0) / (1750.0 - 1440.0), 0, 1)
        text_mat[0][j] = f"{r['Xc_P05_mean']:.0f}\nMPa"

        score_mat[1, j] = np.clip((r['Xc_P10_mean'] - 1160.0) / (1355.0 - 1160.0), 0, 1)
        text_mat[1][j] = f"{r['Xc_P10_mean']:.0f}\nMPa"

        score_mat[2, j] = np.clip((r['Xc_P30_mean'] - 595.0) / (695.0 - 595.0), 0, 1)
        text_mat[2][j] = f"{r['Xc_P30_mean']:.0f}\nMPa"

        score_mat[3, j] = np.clip(1.0 - r['Tn_worst_P05'] / (2.0 * N_INT), 0, 1)
        status05 = 'SAFE' if r['QUADS_worst_P05'] < 1.0 else 'BREACH'
        text_mat[3][j] = f"{r['Tn_worst_P05']:.1f} MPa\n({status05})"

        score_mat[4, j] = np.clip(1.0 - r['Tn_worst_P10'] / 76.0, 0, 1)
        status10 = 'SAFE' if r['QUADS_worst_P10'] < 1.0 else 'BREACH'
        text_mat[4][j] = f"{r['Tn_worst_P10']:.1f} MPa\n({status10})"

        score_mat[5, j] = np.clip(r['g_eff_um'] / 1.20, 0, 1)
        g_lbl = f"{r['g_eff_um']:.2f} $\\mu$m" if r['Family'] != 'Circ-Diamond' else "3.74 $\\mu$m\n(in-plane)"
        text_mat[5][j] = g_lbl

        score_mat[6, j] = np.clip((58.0 - r['Tau_max_all']) / 13.0, 0.2, 1.0)
        text_mat[6][j] = f"{r['Tau_max_all']:.1f}\nMPa"

        score_mat[7, j] = np.clip((r['CSCS_P05'] - 78.0) / (144.0 - 78.0), 0, 1)
        text_mat[7][j] = f"{r['CSCS_P05']:.1f}\n(\\${r['Cost_USD_kg']:.2f})"

    weights = np.array([1.2, 1.2, 0.8, 1.6, 1.4, 1.4, 0.8, 1.6])
    weights = weights / weights.sum()
    w_scores = (score_mat.T @ weights)

    # Clean 2-row layout: Top = Heatmap (left) + Radar (right); Bottom = Full-width Prescriptive Blueprint Table!
    fig = plt.figure(figsize=(19.2, 13.0), dpi=300, facecolor='white')
    gs_top = gridspec.GridSpec(1, 2, width_ratios=[1.42, 0.90], wspace=0.18,
                               top=0.86, bottom=0.385, left=0.145, right=0.965)
    gs_bot = gridspec.GridSpec(1, 1, top=0.285, bottom=0.032, left=0.035, right=0.965)

    ax_hm = fig.add_subplot(gs_top[0, 0])
    ax_rad = fig.add_subplot(gs_top[0, 1], projection='polar')
    ax_tbl = fig.add_subplot(gs_bot[0, 0])

    # --- PANEL (a): Multi-Criteria Decision Heatmap ---
    full_mat = np.vstack([score_mat, w_scores[None, :]])
    full_rows = crit_names + ['OVERALL FAILURE-MINIMIZED SCORE']

    im = ax_hm.imshow(full_mat, cmap='RdYlGn', vmin=0.0, vmax=1.0, aspect='auto')
    ax_hm.set_xticks(np.arange(len(df_sum)))
    ax_hm.set_xticklabels(df_sum['Display_Name'].tolist(), fontsize=9.6, fontweight='bold')
    ax_hm.xaxis.tick_top()
    ax_hm.set_yticks(np.arange(len(full_rows)))
    ax_hm.set_yticklabels(full_rows, fontsize=9.2, fontweight='bold')

    for i in range(full_mat.shape[0]):
        for j in range(full_mat.shape[1]):
            val = full_mat[i, j]
            txt_col = 'white' if (val <= 0.25 or val >= 0.80) else '#111111'
            if i < len(crit_names):
                txt = text_mat[i][j]
                ax_hm.text(j, i, txt, ha='center', va='center', fontsize=8.1, fontweight='bold', color=txt_col)
            else:
                ax_hm.text(j, i, f"{100.0 * val:.1f} / 100", ha='center', va='center',
                           fontsize=9.1, fontweight='bold', color=txt_col)

    ax_hm.set_xticks(np.arange(-0.5, len(df_sum), 1), minor=True)
    ax_hm.set_yticks(np.arange(-0.5, len(full_rows), 1), minor=True)
    ax_hm.grid(which='minor', color='white', linestyle='-', linewidth=2.2)
    ax_hm.tick_params(which='minor', bottom=False, left=False, top=False)
    ax_hm.axhline(len(crit_names) - 0.5, color='#1C2833', lw=2.8)

    cbar = fig.colorbar(im, ax=ax_hm, orientation='horizontal', fraction=0.045, pad=0.045, aspect=38)
    cbar.set_label('Normalized Desirability Index (0 = High Failure Risk / Worst,  1 = Failure Minimized / Optimal)',
                   fontsize=8.8, fontweight='bold')

    ax_hm.set_title('(a) Quantitative Multi-Criteria Scorecard Across All 7 Thesis Families ($V_f = 0.68$)',
                    fontweight='bold', fontsize=11.4, pad=26)
    ax_hm.text(0.0, -0.205,
               '*Note: Circ-Diamond represents a fixed 45° staggered orientation; rotating it 45° produces Circ-Square (19.3/100).\n'
               'Triangular-Hex is the highest-scoring all-orientation-safe non-circular architecture at $V_f = 68\\%$.',
               transform=ax_hm.transAxes, fontsize=7.8, style='italic', color='#444444')

    # --- PANEL (b): Radar Fingerprint of Key Archetypes vs. Synthesized Ideal Target ---
    radar_labels = [
        'Strength\n($\\phi=0.5^\\circ$)',
        'Strength\n($\\phi=1.0^\\circ$)',
        'Peeling Safety\n($0.5^\\circ$)',
        'Clearance\nMargin',
        'Shear\nReserve',
        'Cost Eff.\n(CSCS)',
    ]
    radar_idx = [0, 1, 3, 5, 6, 7]
    N_rad = len(radar_labels)
    angles = np.linspace(0, 2 * np.pi, N_rad, endpoint=False).tolist()
    angles += angles[:1]

    archetypes = [
        ('Circ-Square (Worst Baseline)',   0, '#7F8C8D', '--', 1.8, 0.08),
        ('Circ-Diamond* (Safest Circ)',    2, '#1F618D', '-.', 2.1, 0.12),
        ('Tria-Hex (Best Safe @ 68%)',     4, '#27AE60', '-',  2.5, 0.20),
        ('Tril-Hex (Max $X_c$ & CSCS)',    6, '#C0392B', '-',  2.3, 0.14),
    ]

    ax_rad.set_theta_offset(np.pi / 2.0)
    ax_rad.set_theta_direction(-1)
    ax_rad.set_facecolor('#FBFBFC')

    for lbl, col_idx, col, ls, lw, alp in archetypes:
        vals_r = [score_mat[k, col_idx] for k in radar_idx]
        vals_r += vals_r[:1]
        ax_rad.plot(angles, vals_r, color=col, linestyle=ls, linewidth=lw, label=lbl)
        ax_rad.fill(angles, vals_r, color=col, alpha=alp)

    ideal_r = [0.95, 0.96, 0.92, 0.92, 0.90, 0.94]
    ideal_r += ideal_r[:1]
    ax_rad.plot(angles, ideal_r, color='#D4AC0D', linestyle=':', linewidth=2.8, label='Ideal Target (Pinch-Free Lobed)')

    ax_rad.set_xticks(angles[:-1])
    ax_rad.set_xticklabels(radar_labels, fontsize=8.8, fontweight='bold')
    ax_rad.tick_params(axis='x', pad=13)
    ax_rad.set_ylim(0, 1.05)
    ax_rad.set_yticks([0.25, 0.50, 0.75, 1.00])
    ax_rad.set_yticklabels(['25%', '50%', '75%', '100%'], fontsize=7.6, color='#555555')
    ax_rad.grid(True, linestyle='--', alpha=0.55)
    ax_rad.set_title('(b) Multi-Objective Archetype Fingerprints', fontweight='bold', fontsize=11.4, pad=22)
    ax_rad.legend(loc='upper center', bbox_to_anchor=(0.50, -0.14), ncol=2, fontsize=8.0, framealpha=0.95)

    # --- PANEL (c): Full-Width Prescriptive Design Blueprint Table ---
    ax_tbl.axis('off')
    ax_tbl.set_title('(c) Prescriptive Parameter Blueprint for the Ideal Failure-Minimized Unidirectional Composite',
                     fontweight='bold', fontsize=11.5, pad=8, loc='left')

    table_data = [
        ['Design Parameter', 'Ideal Target Window', 'Failure-Promoting Mechanism Minimized (Direct Quantitative Evidence From Thesis)'],
        ['Initial Fiber Waviness ($\\phi_0$)',
         '$\\leq 0.5^\\circ \\text{–} 1.0^\\circ$ (strict pultrusion control)',
         'Eliminates the #1 compressive failure driver: waviness from $0.5^\\circ \\to 2^\\circ$ cuts $X_c$ by $-45\\%$ to $-49\\%$ (and $-84\\%$ at $10^\\circ$), while low $\\phi_0$ unlocks $+21\\%$ non-circular bending inertia gains.'],
        ['Fiber Volume Fraction ($V_f$)',
         '$65\\text{–}69\\%$ (Circular / Triangular)\n$58\\text{–}62\\%$ (Deep-Lobed Trilobal)',
         'Maximizes stiffness $E_{xx}$ and cohesive $X_c$ just below Study 3\'s $V_f \\approx 70\\%$ pre-peak debonding cliff ($\\mathrm{CSDMG} \\to 0.99$ at $75\\%$) and avoids Trilobal geometric jamming ($V_{f,\\mathrm{jam}} = 71.5\\%$).'],
        ['Equivalent Fiber Radius ($r_{\\mathrm{eq}}$)',
         '$3.0\\text{–}3.6\\,\\mu\\mathrm{m}$  ($r_f / \\ell_{\\mathrm{cz},I} \\leq 0.47$)',
         'Avoids Study 3\'s large-fiber cohesive brittleness penalty ($r_f = 5.0\\,\\mu\\mathrm{m}$ drives $-4.1\\%$ to $-4.5\\%$ knockdown, dominant partial $r = +0.57$) while keeping oxidation time $t_{\\mathrm{oxid}}$ low and $I_f$ high.'],
        ['Fiber Cross-Sectional Shape',
         'Rounded Triangular ($r_c=1.0\\,\\mu\\mathrm{m}$ @ 68%)\nor Pinch-Free / Moderated Trilobal',
         'Triangular: 100% debonding-safe across ALL $Y/Z$ orientations at $V_f=68\\%$ ($d_{\\min}=1.05\\,\\mu\\mathrm{m}$, $+8.7\\%$ $X_c$, $+25\\%$ CSCS). Trilobal: $+20.8\\%$ $X_c$, $-32.3\\%$ cost ($+78\\%$ CSCS) once $d_{\\min} > 0.72\\,\\mu\\mathrm{m}$.'],
        ['Packing & Directional Gap ($g_Y$)',
         'Staggered / Hexagonal ($g_Y > 0.72\\,\\mu\\mathrm{m}$)\nAvoid Square / In-Plane Clustering',
         'Study 1 & 2 prove in-plane clearance $g_Y \\leq 0.72\\,\\mu\\mathrm{m}$ triggers Mode-I peeling ($t_n > 57$ MPa, $G_c^{\\mathrm{BK}} \\to 19\\,\\mathrm{J/m^2}$). Staggered Diamond/Hex shields the interface in Mode-II ($G_c^{\\mathrm{BK}} = 70\\text{–}79\\,\\mathrm{J/m^2}$).'],
        ['Matrix & Interfacial Sizing',
         'High $\\tau_y, G_m$;  $N_{\\mathrm{int}} \\geq 57$ MPa\n($N_{\\mathrm{int}} \\geq 120$ MPa for dense Trilobal)',
         'All 96 models fail strictly after epoxy shear yield ($\\tau_s = 41\\text{–}54$ MPa $< S_{\\mathrm{int}} = 85$ MPa). Raising matrix $\\tau_y$ elevates kinking capacity directly; strong tensile sizing $N_{\\mathrm{int}}$ prevents Mode-I peeling.'],
    ]

    tbl = ax_tbl.table(cellText=table_data[1:], colLabels=table_data[0], loc='center', cellLoc='left',
                       colWidths=[0.175, 0.215, 0.610])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.9)
    tbl.scale(1.0, 1.85)

    for (row_i, col_i), cell in tbl.get_celld().items():
        cell.set_edgecolor('#BDC3C7')
        cell.set_linewidth(0.85)
        cell.PAD = 0.03
        if row_i == 0:
            cell.set_facecolor('#1F4E78')
            cell.set_text_props(color='white', fontweight='bold', fontsize=8.8)
        else:
            cell.set_facecolor('#F8F9F9' if row_i % 2 == 1 else '#FFFFFF')
            if col_i == 0:
                cell.set_text_props(fontweight='bold', color='#1C2833')
            elif col_i == 1:
                cell.set_text_props(fontweight='bold', color='#196F3D')

    fig.suptitle('Figure 4: Conclusion Blueprint — Defining the Ideal Failure-Minimized Unidirectional Composite',
                 fontsize=14.6, fontweight='bold', y=0.968)
    fig.text(0.5, 0.930,
             'Integrated decision scorecard combining 96 production RVE models, Studies 1–3 (interfacial debonding & FVF/size decoupling), and Ennis (2022) economics',
             ha='center', fontsize=10.5, color='#444444')

    out_path = os.path.join(SCRIPT_DIR, 'Fig4_Ideal_UD_Composite_Design_Blueprint.png')
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f'[SAVED] {out_path}')
    return df_sum, w_scores


# ------------------------------------------------------------------------------
# FIGURE 5: PACKING-AVERAGED FIBER SHAPE PERFORMANCE (REALISTIC COMPOSITE VIEW)
# ------------------------------------------------------------------------------
def make_fig5_packing_averaged_shapes(df96, econ):
    shapes = ['Circular', 'Triangular', 'Trilobal']
    shape_colors = {'Circular': '#1F618D', 'Triangular': '#27AE60', 'Trilobal': '#C0392B'}
    shape_light = {'Circular': '#85C1E9', 'Triangular': '#82E0AA', 'Trilobal': '#F1948A'}

    df = df96.copy()
    df['Safe'] = (df['QUADS'] < 1.0).astype(float)

    # 1. Export detailed packing-averaged CSV (by shape x phi_0 + pooled windows)
    rows_csv = []
    for phi in sorted(df['Phi_deg'].unique()):
        sub = df[df['Phi_deg'] == phi]
        for sh in shapes:
            s = sub[sub['Shape'] == sh]
            xc_m, xc_sd = float(s['Peak_Stress_MPa'].mean()), float(s['Peak_Stress_MPa'].std())
            rows_csv.append({
                'Scope': f'Phi={phi:.1f}deg', 'Shape': sh, 'N_Models': int(len(s)),
                'd_min_mean_um': float(s['d_min_um'].mean()),
                'Xc_mean_MPa': xc_m, 'Xc_std_MPa': xc_sd,
                'Xc_CV_pct': 100.0 * xc_sd / xc_m,
                'Xc_min_MPa': float(s['Peak_Stress_MPa'].min()),
                'Xc_max_MPa': float(s['Peak_Stress_MPa'].max()),
                'Tn_mean_MPa': float(s['Max_Tn_Tension_MPa'].mean()),
                'Tn_max_MPa': float(s['Max_Tn_Tension_MPa'].max()),
                'Tau_mean_MPa': float(s['Max_Tau_s_MPa'].mean()),
                'Tau_max_MPa': float(s['Max_Tau_s_MPa'].max()),
                'QUADS_mean': float(s['QUADS'].mean()),
                'QUADS_max': float(s['QUADS'].max()),
                'Safe_pct': 100.0 * float(s['Safe'].mean()),
                'Cost_USD_kg': econ[sh]['cost'],
                'CSCS_mean': float(s['CSCS'].mean()),
            })

    # Add realistic pultrusion window (Phi 0.5..2.0 deg, N=16/shape) and all-Phi pooled (N=32/shape)
    for scope_lbl, phi_list in [('Pultrusion_0.5-2.0deg', [0.5, 1.0, 1.5, 2.0]),
                                ('All_Phi_0.5-10.0deg', sorted(df['Phi_deg'].unique()))]:
        sub = df[df['Phi_deg'].isin(phi_list)]
        for sh in shapes:
            s = sub[sub['Shape'] == sh]
            cvs = []
            for p in phi_list:
                v = sub[(sub['Shape'] == sh) & (sub['Phi_deg'] == p)]['Peak_Stress_MPa']
                cvs.append(100.0 * float(v.std()) / float(v.mean()))
            rows_csv.append({
                'Scope': scope_lbl, 'Shape': sh, 'N_Models': int(len(s)),
                'd_min_mean_um': float(s['d_min_um'].mean()),
                'Xc_mean_MPa': float(s['Peak_Stress_MPa'].mean()),
                'Xc_std_MPa': float(s['Peak_Stress_MPa'].std()),
                'Xc_CV_pct': float(np.mean(cvs)),
                'Xc_min_MPa': float(s['Peak_Stress_MPa'].min()),
                'Xc_max_MPa': float(s['Peak_Stress_MPa'].max()),
                'Tn_mean_MPa': float(s['Max_Tn_Tension_MPa'].mean()),
                'Tn_max_MPa': float(s['Max_Tn_Tension_MPa'].max()),
                'Tau_mean_MPa': float(s['Max_Tau_s_MPa'].mean()),
                'Tau_max_MPa': float(s['Max_Tau_s_MPa'].max()),
                'QUADS_mean': float(s['QUADS'].mean()),
                'QUADS_max': float(s['QUADS'].max()),
                'Safe_pct': 100.0 * float(s['Safe'].mean()),
                'Cost_USD_kg': econ[sh]['cost'],
                'CSCS_mean': float(s['CSCS'].mean()),
            })

    df_avg = pd.DataFrame(rows_csv)
    csv_out = os.path.join(SCRIPT_DIR, 'packing_averaged_fiber_shape_metrics.csv')
    df_avg.to_csv(csv_out, index=False)
    print(f'[SAVED] {csv_out}')

    # 2. Build 2x2 Master Figure (generous horizontal spacing so Panel d y-labels never kiss Panel c)
    fig = plt.figure(figsize=(19.8, 12.8), dpi=300, facecolor='white')
    gs_top = gridspec.GridSpec(1, 2, width_ratios=[1.05, 1.0], wspace=0.22,
                               top=0.885, bottom=0.525, left=0.062, right=0.968)
    gs_bot = gridspec.GridSpec(1, 2, width_ratios=[1.05, 0.98], wspace=0.36,
                               top=0.415, bottom=0.062, left=0.062, right=0.968)

    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_b = fig.add_subplot(gs_top[0, 1])
    ax_c = fig.add_subplot(gs_bot[0, 0])
    ax_d = fig.add_subplot(gs_bot[0, 1])

    for ax in (ax_a, ax_b, ax_c):
        ax.set_facecolor('#FBFBFC')

    # --- PANEL (a): Packing-Averaged Strength Mean + Min–Max Pocket Range ---
    phis_show = [0.5, 1.0, 1.5, 2.0, 3.0]
    x_p = np.arange(len(phis_show))
    w = 0.26
    offs = [-w, 0.0, w]

    for sh, off in zip(shapes, offs):
        means, mins, maxs = [], [], []
        for phi in phis_show:
            row = df_avg[(df_avg['Scope'] == f'Phi={phi:.1f}deg') & (df_avg['Shape'] == sh)].iloc[0]
            means.append(row['Xc_mean_MPa'])
            mins.append(row['Xc_min_MPa'])
            maxs.append(row['Xc_max_MPa'])
        means = np.array(means)
        yerr = np.vstack([means - np.array(mins), np.array(maxs) - means])
        bars = ax_a.bar(x_p + off, means, width=w, color=shape_colors[sh], edgecolor='#222222', lw=0.95,
                        alpha=0.88, zorder=3, label=f'{sh} (Mean of 4 Packings/Orients)')
        ax_a.errorbar(x_p + off, means, yerr=yerr, fmt='none', ecolor='#111111', elinewidth=1.6,
                      capsize=4.0, capthick=1.4, zorder=5)
        # Value labels above max cap
        for xi, m_val, mx_val in zip(x_p + off, means, maxs):
            ax_a.text(xi, mx_val + 22, f'{m_val:.0f}', ha='center', va='bottom',
                      fontsize=7.6, fontweight='bold', color=shape_colors[sh])

    # Callout highlighting Circular's huge packing scatter vs Triangular/Trilobal stability
    ax_a.annotate('Circular packing scatter:\n$1171\\text{–}1340$ MPa ($\\pm 5.5\\%$)\nWeakest pocket = Square!',
                  xy=(1.0 - w, 1340.0), xytext=(1.55, 1610),
                  arrowprops=dict(arrowstyle='->', color='#1F618D', lw=1.4, connectionstyle='arc3,rad=0.12'),
                  fontsize=8.1, fontweight='bold', color='#1B4F72',
                  bbox=dict(boxstyle='round,pad=0.28', facecolor='#EBF5FB', edgecolor='#1F618D', alpha=0.95))

    ax_a.annotate('Non-circular shapes cut\npacking scatter $4\\times\\text{–}5\\times$\n(CV: Tria 0.7%, Tril 1.1%)',
                  xy=(1.0, 1246.0), xytext=(2.52, 1255),
                  arrowprops=dict(arrowstyle='->', color='#196F3D', lw=1.35),
                  fontsize=8.0, fontweight='bold', color='#196F3D',
                  bbox=dict(boxstyle='round,pad=0.26', facecolor='#EAFAF1', edgecolor='#27AE60', alpha=0.95))

    ax_a.set_xticks(x_p)
    ax_a.set_xticklabels([f'$\\phi_0 = {p:.1f}^\\circ$' for p in phis_show], fontsize=9.5, fontweight='bold')
    ax_a.set_ylim(0, 1960)
    ax_a.set_ylabel(r'Packing-Averaged Compressive Strength $X_c$ [MPa]', fontweight='bold')
    ax_a.set_title('(a) Ensemble Mean Strength & Min–Max Packing Bounds (Error Bars = Weakest to Strongest Pocket)',
                   fontweight='bold', fontsize=10.8, pad=8)
    ax_a.grid(True, axis='y', linestyle='--', alpha=0.45)
    ax_a.legend(loc='upper right', fontsize=8.0, framealpha=0.95)

    # --- PANEL (b): Packing-Averaged Mode-I Peeling Traction & Intact Pocket Rate ---
    phis_peel = [0.5, 1.0, 1.5, 2.0]
    x_b = np.arange(len(phis_peel))
    ax_b.axhspan(0, N_INT, color='#D5F5E3', alpha=0.35, zorder=1)
    ax_b.axhspan(N_INT, 142, color='#FADBD8', alpha=0.32, zorder=1)
    ax_b.axhline(N_INT, color='#C0392B', ls='--', lw=1.8, zorder=2, label=r'Camarena Peeling Limit ($N_{\mathrm{int}}=57$ MPa)')

    for sh, off in zip(shapes, offs):
        tn_m, tn_mx, safe_p = [], [], []
        for phi in phis_peel:
            row = df_avg[(df_avg['Scope'] == f'Phi={phi:.1f}deg') & (df_avg['Shape'] == sh)].iloc[0]
            tn_m.append(row['Tn_mean_MPa'])
            tn_mx.append(row['Tn_max_MPa'])
            safe_p.append(row['Safe_pct'])
        ax_b.bar(x_b + off, tn_m, width=w, color=shape_colors[sh], edgecolor='#222222', lw=0.95, alpha=0.88, zorder=3,
                 label=f'{sh} Mean $t_n$')
        # Plot worst-pocket max peeling as marker connected by thin vertical stem
        for xi, mv, mxv, spv in zip(x_b + off, tn_m, tn_mx, safe_p):
            ax_b.plot([xi, xi], [mv, mxv], color='#222222', lw=1.3, zorder=4)
            ax_b.scatter([xi], [mxv], marker='^', s=52, color=shape_light[sh], edgecolor='#111111', lw=0.9, zorder=5)
            lbl_col = '#196F3D' if spv == 100.0 else ('#922B21' if spv <= 50.0 else '#9A7D0A')
            y_lbl = mxv + 3.4 if abs((mxv + 3.0) - N_INT) > 3.5 else N_INT + 2.2
            ax_b.text(xi, y_lbl, f'{spv:.0f}%', ha='center', va='bottom', fontsize=7.6, fontweight='bold', color=lbl_col,
                      bbox=dict(boxstyle='round,pad=0.10', facecolor='white', edgecolor='none', alpha=0.82), zorder=7)

    ax_b.scatter([], [], marker='^', s=52, color='#DDDDDD', edgecolor='#111111', lw=0.9, label='Worst-Pocket Max $t_n$ (% = Safe Pockets)')
    ax_b.text(2.45, 128, 'Labels above triangles = % of\npackings/orients with $d_{\\mathrm{QUADS}} < 1$',
              ha='center', va='top', fontsize=8.0, style='italic', color='#2C3E50',
              bbox=dict(boxstyle='round,pad=0.28', facecolor='white', edgecolor='#BDC3C7', alpha=0.94))

    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels([f'$\\phi_0 = {p:.1f}^\\circ$' for p in phis_peel], fontsize=9.5, fontweight='bold')
    ax_b.set_ylim(0, 138)
    ax_b.set_ylabel(r'Interfacial Tensile Peeling Traction $t_{n,\max}$ [MPa]', fontweight='bold')
    ax_b.set_title('(b) Packing-Averaged Peeling Exposure & Fraction of Debonding-Safe Pockets',
                   fontweight='bold', fontsize=10.8, pad=8)
    ax_b.grid(True, axis='y', linestyle='--', alpha=0.45)
    ax_b.legend(loc='upper right', bbox_to_anchor=(0.99, 0.86), fontsize=7.6, ncol=2, framealpha=0.95)

    # --- PANEL (c): Realistic Random-Microstructure Trade-Off (CSCS vs Mean & Worst QUADS) ---
    ax_c.axvspan(0.0, 1.0, color='#D5F5E3', alpha=0.48, zorder=1)
    ax_c.axvspan(1.0, 5.1, color='#FADBD8', alpha=0.40, zorder=1)
    ax_c.axvline(1.0, color='#C0392B', ls='--', lw=1.9, zorder=3)
    ax_c.text(0.50, 152, 'Intact Zone\n($d_{\\mathrm{QUADS}} < 1$)', ha='center', va='top',
              fontsize=8.2, fontweight='bold', color='#196F3D')
    ax_c.text(3.05, 152, 'Pre-Peak Peeling Hazard ($d_{\\mathrm{QUADS}} \\geq 1$)', ha='center', va='top',
              fontsize=8.2, fontweight='bold', color='#922B21')

    # Plot both Pultrusion-Window Average (Phi 0.5-2.0, N=16/shape, circles) AND High-Alignment (Phi=0.5, N=4/shape, stars)
    markers_scope = [('Pultrusion_0.5-2.0deg', 'o', 135, 'Pultrusion Avg ($0.5^\\circ\\text{–}2.0^\\circ$, $N=16$)'),
                     ('Phi=0.5deg',            'D', 120, 'High-Alignment Avg ($\\phi_0=0.5^\\circ$, $N=4$)')]

    for sc, mk, sz, sc_lbl in markers_scope:
        for sh in shapes:
            r = df_avg[(df_avg['Scope'] == sc) & (df_avg['Shape'] == sh)].iloc[0]
            col = shape_colors[sh]
            qm, qx, cscs = r['QUADS_mean'], r['QUADS_max'], r['CSCS_mean']
            # Horizontal bar from Ensemble Mean QUADS -> Worst-Pocket QUADS
            ax_c.plot([qm, qx], [cscs, cscs], color=col, lw=2.4, ls='-' if sc.startswith('Pul') else ':', alpha=0.85, zorder=4)
            ax_c.scatter([qx], [cscs], marker='|', s=120, color=col, linewidths=2.2, zorder=5)
            ax_c.scatter([qm], [cscs], marker=mk, s=sz, color=col if sc.startswith('Pul') else 'white',
                         edgecolor=col if not sc.startswith('Pul') else 'black', linewidths=1.8 if not sc.startswith('Pul') else 1.1, zorder=6)

    # Clear annotations for each fiber shape (Pultrusion Avg & 0.5 deg)
    r_c_p = df_avg[(df_avg['Scope'] == 'Pultrusion_0.5-2.0deg') & (df_avg['Shape'] == 'Circular')].iloc[0]
    ax_c.annotate(f"Circular (Dominated)\nMean CSCS = {r_c_p['CSCS_mean']:.1f}, Safe = {r_c_p['Safe_pct']:.0f}%\nWorst pocket QUADS = {r_c_p['QUADS_max']:.2f}",
                  xy=(r_c_p['QUADS_mean'], r_c_p['CSCS_mean']), xytext=(1.95, 67.5),
                  arrowprops=dict(arrowstyle='->', color='#1F618D', lw=1.3),
                  fontsize=8.0, fontweight='bold', color='#1B4F72',
                  bbox=dict(boxstyle='round,pad=0.26', facecolor='#EBF5FB', edgecolor='#1F618D', alpha=0.95))

    r_t_p = df_avg[(df_avg['Scope'] == 'Pultrusion_0.5-2.0deg') & (df_avg['Shape'] == 'Triangular')].iloc[0]
    ax_c.annotate(f"Triangular (Best All-Safe @ 68%)\nMean CSCS = {r_t_p['CSCS_mean']:.1f} (+16%)\n100% Safe (Worst QUADS = {r_t_p['QUADS_max']:.2f} < 1)",
                  xy=(r_t_p['QUADS_mean'], r_t_p['CSCS_mean']), xytext=(1.35, 86.5),
                  arrowprops=dict(arrowstyle='->', color='#196F3D', lw=1.4),
                  fontsize=8.0, fontweight='bold', color='#196F3D',
                  bbox=dict(boxstyle='round,pad=0.28', facecolor='#EAFAF1', edgecolor='#27AE60', alpha=0.95))

    r_tr_p = df_avg[(df_avg['Scope'] == 'Pultrusion_0.5-2.0deg') & (df_avg['Shape'] == 'Trilobal')].iloc[0]
    ax_c.annotate(f"Trilobal (Highest Strength & CSCS)\nMean CSCS = {r_tr_p['CSCS_mean']:.1f} (+63%), @0.5° = 141.7\nSafe = {r_tr_p['Safe_pct']:.0f}% (pinched $d_{{\\min}}=0.17\\,\\mu\\mathrm{{m}}$)",
                  xy=(r_tr_p['QUADS_mean'], r_tr_p['CSCS_mean']), xytext=(1.82, 114.5),
                  arrowprops=dict(arrowstyle='->', color='#922B21', lw=1.4),
                  fontsize=8.0, fontweight='bold', color='#922B21',
                  bbox=dict(boxstyle='round,pad=0.28', facecolor='#FDEDEC', edgecolor='#C0392B', alpha=0.95))

    ax_c.set_xlim(0.0, 5.05)
    ax_c.set_ylim(50, 158)
    ax_c.set_xlabel(r'Ensemble Mean $\longrightarrow$ Worst-Pocket Debonding Index $d_{\mathrm{QUADS}}$ [-]', fontweight='bold')
    ax_c.set_ylabel(r'Packing-Averaged Cost-Specific Strength $\overline{X}_c / C_s$ [MPa / (USD/kg)]', fontweight='bold')
    ax_c.set_title('(c) Realistic Multi-Packing Trade-Off: Ensemble Mean & Worst-Pocket Risk',
                   fontweight='bold', fontsize=10.8, pad=8)
    ax_c.grid(True, linestyle='--', alpha=0.45)

    leg_c = [
        Line2D([0], [0], marker='o', color='#444444', markerfacecolor='#444444', markeredgecolor='black', lw=2.0, ms=7,
               label=r'Pultrusion Avg ($0.5^\circ\text{–}2.0^\circ$, $N=16$)'),
        Line2D([0], [0], marker='D', color='#444444', markerfacecolor='white', markeredgecolor='#444444', markeredgewidth=1.7, ls=':', lw=2.0, ms=7,
               label=r'High-Alignment Avg ($\phi_0=0.5^\circ$, $N=4$)'),
        Line2D([0], [0], marker='|', color='#444444', lw=0, markeredgewidth=2.2, ms=9,
               label='Tick = Worst-Case Local Packing Pocket'),
    ]
    ax_c.legend(handles=leg_c, loc='lower right', fontsize=7.6, framealpha=0.95)

    # --- PANEL (d): Packing-Averaged 3-Shape Scorecard Heatmap ---
    crit_labels = [
        r'Mean Strength ($\phi_0=0.5^\circ$)',
        r'Mean Strength ($0.5^\circ\text{–}2.0^\circ$)',
        r'Weakest Pocket ($\phi_0=1.0^\circ$)',
        r'Packing Stability (CV%)',
        r'Mean Peeling $t_n$ ($0.5^\circ\text{–}2.0^\circ$)',
        r'Safe Pocket Rate ($0.5^\circ\text{–}2.0^\circ$)',
        r'Mean Clearance $\bar{d}_{\min}$',
        r'Mean CSCS ($0.5^\circ\text{–}2.0^\circ$)',
    ]

    mat = np.zeros((len(crit_labels), 3))
    txts = [['' for _ in range(3)] for _ in range(len(crit_labels))]

    for j, sh in enumerate(shapes):
        r05 = df_avg[(df_avg['Scope'] == 'Phi=0.5deg') & (df_avg['Shape'] == sh)].iloc[0]
        r10 = df_avg[(df_avg['Scope'] == 'Phi=1.0deg') & (df_avg['Shape'] == sh)].iloc[0]
        rp = df_avg[(df_avg['Scope'] == 'Pultrusion_0.5-2.0deg') & (df_avg['Shape'] == sh)].iloc[0]
        rall = df_avg[(df_avg['Scope'] == 'All_Phi_0.5-10.0deg') & (df_avg['Shape'] == sh)].iloc[0]

        mat[0, j] = np.clip((r05['Xc_mean_MPa'] - 1430.0) / (1740.0 - 1430.0), 0, 1)
        txts[0][j] = f"{r05['Xc_mean_MPa']:.0f} ± {r05['Xc_std_MPa']:.0f} MPa"

        mat[1, j] = np.clip((rp['Xc_mean_MPa'] - 1120.0) / (1280.0 - 1120.0), 0, 1)
        txts[1][j] = f"{rp['Xc_mean_MPa']:.0f} MPa"

        mat[2, j] = np.clip((r10['Xc_min_MPa'] - 1150.0) / (1345.0 - 1150.0), 0, 1)
        txts[2][j] = f"{r10['Xc_min_MPa']:.0f} MPa"

        # Lower CV is much better (0.5% -> 1.0, 4.5% -> 0.0)
        mat[3, j] = np.clip(1.0 - (rp['Xc_CV_pct'] - 0.5) / 4.0, 0, 1)
        txts[3][j] = f"±{rp['Xc_CV_pct']:.2f}% CV"

        # Mean peeling (10 -> 1.0, 48 -> 0.0)
        mat[4, j] = np.clip(1.0 - (rp['Tn_mean_MPa'] - 10.0) / 38.0, 0, 1)
        txts[4][j] = f"{rp['Tn_mean_MPa']:.1f} MPa (max {rp['Tn_max_MPa']:.0f})"

        # Safe pocket rate (50% -> 0.1, 100% -> 1.0)
        mat[5, j] = np.clip((rp['Safe_pct'] - 45.0) / 55.0, 0, 1)
        txts[5][j] = f"{rp['Safe_pct']:.0f}%  (All 32: {rall['Safe_pct']:.0f}%)"

        # Mean clearance vs 0.72 um (0 -> 0, 1.1 -> 1.0)
        mat[6, j] = np.clip(rp['d_min_mean_um'] / 1.10, 0, 1)
        txts[6][j] = f"{rp['d_min_mean_um']:.2f} $\\mu$m"

        # Mean CSCS (60 -> 0, 106 -> 1.0)
        mat[7, j] = np.clip((rp['CSCS_mean'] - 60.0) / (106.0 - 60.0), 0, 1)
        txts[7][j] = f"{rp['CSCS_mean']:.1f} (\\${rp['Cost_USD_kg']:.2f}/kg)"

    w_sh = np.array([1.2, 1.2, 1.2, 1.1, 1.4, 1.5, 1.2, 1.4])
    w_sh = w_sh / w_sh.sum()
    overall_sh = mat.T @ w_sh

    full_m = np.vstack([mat, overall_sh[None, :]])
    full_r = crit_labels + ['OVERALL REALISTIC\nSHAPE SCORE']

    im = ax_d.imshow(full_m, cmap='RdYlGn', vmin=0.0, vmax=1.0, aspect='auto')
    ax_d.set_xticks(np.arange(3))
    ax_d.set_xticklabels(['Circular\n(Avg of 4 Packings)', 'Triangular\n(Avg of 4 Packings)', 'Trilobal\n(Avg of 4 Packings)'],
                         fontsize=9.6, fontweight='bold')
    ax_d.xaxis.tick_top()
    ax_d.set_yticks(np.arange(len(full_r)))
    ax_d.set_yticklabels(full_r, fontsize=8.8, fontweight='bold')

    for i in range(full_m.shape[0]):
        for j in range(3):
            v = full_m[i, j]
            tc = 'white' if (v <= 0.25 or v >= 0.80) else '#111111'
            if i < len(crit_labels):
                ax_d.text(j, i, txts[i][j], ha='center', va='center', fontsize=8.4, fontweight='bold', color=tc)
            else:
                ax_d.text(j, i, f"{100.0 * v:.1f} / 100", ha='center', va='center', fontsize=9.8, fontweight='bold', color=tc)

    ax_d.set_xticks(np.arange(-0.5, 3, 1), minor=True)
    ax_d.set_yticks(np.arange(-0.5, len(full_r), 1), minor=True)
    ax_d.grid(which='minor', color='white', linestyle='-', linewidth=2.4)
    ax_d.tick_params(which='minor', bottom=False, left=False, top=False)
    ax_d.axhline(len(crit_labels) - 0.5, color='#1C2833', lw=2.8)
    ax_d.set_title('(d) Packing-Averaged Fiber Shape Scorecard ($V_f = 0.68$, $N = 32$ Models/Shape)',
                   fontweight='bold', fontsize=10.8, pad=30)

    fig.suptitle('Figure 5: Packing-Averaged Fiber Shape Performance — Accounting for Mixed Local Packings in Real Composites',
                 fontsize=14.2, fontweight='bold', y=0.962)
    fig.text(0.5, 0.924,
             'Aggregating all 4 considered packing/orientation realizations per fiber shape ($N = 32$ models each; Circular: Square, Diamond, Hex Y/Z; Non-Circular: Hex & Tria Y/Z)',
             ha='center', fontsize=10.3, color='#444444')

    out_path = os.path.join(SCRIPT_DIR, 'Fig5_Packing_Averaged_Fiber_Shape_Comparison.png')
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f'[SAVED] {out_path}')

    print("\n--- PACKING-AVERAGED FIBER SHAPE SCORE (Vf = 0.68, N = 32/shape) ---")
    for sh, sc in zip(shapes, overall_sh):
        print(f"  {sh:12s}: {100.0 * sc:5.1f} / 100")
    return df_avg, overall_sh


def main():
    print("================================================================================")
    print(" SYNTHESIZING IDEAL UNIDIRECTIONAL COMPOSITE CONCLUSION PLOTS")
    print("================================================================================")
    df96, df_s1, df_s2, df_s3, df_s3_corr, df_s3_dim, econ = load_all_datasets()
    print(f"Loaded datasets: 96-model suite ({len(df96)}), Study 1 ({len(df_s1)}), Study 2 ({len(df_s2)}), Study 3 ({len(df_s3)})")

    make_fig1_failure_drivers(df96, df_s1, df_s3, df_s3_corr)
    make_fig2_safe_operating_windows(df_s1, df_s2, df_s3)
    make_fig3_pareto_selection(df96)
    df_sum, w_scores = make_fig4_ideal_blueprint(df96, econ)
    make_fig5_packing_averaged_shapes(df96, econ)

    print("\n--- OVERALL FAILURE-MINIMIZED RANKING (Vf = 0.68) ---")
    rank_df = df_sum[['Display_Name', 'Xc_P05_mean', 'Xc_P10_mean', 'Tn_worst_P05', 'QUADS_worst_P05', 'd_min_um', 'CSCS_P05']].copy()
    rank_df['Score_100'] = np.round(100.0 * w_scores, 1)
    print(rank_df.sort_values('Score_100', ascending=False).to_string(index=False))
    print("================================================================================")


if __name__ == '__main__':
    main()
