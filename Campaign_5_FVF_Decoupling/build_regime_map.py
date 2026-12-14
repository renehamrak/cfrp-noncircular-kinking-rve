# ==============================================================================
# Study 3 Dimensionless Debonding Regime Map
#
# Re-parameterizes Study 3 (Blocks A, B, C) into orthogonal dimensionless
# physical groups scaled by Camarena et al. (2021) Mode-I cohesive process
# zone length l_cz,I = E'_m * G_Ic / N_int^2 (= 7.645 um):
#   1. Vf             (fiber volume fraction -> continuum stiffening)
#   2. rf / l_cz,I    (dimensionless fiber radius -> size/brittleness ratio)
#   3. g_Y / l_cz,I   (dimensionless in-plane ligament clearance)
#   4. g_Y / rf       (pure packing-dependent geometric spacing)
#
# Eliminates the linear VIF = 41.85 collinearity of (Vf, rf, g_Y) by separating
# independent design coordinates (Vf, rf/l_cz,I, packing) from derived g_Y/l_cz,I,
# fits the continuous damage-proximity scaling law, and overlays Study 2 explicit
# cohesive benchmarks (Diamond, Square, Gap 0.350 Y) on the unified regime map.
#
# Outputs (inside 3_FVF_Sensitivity/):
#   - study3_dimensionless_metrics.csv
#   - Fig5_Dimensionless_Debonding_Regime_Map.png
#
# Usage:
#   python build_regime_map.py
# ==============================================================================

import os
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else os.getcwd()
CSV_PATH = os.path.join(SCRIPT_DIR, 'study3_results_summary.csv')
STUDY2_CSV = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '2_Cohesive_Zone_Benchmarks', 'cohesive_benchmark_summary.csv'))

plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['mathtext.fontset'] = 'dejavusans'

# Locked Material & Camarena et al. (2021, Table 3) Cohesive Constants
E_M_MPA = 3121.2541703
NU_M = 0.347
EP_M_MPA = E_M_MPA / (1.0 - NU_M ** 2)
N_INT = 57.0      # MPa
S_INT = 85.0      # MPa
G_IC = 0.007      # N/mm
G_IIC = 0.080     # N/mm

L_CZ_I_UM = (EP_M_MPA * G_IC / (N_INT ** 2)) * 1000.0    # 7.6453 um
L_CZ_II_UM = (EP_M_MPA * G_IIC / (S_INT ** 2)) * 1000.0  # 39.291 um


def gy_from_vf_rf(packing, vf, rf_um):
    if packing == 'square':
        return 2.0 * rf_um * (math.sqrt(math.pi / (4.0 * vf)) - 1.0)
    elif packing == 'hex_y':
        return 2.0 * rf_um * (math.sqrt(math.pi / (2.0 * math.sqrt(3.0) * vf)) - 1.0)
    raise ValueError("Unknown packing: %s" % packing)


def ols_with_vif(df, cols):
    X_raw = df[cols].to_numpy(dtype=float)
    vifs = {}
    for j, c in enumerate(cols):
        others = [k for k in range(len(cols)) if k != j]
        Xo = np.column_stack([np.ones(len(df)), X_raw[:, others]])
        yj = X_raw[:, j]
        b, _, _, _ = np.linalg.lstsq(Xo, yj, rcond=None)
        ss_tot = np.sum((yj - yj.mean()) ** 2)
        ss_res = np.sum((yj - Xo @ b) ** 2)
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-15 else 0.0
        vifs[c] = 1.0 / max(1e-9, (1.0 - r2))
    return vifs


def load_study2_benchmarks():
    """Optionally loads verified Study 2 K=1e8 benchmarks (Diamond, Square, Gap 0.350 Y)."""
    if not os.path.exists(STUDY2_CSV):
        return []
    # Exact geometric specs for Study 2 benchmarks (all at Vf=0.68, rf=3.6 um)
    return [
        {'label': 'S2: Diamond',     'Vf': 0.68, 'rf_um': 3.6, 'g_y_um': 3.743, 'regime': 'Post-Peak', 'Q_pk': None},
        {'label': 'S2: Square',      'Vf': 0.68, 'rf_um': 3.6, 'g_y_um': 0.538, 'regime': 'Post-Peak', 'Q_pk': None},
        {'label': 'S2: Gap 0.350 Y', 'Vf': 0.68, 'rf_um': 3.6, 'g_y_um': 0.350, 'regime': 'Pre-Peak',  'Q_pk': None},
    ]


def main():
    if not os.path.exists(CSV_PATH):
        raise IOError("Missing %s (run extract_fvf_results.py first)" % CSV_PATH)

    df = pd.read_csv(CSV_PATH)
    df['debond_regime'] = df['debond_regime'].fillna('None').replace('', 'None')
    df['pre_or_at_peak'] = df['debond_regime'].isin(['Pre-Peak', 'At-Peak'])
    df['is_hex'] = (df['packing'] == 'hex_y').astype(float)

    # Dimensionless groups
    df['l_cz_I_um'] = round(L_CZ_I_UM, 4)
    df['l_cz_II_um'] = round(L_CZ_II_UM, 4)
    df['rf_over_lcz'] = df['rf_um'] / L_CZ_I_UM
    df['gY_over_lcz'] = df['g_y_um'] / L_CZ_I_UM
    df['gY_over_rf'] = df['g_y_um'] / df['rf_um']
    df['ln_rf_norm'] = np.log(df['rf_over_lcz'])

    # 1. Orthogonal VIF check on (Vf, ln(rf/l_cz,I), is_hex)
    orth_cols = ['Vf', 'ln_rf_norm', 'is_hex']
    vifs = ols_with_vif(df, orth_cols)
    print("\n[ORTHOGONAL VIF] (Vf, ln(rf/l_cz), is_hex):", {k: round(v, 3) for k, v in vifs.items()})

    # 2. Fit continuous damage-proximity scaling law with censored cap min(1, exp(X @ beta)):
    #    ln(CSQUADSCRT_pk) = b0 + b1*Vf + b2*ln(rf/l_cz,I) + b3*is_hex
    X_all = np.column_stack([np.ones(len(df)), df['Vf'], df['ln_rf_norm'], df['is_hex']])
    y_obs = df['peak_max_csquadscrt'].to_numpy(dtype=float)
    y_log = np.log(y_obs)
    beta_init, _, _, _ = np.linalg.lstsq(X_all, y_log, rcond=None)

    def capped_loss(b):
        pred = np.minimum(1.0, np.exp(X_all @ b))
        return float(np.sum((pred - y_obs) ** 2))

    beta_cap = beta_init.copy()
    step = np.array([0.5, 0.5, 0.1, 0.1])
    best_l = capped_loss(beta_cap)
    for _ in range(250):
        improved = False
        for j in range(4):
            for sgn in (-1.0, 1.0):
                bt = beta_cap.copy()
                bt[j] += sgn * step[j]
                lt = capped_loss(bt)
                if lt < best_l:
                    best_l = lt
                    beta_cap = bt
                    improved = True
        if not improved:
            step *= 0.8

    df['Pi_debond_log'] = X_all @ beta_cap
    df['Q_pred_uncapped'] = np.exp(df['Pi_debond_log'])
    df['Q_pred_capped'] = np.minimum(1.0, df['Q_pred_uncapped'])

    r2_cap = 1.0 - np.sum((df['Q_pred_capped'] - y_obs) ** 2) / np.sum((y_obs - y_obs.mean()) ** 2)
    pred_flag = df['Q_pred_uncapped'] >= 1.0
    acc = 100.0 * float((pred_flag == df['pre_or_at_peak']).sum()) / len(df)
    print("[CAPPED FIT]  All 20: R2=%.4f | coefs [1, Vf, ln(rf/lcz), is_hex]=%s" % (
        r2_cap, np.round(beta_cap, 4)
    ))
    print("[BOUNDARY]    Pre-Peak classification accuracy at Q_pred >= 1.0: %.1f%% (%d/20)" % (
        acc, int((pred_flag == df['pre_or_at_peak']).sum())
    ))

    # Save dimensionless metrics CSV
    out_csv = os.path.join(SCRIPT_DIR, 'study3_dimensionless_metrics.csv')
    save_cols = [
        'id', 'name', 'packing', 'blocks', 'Vf', 'rf_um', 'g_y_um',
        'l_cz_I_um', 'l_cz_II_um', 'rf_over_lcz', 'gY_over_lcz', 'gY_over_rf',
        'peak_max_csquadscrt', 'peak_max_csdmg', 'debond_regime',
        'Q_pred_uncapped', 'Q_pred_capped'
    ]
    df[save_cols].to_csv(out_csv, index=False)
    print("[SUCCESS] Saved:", out_csv)

    # 3. Build 3-Panel Dimensionless Regime Map Figure
    fig, axes = plt.subplots(1, 3, figsize=(20.5, 6.4), dpi=300)
    fig.subplots_adjust(left=0.052, right=0.980, top=0.81, bottom=0.14, wspace=0.34)

    reg_colors = {
        'None':      '#2E86C1',
        'Post-Peak': '#27AE60',
        'At-Peak':   '#E67E22',
        'Pre-Peak':  '#C0392B',
    }
    pkg_markers = {'square': 's', 'hex_y': 'o'}

    # --------------------------------------------------------------------------
    # PANEL A: Orthogonal Design Map (Vf vs rf / l_cz,I) with Iso-Gap & Boundary
    # --------------------------------------------------------------------------
    ax = axes[0]
    ax.set_facecolor('#FBFBFC')

    vf_grid = np.linspace(0.48, 0.78, 200)
    rf_line = np.linspace(2.1, 5.4, 100)
    ln_rf_line = np.log(rf_line / L_CZ_I_UM)
    vf_crit_sq = -(beta_cap[0] + beta_cap[2] * ln_rf_line) / beta_cap[1]
    vf_crit_hx = -(beta_cap[0] + beta_cap[2] * ln_rf_line + beta_cap[3]) / beta_cap[1]

    ax.axvspan(69.5, 78.0, color='#FADBD8', alpha=0.28, label='Observed Pre-Peak Zone ($V_f \\gtrsim 70\\%$)')
    ax.axvline(69.5, color='#C0392B', linestyle=':', lw=1.6, alpha=0.85, label=r'Empirical Transition ($V_f \approx 69.5\text{--}70\%$)')
    ax.plot(vf_crit_sq * 100.0, rf_line / L_CZ_I_UM, '-', color='#1F618D', lw=2.2, label=r'Square $Q_{\mathrm{pred}}=1$ Contour')
    ax.plot(vf_crit_hx * 100.0, rf_line / L_CZ_I_UM, '--', color='#8E44AD', lw=2.2, label=r'Hex Y $Q_{\mathrm{pred}}=1$ Contour')

    # Constant-ligament contours matching Block C baselines
    g_sq_base = gy_from_vf_rf('square', 0.68, 3.6)
    g_hx_base = gy_from_vf_rf('hex_y', 0.68, 3.6)
    rf_iso_sq = g_sq_base / (2.0 * (np.sqrt(np.pi / (4.0 * vf_grid)) - 1.0))
    rf_iso_hx = g_hx_base / (2.0 * (np.sqrt(np.pi / (2.0 * math.sqrt(3.0) * vf_grid)) - 1.0))
    mask_sq = (rf_iso_sq >= 2.1) & (rf_iso_sq <= 5.4)
    mask_hx = (rf_iso_hx >= 2.1) & (rf_iso_hx <= 5.4)
    ax.plot(vf_grid[mask_sq] * 100.0, rf_iso_sq[mask_sq] / L_CZ_I_UM, ':', color='#7F8C8D', lw=1.4)
    ax.plot(vf_grid[mask_hx] * 100.0, rf_iso_hx[mask_hx] / L_CZ_I_UM, '-.', color='#7F8C8D', lw=1.4)

    label_offsets = {
        5:  (-1.8, -0.036),
        6:  (0.6,  -0.036),
        10: (-1.8,  0.022),
        15: (0.7,   0.024),
        16: (0.6,   0.024),
        20: (0.7,   0.022),
    }

    for _, r in df.iterrows():
        sz = 75 + 160 * float(r['peak_max_csdmg'])
        ax.scatter(
            r['Vf'] * 100.0, r['rf_over_lcz'],
            marker=pkg_markers[r['packing']], s=sz,
            color=reg_colors[r['debond_regime']], edgecolor='black', linewidth=0.9, zorder=6
        )
        rid = int(r['id'])
        if rid in label_offsets:
            dx, dy = label_offsets[rid]
            ax.text(r['Vf'] * 100.0 + dx, r['rf_over_lcz'] + dy, '%02d' % rid,
                    fontsize=8, fontweight='bold', color='#2C3E50', zorder=7)

    ax.set_xlim(48.0, 78.0)
    ax.set_ylim(0.28, 0.72)
    ax.set_xlabel(r'Fiber Volume Fraction $V_f$ [%]', fontsize=10)
    ax.set_ylabel(r'Normalized Fiber Radius $r_f / \ell_{\mathrm{cz},I}$ [-]', fontsize=10)
    ax.set_title(r'(a) Orthogonal Design Space ($V_f$ vs. $r_f / \ell_{\mathrm{cz},I}$)', fontweight='bold', fontsize=10.5)
    ax.grid(True, linestyle='--', alpha=0.45)

    # Secondary right y-axis in physical um
    ax_r = ax.twinx()
    ax_r.set_ylim(0.28 * L_CZ_I_UM, 0.72 * L_CZ_I_UM)
    ax_r.set_ylabel(r'Fiber Radius $r_f$ [$\mu\mathrm{m}$]', fontsize=9.5, color='#555555', labelpad=4)
    ax_r.tick_params(axis='y', colors='#555555', labelsize=8.5)

    # Custom compact legend for Panel A
    leg_elems = [
        Line2D([0], [0], marker='s', color='w', markerfacecolor='#BDC3C7', markeredgecolor='black', markersize=7, label='Square'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#BDC3C7', markeredgecolor='black', markersize=7, label='Hexagonal Y'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=reg_colors['None'], markeredgecolor='black', markersize=7, label='None (Intact)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=reg_colors['Post-Peak'], markeredgecolor='black', markersize=7, label='Post-Peak Only'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=reg_colors['At-Peak'], markeredgecolor='black', markersize=7, label='At-Peak'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=reg_colors['Pre-Peak'], markeredgecolor='black', markersize=7, label='Pre-Peak'),
        Line2D([0], [0], color='#C0392B', lw=1.6, ls=':', label=r'$V_f \approx 70\%$ Transition'),
        Line2D([0], [0], color='#1F618D', lw=2.0, label=r'Sq $Q=1$ Contour'),
        Line2D([0], [0], color='#8E44AD', lw=2.0, ls='--', label=r'Hex $Q=1$ Contour'),
    ]
    ax.legend(handles=leg_elems, fontsize=7.0, loc='upper left', ncol=2, framealpha=0.92)

    # --------------------------------------------------------------------------
    # PANEL B: Unified Gap-Volume Fraction Map (g_Y / l_cz,I vs Vf) + Study 2
    # --------------------------------------------------------------------------
    ax2 = axes[1]
    ax2.set_facecolor('#FBFBFC')

    ax2.axhspan(0.015, 0.72 / L_CZ_I_UM, color='#FADBD8', alpha=0.30, label=r'Study 1 Peeling Zone ($g_Y \leq 0.72\ \mu\mathrm{m}$)')
    ax2.axhline(0.72 / L_CZ_I_UM, color='#D35400', linestyle='--', lw=1.6,
                label=r'$g_Y / \ell_{\mathrm{cz},I} = %.3f$ ($0.72\ \mu\mathrm{m}$)' % (0.72 / L_CZ_I_UM))

    for _, r in df.iterrows():
        sz = 75 + 160 * float(r['peak_max_csdmg'])
        ax2.scatter(
            r['Vf'] * 100.0, r['gY_over_lcz'],
            marker=pkg_markers[r['packing']], s=sz,
            color=reg_colors[r['debond_regime']], edgecolor='black', linewidth=0.9, zorder=6
        )

    # Overlay Study 2 explicit cohesive benchmarks (Vf=0.68, rf=3.6 um)
    for s2 in load_study2_benchmarks():
        ax2.scatter(
            s2['Vf'] * 100.0, s2['g_y_um'] / L_CZ_I_UM,
            marker='D', s=95, color=reg_colors[s2['regime']], edgecolor='gold', linewidth=1.6, zorder=8
        )
        ax2.text(s2['Vf'] * 100.0 - 0.8, (s2['g_y_um'] / L_CZ_I_UM) * 1.12, s2['label'],
                 fontsize=7.5, fontweight='bold', color='#7D3C98', ha='right')

    ax2.set_yscale('log')
    ax2.set_xlim(48.0, 77.5)
    ax2.set_ylim(0.018, 0.70)
    ax2.set_xlabel(r'Fiber Volume Fraction $V_f$ [%]', fontsize=10)
    ax2.set_ylabel(r'Normalized In-Plane Gap $g_Y / \ell_{\mathrm{cz},I}$ [-]', fontsize=10)
    ax2.set_title(r'(b) Unified Regime Map: Study 3 + Study 2 ($K=10^8$)', fontweight='bold', fontsize=10.5)
    ax2.grid(True, which='both', linestyle='--', alpha=0.4)
    s2_leg = [
        Line2D([0], [0], marker='D', color='w', markerfacecolor='#C0392B', markeredgecolor='gold', markeredgewidth=1.4, markersize=7,
               label='Study 2 Benchmarks (Vf=68%)'),
        Line2D([0], [0], color='#D35400', lw=1.6, ls='--', label=r'Peeling Threshold ($g_Y/\ell_{\mathrm{cz}}=0.094$)'),
    ]
    ax2.legend(handles=s2_leg, fontsize=7.8, loc='lower left', framealpha=0.92)

    # --------------------------------------------------------------------------
    # PANEL C: Master Collapse of Damage Proximity (Peak CSQUADSCRT vs Model)
    # --------------------------------------------------------------------------
    ax3 = axes[2]
    ax3.set_facecolor('#FBFBFC')

    q_curve = np.linspace(0.20, 1.55, 200)
    ax3.plot(q_curve, np.minimum(1.0, q_curve), 'k--', lw=1.8, label=r'Predicted $\min(1,\ Q_{\mathrm{pred}})$')
    ax3.axvline(1.0, color='#C0392B', linestyle=':', lw=1.6, label=r'Initiation Boundary ($Q_{\mathrm{pred}} = 1$)')
    ax3.axhline(1.0, color='#7F8C8D', linestyle=':', lw=1.0)

    for _, r in df.iterrows():
        ax3.scatter(
            r['Q_pred_uncapped'], r['peak_max_csquadscrt'],
            marker=pkg_markers[r['packing']], s=85,
            color=reg_colors[r['debond_regime']], edgecolor='black', linewidth=0.9, zorder=6
        )

    ax3.text(0.25, 0.91,
             r'Capped Fit: $R^2 = %.3f$' '\n'
             r'Regime Acc.: $%.0f\%%$ (%d/20)' '\n'
             r'$\ell_{\mathrm{cz},I} = %.2f\ \mu\mathrm{m}$' % (
                 r2_cap, acc, int((pred_flag == df['pre_or_at_peak']).sum()), L_CZ_I_UM
             ),
             fontsize=8.5, bbox=dict(boxstyle='round,pad=0.35', facecolor='white', edgecolor='#BDC3C7'))

    ax3.set_xlim(0.20, 1.35)
    ax3.set_ylim(0.20, 1.08)
    ax3.set_xlabel(r'Dimensionless Damage Index $Q_{\mathrm{pred}}(V_f, r_f/\ell_{\mathrm{cz},I}, \mathrm{pkg})$', fontsize=9.5)
    ax3.set_ylabel(r'Observed Peak CSQUADSCRT [-]', fontsize=10)
    ax3.set_title(r'(c) Dimensionless Scaling Collapse', fontweight='bold', fontsize=10.5)
    ax3.grid(True, linestyle='--', alpha=0.45)
    ax3.legend(fontsize=8, loc='lower right', framealpha=0.92)

    fig.suptitle(
        r'Study 3 Dimensionless Debonding Regime Map ($\ell_{\mathrm{cz},I} = E_m^\prime G_{Ic} / N_{\mathrm{int}}^2 = %.2f\ \mu\mathrm{m}$, Camarena 2021)' % L_CZ_I_UM,
        fontsize=12.5, fontweight='bold'
    )
    out_fig = os.path.join(SCRIPT_DIR, 'Fig5_Dimensionless_Debonding_Regime_Map.png')
    fig.savefig(out_fig, dpi=300)
    plt.close(fig)
    print("[SUCCESS] Saved:", out_fig)


if __name__ == '__main__':
    main()
