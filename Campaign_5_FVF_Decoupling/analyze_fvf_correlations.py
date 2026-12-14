# ==============================================================================
# Study 3 Statistical Attribution & Correlation Analyzer
#
# Quantifies which physical parameter (Vf, rf, g_min / g_Y, packing) governs
# each mechanical & damage response across Blocks A, B, and C:
#   1. Collinearity / VIF reduction: Block A alone vs. Pooled Blocks A + B + C
#   2. Bivariate Pearson (r) & Spearman rank (rho) correlations
#   3. Standardized Multiple Regression (beta*), Partial Correlations (r_part),
#      and Unique Variance Explained (Delta R^2 = R^2_full - R^2_without_j)
#   4. Controlled Pairwise Contrasts (Block B vs C at fixed rf; Block C at fixed g)
#
# Outputs (written inside 3_FVF_Sensitivity/):
#   - study3_correlation_summary.csv
#   - study3_controlled_contrasts.csv
#   - STUDY3_CORRELATION_REPORT.md
#   - Fig3_Parameter_Attribution_Heatmap.png
#   - Fig4_Bivariate_vs_Partial_Attribution.png
#
# Usage:
#   python analyze_fvf_correlations.py
# ==============================================================================

import os
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else os.getcwd()
CSV_PATH = os.path.join(SCRIPT_DIR, 'study3_results_summary.csv')

plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['mathtext.fontset'] = 'dejavusans'

OUTPUT_SPECS = [
    ('bonded_E_GPa',         'Bonded $E_{xx}$ [GPa]'),
    ('cohesive_E_GPa',       'Cohesive $E_{xx}$ [GPa]'),
    ('bonded_peak_MPa',      'Bonded Peak $\\sigma_{\\mathrm{pk}}$ [MPa]'),
    ('cohesive_peak_MPa',    'Cohesive Peak $\\sigma_{\\mathrm{pk}}$ [MPa]'),
    ('knockdown_MPa',        'Peak Knockdown $\\Delta\\sigma$ [MPa]'),
    ('peak_max_csquadscrt',  'Peak CSQUADSCRT [-]'),
    ('peak_max_csdmg',       'Peak CSDMG [-]'),
    ('csquadscrt_onset_MPa', 'Debond Onset $\\sigma_{\\mathrm{init}}$ [MPa]'),
]

INPUT_LABELS = {
    'Vf': r'$V_f$',
    'rf_um': r'$r_f$',
    'g_y_um': r'$g_Y$',
    'is_hex': 'Packing (Hex)',
}


def has_block(blocks_str, target):
    return target in str(blocks_str).split('+')


def safe_pearson(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def safe_spearman(x, y):
    x = pd.Series(x).rank(method='average').to_numpy(dtype=float)
    y = pd.Series(y).rank(method='average').to_numpy(dtype=float)
    return safe_pearson(x, y)


def ols_fit(X, y):
    """Fits OLS with intercept; returns beta (without intercept), y_hat, R^2."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n, p = X.shape
    Xd = np.column_stack([np.ones(n), X])
    coef, _, _, _ = np.linalg.lstsq(Xd, y, rcond=None)
    y_hat = Xd @ coef
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    ss_res = float(np.sum((y - y_hat) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-15 else np.nan
    return coef[1:], y_hat, r2


def compute_vif(df_sub, cols):
    """Computes Variance Inflation Factors for active predictors with nonzero variance."""
    active = [c for c in cols if df_sub[c].std() > 1e-12]
    vifs = {}
    for j, c in enumerate(active):
        others = [o for o in active if o != c]
        if not others:
            vifs[c] = 1.0
            continue
        _, _, r2 = ols_fit(df_sub[others].to_numpy(dtype=float), df_sub[c].to_numpy(dtype=float))
        if np.isnan(r2) or r2 >= 0.999999:
            vifs[c] = float('inf')
        else:
            vifs[c] = 1.0 / (1.0 - r2)
    return vifs


def partial_stats(df_sub, predictors, target):
    """
    Computes standardized regression coefficients (beta*), partial correlation
    (r_partial), unique variance contribution (Delta R^2), and full/adj R^2.
    """
    valid = df_sub[predictors + [target]].dropna()
    n = len(valid)
    active_preds = [c for c in predictors if valid[c].std() > 1e-12]
    p = len(active_preds)

    if n < p + 3 or valid[target].std() < 1e-12 or p == 0:
        return None

    # Standardize predictors and target (zero mean, unit std)
    Xz = np.column_stack([
        (valid[c].to_numpy(dtype=float) - valid[c].mean()) / valid[c].std(ddof=0)
        for c in active_preds
    ])
    yz = (valid[target].to_numpy(dtype=float) - valid[target].mean()) / valid[target].std(ddof=0)

    betas, _, r2_full = ols_fit(Xz, yz)
    adj_r2 = 1.0 - (1.0 - r2_full) * (n - 1) / max(1, (n - p - 1))

    per_pred = {}
    for j, c in enumerate(active_preds):
        other_idx = [k for k in range(p) if k != j]
        if other_idx:
            X_other = Xz[:, other_idx]
            _, y_hat_other, r2_reduced = ols_fit(X_other, yz)
            _, xj_hat_other, _ = ols_fit(X_other, Xz[:, j])
            res_y = yz - y_hat_other
            res_x = Xz[:, j] - xj_hat_other
            if np.std(res_y) < 1e-12:
                r_part = 0.0
            else:
                r_part = safe_pearson(res_x, res_y)
            delta_r2 = max(0.0, r2_full - r2_reduced)
        else:
            r_part = safe_pearson(Xz[:, j], yz)
            delta_r2 = r2_full

        per_pred[c] = {
            'pearson_r': safe_pearson(valid[c], valid[target]),
            'spearman_rho': safe_spearman(valid[c], valid[target]),
            'std_beta': float(betas[j]),
            'partial_r': r_part,
            'delta_r2': delta_r2,
        }

    return {
        'n': n,
        'r2_full': r2_full,
        'adj_r2': adj_r2,
        'predictors': per_pred,
    }


def compute_controlled_contrasts(df):
    """
    Extracts exact pairwise physical contrasts separating:
      1. Pure gap effect at fixed rf (Block B vs Block C at rf=2.5 and rf=5.0 um)
      2. Pure Vf + rf effect at fixed g_min (Block C extremes: rf=2.5 vs rf=5.0 um)
      3. Pure rf sweep at fixed Vf=0.68 (Block B extremes: rf=2.5 vs rf=5.0 um)
    """
    by_id = {str(r['id']).zfill(2): r for _, r in df.iterrows()}
    pairs = [
        ('Pure Gap (Sq, rf=2.5 um)',    '07', '09', 'Block B -> C at fixed rf=2.5 um (g_Y: 0.374 -> 0.538 um)'),
        ('Pure Gap (Sq, rf=5.0 um)',    '10', '08', 'Block C -> B at fixed rf=5.0 um (g_Y: 0.538 -> 0.747 um)'),
        ('Pure Gap (HexY, rf=2.5 um)',  '17', '19', 'Block B -> C at fixed rf=2.5 um (g_Y: 0.774 -> 1.115 um)'),
        ('Pure Gap (HexY, rf=5.0 um)',  '20', '18', 'Block C -> B at fixed rf=5.0 um (g_Y: 1.115 -> 1.548 um)'),
        ('Fixed Gap (Sq, g=0.538 um)',  '09', '10', 'Block C across rf=2.5->5.0 um (Vf: 64.0%->70.7%, g fixed)'),
        ('Fixed Gap (HexY, g=1.115um)', '19', '20', 'Block C across rf=2.5->5.0 um (Vf: 60.6%->73.4%, g fixed)'),
        ('Fixed Vf=0.68 (Sq)',          '07', '08', 'Block B across rf=2.5->5.0 um (Vf=68% fixed, g: 0.374->0.747)'),
        ('Fixed Vf=0.68 (HexY)',        '17', '18', 'Block B across rf=2.5->5.0 um (Vf=68% fixed, g: 0.774->1.548)'),
    ]

    rows = []
    for label, id_a, id_b, desc in pairs:
        if id_a not in by_id or id_b not in by_id:
            continue
        ra, rb = by_id[id_a], by_id[id_b]
        row = {
            'contrast': label,
            'id_from': id_a,
            'id_to': id_b,
            'description': desc,
            'd_Vf': round(float(rb['Vf'] - ra['Vf']), 5),
            'd_rf_um': round(float(rb['rf_um'] - ra['rf_um']), 3),
            'd_g_y_um': round(float(rb['g_y_um'] - ra['g_y_um']), 4),
        }
        for col, _ in OUTPUT_SPECS:
            va, vb = ra.get(col, np.nan), rb.get(col, np.nan)
            if pd.notna(va) and pd.notna(vb):
                row['d_' + col] = round(float(vb - va), 4)
            else:
                row['d_' + col] = ''
        rows.append(row)
    return pd.DataFrame(rows)


def plot_attribution_heatmap(corr_df):
    """Generates Fig3: Partial Correlation Heatmap + Unique Variance (Delta R^2) Breakdown."""
    pooled = corr_df[corr_df['scope'] == 'pooled'].copy()
    if pooled.empty:
        return

    outputs = [o[0] for o in OUTPUT_SPECS if o[0] in pooled['output'].values]
    out_labels = [dict(OUTPUT_SPECS)[o] for o in outputs]
    inputs = ['Vf', 'rf_um', 'g_y_um', 'is_hex']
    in_labels = [INPUT_LABELS[i] for i in inputs]

    mat_part = np.full((len(outputs), len(inputs)), np.nan)
    mat_dr2 = np.zeros((len(outputs), len(inputs)))
    r2_full_vec = np.zeros(len(outputs))

    for i_out, out_col in enumerate(outputs):
        sub = pooled[pooled['output'] == out_col]
        if sub.empty:
            continue
        r2_full_vec[i_out] = sub['r2_full'].iloc[0]
        for j_in, in_col in enumerate(inputs):
            row = sub[sub['predictor'] == in_col]
            if not row.empty:
                mat_part[i_out, j_in] = row['partial_r'].iloc[0]
                mat_dr2[i_out, j_in] = row['delta_r2'].iloc[0]

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.8), dpi=300,
                             gridspec_kw={'width_ratios': [1.25, 1.0]})
    fig.subplots_adjust(left=0.21, right=0.97, top=0.86, bottom=0.14, wspace=0.25)

    # Panel A: Partial Correlation Heatmap
    ax = axes[0]
    cmap = plt.cm.RdBu_r
    im = ax.imshow(mat_part, cmap=cmap, vmin=-1.0, vmax=1.0, aspect='auto')
    ax.set_xticks(range(len(inputs)))
    ax.set_xticklabels(in_labels, fontsize=10, fontweight='bold')
    ax.set_yticks(range(len(outputs)))
    ax.set_yticklabels(out_labels, fontsize=9.5)
    ax.set_title(r'(a) Partial Correlation $r_{\mathrm{partial}}$ (Controlling for Other Inputs)',
                 fontsize=11, fontweight='bold', pad=10)

    for i in range(len(outputs)):
        for j in range(len(inputs)):
            val = mat_part[i, j]
            if np.isnan(val):
                txt = 'N/A'
                col = '#555555'
            else:
                txt = '%+.2f' % val
                col = 'white' if abs(val) > 0.55 else 'black'
            ax.text(j, i, txt, ha='center', va='center', color=col, fontsize=9.5, fontweight='bold')

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r'Partial Correlation $r_{\mathrm{partial}}$', fontsize=9.5)

    # Panel B: Unique Variance Explained (Delta R^2) + Shared/Total R^2
    ax2 = axes[1]
    y_pos = np.arange(len(outputs))
    pred_colors = ['#1F618D', '#27AE60', '#D35400', '#8E44AD']
    left = np.zeros(len(outputs))
    for j_in, in_col in enumerate(inputs):
        vals = mat_dr2[:, j_in]
        ax2.barh(y_pos, vals, left=left, height=0.62, color=pred_colors[j_in],
                 alpha=0.88, edgecolor='white', label=in_labels[j_in])
        left += vals

    # Show shared variance up to R^2_full
    shared = np.maximum(0.0, r2_full_vec - left)
    ax2.barh(y_pos, shared, left=left, height=0.62, color='#BDC3C7',
             alpha=0.7, edgecolor='white', hatch='///', label='Shared / Collinear $R^2$')

    for i in range(len(outputs)):
        tot = r2_full_vec[i]
        if tot > 0:
            ax2.text(min(1.03, tot + 0.015), i, r'$R^2=%.2f$' % tot,
                     va='center', ha='left', fontsize=8.5, color='#2C3E50')

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([''] * len(outputs))
    ax2.invert_yaxis()
    ax2.set_xlim(0.0, 1.15)
    ax2.set_xlabel(r'Variance Explained ($\Delta R^2$ Unique Contribution & Total $R^2$)', fontsize=9.5)
    ax2.set_title(r'(b) Unique Variance Attribution ($\Delta R^2$)', fontsize=11, fontweight='bold', pad=10)
    ax2.grid(True, axis='x', linestyle='--', alpha=0.45)
    ax2.legend(fontsize=8, loc='lower right')

    fig.suptitle('Study 3 Parameter Attribution: Which Variable Drives Which Response? (Blocks A + B + C)',
                 fontsize=13, fontweight='bold')
    out_path = os.path.join(SCRIPT_DIR, 'Fig3_Parameter_Attribution_Heatmap.png')
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print('[SUCCESS] Saved:', out_path)


def plot_bivariate_vs_partial(corr_df):
    """Generates Fig4: Naive Bivariate r vs True Partial r_partial for key outputs."""
    pooled = corr_df[corr_df['scope'] == 'pooled'].copy()
    key_outputs = ['bonded_E_GPa', 'cohesive_peak_MPa', 'knockdown_MPa', 'peak_max_csquadscrt']
    present = [o for o in key_outputs if o in pooled['output'].values]
    if not present:
        return

    inputs = ['Vf', 'rf_um', 'g_y_um']
    fig, axes = plt.subplots(1, len(present), figsize=(4.6 * len(present), 4.8), dpi=300, sharey=True)
    if len(present) == 1:
        axes = [axes]
    fig.subplots_adjust(left=0.07, right=0.98, top=0.80, bottom=0.16, wspace=0.16)

    out_titles = dict(OUTPUT_SPECS)
    x = np.arange(len(inputs))
    w = 0.34

    for ax, out_col in zip(axes, present):
        sub = pooled[pooled['output'] == out_col]
        biv = [float(sub[sub['predictor'] == c]['pearson_r'].iloc[0]) for c in inputs]
        prt = [float(sub[sub['predictor'] == c]['partial_r'].iloc[0]) for c in inputs]

        ax.bar(x - w / 2, biv, width=w, color='#95A5A6', edgecolor='black', linewidth=0.6, label='Bivariate Pearson $r$')
        ax.bar(x + w / 2, prt, width=w, color='#2980B9', edgecolor='black', linewidth=0.6, label='Partial $r$ (Decoupled)')
        ax.axhline(0.0, color='black', linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([INPUT_LABELS[c] for c in inputs], fontsize=10, fontweight='bold')
        ax.set_ylim(-1.08, 1.08)
        ax.set_title(out_titles.get(out_col, out_col), fontsize=10, fontweight='bold')
        ax.grid(True, axis='y', linestyle='--', alpha=0.45)

    axes[0].set_ylabel('Correlation Coefficient [-]', fontsize=10)
    axes[0].legend(fontsize=8, loc='best')
    fig.suptitle(r'Decoupling Effect: Naive Bivariate $r$ vs. Confounder-Controlled Partial $r$',
                 fontsize=12.5, fontweight='bold')
    out_path = os.path.join(SCRIPT_DIR, 'Fig4_Bivariate_vs_Partial_Attribution.png')
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print('[SUCCESS] Saved:', out_path)


def write_markdown_report(vif_a, vif_pool, corr_df, contrast_df):
    md_path = os.path.join(SCRIPT_DIR, 'STUDY3_CORRELATION_REPORT.md')
    lines = [
        '# Study 3 Statistical Correlation & Parameter Attribution Report',
        '',
        '## 1. Collinearity Check (VIF): Why Blocks B & C Are Required',
        '',
        '| Scope | `VIF(Vf)` | `VIF(rf_um)` | `VIF(g_y_um)` | Interpretation |',
        '| :--- | :---: | :---: | :---: | :--- |',
        '| **Block A Only (Square, fixed $r_f$)** | %.1f | N/A | %.1f | Severe $V_f$–$g_Y$ collinearity |' % (
            vif_a.get('Vf', float('nan')), vif_a.get('g_y_um', float('nan'))
        ),
        '| **Pooled Blocks A + B + C** | %.2f | %.2f | %.2f | Collinearity broken; effects separable |' % (
            vif_pool.get('Vf', float('nan')), vif_pool.get('rf_um', float('nan')), vif_pool.get('g_y_um', float('nan'))
        ),
        '',
        '## 2. Pooled Standardized Attribution (`Vf`, `rf_um`, `g_y_um`, `is_hex`)',
        '',
        '| Output Metric | $N$ | Full $R^2$ | Dominant Driver | Partial $r$ | Unique $\\Delta R^2$ | Std. $\\beta^*$ | Bivariate $r$ | Spearman $\\rho$ |',
        '| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |',
    ]

    pooled = corr_df[corr_df['scope'] == 'pooled']
    for out_col, label in OUTPUT_SPECS:
        sub = pooled[pooled['output'] == out_col]
        if sub.empty:
            continue
        best = sub.loc[sub['partial_r'].abs().idxmax()]
        lines.append(
            '| %s | %d | %.3f | `%s` | %+.3f | %.3f | %+.3f | %+.3f | %+.3f |' % (
                label, int(best['n']), best['r2_full'], best['predictor'],
                best['partial_r'], best['delta_r2'], best['std_beta'],
                best['pearson_r'], best['spearman_rho']
            )
        )

    if not contrast_df.empty:
        lines.extend([
            '',
            '## 3. Controlled Pairwise Contrasts',
            '',
            '| Contrast | $\\Delta V_f$ | $\\Delta r_f$ [um] | $\\Delta g_Y$ [um] | $\\Delta\\sigma_{\\mathrm{pk,coh}}$ [MPa] | $\\Delta(\\mathrm{KD})$ [MPa] | $\\Delta\\mathrm{CSQUADSCRT}_{\\mathrm{pk}}$ |',
            '| :--- | :---: | :---: | :---: | :---: | :---: | :---: |',
        ])
        for _, r in contrast_df.iterrows():
            lines.append(
                '| %s | %+.4f | %+.1f | %+.3f | %s | %s | %s |' % (
                    r['contrast'], r['d_Vf'], r['d_rf_um'], r['d_g_y_um'],
                    str(r.get('d_cohesive_peak_MPa', '')),
                    str(r.get('d_knockdown_MPa', '')),
                    str(r.get('d_peak_max_csquadscrt', '')),
                )
            )

    with open(md_path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('[SUCCESS] Saved:', md_path)


def main():
    if not os.path.exists(CSV_PATH):
        raise IOError("Summary CSV not found (run 'abaqus python extract_fvf_results.py' first): %s" % CSV_PATH)

    df = pd.read_csv(CSV_PATH)
    df['is_hex'] = (df['packing'] == 'hex_y').astype(float)

    num_cols = ['Vf', 'rf_um', 'g_y_um', 'g_min_um', 'is_hex'] + [o[0] for o in OUTPUT_SPECS]
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')

    # 1. Collinearity diagnostic (Block A Square vs Pooled A+B+C)
    df_a_sq = df[df['blocks'].apply(lambda s: has_block(s, 'A')) & (df['packing'] == 'square')]
    vif_a = compute_vif(df_a_sq, ['Vf', 'rf_um', 'g_y_um'])
    vif_pool = compute_vif(df, ['Vf', 'rf_um', 'g_y_um', 'is_hex'])
    print("\n[VIF] Block A Square only:", vif_a)
    print("[VIF] Pooled A + B + C:   ", vif_pool)

    # Check if any solved ODB outputs exist yet
    available_outputs = [c for c, _ in OUTPUT_SPECS if c in df.columns and df[c].notna().sum() >= 6]
    if not available_outputs:
        print("\n[NOTICE] Fewer than 6 solved ODB rows in study3_results_summary.csv yet.")
        print("         Run 'abaqus python extract_fvf_results.py' once HPC ODBs arrive,")
        print("         then re-run 'python analyze_fvf_correlations.py'.")
        return

    # 2. Regression & Partial Correlation across scopes
    scopes = [
        ('pooled', df, ['Vf', 'rf_um', 'g_y_um', 'is_hex']),
        ('square', df[df['packing'] == 'square'], ['Vf', 'rf_um', 'g_y_um']),
        ('hex_y',  df[df['packing'] == 'hex_y'],  ['Vf', 'rf_um', 'g_y_um']),
    ]

    corr_rows = []
    for scope_name, sub_df, preds in scopes:
        for out_col, _ in OUTPUT_SPECS:
            if out_col not in sub_df.columns:
                continue
            res = partial_stats(sub_df, preds, out_col)
            if res is None:
                continue
            for pred_name, pstats in res['predictors'].items():
                corr_rows.append({
                    'scope': scope_name,
                    'output': out_col,
                    'n': res['n'],
                    'r2_full': round(res['r2_full'], 4),
                    'adj_r2': round(res['adj_r2'], 4),
                    'predictor': pred_name,
                    'pearson_r': round(pstats['pearson_r'], 4) if not np.isnan(pstats['pearson_r']) else np.nan,
                    'spearman_rho': round(pstats['spearman_rho'], 4) if not np.isnan(pstats['spearman_rho']) else np.nan,
                    'std_beta': round(pstats['std_beta'], 4),
                    'partial_r': round(pstats['partial_r'], 4) if not np.isnan(pstats['partial_r']) else np.nan,
                    'delta_r2': round(pstats['delta_r2'], 4),
                })

    corr_df = pd.DataFrame(corr_rows)
    corr_csv = os.path.join(SCRIPT_DIR, 'study3_correlation_summary.csv')
    corr_df.to_csv(corr_csv, index=False)
    print("[SUCCESS] Saved:", corr_csv)

    # 3. Controlled pairwise contrasts
    contrast_df = compute_controlled_contrasts(df)
    contrast_csv = os.path.join(SCRIPT_DIR, 'study3_controlled_contrasts.csv')
    contrast_df.to_csv(contrast_csv, index=False)
    print("[SUCCESS] Saved:", contrast_csv)

    # 4. Report & Plots
    write_markdown_report(vif_a, vif_pool, corr_df, contrast_df)
    plot_attribution_heatmap(corr_df)
    plot_bivariate_vs_partial(corr_df)


if __name__ == '__main__':
    main()
