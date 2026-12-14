"""
analyze_tractions_vs_fiber_distance.py

Investigation of the correlation between fiber/matrix interfacial tractions 
(normal peeling/compression t_n and shear tau_s) and the minimum inter-fiber 
distances (matrix ligament thickness d_min) across different fiber packings:
  1. Circular Square (Vf = 0.68, r = 3.6 um, d_min = 0.538 um)
  2. Circular Diamond (Vf = 0.68, r = 3.6 um, d_min = 0.538 um)
  3. Circular Hexagonal (Config Y & Z, Vf = 0.68, r = 3.6 um, d_min = 1.115 um)
  4. Trilobal Triangular (Config Y & Z, Vf = 0.68, A_t = 40.715 um^2, d_min = 0.171 um)
  5. Trilobal Hexagonal (Config Y & Z, Vf = 0.68, A_t = 40.715 um^2, d_min = 0.170 um)
  6. Triangular Triangular (Config Y & Z, Vf = 0.68, A_t = 40.715 um^2, d_min = 1.051 um)

Generates:
  - Multi_Packing_Tractions_vs_Distance.csv
  - tractions_distance_correlation_metrics.csv
  - Fig3_InterFiber_Distance_vs_Shear_Traction.png
  - Fig4_InterFiber_Distance_vs_Normal_Tractions.png
  - Fig5_Interfacial_Stress_Triaxiality_and_Ratio_vs_Distance.png
  - Fig6_Spatial_Traction_Profiles_Comparative_Peak.png
"""

import os
import glob
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({
    'font.size': 11,
    'font.family': 'sans-serif',
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 10,
    'figure.titlesize': 14,
    'lines.linewidth': 2.0,
    'lines.markersize': 7.5
})

# Artifact directories
ARTIFACT_DIRS = [
    r'C:\Users\reneh\Documents\AU (Local)\4th Semester\Rene_Hamrak_Master_Thesis\4_Results_Comparison',
    r'C:\Users\reneh\.gemini\antigravity\brain\0303bf0a-60b3-418a-bc0f-c28b8587680d',
    r'C:\Users\reneh\.gemini\antigravity-ide\brain\0303bf0a-60b3-418a-bc0f-c28b8587680d'
]

# Standard styling and dodging for the 6 configuration series
SERIES_STYLE = {
    'Circ-Square (Y)': {
        'color': '#1f77b4',
        'marker': 's',
        'dodge': -0.025,
        'name': 'Circ Square (Y)',
        'd_min': 0.5378,
        'label': r'Circ Square (Y) [$d_{\min} = 0.54\,\mu\mathrm{m}$]'
    },
    'Circ-Diamond (Y)': {
        'color': '#2ca02c',
        'marker': 'D',
        'dodge': +0.025,
        'name': 'Circ Diamond (Y)',
        'd_min': 0.5378,
        'label': r'Circ Diamond (Y) [$d_{\min} = 0.54\,\mu\mathrm{m}$]'
    },
    'Circ-Hexagonal (Y)': {
        'color': '#ff7f0e',
        'marker': 'o',
        'dodge': -0.030,
        'name': 'Circ Hexagonal (Config Y)',
        'd_min': 1.1149,
        'label': r'Circ Hexagonal (Y) [$d_{\min} = 1.11\,\mu\mathrm{m}$]'
    },
    'Circ-Hexagonal (Z)': {
        'color': '#d62728',
        'marker': '^',
        'dodge': +0.030,
        'name': 'Circ Hexagonal (Config Z)',
        'd_min': 1.1149,
        'label': r'Circ Hexagonal (Z) [$d_{\min} = 1.11\,\mu\mathrm{m}$]'
    },
    'Tril-Triangular (Y)': {
        'color': '#9467bd',
        'marker': 'v',
        'dodge': -0.024,
        'name': 'Trilobal Triangular (Config Y)',
        'd_min': 0.1709,
        'label': r'Tril Triangular (Y) [$d_{\min} = 0.17\,\mu\mathrm{m}$]'
    },
    'Tril-Hexagonal (Y)': {
        'color': '#17becf',
        'marker': 'h',
        'dodge': -0.008,
        'name': 'Trilobal Hexagonal (Config Y)',
        'd_min': 0.1701,
        'label': r'Tril Hexagonal (Y) [$d_{\min} = 0.17\,\mu\mathrm{m}$]'
    },
    'Tril-Hexagonal (Z)': {
        'color': '#bcbd22',
        'marker': 'X',
        'dodge': +0.008,
        'name': 'Trilobal Hexagonal (Config Z)',
        'd_min': 0.1701,
        'label': r'Tril Hexagonal (Z) [$d_{\min} = 0.17\,\mu\mathrm{m}$]'
    },
    'Tril-Triangular (Z)': {
        'color': '#8c564b',
        'marker': 'p',
        'dodge': +0.024,
        'name': 'Trilobal Triangular (Config Z)',
        'd_min': 0.1709,
        'label': r'Tril Triangular (Z) [$d_{\min} = 0.17\,\mu\mathrm{m}$]'
    },
    'Tria-Triangular (Y)': {
        'color': '#e377c2',
        'marker': '<',
        'dodge': -0.024,
        'name': 'Triangular Triangular (Config Y)',
        'd_min': 1.0511,
        'label': r'Tria Triangular (Y) [$d_{\min} = 1.05\,\mu\mathrm{m}$]'
    },
    'Tria-Triangular (Z)': {
        'color': '#4a148c',
        'marker': '>',
        'dodge': +0.024,
        'name': 'Triangular Triangular (Config Z)',
        'd_min': 1.0511,
        'label': r'Tria Triangular (Z) [$d_{\min} = 1.05\,\mu\mathrm{m}$]'
    },
    'Tria-Hexagonal (Y)': {
        'color': '#008080',
        'marker': 'P',
        'dodge': -0.010,
        'name': 'Triangular Hexagonal (Config Y)',
        'd_min': 1.0511,
        'label': r'Tria Hexagonal (Y) [$d_{\min} = 1.05\,\mu\mathrm{m}$]'
    },
    'Tria-Hexagonal (Z)': {
        'color': '#2e7d32',
        'marker': '*',
        'dodge': +0.010,
        'name': 'Triangular Hexagonal (Config Z)',
        'd_min': 1.0511,
        'label': r'Tria Hexagonal (Z) [$d_{\min} = 1.05\,\mu\mathrm{m}$]'
    }
}

def save_dual(fig, filename, out_dir):
    """Save figure to local workspace and artifact directories."""
    os.makedirs(out_dir, exist_ok=True)
    local_path = os.path.join(out_dir, filename)
    fig.savefig(local_path, dpi=300, bbox_inches='tight')
    print("Saved: %s" % local_path)
    
    for art_dir in ARTIFACT_DIRS:
        if os.path.exists(art_dir) and os.path.abspath(art_dir) != os.path.abspath(out_dir):
            art_path = os.path.join(art_dir, filename)
            fig.savefig(art_path, dpi=300, bbox_inches='tight')
            print("Saved to artifacts: %s" % art_path)

def load_all_data():
    base_dir = r'c:\Users\reneh\Documents\AU (Local)\4th Semester\Rene_Hamrak_Master_Thesis'
    
    sources = [
        {
            'Family': 'Circular Square',
            'Packing': 'Square',
            'Shape': 'Circular',
            'd_min_um': 0.5378,
            'r_eq_um': 3.60,
            'ligament_angle_deg': '0° / 90°',
            'path': os.path.join(base_dir, r'1_Circular_R&D\Circular_Square\3_Comparison_Model\interface_tractions_summary.csv')
        },
        {
            'Family': 'Circular Diamond',
            'Packing': 'Diamond',
            'Shape': 'Circular',
            'd_min_um': 0.5378,
            'r_eq_um': 3.60,
            'ligament_angle_deg': '45° / 135°',
            'path': os.path.join(base_dir, r'1_Circular_R&D\Circular_Diamond\3_Comparison_Model\interface_tractions_summary.csv')
        },
        {
            'Family': 'Circular Hexagonal',
            'Packing': 'Hexagonal',
            'Shape': 'Circular',
            'd_min_um': 1.1149,
            'r_eq_um': 3.60,
            'ligament_angle_deg': '30° / 90° (Y) | 0° / 60° (Z)',
            'path': os.path.join(base_dir, r'1_Circular_R&D\Circular_Hexagonal\3_Comparison_Model\interface_tractions_summary.csv')
        },
        {
            'Family': 'Trilobal Triangular',
            'Packing': 'Triangular',
            'Shape': 'Trilobal',
            'd_min_um': 0.1709,
            'r_eq_um': 3.60,
            'ligament_angle_deg': 'Protruding Lobes (30° / 90°)',
            'path': os.path.join(base_dir, r'2_Non_Circular\Trilobal_Triangular\2_Comparison_model\interface_tractions_summary.csv')
        },
        {
            'Family': 'Trilobal Hexagonal',
            'Packing': 'Hexagonal',
            'Shape': 'Trilobal',
            'd_min_um': 0.1701,
            'r_eq_um': 3.60,
            'ligament_angle_deg': 'Intermeshed Lobes (0° / 60° / 120°)',
            'path': os.path.join(base_dir, r'2_Non_Circular\Trilobal_Hexagonal\2_Comparison_model\interface_tractions_summary.csv')
        },
        {
            'Family': 'Triangular Triangular',
            'Packing': 'Triangular',
            'Shape': 'Triangular',
            'd_min_um': 1.0511,
            'r_eq_um': 3.60,
            'ligament_angle_deg': '30° / 90° (Tips & Flats)',
            'path': os.path.join(base_dir, r'2_Non_Circular\Triangular_Triangular\2_Comparison_model\interface_tractions_summary.csv')
        },
        {
            'Family': 'Triangular Hexagonal',
            'Packing': 'Hexagonal',
            'Shape': 'Triangular',
            'd_min_um': 1.0511,
            'r_eq_um': 3.60,
            'ligament_angle_deg': '30° / 90° (Tips & Flats)',
            'path': os.path.join(base_dir, r'2_Non_Circular\Triangular_Hexagonal\2_Comparison_model\interface_tractions_summary.csv')
        }
    ]
    
    dfs = []
    for s in sources:
        if not os.path.exists(s['path']):
            print("[WARN] Summary file not found: %s" % s['path'])
            continue
        df = pd.read_csv(s['path'])
        df['Family'] = s['Family']
        df['Packing'] = s['Packing']
        df['Shape'] = s['Shape']
        df['d_min_um'] = s['d_min_um']
        df['r_eq_um'] = s['r_eq_um']
        df['d_min_norm'] = s['d_min_um'] / s['r_eq_um']
        df['Ligament_Orientation'] = s['ligament_angle_deg']
        
        # Standardize Orient
        if 'Config' in df.columns and 'Orient' not in df.columns:
            df['Orient'] = df['Config']
        elif 'Orient' not in df.columns:
            df['Orient'] = 'Y'
            
        dfs.append(df)
        
    all_df = pd.concat(dfs, ignore_index=True)
    
    # Derived quantities
    all_df['Abs_Tn_Compression_MPa'] = all_df['Min_Tn_Compression_MPa'].abs()
    all_df['Max_Abs_Tn_MPa'] = np.maximum(all_df['Max_Tn_Tension_MPa'].abs(), all_df['Abs_Tn_Compression_MPa'])
    all_df['Triaxiality_Ratio'] = all_df['Max_Abs_Tn_MPa'] / (all_df['Max_Tau_s_MPa'] + 1e-6)
    
    # Label for plotting
    def make_label(row):
        fam = row['Family'].replace('Circular ', 'Circ-').replace('Trilobal ', 'Tril-').replace('Triangular ', 'Tria-')
        return "%s (%s)" % (fam, row['Orient'])
    all_df['Series_Label'] = all_df.apply(make_label, axis=1)
    
    return all_df

def compute_correlations(df, out_dir):
    """Compute Pearson and Spearman rank correlations for key parameters."""
    metrics = []
    
    subsets = [
        ('All Models (N=80)', df),
        ('Peak Capacity (Phi=0.5 deg, N=10)', df[df['Phi_deg'] == 0.5]),
        ('Low Misalignment (Phi=1.0 deg, N=10)', df[df['Phi_deg'] == 1.0]),
        ('Moderate Imperfection (Phi=3.0 deg, N=10)', df[df['Phi_deg'] == 3.0]),
        ('High Imperfection (Phi=5.0 deg, N=10)', df[df['Phi_deg'] == 5.0]),
        ('Extreme Imperfection (Phi=10.0 deg, N=10)', df[df['Phi_deg'] == 10.0]),
        ('Direct Normal-Pinched Models (Square-Y, Circ-Hexa-Z, Tril-Tria-Z, Tril-Hexa-Z, Tria-Tria-Z, N=40)', 
         df[((df['Family']=='Circular Square') & (df['Orient']=='Y')) |
            ((df['Family']=='Circular Hexagonal') & (df['Orient']=='Z')) |
            ((df['Family']=='Trilobal Triangular') & (df['Orient']=='Z')) |
            ((df['Family']=='Trilobal Hexagonal') & (df['Orient']=='Z')) |
            ((df['Family']=='Triangular Triangular') & (df['Orient']=='Z'))])
    ]
    
    targets = [
        ('Max_Tau_s_MPa', 'Peak Interfacial Resultant Shear Traction'),
        ('Max_Tn_Tension_MPa', 'Peak Interfacial Normal Tensile Peeling Traction'),
        ('Abs_Tn_Compression_MPa', 'Peak Interfacial Normal Compressive Pinching Traction'),
        ('Triaxiality_Ratio', 'Interfacial Traction Ratio |t_n| / tau_s'),
        ('Peak_Stress_MPa', 'Macroscopic Compressive Strength')
    ]
    
    for sub_name, sub_df in subsets:
        if len(sub_df) < 3:
            continue
        for col, col_name in targets:
            s_clean = sub_df[['d_min_um', col]].dropna()
            if len(s_clean) < 3:
                continue
            r = s_clean['d_min_um'].corr(s_clean[col])
            rho = s_clean['d_min_um'].rank().corr(s_clean[col].rank())
            metrics.append({
                'Regime_Subset': sub_name,
                'Sample_Count': len(s_clean),
                'Target_Variable': col,
                'Description': col_name,
                'Pearson_r': round(r, 4),
                'Spearman_rho': round(rho, 4)
            })
            
    m_df = pd.DataFrame(metrics)
    csv_path = os.path.join(out_dir, 'tractions_distance_correlation_metrics.csv')
    m_df.to_csv(csv_path, index=False)
    print("Saved correlation metrics: %s" % csv_path)
    return m_df

# ==============================================================================
# FIGURE 1: Resultant Shear Traction vs Phi_0 and vs Inter-Fiber Distance
# ==============================================================================
def plot_shear_correlation(df, out_dir):
    """Figure 1: Dual-panel showing Shear Traction evolution with phi_0 and correlation with d_min."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.8))
    
    # ---------------------------------------------------------
    # Panel (a): Tau_s vs Misalignment Angle Phi_0
    # ---------------------------------------------------------
    for s_name, st in SERIES_STYLE.items():
        sub = df[df['Series_Label'] == s_name].sort_values('Phi_deg')
        if sub.empty:
            continue
        ax1.plot(sub['Phi_deg'], sub['Max_Tau_s_MPa'], 
                 color=st['color'], marker=st['marker'], 
                 label=st['label'], linewidth=2.0, markersize=8, 
                 markeredgecolor='k', markeredgewidth=0.6, alpha=0.9)
        
    ax1.axhline(51.96, color='red', linestyle='-.', linewidth=1.8, 
                label=r'Matrix Shear Yield Limit $\tau_y \approx 52$ MPa')
    
    ax1.set_xlabel(r'Initial Fiber Misalignment Angle $\phi_0\;[^\circ]$')
    ax1.set_ylabel(r'Peak Resultant Shear Traction $\tau_{s,\max}\;[\mathrm{MPa}]$')
    ax1.set_title(r'(a) Shear Traction Evolution with Fiber Misalignment $\phi_0$', fontweight='bold', pad=10)
    ax1.set_xlim(0.0, 10.5)
    ax1.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 5.0, 10.0])
    ax1.set_ylim(39, 54)
    ax1.grid(True, linestyle=':', alpha=0.6)
    
    ax1.text(0.03, 0.12, 
             r"Key Behavior Across Misalignment:" + "\n" +
             r"• Trilobal packings ($d_{\min} \approx 0.17$ µm) saturate nearest to $\tau_y$" + "\n" +
             r"• Hexagonal circular ($d_{\min}=1.11$ µm) remains 5–8 MPa below yield at low $\phi_0$" + "\n" +
             r"• As $\phi_0 \to 10^\circ$, all packings approach plastic shear limit",
             transform=ax1.transAxes, fontsize=9.2,
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#ffffcc', edgecolor='#cccc99', alpha=0.9))

    # ---------------------------------------------------------
    # Panel (b): Tau_s vs Inter-Fiber Distance d_min (Dodged & Labeled)
    # ---------------------------------------------------------
    for s_name, st in SERIES_STYLE.items():
        sub = df[df['Series_Label'] == s_name].sort_values('Phi_deg')
        if sub.empty:
            continue
        x_dodged = sub['d_min_um'] + st['dodge']
        ax2.plot(x_dodged, sub['Max_Tau_s_MPa'], 
                 color=st['color'], marker=st['marker'], 
                 linestyle=':', linewidth=1.2, markersize=8, 
                 markeredgecolor='k', markeredgewidth=0.6,
                 label=st['label'], alpha=0.9)
        
        # Annotate landmark phi points
        for _, r in sub.iterrows():
            p = r['Phi_deg']
            if p in [0.5, 3.0, 10.0]:
                x_pos = r['d_min_um'] + st['dodge']
                y_pos = r['Max_Tau_s_MPa']
                offset_x = 0.018 if st['dodge'] >= 0 else -0.018
                ha = 'left' if offset_x > 0 else 'right'
                ax2.annotate(r"%g$^\circ$" % p, (x_pos, y_pos), xytext=(x_pos + offset_x, y_pos),
                             fontsize=8.5, fontweight='bold', color=st['color'], ha=ha, va='center')

    # Correlation trendlines across packings at key phi
    phi_targets = [0.5, 3.0, 10.0]
    ls_list = ['-', '--', ':']
    lc_list = ['#111111', '#555555', '#888888']
    for p_val, ls, lc in zip(phi_targets, ls_list, lc_list):
        p_df = df[df['Phi_deg'] == p_val].sort_values('d_min_um')
        p_avg = p_df.groupby('d_min_um')['Max_Tau_s_MPa'].mean().reset_index()
        ax2.plot(p_avg['d_min_um'], p_avg['Max_Tau_s_MPa'], color=lc, linestyle=ls, linewidth=2.0,
                 label=r'Global Mean Trend ($\phi_0 = %.1f^\circ$)' % p_val)

    ax2.axhline(51.96, color='red', linestyle='-.', linewidth=1.8)
    ax2.set_xlabel(r'Minimum Inter-Fiber Distance $d_{\min}\;[\mu\mathrm{m}]$')
    ax2.set_ylabel(r'Peak Resultant Shear Traction $\tau_{s,\max}\;[\mathrm{MPa}]$')
    ax2.set_title('(b) Shear Traction vs Matrix Ligament Thickness (Dodged & Labeled)', fontweight='bold', pad=10)
    ax2.set_xlim(0.05, 1.25)
    ax2.set_ylim(39, 54)
    ax2.grid(True, linestyle=':', alpha=0.6)

    # Brackets / Group labels below axis
    for d_val, grp_name in [(0.1705, 'Trilobal\n(0.17 µm)'), (0.5378, 'Circ Sq/Diam\n(0.54 µm)'), (1.083, 'Tria (1.05) &\nCirc-Hex (1.11)')]:
        ax2.text(d_val, 39.4, grp_name, ha='center', va='bottom', fontsize=8.5, style='italic',
                 bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor='#aaaaaa', alpha=0.9))

    # Add correlation statistics box
    r_all = df['d_min_um'].corr(df['Max_Tau_s_MPa'])
    r_30 = df[df['Phi_deg']==3.0]['d_min_um'].corr(df[df['Phi_deg']==3.0]['Max_Tau_s_MPa'])
    stats_text = (
        "Negative Correlation:\n"
        r"• Overall: $r = %.2f$" % r_all + "\n"
        r"• At $\phi_0 = 3^\circ$: $r = %.2f$" % r_30
    )
    ax2.text(0.72, 0.12, stats_text, transform=ax2.transAxes, fontsize=9.2,
             bbox=dict(boxstyle='round,pad=0.4', facecolor='#e6f2ff', edgecolor='#99c2ff', alpha=0.9))

    # Clean legend above
    handles, labels = ax1.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    fig.legend(by_label.values(), by_label.keys(), loc='upper center', bbox_to_anchor=(0.5, 0.99),
               ncol=6, frameon=True, fontsize=8.2)

    fig.suptitle('Figure 3: Identification of Models and Correlation with Minimum Inter-Fiber Distance for Shear Traction',
                 fontweight='bold', y=1.06, fontsize=13)

    fig.tight_layout()
    fig.subplots_adjust(top=0.82)
    save_dual(fig, 'Fig3_InterFiber_Distance_vs_Shear_Traction.png', out_dir)
    plt.close(fig)

# ==============================================================================
# FIGURE 4: Peak Normal Tractions (Tension & Compression) - 2x2 Grid
# ==============================================================================
def plot_normal_correlation(df, out_dir):
    """Figure 4: 2x2 layout clearly identifying models vs phi_0 and vs d_min for normal tractions."""
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.5))
    (ax_ta, ax_tb), (ax_ca, ax_cb) = axes

    # ---------------------------------------------------------
    # Subplot (a): Tensile Peeling vs Phi_0
    # ---------------------------------------------------------
    for s_name, st in SERIES_STYLE.items():
        sub = df[df['Series_Label'] == s_name].sort_values('Phi_deg')
        if sub.empty:
            continue
        ax_ta.plot(sub['Phi_deg'], sub['Max_Tn_Tension_MPa'], 
                   color=st['color'], marker=st['marker'], 
                   label=st['label'], linewidth=2.0, markersize=8, 
                   markeredgecolor='k', markeredgewidth=0.6, alpha=0.9)

    ax_ta.axhline(0.0, color='gray', linestyle=':', linewidth=1.2)
    ax_ta.set_xlabel(r'Initial Fiber Misalignment Angle $\phi_0\;[^\circ]$')
    ax_ta.set_ylabel(r'Peak Tensile Peeling Traction $t_{n,\mathrm{tension}}\;[\mathrm{MPa}]$')
    ax_ta.set_title(r'(a) Tensile Peeling Traction vs Misalignment Angle $\phi_0$', fontweight='bold', pad=10)
    ax_ta.set_xlim(0.0, 10.5)
    ax_ta.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 5.0, 10.0])
    ax_ta.grid(True, linestyle=':', alpha=0.6)

    ax_ta.annotate('Trilobal Z (0.17 µm):\nExtreme Peeling at Peak\n($t_n = 118.6$ MPa)', 
                   xy=(0.5, 118.6), xytext=(1.8, 112),
                   arrowprops=dict(facecolor='black', arrowstyle='->', lw=1.2),
                   fontsize=9, bbox=dict(boxstyle='round,pad=0.35', facecolor='#ffe6e6', edgecolor='#cc9999'))

    ax_ta.annotate('Diamond (0.54 µm):\nShielded by 45° angle\n($t_n < 5$ MPa)', 
                   xy=(0.5, 0.83), xytext=(2.2, 18),
                   arrowprops=dict(facecolor='black', arrowstyle='->', lw=1.2),
                   fontsize=9, bbox=dict(boxstyle='round,pad=0.35', facecolor='#e6ffe6', edgecolor='#99cc99'))

    # ---------------------------------------------------------
    # Subplot (b): Tensile Peeling vs d_min (Dodged & Labeled)
    # ---------------------------------------------------------
    for s_name, st in SERIES_STYLE.items():
        sub = df[df['Series_Label'] == s_name].sort_values('Phi_deg')
        if sub.empty:
            continue
        x_dodged = sub['d_min_um'] + st['dodge']
        ax_tb.plot(x_dodged, sub['Max_Tn_Tension_MPa'], 
                   color=st['color'], marker=st['marker'], 
                   linestyle=':', linewidth=1.2, markersize=8, 
                   markeredgecolor='k', markeredgewidth=0.6,
                   label=st['label'], alpha=0.9)
        
        for _, r in sub.iterrows():
            p = r['Phi_deg']
            if p in [0.5, 1.0, 3.0, 10.0]:
                x_pos = r['d_min_um'] + st['dodge']
                y_pos = r['Max_Tn_Tension_MPa']
                offset_x = 0.018 if st['dodge'] >= 0 else -0.018
                ha = 'left' if offset_x > 0 else 'right'
                ax_tb.annotate(r"%g$^\circ$" % p, (x_pos, y_pos), xytext=(x_pos + offset_x, y_pos),
                               fontsize=8.5, fontweight='bold', color=st['color'], ha=ha, va='center')

    ax_tb.axhline(0.0, color='gray', linestyle=':', linewidth=1.2)
    ax_tb.set_xlabel(r'Minimum Inter-Fiber Distance $d_{\min}\;[\mu\mathrm{m}]$')
    ax_tb.set_ylabel(r'Peak Tensile Peeling Traction $t_{n,\mathrm{tension}}\;[\mathrm{MPa}]$')
    ax_tb.set_title('(b) Tensile Peeling vs Ligament Thickness (Dodged & Labeled)', fontweight='bold', pad=10)
    ax_tb.set_xlim(0.05, 1.25)
    ax_tb.grid(True, linestyle=':', alpha=0.6)

    # ---------------------------------------------------------
    # Subplot (c): Compressive Pinching vs Phi_0
    # ---------------------------------------------------------
    for s_name, st in SERIES_STYLE.items():
        sub = df[df['Series_Label'] == s_name].sort_values('Phi_deg')
        if sub.empty:
            continue
        ax_ca.plot(sub['Phi_deg'], sub['Abs_Tn_Compression_MPa'], 
                   color=st['color'], marker=st['marker'], 
                   label=st['label'], linewidth=2.0, markersize=8, 
                   markeredgecolor='k', markeredgewidth=0.6, alpha=0.9)

    ax_ca.set_xlabel(r'Initial Fiber Misalignment Angle $\phi_0\;[^\circ]$')
    ax_ca.set_ylabel(r'Peak Compressive Pinching $|t_{n,\mathrm{comp}}|\;[\mathrm{MPa}]$')
    ax_ca.set_title(r'(c) Compressive Pinching Traction vs Misalignment Angle $\phi_0$', fontweight='bold', pad=10)
    ax_ca.set_xlim(0.0, 10.5)
    ax_ca.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 5.0, 10.0])
    ax_ca.grid(True, linestyle=':', alpha=0.6)

    ax_ca.annotate('Square Packing (0.54 µm):\nNormal Pinching at Peak\n($|t_n| = 228.6$ MPa)', 
                   xy=(0.5, 228.6), xytext=(1.8, 220),
                   arrowprops=dict(facecolor='black', arrowstyle='->', lw=1.2),
                   fontsize=9, bbox=dict(boxstyle='round,pad=0.35', facecolor='#e6f2ff', edgecolor='#99c2ff'))

    ax_ca.annotate('Trilobal Y (Phi=10°):\nExtreme transverse crushing\n($|t_n| = 312.8$ MPa)', 
                   xy=(10.0, 312.8), xytext=(5.8, 290),
                   arrowprops=dict(facecolor='black', arrowstyle='->', lw=1.2),
                   fontsize=9, bbox=dict(boxstyle='round,pad=0.35', facecolor='#ffe6f2', edgecolor='#ff99c2'))

    # ---------------------------------------------------------
    # Subplot (d): Compressive Pinching vs d_min (Dodged & Labeled)
    # ---------------------------------------------------------
    for s_name, st in SERIES_STYLE.items():
        sub = df[df['Series_Label'] == s_name].sort_values('Phi_deg')
        if sub.empty:
            continue
        x_dodged = sub['d_min_um'] + st['dodge']
        ax_cb.plot(x_dodged, sub['Abs_Tn_Compression_MPa'], 
                   color=st['color'], marker=st['marker'], 
                   linestyle=':', linewidth=1.2, markersize=8, 
                   markeredgecolor='k', markeredgewidth=0.6,
                   label=st['label'], alpha=0.9)
        
        for _, r in sub.iterrows():
            p = r['Phi_deg']
            if p in [0.5, 1.0, 3.0, 10.0]:
                x_pos = r['d_min_um'] + st['dodge']
                y_pos = r['Abs_Tn_Compression_MPa']
                offset_x = 0.018 if st['dodge'] >= 0 else -0.018
                ha = 'left' if offset_x > 0 else 'right'
                ax_cb.annotate(r"%g$^\circ$" % p, (x_pos, y_pos), xytext=(x_pos + offset_x, y_pos),
                               fontsize=8.5, fontweight='bold', color=st['color'], ha=ha, va='center')

    ax_cb.set_xlabel(r'Minimum Inter-Fiber Distance $d_{\min}\;[\mu\mathrm{m}]$')
    ax_cb.set_ylabel(r'Peak Compressive Pinching $|t_{n,\mathrm{comp}}|\;[\mathrm{MPa}]$')
    ax_cb.set_title('(d) Compressive Pinching vs Ligament Thickness (Dodged & Labeled)', fontweight='bold', pad=10)
    ax_cb.set_xlim(0.05, 1.25)
    ax_cb.grid(True, linestyle=':', alpha=0.6)

    # Brackets / Group labels below x-axes
    for ax in [ax_tb, ax_cb]:
        for d_val, grp_name in [(0.1705, 'Trilobal'), (0.5378, 'Square/Diam'), (1.083, 'Tria / Circ-Hex')]:
            ax.text(d_val, ax.get_ylim()[0] + 0.03 * (ax.get_ylim()[1] - ax.get_ylim()[0]), 
                    grp_name, ha='center', va='bottom', fontsize=8.5, style='italic',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='#aaaaaa', alpha=0.9))

    # Unified Legend Above
    handles, labels = ax_ta.get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.99),
               ncol=6, frameon=True, fontsize=8.2)

    fig.suptitle('Figure 4: Identification of Normal Tractions (Tensile Peeling & Compressive Pinching) Across Packings',
                 fontweight='bold', y=1.03, fontsize=13)

    fig.tight_layout()
    fig.subplots_adjust(top=0.89, hspace=0.28)
    save_dual(fig, 'Fig4_InterFiber_Distance_vs_Normal_Tractions.png', out_dir)
    plt.close(fig)

# ==============================================================================
# FIGURE 5: Stress Triaxiality & Macroscopic Compressive Strength - 2x2 Grid
# ==============================================================================
def plot_triaxiality_and_strength(df, out_dir):
    """Figure 5: 2x2 layout clearly identifying models for Triaxiality and Strength."""
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.5))
    (ax_ra, ax_rb), (ax_sa, ax_sb) = axes

    # ---------------------------------------------------------
    # Subplot (a): Ratio |t_n| / tau_s vs Phi_0
    # ---------------------------------------------------------
    for s_name, st in SERIES_STYLE.items():
        sub = df[df['Series_Label'] == s_name].sort_values('Phi_deg')
        if sub.empty:
            continue
        ax_ra.plot(sub['Phi_deg'], sub['Triaxiality_Ratio'], 
                   color=st['color'], marker=st['marker'], 
                   label=st['label'], linewidth=2.0, markersize=8, 
                   markeredgecolor='k', markeredgewidth=0.6, alpha=0.9)

    ax_ra.axhline(1.0, color='gray', linestyle='--', linewidth=1.5, label='Equi-Traction (|t_n| = tau_s)')
    ax_ra.set_xlabel(r'Initial Fiber Misalignment Angle $\phi_0\;[^\circ]$')
    ax_ra.set_ylabel(r'Interfacial Traction Ratio $|t_n| / \tau_s\;[-]$')
    ax_ra.set_title(r'(a) Normal-to-Shear Ratio vs Misalignment Angle $\phi_0$', fontweight='bold', pad=10)
    ax_ra.set_xlim(0.0, 10.5)
    ax_ra.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 5.0, 10.0])
    ax_ra.set_ylim(-0.1, 6.5)
    ax_ra.grid(True, linestyle=':', alpha=0.6)

    # ---------------------------------------------------------
    # Subplot (b): Ratio |t_n| / tau_s vs d_min (Dodged & Labeled)
    # ---------------------------------------------------------
    for s_name, st in SERIES_STYLE.items():
        sub = df[df['Series_Label'] == s_name].sort_values('Phi_deg')
        if sub.empty:
            continue
        x_dodged = sub['d_min_um'] + st['dodge']
        ax_rb.plot(x_dodged, sub['Triaxiality_Ratio'], 
                   color=st['color'], marker=st['marker'], 
                   linestyle=':', linewidth=1.2, markersize=8, 
                   markeredgecolor='k', markeredgewidth=0.6,
                   label=st['label'], alpha=0.9)
        
        for _, r in sub.iterrows():
            p = r['Phi_deg']
            if p in [0.5, 1.0, 3.0, 10.0]:
                x_pos = r['d_min_um'] + st['dodge']
                y_pos = r['Triaxiality_Ratio']
                offset_x = 0.018 if st['dodge'] >= 0 else -0.018
                ha = 'left' if offset_x > 0 else 'right'
                ax_rb.annotate(r"%g$^\circ$" % p, (x_pos, y_pos), xytext=(x_pos + offset_x, y_pos),
                               fontsize=8.5, fontweight='bold', color=st['color'], ha=ha, va='center')

    ax_rb.axhline(1.0, color='gray', linestyle='--', linewidth=1.5)
    ax_rb.set_xlabel(r'Minimum Inter-Fiber Distance $d_{\min}\;[\mu\mathrm{m}]$')
    ax_rb.set_ylabel(r'Interfacial Traction Ratio $|t_n| / \tau_s\;[-]$')
    ax_rb.set_title('(b) Normal-to-Shear Ratio vs Ligament Thickness (Dodged & Labeled)', fontweight='bold', pad=10)
    ax_rb.set_xlim(0.05, 1.25)
    ax_rb.set_ylim(-0.1, 6.5)
    ax_rb.grid(True, linestyle=':', alpha=0.6)

    # ---------------------------------------------------------
    # Subplot (c): Macroscopic Strength Sigma_peak vs Phi_0
    # ---------------------------------------------------------
    for s_name, st in SERIES_STYLE.items():
        sub = df[df['Series_Label'] == s_name].sort_values('Phi_deg')
        if sub.empty:
            continue
        ax_sa.plot(sub['Phi_deg'], sub['Peak_Stress_MPa'], 
                   color=st['color'], marker=st['marker'], 
                   label=st['label'], linewidth=2.0, markersize=8, 
                   markeredgecolor='k', markeredgewidth=0.6, alpha=0.9)

    ax_sa.set_xlabel(r'Initial Fiber Misalignment Angle $\phi_0\;[^\circ]$')
    ax_sa.set_ylabel(r'Macroscopic Peak Compressive Strength $\sigma_{\mathrm{peak}}\;[\mathrm{MPa}]$')
    ax_sa.set_title(r'(c) Compressive Strength Imperfection Sensitivity $\sigma_{\mathrm{peak}}(\phi_0)$', fontweight='bold', pad=10)
    ax_sa.set_xlim(0.0, 10.5)
    ax_sa.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 5.0, 10.0])
    ax_sa.set_ylim(150, 1850)
    ax_sa.grid(True, linestyle=':', alpha=0.6)

    # ---------------------------------------------------------
    # Subplot (d): Macroscopic Strength Sigma_peak vs d_min (Connected at each Phi)
    # ---------------------------------------------------------
    # Connect packings across d_min for distinct phi levels
    phi_levels = [0.5, 1.0, 2.0, 3.0, 5.0, 10.0]
    cmap_phi = plt.cm.plasma(np.linspace(0.15, 0.85, len(phi_levels)))

    for p_val, col in zip(phi_levels, cmap_phi):
        p_sub = df[df['Phi_deg'] == p_val].sort_values('d_min_um')
        ax_sb.plot(p_sub['d_min_um'], p_sub['Peak_Stress_MPa'], 
                   linestyle='-', linewidth=1.8, color=col, alpha=0.85,
                   label=r'$\phi_0 = %.1f^\circ$' % p_val)
        
    for s_name, st in SERIES_STYLE.items():
        sub = df[df['Series_Label'] == s_name].sort_values('Phi_deg')
        if sub.empty:
            continue
        x_dodged = sub['d_min_um'] + st['dodge']
        ax_sb.plot(x_dodged, sub['Peak_Stress_MPa'], 
                   color=st['color'], marker=st['marker'], 
                   linestyle='None', markersize=8, 
                   markeredgecolor='k', markeredgewidth=0.6, alpha=0.9)
        
        # Annotate peak and extreme phi
        for _, r in sub.iterrows():
            p = r['Phi_deg']
            if p in [0.5, 10.0]:
                x_pos = r['d_min_um'] + st['dodge']
                y_pos = r['Peak_Stress_MPa']
                offset_x = 0.018 if st['dodge'] >= 0 else -0.018
                ha = 'left' if offset_x > 0 else 'right'
                ax_sb.annotate(r"%g$^\circ$" % p, (x_pos, y_pos), xytext=(x_pos + offset_x, y_pos),
                               fontsize=8.5, fontweight='bold', color=st['color'], ha=ha, va='center')

    ax_sb.set_xlabel(r'Minimum Inter-Fiber Distance $d_{\min}\;[\mu\mathrm{m}]$')
    ax_sb.set_ylabel(r'Macroscopic Peak Compressive Strength $\sigma_{\mathrm{peak}}\;[\mathrm{MPa}]$')
    ax_sb.set_title('(d) Compressive Strength vs Ligament Thickness by Imperfection Angle', fontweight='bold', pad=10)
    ax_sb.set_xlim(0.05, 1.25)
    ax_sb.set_ylim(150, 1850)
    ax_sb.grid(True, linestyle=':', alpha=0.6)
    ax_sb.legend(loc='upper right', ncol=2, fontsize=9.0, frameon=True)

    # Brackets / Group labels below x-axes
    for ax in [ax_rb, ax_sb]:
        for d_val, grp_name in [(0.1705, 'Trilobal'), (0.5378, 'Square/Diam'), (1.083, 'Tria / Circ-Hex')]:
            ax.text(d_val, ax.get_ylim()[0] + 0.03 * (ax.get_ylim()[1] - ax.get_ylim()[0]), 
                    grp_name, ha='center', va='bottom', fontsize=8.5, style='italic',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='#aaaaaa', alpha=0.9))

    # Unified Legend Above
    handles, labels = ax_ra.get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.99),
               ncol=6, frameon=True, fontsize=8.2)

    fig.suptitle('Figure 7: Identification of Stress Triaxiality Ratio and Compressive Strength Across Packings',
                 fontweight='bold', y=1.03, fontsize=13)

    fig.tight_layout()
    fig.subplots_adjust(top=0.89, hspace=0.28)
    save_dual(fig, 'Fig7_Interfacial_Stress_Triaxiality_and_Ratio_vs_Distance.png', out_dir)
    plt.close(fig)

# ==============================================================================
# FIGURE 8: Spatial Traction Profiles Around Circumference
# ==============================================================================
def plot_spatial_comparisons(out_dir):
    """Figure 8: Spatial Traction Profiles along Circumference at Peak Load across all packings."""
    base_dir = r'c:\Users\reneh\Documents\AU (Local)\4th Semester\Rene_Hamrak_Master_Thesis'
    
    files = {
        'Circ Square (Y)': os.path.join(base_dir, r'1_Circular_R&D\Circular_Square\3_Comparison_Model\Circ_Squa_P0_5_B16_0_interface_tractions_midspan.csv'),
        'Circ Diamond (Y)': os.path.join(base_dir, r'1_Circular_R&D\Circular_Diamond\3_Comparison_Model\Circ_Diam_P0_5_B16_0_interface_tractions_midspan.csv'),
        'Circ Hexagonal (Y)': os.path.join(base_dir, r'1_Circular_R&D\Circular_Hexagonal\3_Comparison_Model\Circ_Hexa_Y_P0_5_B16_0_interface_tractions_midspan.csv'),
        'Circ Hexagonal (Z)': os.path.join(base_dir, r'1_Circular_R&D\Circular_Hexagonal\3_Comparison_Model\Circ_Hexa_Z_P0_5_B16_0_interface_tractions_midspan.csv'),
        'Tril Triangular (Y)': os.path.join(base_dir, r'2_Non_Circular\Trilobal_Triangular\2_Comparison_model\Tril_Tria_Y_P0_5_B16_0_interface_tractions_midspan.csv'),
        'Tril Triangular (Z)': os.path.join(base_dir, r'2_Non_Circular\Trilobal_Triangular\2_Comparison_model\Tril_Tria_Z_P0_5_B16_0_interface_tractions_midspan.csv'),
        'Tril Hexagonal (Y)': os.path.join(base_dir, r'2_Non_Circular\Trilobal_Hexagonal\2_Comparison_model\Tril_Hexa_Y_P0_5_B16_0_interface_tractions_midspan.csv'),
        'Tril Hexagonal (Z)': os.path.join(base_dir, r'2_Non_Circular\Trilobal_Hexagonal\2_Comparison_model\Tril_Hexa_Z_P0_5_B16_0_interface_tractions_midspan.csv'),
        'Tria Triangular (Y)': os.path.join(base_dir, r'2_Non_Circular\Triangular_Triangular\2_Comparison_model\Tria_Tria_Y_P0_5_B16_0_interface_tractions_midspan.csv'),
        'Tria Triangular (Z)': os.path.join(base_dir, r'2_Non_Circular\Triangular_Triangular\2_Comparison_model\Tria_Tria_Z_P0_5_B16_0_interface_tractions_midspan.csv'),
        'Tria Hexagonal (Y)': os.path.join(base_dir, r'2_Non_Circular\Triangular_Hexagonal\2_Comparison_model\Tria_Hexa_Y_P0_5_B16_0_interface_tractions_midspan.csv'),
        'Tria Hexagonal (Z)': os.path.join(base_dir, r'2_Non_Circular\Triangular_Hexagonal\2_Comparison_model\Tria_Hexa_Z_P0_5_B16_0_interface_tractions_midspan.csv')
    }
    
    colors = {
        'Circ Square (Y)': '#1f77b4',
        'Circ Diamond (Y)': '#2ca02c',
        'Circ Hexagonal (Y)': '#ff7f0e',
        'Circ Hexagonal (Z)': '#d62728',
        'Tril Triangular (Y)': '#9467bd',
        'Tril Triangular (Z)': '#8c564b',
        'Tril Hexagonal (Y)': '#17becf',
        'Tril Hexagonal (Z)': '#bcbd22',
        'Tria Triangular (Y)': '#e377c2',
        'Tria Triangular (Z)': '#4a148c',
        'Tria Hexagonal (Y)': '#008080',
        'Tria Hexagonal (Z)': '#2e7d32'
    }
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.8))
    
    for name, fpath in files.items():
        if not os.path.exists(fpath):
            continue
        df = pd.read_csv(fpath).sort_values('Theta_deg')
        ax1.plot(df['Theta_deg'], df['t_n_MPa'], label=name, color=colors[name], linewidth=2.2)
        ax2.plot(df['Theta_deg'], df['tau_s_MPa'], label=name, color=colors[name], linewidth=2.2)
        
    ax1.axhline(0.0, color='gray', linestyle=':', linewidth=1.2)
    ax1.set_xlabel(r'Circumferential Angle $\theta\;[^\circ]$')
    ax1.set_ylabel(r'Normal Traction $t_n\;[\mathrm{MPa}]$ (Tension > 0, Comp < 0)')
    ax1.set_title('(a) Normal Traction Distribution Around Perimeter', fontweight='bold', pad=10)
    ax1.set_xlim(0, 360)
    ax1.set_xticks(np.arange(0, 361, 45))
    ax1.grid(True, linestyle=':', alpha=0.6)
    
    ax2.axhline(51.96, color='red', linestyle='-.', linewidth=1.5, label=r'$\tau_y \approx 52$ MPa')
    ax2.set_xlabel(r'Circumferential Angle $\theta\;[^\circ]$')
    ax2.set_ylabel(r'Resultant Shear Traction $\tau_s\;[\mathrm{MPa}]$')
    ax2.set_title('(b) Resultant Shear Traction Distribution Around Perimeter', fontweight='bold', pad=10)
    ax2.set_xlim(0, 360)
    ax2.set_xticks(np.arange(0, 361, 45))
    ax2.grid(True, linestyle=':', alpha=0.6)
    
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.99),
               ncol=6, frameon=True, fontsize=8.2)
    
    fig.suptitle(r'Figure 8: Spatial Interfacial Traction Profiles at Peak Capacity ($\phi_0 = 0.5^\circ$, $\beta = 16^\circ$)',
                 fontweight='bold', y=1.05, fontsize=13)
    
    fig.tight_layout()
    fig.subplots_adjust(top=0.82)
    save_dual(fig, 'Fig8_Spatial_Traction_Profiles_Comparative_Peak.png', out_dir)
    plt.close(fig)

def main():
    print("="*75)
    print(" MULTI-PACKING TRACTIONS VS INTER-FIBER DISTANCE CORRELATION ANALYSIS (REVISED)")
    print("="*75)
    
    out_dir = r'c:\Users\reneh\Documents\AU (Local)\4th Semester\Rene_Hamrak_Master_Thesis\4_Results_Comparison'
    
    df = load_all_data()
    print("Loaded %d models across %d packing/geometry configurations." % 
          (len(df), len(df['Series_Label'].unique())))
    
    # Save master dataset
    master_csv = os.path.join(out_dir, 'Multi_Packing_Tractions_vs_Distance.csv')
    df.to_csv(master_csv, index=False)
    print("Saved master dataset: %s" % master_csv)
    
    # Compute and save correlations
    corr_df = compute_correlations(df, out_dir)
    
    # Generate Figures
    print("\nGenerating Figures with Enhanced Identification & Dodging...")
    plot_shear_correlation(df, out_dir)
    plot_normal_correlation(df, out_dir)
    plot_triaxiality_and_strength(df, out_dir)
    plot_spatial_comparisons(out_dir)
    
    # Clean up test file if exists
    test_f = os.path.join(out_dir, 'test_fig1_enhanced.py')
    if os.path.exists(test_f):
        try: os.remove(test_f)
        except: pass
    test_png = os.path.join(out_dir, 'test_fig1_enhanced.png')
    if os.path.exists(test_png):
        try: os.remove(test_png)
        except: pass
        
    print("\n[SUCCESS] All revised figures generated and mirrored successfully.")

if __name__ == '__main__':
    main()
