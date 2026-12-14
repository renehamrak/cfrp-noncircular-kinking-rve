"""
plot_fiber_type_bands.py

Generates Figure 2: Imperfection Sensitivity Envelopes Grouped by Fiber Morphology.
Groups all 10 microstructural configurations into 3 distinct fiber families:
  1. Circular Fibers (4 series: Square, Diamond, Hexagonal Y, Hexagonal Z)
  2. Triangular Fibers (2 series: Triangular Y, Triangular Z)
  3. Trilobal Fibers (4 series: Trilobal Triangular Y/Z, Trilobal Hexagonal Y/Z)

Renders shaded range bands across packings and solid mean trajectory lines.
Saves to local directory and mirrors to artifact directories.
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
    'lines.linewidth': 2.2,
    'lines.markersize': 8.0
})

ARTIFACT_DIRS = [
    r'c:\Users\reneh\Documents\AU (Local)\4th Semester\Rene_Hamrak_Master_Thesis\4_Results_Comparison',
    r'C:\Users\reneh\.gemini\antigravity\brain\0303bf0a-60b3-418a-bc0f-c28b8587680d',
    r'C:\Users\reneh\.gemini\antigravity-ide\brain\0303bf0a-60b3-418a-bc0f-c28b8587680d'
]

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

def load_data(script_dir):
    csv_files = glob.glob(os.path.join(script_dir, "Master_*_Final_Results.csv"))
    records = []
    
    for f in csv_files:
        fname = os.path.basename(f)
        m = re.search(r'Master_(.*?)_Final_Results', fname)
        if not m:
            continue
        shape = m.group(1).replace('_', ' ')
        
        if 'Square' in shape or 'Diamond' in shape or ('Hexagonal' in shape and 'Trilobal' not in shape and 'Triangular' not in shape):
            fiber_type = 'Circular'
        elif 'Trilobal' in shape:
            fiber_type = 'Trilobal'
        elif 'Triangular' in shape:
            fiber_type = 'Triangular'
        else:
            continue
            
        try:
            df = pd.read_csv(f)
        except Exception:
            continue
            
        for col in df.columns:
            if col.startswith('Stress_'):
                m_col = re.search(r'Stress_(.*?)Phi([0-9_]+)_Beta([0-9_]+)', col)
                if m_col:
                    prefix = m_col.group(1).strip('_')
                    phi = float(m_col.group(2).replace('_', '.'))
                    s_clean = df[col].dropna()
                    if s_clean.empty:
                        continue
                    val = s_clean.max()
                    label = f"{shape} {prefix}".strip()
                    records.append({
                        'fiber_type': fiber_type,
                        'shape': shape,
                        'prefix': prefix,
                        'label': label,
                        'phi': phi,
                        'stress_mpa': val
                    })
                    
    return pd.DataFrame(records)

def plot_grouped_fiber_bands(df, out_dir):
    fig, ax = plt.subplots(figsize=(11.5, 7.0))
    
    # Styling for the 3 fiber categories
    fiber_config = {
        'Circular': {
            'color': '#1f77b4',     # Classic Blue
            'marker': 'o',
            'alpha_band': 0.18,
            'label_mean': r'Circular Fibers (Mean across Square, Diam, Hexa)',
            'label_band': r'Circular Envelope (Across Packings, $N=4$)',
            'zorder': 3
        },
        'Triangular': {
            'color': '#2ca02c',     # Rich Emerald Green
            'marker': '^',
            'alpha_band': 0.22,
            'label_mean': r'Triangular Fibers (Mean across Tria & Hexa)',
            'label_band': r'Triangular Envelope (Across Packings, $N=4$)',
            'zorder': 4
        },
        'Trilobal': {
            'color': '#d95f02',     # Warm Vermilion / Amber
            'marker': 'v',
            'alpha_band': 0.22,
            'label_mean': r'Trilobal Fibers (Mean across Tria & Hexa)',
            'label_band': r'Trilobal Envelope (Across Packings, $N=4$)',
            'zorder': 5
        }
    }
    
    # Order of plotting: Circular first, then Triangular, then Trilobal
    types_order = ['Circular', 'Triangular', 'Trilobal']
    
    # Plot individual packing trajectories faintly inside the bands
    for ft in types_order:
        cfg = fiber_config[ft]
        sub = df[df['fiber_type'] == ft]
        
        # Plot individual lines lightly
        for lbl, lgrp in sub.groupby('label'):
            lgrp_sorted = lgrp.sort_values('phi')
            ax.plot(lgrp_sorted['phi'], lgrp_sorted['stress_mpa'],
                    color=cfg['color'], linestyle=':', linewidth=1.1, alpha=0.45, zorder=cfg['zorder']-1)
    
    # Plot shaded range bands and mean lines
    for ft in types_order:
        cfg = fiber_config[ft]
        sub = df[df['fiber_type'] == ft]
        
        # Aggregate statistics at each phi
        agg = sub.groupby('phi')['stress_mpa'].agg(['min', 'max', 'mean']).reset_index().sort_values('phi')
        
        phis = agg['phi'].values
        mins = agg['min'].values
        maxs = agg['max'].values
        means = agg['mean'].values
        
        # Shaded band across packings
        ax.fill_between(phis, mins, maxs, color=cfg['color'], alpha=cfg['alpha_band'],
                        label=cfg['label_band'], zorder=cfg['zorder'])
        
        # Upper and lower bounding outline
        ax.plot(phis, mins, color=cfg['color'], linestyle='--', linewidth=0.9, alpha=0.6, zorder=cfg['zorder'])
        ax.plot(phis, maxs, color=cfg['color'], linestyle='--', linewidth=0.9, alpha=0.6, zorder=cfg['zorder'])
        
        # Mean trajectory line
        ax.plot(phis, means, color=cfg['color'], marker=cfg['marker'],
                linewidth=2.5, markersize=8.5, markeredgecolor='black', markeredgewidth=0.9,
                label=cfg['label_mean'], zorder=cfg['zorder']+1)
        
        # Annotate landmark mean values
        for p, m_val in zip(phis, means):
            if p in [0.5, 3.0, 10.0]:
                if ft == 'Trilobal':
                    offset_y = 35
                    va = 'bottom'
                elif ft == 'Triangular':
                    offset_y = -30 if p != 0.5 else 25
                    va = 'top' if p != 0.5 else 'bottom'
                else:  # Circular
                    offset_y = -45 if p == 0.5 else -48
                    va = 'top'
                ax.annotate(f"{m_val:.0f}", (p, m_val), xytext=(p, m_val + offset_y),
                            ha='center', va=va,
                            fontsize=9.0, fontweight='bold', color=cfg['color'])

    # Axes configuration
    ax.set_xlabel(r"Initial Misalignment Angle $\phi_0\;[^\circ]$", fontsize=12.5)
    ax.set_ylabel(r"Peak Compressive Strength $\sigma_{\mathrm{peak}}\;[\mathrm{MPa}]$", fontsize=12.5)
    ax.set_title("Figure 2: Imperfection Sensitivity Envelopes Grouped by Fiber Morphology", 
                 fontsize=14.5, fontweight='bold', pad=12)
    
    ax.set_xlim(0.0, 10.5)
    ax.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 5.0, 10.0])
    ax.set_ylim(150, 1880)
    ax.grid(True, linestyle='--', alpha=0.6)
    
    # Clean legend
    ax.legend(loc='upper right', ncol=1, frameon=True, fontsize=9.2, edgecolor='black', framealpha=0.95)
    
    fig.tight_layout()
    save_dual(fig, 'Fig2_Imperfection_Sensitivity_By_Fiber_Type.png', out_dir)
    plt.close(fig)

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    print("="*75)
    print(" GENERATING FIGURE 2: IMPERFECTION SENSITIVITY GROUPED BY FIBER MORPHOLOGY")
    print("="*75)
    
    df = load_data(script_dir)
    print(f"Loaded {len(df)} datapoints across {len(df['label'].unique())} microstructural series.")
    
    plot_grouped_fiber_bands(df, script_dir)
    print("[SUCCESS] Figure 2 generated successfully.")

if __name__ == '__main__':
    main()

