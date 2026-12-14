import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import glob
import os
import re

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_files = sorted(glob.glob(os.path.join(script_dir, "Master_*_Final_Results.csv")))

    if not csv_files:
        print("No CSV files found in the directory.")
        return

    # Unified series styles across thesis
    series_styles = {
        'Square': {'color': '#1f77b4', 'marker': 's', 'label': 'Circ Square'},
        'Diamond': {'color': '#2ca02c', 'marker': 'D', 'label': 'Circ Diamond'},
        'Hexagonal Y': {'color': '#ff7f0e', 'marker': 'o', 'label': 'Circ Hexagonal Y'},
        'Hexagonal Z': {'color': '#d62728', 'marker': '^', 'label': 'Circ Hexagonal Z'},
        'Trilobal Triangular Y': {'color': '#9467bd', 'marker': 'v', 'label': 'Tril Triangular Y'},
        'Trilobal Triangular Z': {'color': '#8c564b', 'marker': 'p', 'label': 'Tril Triangular Z'},
        'Trilobal Hexagonal Y': {'color': '#17becf', 'marker': 'h', 'label': 'Tril Hexagonal Y'},
        'Trilobal Hexagonal Z': {'color': '#bcbd22', 'marker': 'X', 'label': 'Tril Hexagonal Z'},
        'Triangular Triangular Y': {'color': '#e377c2', 'marker': '<', 'label': 'Tria Triangular Y'},
        'Triangular Triangular Z': {'color': '#4a148c', 'marker': '>', 'label': 'Tria Triangular Z'},
        'Triangular Hexagonal Y': {'color': '#008080', 'marker': 'P', 'label': 'Tria Hexagonal Y'},
        'Triangular Hexagonal Z': {'color': '#2e7d32', 'marker': '*', 'label': 'Tria Hexagonal Z'},
    }

    # Initialize the Imperfection Sensitivity plot
    fig_is, ax_is = plt.subplots(figsize=(11, 6.8))

    for csv_file in csv_files:
        filename = os.path.basename(csv_file)
        # Extract shape name, e.g., Master_Diamond_Final_Results.csv -> Diamond
        shape_match = re.search(r'Master_(.*?)_Final_Results', filename)
        if not shape_match:
            continue
        shape_name = shape_match.group(1).replace('_', ' ')
        
        try:
            df = pd.read_csv(csv_file)
        except Exception as e:
            print(f"Error reading {filename}: {e}")
            continue
        
        # Find all unique Phi and Beta combinations by looking at columns starting with Strain_
        strain_cols = [c for c in df.columns if c.startswith('Strain_')]
        
        # Store phi -> max stress for each prefix (orientation)
        prefix_to_phi_to_stress = {}
        
        for col in strain_cols:
            match = re.search(r'Strain_(.*?)Phi([0-9_]+)_Beta([0-9_]+)', col)
            if match:
                prefix = match.group(1)
                phi_str = match.group(2)
                beta_str = match.group(3)
                
                suffix = f"{prefix}Phi{phi_str}_Beta{beta_str}"
                stress_col = f"Stress_{suffix}"
                
                if stress_col not in df.columns:
                    continue
                
                phi = float(phi_str.replace('_', '.'))
                stress = df[stress_col].dropna()
                if stress.empty:
                    continue
                    
                max_stress = stress.max()
                
                if prefix not in prefix_to_phi_to_stress:
                    prefix_to_phi_to_stress[prefix] = {}
                    
                phi_dict = prefix_to_phi_to_stress[prefix]
                if phi not in phi_dict:
                    phi_dict[phi] = max_stress
                else:
                    phi_dict[phi] = max(phi_dict[phi], max_stress)
                
        # Handle Imperfection sensitivity logic
        for prefix, phi_dict in sorted(prefix_to_phi_to_stress.items()):
            if not phi_dict:
                continue
                
            sorted_phis = sorted(phi_dict.keys())
            max_stresses = [phi_dict[p] for p in sorted_phis]
            
            clean_prefix = prefix.strip('_')
            raw_label = f"{shape_name} {clean_prefix}" if clean_prefix else shape_name
            st = series_styles.get(raw_label, {'color': 'gray', 'marker': 'o', 'label': raw_label})
            
            ax_is.plot(sorted_phis, max_stresses, marker=st['marker'], color=st['color'], 
                       linewidth=2.0, markersize=8, markeredgecolor='black', markeredgewidth=0.7, 
                       label=st['label'], alpha=0.9)
        
    # Format and save Imperfection Sensitivity plot
    ax_is.set_xlabel(r"Initial Misalignment Angle $\phi_0\;[^\circ]$", fontsize=12.5)
    ax_is.set_ylabel(r"Peak Compressive Strength $\sigma_{\mathrm{peak}}\;[\mathrm{MPa}]$", fontsize=12.5)
    ax_is.set_title("Figure 1: Imperfection Sensitivity Comparison Across Microstructures", fontsize=14, fontweight='bold')
    ax_is.set_xlim(0.0, 10.5)
    ax_is.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 5.0, 10.0])
    ax_is.set_ylim(150, 1850)
    ax_is.legend(loc='upper right', ncol=2, frameon=True, fontsize=9.5, edgecolor='black')
    ax_is.grid(True, linestyle='--', alpha=0.6)
    
    fig_is.tight_layout()
    local_path = os.path.join(script_dir, "Fig1_Imperfection_Sensitivity_Comparison.png")
    fig_is.savefig(local_path, dpi=300, bbox_inches='tight')
    for art_dir in [r'C:\Users\reneh\.gemini\antigravity\brain\0303bf0a-60b3-418a-bc0f-c28b8587680d',
                    r'C:\Users\reneh\.gemini\antigravity-ide\brain\0303bf0a-60b3-418a-bc0f-c28b8587680d']:
        if os.path.exists(art_dir):
            fig_is.savefig(os.path.join(art_dir, "Fig1_Imperfection_Sensitivity_Comparison.png"), dpi=300, bbox_inches='tight')
    plt.close(fig_is)

    print("Imperfection sensitivity plot generated successfully as Fig1_Imperfection_Sensitivity_Comparison.png in", script_dir)

    # Also generate Figure 2 (Grouped by Fiber Morphology)
    try:
        import plot_fiber_type_bands
        plot_fiber_type_bands.main()
    except Exception as e:
        print(f"Note: Could not run plot_fiber_type_bands: {e}")

if __name__ == "__main__":
    main()
