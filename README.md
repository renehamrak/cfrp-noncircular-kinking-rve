# 3D Micromechanical FEA & Techno-Economic Framework for Non-Circular Carbon Fiber Pultrusions

Companion code repository for the Master's Thesis:

> **Micro Mechanical Properties and Failure Modes of Carbon Fiber Pultrusions: Influence of Fiber Geometry**  
> Rene Hamrak — Department of Mechanical and Production Engineering, Aarhus University (in collaboration with Vestas Wind Systems A/S)

Interactive 3D interfacial traction and QUADS damage viewers across all 96 baseline RVE models are hosted at:
- Circular Fiber Suite (32 models): https://renehamrak.github.io/cfrp-3d-traction-viewers/circular.html
- Non-Circular Fiber Suite (64 models): https://renehamrak.github.io/cfrp-3d-traction-viewers/non-circular.html

---

## Repository Structure

| Folder | Campaign | Scope |
| :--- | :---: | :--- |
| `shared/` | All | Tabulated 474-point $J_2$ epoxy hardening curve (`EpoxyMat.inp`) and shared Abaqus geometry/meshing utilities (`shared_abaqus_utils.py`). |
| `Campaign_1_Kink_Band_Schedule/` | 1 | Circular baseline inclination sweeps ($\phi_0 \in [0.5^\circ, 10.0^\circ]$), minimum-resistance $\beta^*(\phi_0)$ calibration, and reciprocal/Laurent master fits. |
| `Campaign_2_Mesh_Convergence/` | 2 | Non-circular pure-hexahedral (`C3D8R`) ribbon meshing, dual-metric convergence (`Tril_Tria_Y`), and 12-architecture mesh quality audit. |
| `Campaign_3_Shape_Packing/` | 3 | 96-model circular, rounded triangular, and trilobal compression suite ($V_f = 68\%$), resin-side `IFACE_MAT` traction extraction, and clearance correlations. |
| `Campaign_4_Spacing_Cohesive/` | 4 | 18 area-preserving morphed circular cells ($\lambda = W/H \in [0.48, 2.10]$), $\ell_{\text{cz}}$-filtered BK screening, and explicit zero-thickness cohesive contact benchmarks ($K = 10^8\ \text{N/mm}^3$). |
| `Campaign_5_FVF_Decoupling/` | 5 | 40-model orthogonal $(V_f, r_f, g_Y)$ decoupling study (20 bonded + 20 cohesive pairs), partial correlations, and dimensionless debonding regime maps. |
| `Campaign_6_Cost_Vf_Equivalence/` | 6 | Precursor PAN oxidation cost model, 40-model non-circular $V_f \in [50\%, 68\%]$ sweep, break-even $V_f^*$ interpolation, and 2030 EU landed cost / embodied GWP analysis. |

---

## Software Requirements

- **Finite Element Modeling & ODB Extraction:** Abaqus/Standard 2025 (`abaqus cae`, `abaqus job`, `abaqus python`)
- **Post-Processing, Regression & Economics:** Python 3.10+ with `numpy`, `scipy`, `pandas`, and `matplotlib`

---

## Quick-Start Workflow

Copy `shared/EpoxyMat.inp` (and `shared/shared_abaqus_utils.py` where imported) into the target campaign directory, then run the standard 4-step pipeline:

```bash
# 1. Generate .inp files headlessly in Abaqus/CAE
abaqus cae noGUI=build_gap_models.py

# (Optional, Campaign 4) Inject zero-thickness cohesive contact interfaces into bonded .inp decks
python build_cohesive_benchmarks.py

# 2. Submit solver job in Abaqus/Standard
abaqus job=<model_name> cpus=8 interactive

# 3. Extract ODB history (RF1, U1) and matrix-side IFACE_MAT tractions
abaqus python extract_fvf_results.py

# 4. Run downstream analysis, screening, and cost/GWP scripts in Python 3
python analyze_fvf_correlations.py
python cost_analysis_thesis_shapes.py
python carbon_footprint_eu_cbam_analysis.py
```

---

## Verification Checkpoints

To confirm an identical local Abaqus/Standard 2025 setup ($V_f = 68\%$, $r_f = 3.60\ \mu\text{m}$, $h_{\text{matrix}} = 0.32\ \mu\text{m}$, $\text{AR}_{\text{long}} = 5.0$), reproduce these three reference benchmarks:

| Checkpoint Model | $\phi_0 / \beta^*$ | Interface | Target $X_c$ | Secondary Check |
| :--- | :---: | :--- | :---: | :--- |
| Circular Square (Campaign 3) | $1.0^\circ / 7.0^\circ$ | Bonded | `1171.0 MPa` | $t_{n,\max} = 65.4\ \text{MPa}$ |
| `Tril_Tria_Y` (Campaign 2) | $3.0^\circ / 6.0^\circ$ | Bonded | `695.0 MPa` | `91,014` C3D8R elements, $\theta_{\min} = 29.0^\circ$ |
| `Gap 0.350 Y` (Campaign 4) | $1.0^\circ / 7.0^\circ$ | Cohesive ($K = 10^8\ \text{N/mm}^3$) | `1267.4 MPa` | Pre-peak onset `891.9 MPa`, $\text{CSDMG}_{\max} = 0.921$ |

For complete closed-form geometric equations, constitutive definitions, and verbatim Abaqus keyword cards, refer to **Appendices A–H** of the thesis.
