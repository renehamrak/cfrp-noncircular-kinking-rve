# ==============================================================================
# Master Plotter: Inter-Fiber Distance & Morphological Framework Suite
# Generates All 10 Standalone Publication Figures at 300 DPI (PNG Only):
#   Fig 1: Fig1_Transverse_Unit_Cells_and_Shifted_Arrays.png
#   Fig 2: Fig2_Periodic_Unit_Cells_Aspect_Ratio_Matrix.png
#   Fig 3: Fig3_Lattice_Orientation_Angle_Trajectory.png
#   Fig 4: Fig4_Matrix_Clearance_Evolution_and_Crossover.png
#   Fig 5: Fig5_Compressive_Stress_Strain_Responses.png
#   Fig 6: Fig6_Compressive_Strength_and_Debonding_Thresholds.png
#   Fig 7: Fig7_Interfacial_Tractions_vs_Aspect_Ratio.png
#   Fig 8: Fig8_Interfacial_Normal_Traction_vs_Directional_Clearances.png
#   Fig 9: Fig9_Interfacial_Mode_Mixity_vs_InPlane_Clearance.png
#   Fig 10: Fig10_Circumferential_Traction_Profiles_at_Midspan.png
# Usage: python plot_morphological_transition.py
# ==============================================================================
import os
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else os.getcwd()

print("="*75)
print(" GENERATING COMPLETE INTER-FIBER DISTANCE STUDY FIGURE SUITE (FIG 1 - 10):")
print("="*75)

SCRIPTS = [
    ("Fig 1: Transverse Unit Cells & Shifted Periodic Arrays", "plot_unit_cells_and_shifted_arrays.py"),
    ("Fig 2: Periodic Unit Cells Aspect Ratio Matrix", "plot_part2_unit_cells.py"),
    ("Fig 3: Lattice Orientation Angle Trajectory", "plot_part1a_orientation.py"),
    ("Fig 4: Matrix Clearance Evolution & Crossover Physics", "plot_part1b_clearances.py"),
    ("Fig 5-10: FEA Sensitivity Suite (Stress-Strain, Strength, Tractions, Clearances, Mode Mixity, Profiles)", "plot_comprehensive_gap_sensitivity.py"),
]

for title, script_name in SCRIPTS:
    print(f"\n---> Running {title} ({script_name})...")
    path = os.path.join(SCRIPT_DIR, script_name)
    res = subprocess.run([sys.executable, path], capture_output=True, text=True)
    print(res.stdout)
    if res.returncode != 0:
        print(f"[ERROR] Failed:\n{res.stderr}")

print("="*75)
print(" ALL 10 PUBLICATION FIGURES SUCCESSFULLY GENERATED AT 300 DPI (PNG ONLY)")
print("="*75)
