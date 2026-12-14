# ==============================================================================
# Extract Stress-Strain History Curves for All Available ODBs
# Usage: SMAPython extract_stress_strain_curves.py
# ==============================================================================
import os
import glob
import json
import math
from odbAccess import openOdb

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else os.getcwd()
if not os.path.exists(os.path.join(SCRIPT_DIR, "01_AR0_48_Gap_0_350_Z_P1_0_B7_0.odb")):
    SCRIPT_DIR = os.path.join(os.getcwd(), "5_Ideation_Sandbox", "Inter_Fiber_Distance_Sensitivity")

L_X_MM = 0.5  # 500 um
R_FIBER_MM = 0.0036  # 3.6 um
VF = 0.68

# Exact model specifications
MODEL_SPECS = {
    '01': {'name': 'Gap 0.350 Z', 'ar': 0.476, 'g_min': 0.350, 'gy': 8.661, 'gz': 0.350, 'g_diag': 1.583, 'orient': 'Z', 'type': 'gap'},
    '02': {'name': 'Gap 0.534 Z', 'ar': 0.499, 'g_min': 0.534, 'gy': 8.284, 'gz': 0.534, 'g_diag': 1.454, 'orient': 'Z', 'type': 'gap'},
    '03': {'name': 'Gap 0.720 Z', 'ar': 0.524, 'g_min': 0.720, 'gy': 7.920, 'gz': 0.720, 'g_diag': 1.334, 'orient': 'Z', 'type': 'gap'},
    '04': {'name': 'Gap 0.920 Z', 'ar': 0.551, 'g_min': 0.920, 'gy': 7.548, 'gz': 0.920, 'g_diag': 1.218, 'orient': 'Z', 'type': 'gap'},
    '05': {'name': 'Gap 1.112 Z', 'ar': 0.577, 'g_min': 1.112, 'gy': 7.207, 'gz': 1.112, 'g_diag': 1.116, 'orient': 'Z', 'type': 'gap'},
    '06': {'name': 'Hexagonal Z', 'ar': 0.577, 'g_min': 1.115, 'gy': 7.202, 'gz': 1.115, 'g_diag': 1.115, 'orient': 'Z', 'type': 'ar'},
    '07': {'name': 'Morph 1.50 Z', 'ar': 0.667, 'g_min': 0.854, 'gy': 6.202, 'gz': 1.735, 'g_diag': 0.854, 'orient': 'Z', 'type': 'ar'},
    '08': {'name': 'Morph 1.25 Z', 'ar': 0.800, 'g_min': 0.634, 'gy': 5.035, 'gz': 2.588, 'g_diag': 0.634, 'orient': 'Z', 'type': 'ar'},
    '09': {'name': 'Square',      'ar': 1.000, 'g_min': 0.538, 'gy': 0.538, 'gz': 0.538, 'g_diag': 3.743, 'orient': 'Iso', 'type': 'square'},
    '10': {'name': 'Diamond',     'ar': 1.000, 'g_min': 0.538, 'gy': 3.743, 'gz': 3.743, 'g_diag': 0.538, 'orient': 'Iso', 'type': 'diamond'},
    '11': {'name': 'Morph 1.25 Y', 'ar': 1.250, 'g_min': 0.634, 'gy': 2.588, 'gz': 5.035, 'g_diag': 0.634, 'orient': 'Y', 'type': 'ar'},
    '12': {'name': 'Morph 1.50 Y', 'ar': 1.500, 'g_min': 0.854, 'gy': 1.735, 'gz': 6.202, 'g_diag': 0.854, 'orient': 'Y', 'type': 'ar'},
    '13': {'name': 'Hexagonal Y', 'ar': 1.732, 'g_min': 1.115, 'gy': 1.115, 'gz': 7.202, 'g_diag': 1.115, 'orient': 'Y', 'type': 'ar'},
    '14': {'name': 'Gap 1.112 Y', 'ar': 1.733, 'g_min': 1.112, 'gy': 1.112, 'gz': 7.207, 'g_diag': 1.116, 'orient': 'Y', 'type': 'gap'},
    '15': {'name': 'Gap 0.920 Y', 'ar': 1.816, 'g_min': 0.920, 'gy': 0.920, 'gz': 7.548, 'g_diag': 1.218, 'orient': 'Y', 'type': 'gap'},
    '16': {'name': 'Gap 0.720 Y', 'ar': 1.909, 'g_min': 0.720, 'gy': 0.720, 'gz': 7.920, 'g_diag': 1.334, 'orient': 'Y', 'type': 'gap'},
    '17': {'name': 'Gap 0.534 Y', 'ar': 2.002, 'g_min': 0.534, 'gy': 0.534, 'gz': 8.284, 'g_diag': 1.454, 'orient': 'Y', 'type': 'gap'},
    '18': {'name': 'Gap 0.350 Y', 'ar': 2.101, 'g_min': 0.350, 'gy': 0.350, 'gz': 8.661, 'g_diag': 1.583, 'orient': 'Y', 'type': 'gap'},
}

odbs = sorted(glob.glob(os.path.join(SCRIPT_DIR, "[0-1][0-9]_AR*.odb")))
print("Found {} ODBs to extract stress-strain curves from.".format(len(odbs)))

results = {}

for odb_path in odbs:
    base = os.path.splitext(os.path.basename(odb_path))[0]
    idx_str = base[:2]
    spec = MODEL_SPECS.get(idx_str, None)
    if not spec:
        continue

    # Cell Area
    if spec['type'] == 'square':
        area_mm2 = (math.pi * R_FIBER_MM**2) / VF  # 1-fiber cell
    else:
        area_mm2 = (2.0 * math.pi * R_FIBER_MM**2) / VF  # 2-fiber cell

    odb = openOdb(odb_path, readOnly=True)
    step = odb.steps['Compression_Step']

    # Extract history outputs
    rf1_history = None
    lpf_history = None

    for hr in step.historyRegions.values():
        if 'RF1' in hr.historyOutputs:
            rf1_history = hr.historyOutputs['RF1'].data
        if 'LPF' in hr.historyOutputs:
            lpf_history = hr.historyOutputs['LPF'].data

    # Also extract displacement U1 from end frames if needed
    # Riks reference displacement was -0.015 mm
    disp_ref = 0.015

    # Match time points
    strains = []
    stresses = []
    lpfs = []

    if rf1_history and lpf_history:
        # Dictionary of time -> lpf
        lpf_dict = {round(pt[0], 6): pt[1] for pt in lpf_history}
        for t, rf in rf1_history:
            t_key = round(t, 6)
            if t_key in lpf_dict:
                lpf_val = lpf_dict[t_key]
                # Nominal compressive strain: (LPF * disp_ref) / L_X_MM
                eps = (lpf_val * disp_ref) / L_X_MM
                sig = abs(rf) / area_mm2
                strains.append(round(eps * 100.0, 4))  # in %
                stresses.append(round(sig, 2))  # in MPa
                lpfs.append(round(lpf_val, 4))

    # Peak stress
    peak_sig = max(stresses) if stresses else 0.0
    peak_idx = stresses.index(peak_sig) if stresses else 0
    peak_eps = strains[peak_idx] if strains else 0.0

    # Initial modulus (slope between 0.1% and 0.3% strain)
    e_mod = 0.0
    valid_pts = [(e, s) for e, s in zip(strains, stresses) if 0.05 <= e <= 0.40]
    if len(valid_pts) >= 2:
        e1, s1 = valid_pts[0]
        e2, s2 = valid_pts[-1]
        if e2 > e1:
            e_mod = (s2 - s1) / ((e2 - e1) * 0.01 * 1000.0)  # GPa

    odb.close()

    results[idx_str] = {
        'model_name': base,
        'spec_name': spec['name'],
        'aspect_ratio': spec['ar'],
        'orient': spec['orient'],
        'type': spec['type'],
        'g_min': spec['g_min'],
        'g_y': spec['gy'],
        'g_z': spec['gz'],
        'g_diag': spec['g_diag'],
        'peak_stress_MPa': peak_sig,
        'peak_strain_pct': peak_eps,
        'modulus_GPa': round(e_mod, 1),
        'n_points': len(stresses),
        'strains_pct': strains,
        'stresses_MPa': stresses,
        'lpfs': lpfs
    }
    print("Model #{}: {:<16} | AR={:.3f} | g_min={:.3f} um | Peak Stress = {:6.1f} MPa at {:4.2f}% strain | E = {:5.1f} GPa".format(
          idx_str, spec['name'], spec['ar'], spec['g_min'], peak_sig, peak_eps, e_mod))

out_json = os.path.join(SCRIPT_DIR, "stress_strain_results.json")
with open(out_json, 'w') as f:
    json.dump(results, f, indent=2)

print("\n[SUCCESS] Extracted stress-strain results for {} models to: {}".format(len(results), out_json))

