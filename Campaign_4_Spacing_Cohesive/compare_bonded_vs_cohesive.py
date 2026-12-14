# ==============================================================================
# Post-Processor & Benchmark Comparator: Bonded vs. Cohesive Interface
#
# Compares macroscopic stress-strain response, peak compressive strength,
# and quantifies the exact knockdown caused by interfacial debonding:
#   Delta_sigma = sigma_bonded - sigma_cohesive
#
# Usage:
#   abaqus python compare_bonded_vs_cohesive.py
# ==============================================================================
import os
import sys
import math
import json
import csv

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else os.getcwd()
PARENT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "1_Inter_Fiber_Distance_Sensitivity"))

L_X_MM = 0.500
R_FIBER_MM = 0.0036
VF = 0.68

BENCHMARKS = [
    {
        'id': '01',
        'name': 'Diamond Packing (AR=1.00)',
        'type': 'diamond',
        'bonded_odb': os.path.join(PARENT_DIR, '10_AR1_00_Diamond_P1_0_B7_0.odb'),
        'cohesive_odb': os.path.join(SCRIPT_DIR, '01_Benchmark_Diamond_AR1_00_Cohesive.odb') if os.path.exists(os.path.join(SCRIPT_DIR, '01_Benchmark_Diamond_AR1_00_Cohesive.odb')) else os.path.join(SCRIPT_DIR, '01_Diamond_Cohesive.odb'),
        'color': '#8E44AD'
    },
    {
        'id': '02',
        'name': 'Square Packing (AR=1.00)',
        'type': 'square',
        'bonded_odb': os.path.join(PARENT_DIR, '09_AR1_00_Square_P1_0_B7_0.odb'),
        'cohesive_odb': os.path.join(SCRIPT_DIR, '02_Benchmark_Square_AR1_00_Cohesive.odb'),
        'color': '#27AE60'
    },
    {
        'id': '03',
        'name': 'Gap 0.350 Y (AR=2.10)',
        'type': 'gap',
        'bonded_odb': os.path.join(PARENT_DIR, '18_AR2_10_Gap_0_350_Y_P1_0_B7_0.odb'),
        'cohesive_odb': os.path.join(SCRIPT_DIR, '03_Benchmark_Gap_0_350_Y_Cohesive.odb'),
        'color': '#C0392B'
    }
]

def extract_curve(odb_path, model_type):
    if not os.path.exists(odb_path):
        return None
    try:
        from odbAccess import openOdb
        odb = openOdb(odb_path, readOnly=True)
        step = odb.steps['Compression_Step']

        if model_type == 'square':
            area_mm2 = (math.pi * R_FIBER_MM**2) / VF
        else:
            area_mm2 = (2.0 * math.pi * R_FIBER_MM**2) / VF

        rf1_data = None
        u1_data = None
        lpf_data = None

        for hr in step.historyRegions.values():
            if 'RF1' in hr.historyOutputs: rf1_data = hr.historyOutputs['RF1'].data
            if 'U1' in hr.historyOutputs:  u1_data  = hr.historyOutputs['U1'].data
            if 'LPF' in hr.historyOutputs: lpf_data = hr.historyOutputs['LPF'].data

        strains = []
        stresses = []
        n_pts = len(rf1_data) if rf1_data else 0

        for i in range(n_pts):
            lpf_val = lpf_data[i][1] if lpf_data and i < len(lpf_data) else 1.0
            if lpf_val <= 0.0:
                # Once compressive capacity is fully shed and LPF crosses zero, stop extracting
                if len(strains) > 5:
                    break
                else:
                    continue
            rf = abs(rf1_data[i][1])
            u1 = abs(u1_data[i][1]) if u1_data else (abs(lpf_val) * 0.015)
            strains.append((u1 / L_X_MM) * 100.0)
            stresses.append(rf / area_mm2)

        odb.close()
        peak_stress = max(stresses) if stresses else 0.0
        return {
            'strains': strains,
            'stresses': stresses,
            'peak_stress': round(peak_stress, 1)
        }
    except Exception as e:
        print("[ERROR] Failed to extract %s: %s" % (odb_path, str(e)))
        return None

def main():
    print("="*75)
    print(" EXTRACTING & COMPARING BONDED VS. COHESIVE BENCHMARK RESULTS")
    print("="*75)

    results = []
    plot_data = {}

    for bench in BENCHMARKS:
        b_res = extract_curve(bench['bonded_odb'], bench['type'])
        c_res = extract_curve(bench['cohesive_odb'], bench['type'])

        b_peak = b_res['peak_stress'] if b_res else 0.0
        c_peak = c_res['peak_stress'] if c_res else 0.0
        knockdown_mpa = round(b_peak - c_peak, 1) if (b_res and c_res) else 0.0
        knockdown_pct = round((knockdown_mpa / b_peak) * 100.0, 1) if (b_res and c_res and b_peak > 0) else 0.0

        print("\nBenchmark: %s" % bench['name'])
        print("  -> Bonded Peak:    %.1f MPa" % b_peak)
        if c_res:
            print("  -> Cohesive Peak:  %.1f MPa" % c_peak)
            print("  -> Knockdown:      %.1f MPa (%.1f%%)" % (knockdown_mpa, knockdown_pct))
        else:
            print("  -> Cohesive Peak:  [Pending ODB solution]")

        results.append({
            'id': bench['id'],
            'name': bench['name'],
            'bonded_peak_MPa': b_peak,
            'cohesive_peak_MPa': c_peak if c_res else 'N/A',
            'knockdown_MPa': knockdown_mpa if c_res else 'N/A',
            'knockdown_pct': knockdown_pct if c_res else 'N/A'
        })
        plot_data[bench['id']] = {
            'name': bench['name'],
            'color': bench['color'],
            'bonded': b_res,
            'cohesive': c_res
        }

    # Save summary CSV
    csv_path = os.path.join(SCRIPT_DIR, "cohesive_benchmark_summary.csv")
    with open(csv_path, 'w') as f:
        writer = csv.DictWriter(f, fieldnames=['id', 'name', 'bonded_peak_MPa', 'cohesive_peak_MPa', 'knockdown_MPa', 'knockdown_pct'])
        writer.writeheader()
        writer.writerows(results)
    print("\n[SUCCESS] Summary saved to: %s" % csv_path)

    # Save curve data for plotting with standard matplotlib
    json_path = os.path.join(SCRIPT_DIR, "cohesive_benchmark_curves.json")
    with open(json_path, 'w') as f:
        json.dump(plot_data, f, indent=2)
    print("[SUCCESS] Curve histories saved to: %s" % json_path)

if __name__ == '__main__':
    main()

