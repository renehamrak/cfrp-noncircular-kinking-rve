# ==============================================================================
# Cohesive Zone Benchmark Generator: 3 Representative Extreme Cases
#
# Generates cohesive traction-separation models with cohesive interfaces
# across ALL fibers (center fiber + 4 corner quarter-fibers = 2 full fibers in staggered;
# 1 center fiber in square):
#   1. Diamond Packing (#10): Negative Control (Debonding 100% suppressed)
#   2. Square Packing  (#09): Threshold Benchmark (Camarena debonds at 99.9% of peak: 1169.6 MPa)
#   3. Gap 0.350 Y     (#18): Critical Pre-Peak Debonding (Camarena debonds at 70.3% of peak: 892.7 MPa)
#
# Usage:
#   python build_cohesive_benchmarks.py [--cae]
# ==============================================================================

import os
import math
import sys
import shutil
import re

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else os.getcwd()
PARENT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "1_Inter_Fiber_Distance_Sensitivity"))

# ==============================================================================
# COHESIVE INTERFACE MATERIAL & CONTACT PROPERTIES
# Literature Source:
#   Camarena, Clarke, & Ennis (Sandia National Laboratories, 2021)
#   "Development of a compressive failure model for carbon fiber composites and
#    associated uncertainties", Composites Science and Technology, 211, 108855.
#   (Baseline interface properties from Herraez et al. 2020 & Naya et al. 2017)
# ==============================================================================
# 1. Initial Elastic Interface Stiffness (Penalty, Camarena et al. 2021 Table 3):
#    k_n = k_s = 100 GPa/um = 1.0e8 N/mm^3
#    Unit conversion: 100 GPa/um = 100e3 (N/mm^2) / 1e-3 mm = 1.0e8 N/mm^3.
#    Ensures artificial pre-debonding interface compliance remains negligible
#    relative to matrix shear/normal stiffness across sub-micron ligaments.
K_PENALTY = 1.0e8  # N/mm^3

# 2. Interfacial Damage Initiation Strengths (Camarena et al. 2021 Table 3):
#    N_int = 57.0 MPa (Mode I normal tensile peeling strength)
#    S_int = 85.0 MPa (Mode II/III interfacial shear strength)
#    Quadratic criterion: ( <t_n> / N_int )^2 + ( t_s / S_int )^2 >= 1.0
N_INT = 57.0  # MPa
S_INT = 85.0  # MPa

# 3. Interfacial Fracture Toughness (Critical Strain Energy Release Rates, Table 3):
#    G_Ic  = 0.007 N/mm = 7.0 J/m^2 (Mode I normal cleavage toughness)
#    G_IIc = 0.080 N/mm = 80.0 J/m^2 (Mode II shear fracture toughness)
#    Mixed-Mode Law: Benzeggagh-Kenane (BK) criterion with exponent eta = 1.20
G_IC  = 0.007  # N/mm (mJ/mm^2)
G_IIC = 0.080  # N/mm (mJ/mm^2)
BK_ETA = 1.20

# 4. Numerical Viscous Regularization & Post-Debond Friction:
#    visc = 1.0e-5 s (Restores positive definiteness during softening in Abaqus/Standard)
#    mu_fric = 0.30 (Hard normal contact + Coulomb friction after cohesive separation)
VISC_REG = 1.0e-5
MU_FRIC = 0.30

# 5. Maximum Increments:
#    Imposes an upper limit of 50 increments on the Riks compression step.
#    50 increments captures the pre-peak elastic-plastic compression (Inc 1-16),
#    the limit load peak, and the full post-peak softening down to zero load (Inc 17-27),
#    preventing excessive cluster compute time once the specimen has completely failed.
MAX_INCR = 50

# ==============================================================================
# 3 REPRESENTATIVE BENCHMARK CONFIGURATIONS
# ==============================================================================
BENCHMARKS = [
    {
        'id': '01',
        'key': 'Diamond',
        'source_inp': '10_AR1_00_Diamond_P1_0_B7_0.inp',
        'target_inp': '01_Benchmark_Diamond_AR1_00_Cohesive.inp',
        'model_name': '01_Diamond_Cohesive',
        'aspect_ratio': 1.000,
        'g_y': 3.743,
        'g_z': 3.743,
        'bonded_peak': 1339.7,
        'bonded_debond': 0.0,
        'role': 'Negative Control: Wide in-plane spacing (gY=3.74 um) suppresses peeling. Cohesive model confirms near-zero knockdown across all fibers.'
    },
    {
        'id': '02',
        'key': 'Square',
        'source_inp': '09_AR1_00_Square_P1_0_B7_0.inp',
        'target_inp': '02_Benchmark_Square_AR1_00_Cohesive.inp',
        'model_name': '02_Square_Cohesive',
        'aspect_ratio': 1.000,
        'g_y': 0.538,
        'g_z': 0.538,
        'bonded_peak': 1170.3,
        'bonded_debond': 1169.6,
        'role': 'Threshold Benchmark: Square packing (gY=0.54 um) reaches Camarena initiation right at peak (1169.6 MPa, 99.9%).'
    },
    {
        'id': '03',
        'key': 'Gap_0_350_Y',
        'source_inp': '18_AR2_10_Gap_0_350_Y_P1_0_B7_0.inp',
        'target_inp': '03_Benchmark_Gap_0_350_Y_Cohesive.inp',
        'model_name': '03_Gap_0_350_Y_Cohesive',
        'aspect_ratio': 2.101,
        'g_y': 0.350,
        'g_z': 8.661,
        'bonded_peak': 1270.2,
        'bonded_debond': 892.7,
        'role': 'Critical Premature Debonding: Severely pinched ligament (gY=0.35 um) causes peeling spike and debonds at 70.3% of peak (892.7 MPa).'
    }
]

def build_cohesive_benchmark(source_path, target_path):
    """
    Parses an existing validated bonded INP model, duplicates interface nodes across ALL fibers
    (central fiber + all 4 corner quarter-fibers), updates end boundary couplings,
    and inserts surface-based cohesive contact.
    """
    if not os.path.exists(source_path):
        raise IOError("Source INP not found: %s" % source_path)

    print("\n" + "="*70)
    print(" Building: %s" % os.path.basename(target_path))
    print(" From:     %s" % os.path.basename(source_path))
    print("="*70)

    with open(source_path, 'r') as f:
        lines = f.readlines()

    # Step 1: Parse Part-Level Nodes, Elements, and Elsets ONLY (stop at *End Part to avoid Reference Point nodes)
    nodes = {}
    elems = {}
    mat_elems = set()
    fib_elems = set()
    sec = None

    for line in lines:
        ls = line.strip()
        if ls.startswith('*'):
            lsu = ls.upper()
            if lsu.startswith('*END PART'): sec = None; continue
            if lsu.startswith('*ASSEMBLY'): sec = 'ASSEMBLY'; continue
            if sec != 'ASSEMBLY':
                if lsu == '*NODE' or lsu.startswith('*NODE,'): sec = 'NODE'
                elif lsu.startswith('*ELEMENT'): sec = 'ELEMENT'
                elif 'ELSET=ALL_MATRIX' in lsu: sec = 'MAT_ELSET'
                elif 'ELSET=ALL_FIBER' in lsu: sec = 'FIB_ELSET'
                elif lsu.startswith('*ELSET') or lsu.startswith('*NSET'): sec = 'OTHER'
                else: sec = 'OTHER'
            continue
        if sec == 'NODE':
            p = [x.strip() for x in ls.split(',')]
            if len(p) >= 4:
                nodes[int(p[0])] = (float(p[1]), float(p[2]), float(p[3]))
        elif sec == 'ELEMENT':
            p = [x.strip() for x in ls.split(',')]
            if len(p) >= 9:
                elems[int(p[0])] = [int(x) for x in p[1:9]]
        elif sec == 'MAT_ELSET':
            for x in ls.replace(',', ' ').split():
                if x.isdigit(): mat_elems.add(int(x))
        elif sec == 'FIB_ELSET':
            for x in ls.replace(',', ' ').split():
                if x.isdigit(): fib_elems.add(int(x))

    # Step 2: Identify Shared Interface Nodes across ALL fibers (Center + 4 Corner Quarter-Fibers)
    fib_nodes = set()
    for eid in fib_elems: fib_nodes.update(elems[eid])
    mat_nodes = set()
    for eid in mat_elems: mat_nodes.update(elems[eid])
    all_shared = fib_nodes.intersection(mat_nodes)

    print("  -> Total Part Nodes: %d" % len(nodes))
    print("  -> Total Shared Interface Nodes across ALL fibers: %d" % len(all_shared))

    # Step 3: Duplicate ALL shared interface nodes for Matrix Elements
    max_node_id = max(nodes.keys())
    node_dupl_map = {}
    new_nodes_lines = []
    end_0_new = []
    end_L_new = []
    lat_z_neg_new = []
    lat_z_pos_new = []

    x_min = min(c[0] for c in nodes.values())
    x_max = max(c[0] for c in nodes.values())
    z_min = min(c[2] for c in nodes.values())
    z_max = max(c[2] for c in nodes.values())
    tol = 1e-4

    for nid in sorted(list(all_shared)):
        max_node_id += 1
        node_dupl_map[nid] = max_node_id
        x, y, z = nodes[nid]
        new_nodes_lines.append("  %10d,  %.12e,  %.12e,  %.12e\n" % (max_node_id, x, y, z))
        if abs(x - x_min) < tol:
            end_0_new.append(max_node_id)
        elif abs(x - x_max) < tol:
            end_L_new.append(max_node_id)
        if abs(z - z_min) < tol:
            lat_z_neg_new.append(max_node_id)
        elif abs(z - z_max) < tol:
            lat_z_pos_new.append(max_node_id)

    print("  -> Created %d duplicate nodes (IDs %d to %d)" % (len(node_dupl_map), min(node_dupl_map.values()), max_node_id))
    print("  -> Duplicate nodes on End X=0: %d, on End X=L: %d" % (len(end_0_new), len(end_L_new)))
    print("  -> Duplicate nodes on Z_Neg: %d, on Z_Pos: %d" % (len(lat_z_neg_new), len(lat_z_pos_new)))

    # Step 4: Identify Hex Element Faces on the Fiber-Matrix Interface
    HEX_FACES = [
        ('S1', (0, 1, 2, 3)),
        ('S2', (4, 7, 6, 5)),
        ('S3', (0, 4, 5, 1)),
        ('S4', (1, 5, 6, 2)),
        ('S5', (2, 6, 7, 3)),
        ('S6', (3, 7, 4, 0)),
    ]

    # Fiber surface faces: all faces on the boundary between fiber and matrix
    fib_surf_faces = []
    fib_facets = set()
    for eid in sorted(list(fib_elems)):
        conn = elems[eid]
        for sname, f_idx in HEX_FACES:
            fnodes = tuple(conn[i] for i in f_idx)
            if all(nid in all_shared for nid in fnodes):
                fib_surf_faces.append((eid, sname))
                fib_facets.add(frozenset(fnodes))

    # Matrix surface faces: strictly faces that 1-to-1 geometrically match a fiber boundary facet!
    # (Checking frozenset(fnodes) in fib_facets prevents capturing internal side/end faces
    # of 1-element-thick matrix bridging ligaments where all nodes happen to lie in all_shared)
    mat_surf_faces = []
    updated_mat_elems = {}
    for eid in sorted(list(mat_elems)):
        conn = elems[eid]
        for sname, f_idx in HEX_FACES:
            fnodes = tuple(conn[i] for i in f_idx)
            if frozenset(fnodes) in fib_facets:
                mat_surf_faces.append((eid, sname))
        if any(nid in node_dupl_map for nid in conn):
            new_conn = [node_dupl_map.get(nid, nid) for nid in conn]
            updated_mat_elems[eid] = new_conn

    print("  -> Fiber Interface Faces:  %d" % len(fib_surf_faces))
    print("  -> Matrix Interface Faces: %d" % len(mat_surf_faces))

    # Step 5: Write the Cohesive Model INP
    with open(target_path, 'w') as f_out:
        in_part = False
        in_node_sec = False
        in_elem_sec = False
        curr_nset = None
        
        for line in lines:
            ls = line.strip()
            lsu = ls.upper()

            # Skip redundant preselect history output to avoid 10,000 request limit
            if lsu == '*OUTPUT, HISTORY, VARIABLE=PRESELECT':
                continue

            if lsu.startswith('*PART, NAME=COMPOSITE'):
                in_part = True
                f_out.write(line)
                continue

            if in_part and (lsu == '*NODE' or lsu.startswith('*NODE,')):
                in_node_sec = True
                f_out.write(line)
                continue

            if in_node_sec and ls.startswith('*'):
                in_node_sec = False
                for nl in new_nodes_lines:
                    f_out.write(nl)
                # do not continue, process the current keyword line below

            if lsu.startswith('*ELEMENT'):
                in_elem_sec = True
                f_out.write(line)
                continue
            elif in_elem_sec and ls.startswith('*'):
                in_elem_sec = False

            if in_elem_sec and ls and not ls.startswith('*'):
                p = [x.strip() for x in ls.split(',')]
                if len(p) >= 9 and int(p[0]) in updated_mat_elems:
                    eid = int(p[0])
                    nc = updated_mat_elems[eid]
                    f_out.write("  %8d, %8d, %8d, %8d, %8d, %8d, %8d, %8d, %8d\n" % (
                        eid, nc[0], nc[1], nc[2], nc[3], nc[4], nc[5], nc[6], nc[7]
                    ))
                    continue

            # Flush previous node set if a new keyword line is encountered
            if ls.startswith('*') and curr_nset:
                nu = curr_nset.upper()
                if nu in ['END_X_0', 'AS_END_X_0'] and end_0_new:
                    for i in range(0, len(end_0_new), 16):
                        f_out.write(", ".join(str(n) for n in end_0_new[i:i+16]) + "\n")
                elif nu in ['END_X_L', 'AS_END_X_L'] and end_L_new:
                    for i in range(0, len(end_L_new), 16):
                        f_out.write(", ".join(str(n) for n in end_L_new[i:i+16]) + "\n")
                elif nu in ['LATERAL_Z_NEG', 'AS_LATERAL_Z_NEG'] and lat_z_neg_new:
                    for i in range(0, len(lat_z_neg_new), 16):
                        f_out.write(", ".join(str(n) for n in lat_z_neg_new[i:i+16]) + "\n")
                elif nu in ['LATERAL_Z_POS', 'AS_LATERAL_Z_POS'] and lat_z_pos_new:
                    for i in range(0, len(lat_z_pos_new), 16):
                        f_out.write(", ".join(str(n) for n in lat_z_pos_new[i:i+16]) + "\n")
                curr_nset = None

            # Update boundary node sets with the duplicate matrix nodes
            if lsu.startswith('*NSET'):
                for p in ls.split(','):
                    if 'nset=' in p.lower():
                        curr_nset = p.split('=')[1].strip()
                f_out.write(line)
                continue

            # Inject Interface Surfaces at Part Level
            if lsu.startswith('*END PART'):
                in_part = False
                f_out.write("**\n** -------------------------------------------------------------------------\n")
                f_out.write("** COHESIVE INTERFACE SURFACES ACROSS ALL FIBERS (PART LEVEL)\n")
                f_out.write("** -------------------------------------------------------------------------\n")
                f_out.write("*Surface, type=ELEMENT, name=SURF_FIBER_IFACE\n")
                for eid, sname in fib_surf_faces:
                    f_out.write("  %d, %s\n" % (eid, sname))
                f_out.write("*Surface, type=ELEMENT, name=SURF_MATRIX_IFACE\n")
                for eid, sname in mat_surf_faces:
                    f_out.write("  %d, %s\n" % (eid, sname))
                f_out.write(line)
                continue

            # Inject Cohesive Contact Pair at Model Level right after *End Assembly
            if lsu.startswith('*END ASSEMBLY'):
                f_out.write(line)
                f_out.write("**\n** -------------------------------------------------------------------------\n")
                f_out.write("** COHESIVE INTERFACE CONTACT PAIR (MODEL LEVEL)\n")
                f_out.write("** -------------------------------------------------------------------------\n")
                f_out.write("*Contact Pair, interaction=COHESIVE_INTERACTION, type=SURFACE TO SURFACE, SMALL SLIDING\n")
                f_out.write("Composite-1.SURF_FIBER_IFACE, Composite-1.SURF_MATRIX_IFACE\n")
                continue

            # Inject Cohesive Interaction Property before *Step
            if lsu.startswith('*STEP'):
                f_out.write("**\n** -------------------------------------------------------------------------\n")
                f_out.write("** COHESIVE TRACTION-SEPARATION & DAMAGE DEFINITION\n")
                f_out.write("** -------------------------------------------------------------------------\n")
                f_out.write("*Surface Interaction, name=COHESIVE_INTERACTION\n")
                f_out.write("*Cohesive Behavior\n")
                f_out.write(" %.6e, %.6e, %.6e\n" % (K_PENALTY, K_PENALTY, K_PENALTY))
                f_out.write("*Damage Initiation, criterion=QUADS\n")
                f_out.write(" %.2f, %.2f, %.2f\n" % (N_INT, S_INT, S_INT))
                f_out.write("*Damage Evolution, type=ENERGY, mixed mode behavior=BK, power=%.2f, softening=LINEAR\n" % BK_ETA)
                f_out.write(" %.4f, %.4f, %.4f\n" % (G_IC, G_IIC, G_IIC))
                f_out.write("*Damage Stabilization\n")
                f_out.write(" %.2e\n" % VISC_REG)
                f_out.write("*Surface Behavior, pressure-overclosure=HARD\n")
                f_out.write("*Friction\n")
                f_out.write(" %.2f\n**\n" % MU_FRIC)
                
                # Impose maximum increments limit (e.g. inc=50)
                step_line = re.sub(r'inc=\d+', 'inc=%d' % MAX_INCR, line, flags=re.IGNORECASE)
                f_out.write(step_line)
                continue

            # Output contact damage and separation variables in FIELD output
            if lsu.startswith('*OUTPUT, FIELD'):
                f_out.write(line)
                f_out.write("*Contact Output\n")
                f_out.write("CDISP, CSTRESS, CSDMG\n")
                continue

            # Ensure History Output tracks both RF1 and U1 for RP_Load
            if lsu.startswith('*NODE OUTPUT, NSET=RP_LOAD'):
                f_out.write(line)
                f_out.write("RF1, U1\n")
                continue
            if ls == 'RF1,' or ls == 'RF1':
                continue

            f_out.write(line)

    print("[SUCCESS] Created: %s" % target_path)

def build_cae_database(benchmarks=None):
    """Builds a unified .cae database containing all 3 models for visual inspection."""
    if benchmarks is None:
        benchmarks = BENCHMARKS
    print("\n" + "="*70)
    print(" Building unified Cohesive_Zone_Benchmarks_Updated.cae database...")
    print("="*70)
    cae_script = os.path.join(SCRIPT_DIR, "_build_cae_tmp.py")
    script_dir_fwd = SCRIPT_DIR.replace('\\', '/')
    cae_path_fwd = os.path.join(SCRIPT_DIR, 'Cohesive_Zone_Benchmarks_Updated.cae').replace('\\', '/')
    with open(cae_script, 'w') as f:
        f.write("import os\nfrom abaqus import mdb\nfrom abaqusConstants import *\n")
        f.write("script_dir = '%s'\nos.chdir(script_dir)\n" % script_dir_fwd)
        for bench in benchmarks:
            inp_fwd = os.path.join(SCRIPT_DIR, bench['target_inp']).replace('\\', '/')
            f.write("print('Importing %s...')\n" % bench['model_name'])
            f.write("mdb.ModelFromInputFile(name='%s', inputFileName='%s')\n" % (
                bench['model_name'], inp_fwd
            ))
        f.write("if 'Model-1' in mdb.models: del mdb.models['Model-1']\n")
        f.write("mdb.saveAs(pathName='%s')\n" % cae_path_fwd)
        f.write("print('[SUCCESS] Saved %s')\n" % cae_path_fwd)

    import subprocess
    cmd = ["abaqus", "cae", "noGUI=" + cae_script]
    ret = subprocess.call(cmd, shell=True)
    if os.path.exists(cae_script): os.remove(cae_script)
    if ret == 0:
        print("[SUCCESS] Cohesive_Zone_Benchmarks.cae successfully updated!")
    else:
        print("[WARN] CAE generation exited with code %d" % ret)

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Cohesive Benchmark Generator with Camarena 2021 Baseline")
    parser.add_argument('--scale-k', type=float, default=1.0, help="Multiplier for cohesive penalty stiffness K_penalty")
    parser.add_argument('--scale-s', type=float, default=1.0, help="Multiplier for shear strength S_int")
    parser.add_argument('--scale-n', type=float, default=1.0, help="Multiplier for normal strength N_int")
    parser.add_argument('--scale-g', type=float, default=1.0, help="Multiplier for fracture toughness G_Ic and G_IIc")
    parser.add_argument('--tag', type=str, default="", help="Optional suffix tag for INP and model names")
    parser.add_argument('--no-cae', action='store_true', help="Skip CAE database generation")
    args = parser.parse_args()

    global K_PENALTY, N_INT, S_INT, G_IC, G_IIC
    K_PENALTY *= args.scale_k
    N_INT *= args.scale_n
    S_INT *= args.scale_s
    G_IC *= args.scale_g
    G_IIC *= args.scale_g

    tag_str = ("_" + args.tag) if args.tag else ""

    print("="*75)
    print(" GENERATING COHESIVE ZONE BENCHMARKS (Camarena et al. 2021 Baseline)")
    print(" Interface covers ALL fibers (Center + 4 Corner Quarter-Fibers)")
    if tag_str:
        print(" Active Parametric Variation Tag: %s" % tag_str)
    print("="*75)
    print("Cohesive Parameters:")
    print("  Penalty Stiffness Knn = Kss = Ktt: %.1e N/mm^3 (scale=%.2f)" % (K_PENALTY, args.scale_k))
    print("  Normal Strength N_int:             %.1f MPa (scale=%.2f)" % (N_INT, args.scale_n))
    print("  Shear Strength S_int:              %.1f MPa (scale=%.2f)" % (S_INT, args.scale_s))
    print("  Fracture Toughness G_Ic / G_IIc:   %.4f / %.4f N/mm (scale=%.2f, BK eta=%.2f)" % (G_IC, G_IIC, args.scale_g, BK_ETA))
    print("  Viscous Regularization:            %.1e s" % VISC_REG)
    print("  Max Step Increments (Limit):       %d" % MAX_INCR)

    active_benchmarks = []
    for bench in BENCHMARKS:
        b_copy = dict(bench)
        if tag_str:
            base, ext = os.path.splitext(b_copy['target_inp'])
            b_copy['target_inp'] = base + tag_str + ext
            b_copy['model_name'] = b_copy['model_name'] + tag_str
        active_benchmarks.append(b_copy)

        src = os.path.join(PARENT_DIR, b_copy['source_inp'])
        tgt = os.path.join(SCRIPT_DIR, b_copy['target_inp'])
        build_cohesive_benchmark(src, tgt)

    print("\n" + "="*75)
    print(" ALL 3 COHESIVE BENCHMARK INP MODELS READY")
    print("="*75)

    if not args.no_cae:
        build_cae_database(active_benchmarks)

if __name__ == '__main__':
    main()
