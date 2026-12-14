# ==============================================================================
# Study 3 Model Builder: Fiber Volume Fraction (Vf), Fiber Radius (rf),
#                        & Matched-Ligament Decoupling Suite
#
# Structure (Square & Hexagonal_Config_Y tested identically across Blocks A, B, C):
#   - Block A (Vf sweep at rf = 3.6 um): Vf in {0.50, 0.55, 0.60, 0.68, 0.72, 0.75}
#   - Block B (rf sweep at Vf = 0.68):   rf in {2.5, 3.6, 5.0} um
#   - Block C (Matched g_min across rf):
#       Square     (g_sq  = 0.538 um): (2.5, 64.03%), (3.6, 68.00%), (5.0, 70.73%)
#       Hexagonal  (g_hex = 1.115 um): (2.5, 60.63%), (3.6, 68.00%), (5.0, 73.41%)
#
# Key Study 3 Upgrades (over Studies 1 & 2):
#   1. Adaptive transverse mesh <= min(0.32 um, g_min/3); double-biased ligament
#      refinement when g_min/3 < 0.12 um (Square Vf=0.72, 0.75) to avoid >1M elems.
#   2. Parameterized INP mesh-healing merge tolerance (< 0.15 * min_seed) so
#      fine-gap nodes (56 nm) are never falsely merged with adjacent real nodes.
#   3. Cohesive Contact Pair assigns SURF_MATRIX_IFACE as slave and
#      SURF_FIBER_IFACE as master, with Camarena et al. (2021, Table 3) constants:
#      K = 1.0e8 N/mm^3, N_int = 57.0 MPa, S_int = 85.0 MPa,
#      G_Ic = 0.007 N/mm, G_IIc = 0.080 N/mm, eta_BK = 1.20, visc = 1e-5, mu = 0.30.
#   4. Requests CDISP, CSTRESS, CSDMG, CSQUADSCRT in *Contact Output.
#
# Usage:
#   abaqus cae noGUI=build_fvf_study_models.py
#   abaqus cae noGUI=build_fvf_study_models.py -- --ids 06,16 --no-cae
# ==============================================================================

import os
import sys
import math
import json
import csv
import re
import shutil
import bisect

try:
    from abaqus import mdb
    from abaqusConstants import *
    import part, mesh, assembly, step, interaction, load
except ImportError:
    pass

try:
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    import inspect
    _self_path = inspect.getfile(inspect.currentframe())
    if os.path.exists(_self_path):
        SCRIPT_DIR = os.path.dirname(os.path.abspath(_self_path))
    elif os.path.exists(os.path.join(os.getcwd(), 'EpoxyMat.inp')):
        SCRIPT_DIR = os.getcwd()
    else:
        SCRIPT_DIR = os.path.abspath(os.path.join(os.getcwd(), '5_Ideation_Sandbox', '3_FVF_Sensitivity'))

ROOT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import shared_abaqus_utils

# ==============================================================================
# LOCKED BASELINE & CAMARENA ET AL. (2021, TABLE 3) COHESIVE PARAMETERS
# ==============================================================================
PHI_DEG = 1.0
BETA_DEG = 7.0
L_MM = 0.5
TARGET_LONG_AR = 5.0  # dx_min = 5.0 um in kink band, graded 10 -> 5 -> 10

K_PENALTY = 1.0e8   # N/mm^3 (100 GPa/um)
N_INT = 57.0        # MPa
S_INT = 85.0        # MPa
G_IC = 0.007        # N/mm (7.0 J/m^2)
G_IIC = 0.080       # N/mm (80.0 J/m^2)
BK_ETA = 1.20
VISC_REG = 1.0e-5
MU_FRIC = 0.30
MAX_INCR_BONDED = 60
MAX_INCR_COHESIVE = 60

# Baseline gaps at (rf = 3.6 um, Vf = 0.68)
G_SQ_BASE_UM = 2.0 * 3.6 * (math.sqrt(math.pi / (4.0 * 0.68)) - 1.0)
G_HEX_BASE_UM = 2.0 * 3.6 * (math.sqrt(math.pi / (2.0 * math.sqrt(3.0) * 0.68)) - 1.0)


def vf_for_matched_gap(packing, rf_um, target_gap_um):
    ratio = 1.0 + (target_gap_um / (2.0 * rf_um))
    if packing == 'square':
        return math.pi / (4.0 * (ratio ** 2))
    elif packing == 'hex_y':
        return math.pi / (2.0 * math.sqrt(3.0) * (ratio ** 2))
    raise ValueError("Unknown packing: %s" % packing)


def compute_geometry_metrics(packing, Vf, rf_um):
    r_mm = rf_um * 0.001
    if packing == 'square':
        n_fib = 1.0
        A_cell_mm2 = (math.pi * r_mm ** 2) / Vf
        a_mm = math.sqrt(A_cell_mm2)
        hy_mm = a_mm / 2.0
        hz_mm = a_mm / 2.0
        g_y_um = (2.0 * hy_mm - 2.0 * r_mm) * 1000.0
        g_z_um = g_y_um
        g_diag_um = (math.sqrt(2.0) * a_mm - 2.0 * r_mm) * 1000.0
        g_min_um = g_y_um
    elif packing == 'hex_y':
        n_fib = 2.0
        lam = math.sqrt(3.0)
        A_cell_mm2 = (2.0 * math.pi * r_mm ** 2) / Vf
        hy_mm = math.sqrt(A_cell_mm2 / (4.0 * lam))
        hz_mm = lam * hy_mm
        g_y_um = (2.0 * hy_mm - 2.0 * r_mm) * 1000.0
        g_z_um = (2.0 * hz_mm - 2.0 * r_mm) * 1000.0
        g_diag_um = (math.sqrt(hy_mm ** 2 + hz_mm ** 2) - 2.0 * r_mm) * 1000.0
        g_min_um = min(g_y_um, g_z_um, g_diag_um)
    else:
        raise ValueError("Unknown packing: %s" % packing)

    min_seed_um = min(0.32, g_min_um / 3.0)
    use_biased = (packing == 'square' and min_seed_um < 0.12)
    max_seed_um = 0.28 if use_biased else min_seed_um

    return {
        'n_fibers': n_fib,
        'area_mm2': A_cell_mm2,
        'hy_mm': hy_mm,
        'hz_mm': hz_mm,
        'g_y_um': g_y_um,
        'g_z_um': g_z_um,
        'g_diag_um': g_diag_um,
        'g_min_um': g_min_um,
        'min_seed_um': min_seed_um,
        'max_seed_um': max_seed_um,
        'biased_mesh': use_biased,
    }


def build_study3_matrix():
    """Constructs the 20 unique geometries covering Blocks A, B, and C across Square & Hexagonal Y."""
    matrix = []

    def add_case(gid, packing, blocks, Vf, rf_um, tag):
        m = compute_geometry_metrics(packing, Vf, rf_um)
        entry = {
            'id': gid,
            'name': '%s_%s' % (gid, tag),
            'packing': packing,
            'blocks': blocks,
            'Vf': round(Vf, 6),
            'rf_um': round(rf_um, 4),
        }
        entry.update(m)
        matrix.append(entry)

    # --- SQUARE PACKING (01 - 10) ---
    add_case('01', 'square', ['A'], 0.50, 3.6, 'Sq_A_Vf050_R3_60')
    add_case('02', 'square', ['A'], 0.55, 3.6, 'Sq_A_Vf055_R3_60')
    add_case('03', 'square', ['A'], 0.60, 3.6, 'Sq_A_Vf060_R3_60')
    add_case('04', 'square', ['A', 'B', 'C'], 0.68, 3.6, 'Sq_ABC_Vf068_R3_60')
    add_case('05', 'square', ['A'], 0.72, 3.6, 'Sq_A_Vf072_R3_60')
    add_case('06', 'square', ['A'], 0.75, 3.6, 'Sq_A_Vf075_R3_60')
    add_case('07', 'square', ['B'], 0.68, 2.5, 'Sq_B_Vf068_R2_50')
    add_case('08', 'square', ['B'], 0.68, 5.0, 'Sq_B_Vf068_R5_00')
    vf_sq_25 = vf_for_matched_gap('square', 2.5, G_SQ_BASE_UM)
    vf_sq_50 = vf_for_matched_gap('square', 5.0, G_SQ_BASE_UM)
    add_case('09', 'square', ['C'], vf_sq_25, 2.5, 'Sq_C_Vf0640_R2_50')
    add_case('10', 'square', ['C'], vf_sq_50, 5.0, 'Sq_C_Vf0707_R5_00')

    # --- HEXAGONAL CONFIG Y PACKING (11 - 20) ---
    add_case('11', 'hex_y', ['A'], 0.50, 3.6, 'HexY_A_Vf050_R3_60')
    add_case('12', 'hex_y', ['A'], 0.55, 3.6, 'HexY_A_Vf055_R3_60')
    add_case('13', 'hex_y', ['A'], 0.60, 3.6, 'HexY_A_Vf060_R3_60')
    add_case('14', 'hex_y', ['A', 'B', 'C'], 0.68, 3.6, 'HexY_ABC_Vf068_R3_60')
    add_case('15', 'hex_y', ['A'], 0.72, 3.6, 'HexY_A_Vf072_R3_60')
    add_case('16', 'hex_y', ['A'], 0.75, 3.6, 'HexY_A_Vf075_R3_60')
    add_case('17', 'hex_y', ['B'], 0.68, 2.5, 'HexY_B_Vf068_R2_50')
    add_case('18', 'hex_y', ['B'], 0.68, 5.0, 'HexY_B_Vf068_R5_00')
    vf_hx_25 = vf_for_matched_gap('hex_y', 2.5, G_HEX_BASE_UM)
    vf_hx_50 = vf_for_matched_gap('hex_y', 5.0, G_HEX_BASE_UM)
    add_case('19', 'hex_y', ['C'], vf_hx_25, 2.5, 'HexY_C_Vf0606_R2_50')
    add_case('20', 'hex_y', ['C'], vf_hx_50, 5.0, 'HexY_C_Vf0734_R5_00')

    return matrix


# ==============================================================================
# SAFE INP MESH HEALING (PARAMETERIZED MERGE TOLERANCE)
# ==============================================================================
def heal_inp_mesh_safe(fpath, merge_tol_mm):
    """
    Merges duplicate CAD sweep nodes (< merge_tol_mm) and deletes collapsed
    degenerate elements without risking false merges in sub-100 nm gap meshes.
    """
    if not os.path.exists(fpath):
        return 0, 0
    import numpy as np

    with open(fpath, 'r') as f:
        lines = f.readlines()

    nodes = {}
    elems = {}
    sec = None
    for line in lines:
        ls = line.strip()
        if ls.upper().startswith('*NODE'):
            sec = 'NODE'
            continue
        elif ls.upper().startswith('*ELEMENT'):
            sec = 'ELEMENT'
            continue
        elif ls.startswith('*'):
            sec = None
            continue
        if sec == 'NODE':
            p = [x.strip() for x in ls.split(',')]
            if len(p) >= 4:
                try:
                    nodes[int(p[0])] = np.array([float(x) for x in p[1:4]])
                except Exception:
                    pass
        elif sec == 'ELEMENT':
            p = [x.strip() for x in ls.split(',')]
            if len(p) >= 9:
                try:
                    elems[int(p[0])] = [int(x) for x in p[1:9]]
                except Exception:
                    pass

    sorted_nids = sorted(nodes.keys(), key=lambda n: nodes[n][0])
    node_map = {}
    for idx_i, ni in enumerate(sorted_nids):
        if ni in node_map:
            continue
        ci = nodes[ni]
        idx_j = idx_i + 1
        while idx_j < len(sorted_nids) and (nodes[sorted_nids[idx_j]][0] - ci[0]) < merge_tol_mm:
            nj = sorted_nids[idx_j]
            if nj not in node_map:
                if np.linalg.norm(ci - nodes[nj]) < merge_tol_mm:
                    node_map[nj] = ni
            idx_j += 1

    if not node_map:
        return 0, 0

    degenerate_elems = set()
    updated_elems = {}
    for eid, conn in elems.items():
        new_conn = [node_map.get(n, n) for n in conn]
        if len(set(new_conn)) < len(new_conn):
            degenerate_elems.add(eid)
        else:
            updated_elems[eid] = new_conn

    temp_out = fpath + '.tmp'
    with open(temp_out, 'w') as f_out:
        current_section = 'OTHER'
        for line in lines:
            ls = line.strip()
            if ls.startswith('*'):
                kw = ls.split(',')[0].upper()
                if kw == '*NODE':
                    current_section = 'NODE'
                elif kw == '*ELEMENT':
                    current_section = 'ELEMENT'
                elif kw == '*NSET':
                    current_section = 'NSET'
                elif kw == '*ELSET':
                    current_section = 'ELSET'
                else:
                    current_section = 'OTHER'
                f_out.write(line)
                continue

            if current_section == 'NODE':
                p = [x.strip() for x in ls.split(',')]
                if len(p) >= 4:
                    try:
                        if int(p[0]) in node_map:
                            continue
                    except Exception:
                        pass
                f_out.write(line)
            elif current_section == 'ELEMENT':
                p = [x.strip() for x in ls.split(',')]
                if len(p) >= 9:
                    try:
                        eid = int(p[0])
                        if eid in degenerate_elems:
                            continue
                        f_out.write('%d, %s\n' % (eid, ', '.join(str(n) for n in updated_elems[eid])))
                        continue
                    except Exception:
                        pass
                f_out.write(line)
            elif current_section == 'NSET':
                p = [x.strip() for x in ls.split(',') if x.strip()]
                mapped = []
                for x in p:
                    try:
                        mn = node_map.get(int(x), int(x))
                        if mn not in mapped:
                            mapped.append(mn)
                    except ValueError:
                        mapped.append(x)
                if mapped:
                    f_out.write(', '.join(str(n) for n in mapped) + '\n')
            elif current_section == 'ELSET':
                p = [x.strip() for x in ls.split(',') if x.strip()]
                surv = []
                for x in p:
                    try:
                        e = int(x)
                        if e not in degenerate_elems:
                            surv.append(e)
                    except ValueError:
                        surv.append(x)
                if surv:
                    f_out.write(', '.join(str(e) for e in surv) + '\n')
            else:
                f_out.write(line)

    shutil.move(temp_out, fpath)
    return len(node_map), len(degenerate_elems)


# ==============================================================================
# BUILD BONDED MODEL IN ABAQUS CAE & EXPORT INP
# ==============================================================================
def build_bonded_model(case, write_inp=True):
    model_name = case['name'] + '_Bonded'
    packing = case['packing']
    is_staggered = (packing == 'hex_y')
    r = case['rf_um'] * 0.001
    L = L_MM
    hy = case['hy_mm']
    hz = case['hz_mm']
    sx, sy = hy, hz
    phi_rad = math.radians(PHI_DEG)
    beta_rad_max = math.radians(BETA_DEG)
    min_seed_mm = case['min_seed_um'] * 0.001
    max_seed_mm = case['max_seed_um'] * 0.001

    if model_name in mdb.models:
        del mdb.models[model_name]
    model = mdb.Model(name=model_name)

    # 1. Longitudinal Slicing (Graded AR 10 -> 5 -> 10, identical to Studies 1 & 2)
    ref_long_unit = 0.001
    dx_min = TARGET_LONG_AR * ref_long_unit
    dx_max = max(10.0 * ref_long_unit, dx_min)

    L1 = L / 3.0
    N1 = max(1, int(round(2.0 * L1 / (dx_max + dx_min))))
    l_1 = (2.0 * L1 / N1) - dx_min
    d1 = (dx_min - l_1) / (N1 - 1) if N1 > 1 else 0.0

    L_mid = L / 3.0
    N_mid = max(1, int(round(L_mid / dx_min)))
    l_mid = L_mid / float(N_mid)

    L3 = L - L1 - L_mid
    N3 = N1
    l_N3 = (2.0 * L3 / N3) - dx_min
    d3 = (l_N3 - dx_min) / (N3 - 1) if N3 > 1 else 0.0

    x_coordinates = [0.0]
    for i in range(N1):
        x_coordinates.append(x_coordinates[-1] + l_1 + i * d1)
    for i in range(N_mid):
        x_coordinates.append(x_coordinates[-1] + l_mid)
    for i in range(N3):
        x_coordinates.append(x_coordinates[-1] + dx_min + i * d3)
    x_coordinates[-1] = L

    # 2. Sketches & Swept Parts
    path_sketch = model.ConstrainedSketch(name='MisalignmentPath', sheetSize=2.0)
    path_pts = [(x, shared_abaqus_utils.get_y_wavy(x, L, phi_rad)) for x in x_coordinates]
    path_sketch.Spline(points=path_pts)

    shared_abaqus_utils.create_materials_and_sections(model, SCRIPT_DIR, include_fiber_plasticity=True)

    matrix_sketch = model.ConstrainedSketch(name='MatrixProfile', sheetSize=0.1)
    if not is_staggered:
        matrix_sketch.rectangle(point1=(-sx, -sy), point2=(sx, sy))
        matrix_sketch.CircleByCenterPerimeter(center=(0.0, 0.0), point1=(r, 0.0))
    else:
        p_b1, p_b2 = (-sx + r, -sy), (sx - r, -sy)
        p_r1, p_r2 = (sx, -sy + r), (sx, sy - r)
        p_t1, p_t2 = (sx - r, sy), (-sx + r, sy)
        p_l1, p_l2 = (-sx, sy - r), (-sx, -sy + r)

        matrix_sketch.Line(point1=p_b1, point2=p_b2)
        matrix_sketch.ArcByCenterEnds(center=(sx, -sy), point1=p_r1, point2=p_b2)
        matrix_sketch.Line(point1=p_r1, point2=p_r2)
        matrix_sketch.ArcByCenterEnds(center=(sx, sy), point1=p_t1, point2=p_r2)
        matrix_sketch.Line(point1=p_t1, point2=p_t2)
        matrix_sketch.ArcByCenterEnds(center=(-sx, sy), point1=p_l1, point2=p_t2)
        matrix_sketch.Line(point1=p_l1, point2=p_l2)
        matrix_sketch.ArcByCenterEnds(center=(-sx, -sy), point1=p_b1, point2=p_l2)
        matrix_sketch.CircleByCenterPerimeter(center=(0.0, 0.0), point1=(r, 0.0))

    matrix_part = model.Part(name='Matrix', dimensionality=THREE_D, type=DEFORMABLE_BODY)
    matrix_part.BaseSolidSweep(sketch=matrix_sketch, path=path_sketch)

    fiber_parts = []
    quads = [
        ('FQ1', (r, 0.0), (0.0, r), (0.0, 0.0)),
        ('FQ2', (0.0, r), (-r, 0.0), (0.0, 0.0)),
        ('FQ3', (-r, 0.0), (0.0, -r), (0.0, 0.0)),
        ('FQ4', (0.0, -r), (r, 0.0), (0.0, 0.0)),
    ]
    for qname, p_arc_start, p_arc_end, p_cen in quads:
        sq = model.ConstrainedSketch(name=qname, sheetSize=0.1)
        sq.ArcByCenterEnds(center=p_cen, point1=p_arc_start, point2=p_arc_end)
        sq.Line(point1=p_arc_end, point2=p_cen)
        sq.Line(point1=p_cen, point2=p_arc_start)
        pq = model.Part(name=qname, dimensionality=THREE_D, type=DEFORMABLE_BODY)
        pq.BaseSolidSweep(sketch=sq, path=path_sketch)
        fiber_parts.append(pq)

    if is_staggered:
        corner_sketch = model.ConstrainedSketch(name='CornerFibers', sheetSize=0.1)
        corner_sketch.Line(point1=(-sx, -sy), point2=p_b1)
        corner_sketch.ArcByCenterEnds(center=(-sx, -sy), point1=p_b1, point2=p_l2)
        corner_sketch.Line(point1=p_l2, point2=(-sx, -sy))

        corner_sketch.Line(point1=(sx, -sy), point2=p_r1)
        corner_sketch.ArcByCenterEnds(center=(sx, -sy), point1=p_r1, point2=p_b2)
        corner_sketch.Line(point1=p_b2, point2=(sx, -sy))

        corner_sketch.Line(point1=(sx, sy), point2=p_t1)
        corner_sketch.ArcByCenterEnds(center=(sx, sy), point1=p_t1, point2=p_r2)
        corner_sketch.Line(point1=p_r2, point2=(sx, sy))

        corner_sketch.Line(point1=(-sx, sy), point2=p_l1)
        corner_sketch.ArcByCenterEnds(center=(-sx, sy), point1=p_l1, point2=p_t2)
        corner_sketch.Line(point1=p_t2, point2=(-sx, sy))

        p_c = model.Part(name='Fiber_Corners', dimensionality=THREE_D, type=DEFORMABLE_BODY)
        p_c.BaseSolidSweep(sketch=corner_sketch, path=path_sketch)
        fiber_parts.append(p_c)

    matrix_part.SectionAssignment(region=matrix_part.Set(cells=matrix_part.cells, name='All_Matrix'), sectionName='Section-Matrix')
    for idx, fp in enumerate(fiber_parts):
        fp.SectionAssignment(region=fp.Set(cells=fp.cells, name='Fiber_Cells_%d' % idx), sectionName='Section-Fiber')

    rootAssembly = model.rootAssembly
    inst_m = rootAssembly.Instance(name='Matrix-1', part=matrix_part, dependent=ON)
    inst_f_list = [rootAssembly.Instance(name='Fiber-%d' % (i + 1), part=p, dependent=ON) for i, p in enumerate(fiber_parts)]

    comp_part = rootAssembly.InstanceFromBooleanMerge(
        name='Composite',
        instances=tuple([inst_m] + inst_f_list),
        keepIntersections=ON,
        originalInstances=DELETE,
        domain=GEOMETRY,
    ).part

    # 3. Cell Identification (Fiber vs Matrix)
    mat_cells, fib_cells = [], []
    for c in comp_part.cells:
        p = c.pointOn[0]
        y_w = shared_abaqus_utils.get_y_wavy(p[0], L, phi_rad)
        dy = p[1] - y_w
        dz = p[2]
        if math.sqrt(dy ** 2 + dz ** 2) < r * 0.98:
            fib_cells.append(c)
        elif is_staggered:
            in_corner = False
            for c_z in [-hz, hz]:
                for c_y in [-hy, hy]:
                    if math.sqrt((dz - c_z) ** 2 + (dy - c_y) ** 2) < r * 0.98:
                        in_corner = True
                        break
                if in_corner:
                    break
            if in_corner:
                fib_cells.append(c)
            else:
                mat_cells.append(c)
        else:
            mat_cells.append(c)

    if mat_cells:
        comp_part.Set(cells=part.CellArray(cells=mat_cells), name='All_Matrix')
    if fib_cells:
        comp_part.Set(cells=part.CellArray(cells=fib_cells), name='All_Fiber')

    # 4. Longitudinal Slicing with Kink Band Angle Beta
    planes = []
    for i in range(1, len(x_coordinates) - 1):
        x_bot = x_coordinates[i]
        theta = shared_abaqus_utils.get_local_beta(x_bot, L, beta_rad_max)
        x_top = x_bot - (2.0 * hy) * math.tan(theta)
        for _ in range(3):
            dy = 2.0 * hy + shared_abaqus_utils.get_y_wavy(x_top, L, phi_rad) - shared_abaqus_utils.get_y_wavy(x_bot, L, phi_rad)
            x_top = x_bot - dy * math.tan(theta)
        y_bot = -hy + shared_abaqus_utils.get_y_wavy(x_bot, L, phi_rad)
        y_top = hy + shared_abaqus_utils.get_y_wavy(x_top, L, phi_rad)
        try:
            d_plane = comp_part.DatumPlaneByThreePoints(
                point1=(x_bot, y_bot, 0.0), point2=(x_bot, y_bot, 1.0), point3=(x_top, y_top, 0.0)
            )
            planes.append(comp_part.datums[d_plane.id])
        except Exception:
            pass

    for plane in planes:
        try:
            comp_part.PartitionCellByDatumPlane(datumPlane=plane, cells=comp_part.cells)
        except Exception:
            pass

    tol = 1e-4
    front_faces, back_faces, left_faces, right_faces = [], [], [], []
    ext_faces = [f for f in comp_part.faces if len(f.getCells()) == 1]
    z_coords = [f.pointOn[0][2] for f in ext_faces]
    max_z, min_z = max(z_coords), min(z_coords)

    for f in ext_faces:
        x, y, z = f.pointOn[0]
        if abs(x - 0.0) < tol:
            left_faces.append(f)
        elif abs(x - L) < tol:
            right_faces.append(f)
        else:
            if abs(z - max_z) < tol:
                front_faces.append(f)
            elif abs(z - min_z) < tol:
                back_faces.append(f)

    if left_faces:
        comp_part.Set(faces=part.FaceArray(faces=left_faces), name='End_X_0')
    if right_faces:
        comp_part.Set(faces=part.FaceArray(faces=right_faces), name='End_X_L')
    if front_faces:
        comp_part.Set(faces=part.FaceArray(faces=front_faces), name='Lateral_Z_Pos')
    if back_faces:
        comp_part.Set(faces=part.FaceArray(faces=back_faces), name='Lateral_Z_Neg')

    # 5. Adaptive Transverse Seeding & Mesh Generation
    long_edges, fib_interior_edges = [], []
    box_edges, arc_edges, trans_edges = [], [], []
    for e in comp_part.edges:
        v_indices = e.getVertices()
        if len(v_indices) < 2:
            trans_edges.append(e)
            continue
        v1 = comp_part.vertices[v_indices[0]].pointOn[0]
        v2 = comp_part.vertices[v_indices[1]].pointOn[0]
        dx, dy, dz = abs(v1[0] - v2[0]), abs(v1[1] - v2[1]), abs(v1[2] - v2[2])
        edge_len = math.sqrt(dx ** 2 + dy ** 2 + dz ** 2) + 1e-9
        if dx / edge_len > 0.75:
            long_edges.append(e)
        else:
            pm = e.pointOn[0]
            y_w = shared_abaqus_utils.get_y_wavy(pm[0], L, phi_rad)
            dy_m = pm[1] - y_w
            dz_m = pm[2]
            rad_m = math.sqrt(dy_m ** 2 + dz_m ** 2)
            if (abs(dy_m) < 1e-4 or abs(dz_m) < 1e-4) and rad_m < r - 1e-5:
                fib_interior_edges.append(e)
            elif case['biased_mesh'] and (abs(abs(dy_m) - hy) < 1e-5 or abs(abs(dz_m) - hz) < 1e-5):
                box_edges.append(e)
            elif case['biased_mesh'] and abs(rad_m - r) < 1e-4:
                arc_edges.append(e)
            else:
                trans_edges.append(e)

    fib_interior_seed = min(2.8 * max_seed_mm, 0.00135)
    if case['biased_mesh']:
        if box_edges:
            comp_part.seedEdgeByBias(
                biasMethod=DOUBLE, centerEdges=part.EdgeArray(edges=box_edges),
                minSize=min_seed_mm, maxSize=max_seed_mm, constraint=FREE
            )
        if arc_edges:
            comp_part.seedEdgeByBias(
                biasMethod=DOUBLE, endEdges=part.EdgeArray(edges=arc_edges),
                minSize=min_seed_mm, maxSize=max_seed_mm, constraint=FREE
            )
        if trans_edges:
            comp_part.seedEdgeBySize(edges=part.EdgeArray(edges=trans_edges), size=min_seed_mm, deviationFactor=0)
    else:
        if trans_edges:
            comp_part.seedEdgeBySize(edges=part.EdgeArray(edges=trans_edges), size=min_seed_mm, deviationFactor=0)

    if fib_interior_edges:
        comp_part.seedEdgeBySize(edges=part.EdgeArray(edges=fib_interior_edges), size=fib_interior_seed, constraint=FREE)
    if long_edges:
        comp_part.seedEdgeByNumber(edges=part.EdgeArray(edges=long_edges), number=1, constraint=FIXED)

    comp_part.setMeshControls(regions=comp_part.cells, technique=SWEEP, algorithm=ADVANCING_FRONT)
    elemType1 = mesh.ElemType(elemCode=C3D8R, elemLibrary=STANDARD)
    elemType2 = mesh.ElemType(elemCode=C3D6, elemLibrary=STANDARD)
    comp_part.setElementType(regions=(comp_part.cells,), elemTypes=(elemType1, elemType2))
    comp_part.generateMesh()

    n_nodes = len(comp_part.nodes)
    n_elems = len(comp_part.elements)

    rootAssembly.Instance(name='Composite-1', part=comp_part, dependent=ON)
    inst = rootAssembly.instances['Composite-1']

    # 6. Shear-Shifted Periodic Boundary Conditions (Y)
    rp_y_coord = (L / 2.0, (2.0 * hy) + 0.1, 0.0)
    rp_y_feature = rootAssembly.ReferencePoint(point=rp_y_coord)
    rp_y_reg = rootAssembly.Set(referencePoints=(rootAssembly.referencePoints[rp_y_feature.id],), name='RP_Periodic_Y')

    top_f, bot_f = [], []
    for f in ext_faces:
        x, y, z = f.pointOn[0]
        if abs(x - 0.0) < tol or abs(x - L) < tol:
            continue
        if abs(z - max_z) < tol or abs(z - min_z) < tol:
            continue
        y_center = shared_abaqus_utils.get_y_wavy(x, L, phi_rad)
        y_loc = y - y_center
        if y_loc > hy * 0.35:
            top_f.append(f)
        elif y_loc < -hy * 0.35:
            bot_f.append(f)

    comp_part.Set(faces=part.FaceArray(faces=top_f), name='Set_Y_Pos')
    comp_part.Set(faces=part.FaceArray(faces=bot_f), name='Set_Y_Neg')

    y_pos_nodes = [n for n in inst.sets['Set_Y_Pos'].nodes if 1e-4 < n.coordinates[0] < (L - 1e-4)]
    y_neg_nodes = [n for n in inst.sets['Set_Y_Neg'].nodes if 1e-4 < n.coordinates[0] < (L - 1e-4)]
    z_pos_nodes_raw = inst.sets['Lateral_Z_Pos'].nodes
    z_neg_nodes_raw = inst.sets['Lateral_Z_Neg'].nodes
    z_claimed_labels = set([n.label for n in z_pos_nodes_raw] + [n.label for n in z_neg_nodes_raw])

    bin_size = max(1e-5, min_seed_mm * 0.5)
    pos_by_bin = {}
    for np_node in y_pos_nodes:
        xp, yp, zp = np_node.coordinates
        b_idx = int(math.floor(zp / bin_size))
        pos_by_bin.setdefault(b_idx, []).append(np_node)

    match_count_y = 0
    used_np_labels = set()
    tol_match = max(1e-3, 0.25 * dx_min)

    for nn in y_neg_nodes:
        xn, yn, zn = nn.coordinates
        theta = shared_abaqus_utils.get_local_beta(xn, L, beta_rad_max)
        b_idx = int(math.floor(zn / bin_size))
        candidate_pos = []
        for delta in [-1, 0, 1]:
            candidate_pos.extend(pos_by_bin.get(b_idx + delta, []))

        best_match = None
        min_dist = 9999.0
        for np_node in candidate_pos:
            if np_node.label in used_np_labels:
                continue
            xp, yp, zp = np_node.coordinates
            expected_xp = xn - (yp - yn) * math.tan(theta)
            dist = math.sqrt((expected_xp - xp) ** 2 + (zn - zp) ** 2)
            if dist < min_dist:
                min_dist = dist
                best_match = np_node

        if min_dist < tol_match and best_match is not None:
            used_np_labels.add(best_match.label)
            sp = 'Y_P_%d' % match_count_y
            sn = 'Y_N_%d' % match_count_y
            rootAssembly.Set(nodes=inst.nodes.sequenceFromLabels((best_match.label,)), name=sp)
            rootAssembly.Set(nodes=inst.nodes.sequenceFromLabels((nn.label,)), name=sn)
            for d_idx in [1, 2, 3]:
                if d_idx == 3 and (nn.label in z_claimed_labels or best_match.label in z_claimed_labels):
                    continue
                model.Equation(
                    name='EqY_%d_D%d' % (match_count_y, d_idx),
                    terms=((1.0, sp, d_idx), (-1.0, sn, d_idx), (-1.0, 'RP_Periodic_Y', d_idx))
                )
            match_count_y += 1

    pct_pbc = (100.0 * match_count_y / len(y_neg_nodes)) if y_neg_nodes else 0.0

    # 7. Material Orientations, Step, Couplings & BCs
    for idx, cell in enumerate(comp_part.cells):
        x_approx = cell.pointOn[0][0]
        seg_idx = max(0, min(len(x_coordinates) - 2, bisect.bisect_right(x_coordinates, x_approx) - 1))
        x_start = x_coordinates[seg_idx]
        y_face_center = shared_abaqus_utils.get_y_wavy(x_start, L, phi_rad)
        theta_start = math.atan(phi_rad * math.sin(math.pi * x_start / L))
        origin_geo = (x_start, y_face_center, 0.0)
        pt_x_geo = (x_start + math.cos(theta_start), y_face_center + math.sin(theta_start), 0.0)
        pt_y_geo = (x_start - math.sin(theta_start), y_face_center + math.cos(theta_start), 0.0)
        csys = comp_part.DatumCsysByThreePoints(
            name='Csys_%d' % idx, coordSysType=CARTESIAN, origin=origin_geo, point1=pt_x_geo, point2=pt_y_geo
        )
        cell_set = comp_part.Set(cells=part.CellArray(cells=[cell]), name='Cell_Set_%d' % idx)
        comp_part.MaterialOrientation(
            region=cell_set, orientationType=SYSTEM, axis=AXIS_1, localCsys=comp_part.datums[csys.id]
        )

    shared_abaqus_utils.create_compression_step(model, 'Compression_Step', 'Initial')
    model.steps['Compression_Step'].setValues(maxNumInc=MAX_INCR_BONDED)

    y_end_center = shared_abaqus_utils.get_y_wavy(L, L, phi_rad)
    rp_feature = rootAssembly.ReferencePoint(point=(L + 0.01, y_end_center, 0.0))
    rp_reg = rootAssembly.Set(referencePoints=(rootAssembly.referencePoints[rp_feature.id],), name='RP_Load')

    end_L_nodes = inst.sets['End_X_L'].nodes
    set_end_L = rootAssembly.Set(nodes=end_L_nodes, name='AS_End_X_L')
    model.Coupling(
        name='Load_Coupling', controlPoint=rp_reg, surface=set_end_L,
        influenceRadius=WHOLE_SURFACE, couplingType=KINEMATIC,
        localCsys=None, u1=ON, u2=OFF, u3=OFF, ur1=OFF, ur2=OFF, ur3=OFF
    )
    model.HistoryOutputRequest(name='RF_Output', createStepName='Compression_Step', variables=('RF1', 'U1'), region=rp_reg)

    end_0_nodes = inst.sets['End_X_0'].nodes
    set_end_0 = rootAssembly.Set(nodes=end_0_nodes, name='AS_End_X_0')
    model.DisplacementBC(name='Fix_X0', createStepName='Initial', region=set_end_0, u1=0.0)

    min_dist_to_center = 9999.0
    node_pin = None
    y0_cen = shared_abaqus_utils.get_y_wavy(0.0, L, phi_rad)
    for n in end_0_nodes:
        d = (n.coordinates[1] - y0_cen) ** 2 + n.coordinates[2] ** 2
        if d < min_dist_to_center:
            min_dist_to_center = d
            node_pin = n
    if node_pin:
        set_pin = rootAssembly.Set(nodes=inst.nodes.sequenceFromLabels((node_pin.label,)), name='AS_Pin_Node')
        model.DisplacementBC(name='Fix_RBM', createStepName='Initial', region=set_pin, u2=0.0, u3=0.0)

    model.DisplacementBC(name='Lock_RP_Unused_DOFs', createStepName='Initial', region=rp_reg, u2=0.0, u3=0.0, ur1=0.0, ur2=0.0, ur3=0.0)
    model.DisplacementBC(name='Plane_Strain_Z_Pos', createStepName='Initial', region=inst.sets['Lateral_Z_Pos'], u3=0.0)
    model.DisplacementBC(name='Plane_Strain_Z_Neg', createStepName='Initial', region=inst.sets['Lateral_Z_Neg'], u3=0.0)
    model.DisplacementBC(name='Lock_Macro_Shear', createStepName='Initial', region=rp_y_reg, u1=0.0, u3=0.0, ur1=0.0, ur2=0.0, ur3=0.0)
    model.DisplacementBC(name='Compress', createStepName='Compression_Step', region=rp_reg, u1=-0.03 * L)

    bonded_inp = os.path.abspath(os.path.join(SCRIPT_DIR, '%s.inp' % model_name))
    healed_nodes, removed_elems = 0, 0
    if write_inp:
        if model_name in mdb.jobs:
            del mdb.jobs[model_name]
        mdb.Job(
            name=model_name, model=model_name,
            description='Study 3 Bonded: %s (Vf=%.4f, rf=%.2fum)' % (case['name'], case['Vf'], case['rf_um']),
            type=ANALYSIS, resultsFormat=ODB, numCpus=4, numDomains=4
        )
        mdb.jobs[model_name].writeInput(consistencyChecking=OFF)
        cwd_inp = os.path.abspath(os.path.join(os.getcwd(), '%s.inp' % model_name))
        if os.path.exists(cwd_inp) and cwd_inp != bonded_inp:
            shutil.move(cwd_inp, bonded_inp)

        merge_tol_mm = min(0.00005, 0.15 * min_seed_mm)
        healed_nodes, removed_elems = heal_inp_mesh_safe(bonded_inp, merge_tol_mm)

    return {
        'bonded_model': model_name,
        'bonded_inp': bonded_inp,
        'nodes': n_nodes,
        'elems': n_elems - removed_elems,
        'pbc_pct': pct_pbc,
        'healed_nodes': healed_nodes,
        'removed_elems': removed_elems,
    }


# ==============================================================================
# CONVERT BONDED INP TO COHESIVE INP (MATRIX SLAVE / FIBER MASTER + CSQUADSCRT)
# ==============================================================================
def convert_bonded_to_cohesive_inp(bonded_inp_path, cohesive_inp_path):
    with open(bonded_inp_path, 'r') as f:
        lines = f.readlines()

    nodes = {}
    elems = {}
    mat_elems = set()
    fib_elems = set()
    sec = None

    for line in lines:
        ls = line.strip()
        if ls.startswith('*'):
            lsu = ls.upper()
            if lsu.startswith('*END PART'):
                sec = None
                continue
            if lsu.startswith('*ASSEMBLY'):
                sec = 'ASSEMBLY'
                continue
            if sec != 'ASSEMBLY':
                if lsu == '*NODE' or lsu.startswith('*NODE,'):
                    sec = 'NODE'
                elif lsu.startswith('*ELEMENT'):
                    sec = 'ELEMENT'
                elif 'ELSET=ALL_MATRIX' in lsu:
                    sec = 'MAT_ELSET'
                elif 'ELSET=ALL_FIBER' in lsu:
                    sec = 'FIB_ELSET'
                else:
                    sec = 'OTHER'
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
                if x.isdigit():
                    mat_elems.add(int(x))
        elif sec == 'FIB_ELSET':
            for x in ls.replace(',', ' ').split():
                if x.isdigit():
                    fib_elems.add(int(x))

    fib_nodes = set()
    for eid in fib_elems:
        fib_nodes.update(elems[eid])
    mat_nodes = set()
    for eid in mat_elems:
        mat_nodes.update(elems[eid])
    all_shared = fib_nodes.intersection(mat_nodes)

    max_node_id = max(nodes.keys())
    node_dupl_map = {}
    new_nodes_lines = []
    end_0_new, end_L_new, lat_z_neg_new, lat_z_pos_new = [], [], [], []

    x_min = min(c[0] for c in nodes.values())
    x_max = max(c[0] for c in nodes.values())
    z_min = min(c[2] for c in nodes.values())
    z_max = max(c[2] for c in nodes.values())
    tol = 1e-4

    for nid in sorted(all_shared):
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

    HEX_FACES = [
        ('S1', (0, 1, 2, 3)),
        ('S2', (4, 7, 6, 5)),
        ('S3', (0, 4, 5, 1)),
        ('S4', (1, 5, 6, 2)),
        ('S5', (2, 6, 7, 3)),
        ('S6', (3, 7, 4, 0)),
    ]

    fib_surf_faces = []
    fib_facets = set()
    for eid in sorted(fib_elems):
        conn = elems[eid]
        for sname, f_idx in HEX_FACES:
            fnodes = tuple(conn[i] for i in f_idx)
            if all(nid in all_shared for nid in fnodes):
                fib_surf_faces.append((eid, sname))
                fib_facets.add(frozenset(fnodes))

    mat_surf_faces = []
    updated_mat_elems = {}
    for eid in sorted(mat_elems):
        conn = elems[eid]
        for sname, f_idx in HEX_FACES:
            fnodes = tuple(conn[i] for i in f_idx)
            if frozenset(fnodes) in fib_facets:
                mat_surf_faces.append((eid, sname))
        if any(nid in node_dupl_map for nid in conn):
            updated_mat_elems[eid] = [node_dupl_map.get(nid, nid) for nid in conn]

    with open(cohesive_inp_path, 'w') as f_out:
        in_part = False
        in_node_sec = False
        in_elem_sec = False
        curr_nset = None

        for line in lines:
            ls = line.strip()
            lsu = ls.upper()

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

            if ls.startswith('*') and curr_nset:
                nu = curr_nset.upper()
                extra = []
                if nu in ('END_X_0', 'AS_END_X_0'):
                    extra = end_0_new
                elif nu in ('END_X_L', 'AS_END_X_L'):
                    extra = end_L_new
                elif nu in ('LATERAL_Z_NEG', 'AS_LATERAL_Z_NEG'):
                    extra = lat_z_neg_new
                elif nu in ('LATERAL_Z_POS', 'AS_LATERAL_Z_POS'):
                    extra = lat_z_pos_new
                if extra:
                    for i in range(0, len(extra), 16):
                        f_out.write(", ".join(str(n) for n in extra[i:i + 16]) + "\n")
                curr_nset = None

            if lsu.startswith('*NSET'):
                for p in ls.split(','):
                    if 'nset=' in p.lower():
                        curr_nset = p.split('=')[1].strip()
                f_out.write(line)
                continue

            if lsu.startswith('*END PART'):
                in_part = False
                f_out.write("**\n** COHESIVE INTERFACE SURFACES ACROSS ALL FIBERS (PART LEVEL)\n**\n")
                f_out.write("*Surface, type=ELEMENT, name=SURF_FIBER_IFACE\n")
                for eid, sname in fib_surf_faces:
                    f_out.write("  %d, %s\n" % (eid, sname))
                f_out.write("*Surface, type=ELEMENT, name=SURF_MATRIX_IFACE\n")
                for eid, sname in mat_surf_faces:
                    f_out.write("  %d, %s\n" % (eid, sname))
                f_out.write(line)
                continue

            if lsu.startswith('*END ASSEMBLY'):
                f_out.write(line)
                f_out.write("**\n** COHESIVE INTERFACE CONTACT PAIR (SLAVE=MATRIX, MASTER=FIBER)\n**\n")
                f_out.write("*Contact Pair, interaction=COHESIVE_INTERACTION, type=SURFACE TO SURFACE, SMALL SLIDING\n")
                f_out.write("Composite-1.SURF_MATRIX_IFACE, Composite-1.SURF_FIBER_IFACE\n")
                continue

            if lsu.startswith('*STEP'):
                f_out.write("**\n** COHESIVE TRACTION-SEPARATION & DAMAGE (CAMARENA ET AL. 2021)\n**\n")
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

                step_line = re.sub(r'inc=\d+', 'inc=%d' % MAX_INCR_COHESIVE, line, flags=re.IGNORECASE)
                f_out.write(step_line)
                continue

            if lsu.startswith('*OUTPUT, FIELD'):
                f_out.write(line)
                f_out.write("*Contact Output\n")
                f_out.write("CDISP, CSTRESS, CSDMG, CSQUADSCRT\n")
                continue

            f_out.write(line)

    return len(all_shared), len(fib_surf_faces), len(mat_surf_faces)


# ==============================================================================
# MAIN EXECUTION
# ==============================================================================
def main():
    import argparse
    parser = argparse.ArgumentParser(description="Study 3 Model Generator (Vf, rf, Matched-Gap)")
    parser.add_argument('--ids', nargs='*', default=[], help="Geometry IDs to build (e.g. 01 06 16 or 01,06,16)")
    parser.add_argument('--no-inp', action='store_true', help="Build CAE models only without exporting .inp")
    parser.add_argument('--no-cae', action='store_true', help="Skip saving Study3_FVF_Sensitivity.cae")
    parser.add_argument('--bonded-only', action='store_true', help="Skip cohesive INP generation")
    args, _ = parser.parse_known_args()

    matrix = build_study3_matrix()
    raw_ids = []
    for item in args.ids:
        raw_ids.extend([x.strip() for x in item.split(',') if x.strip()])
    id_filter = set(raw_ids) if raw_ids else None

    # Always write full manifest JSON & CSV (preserving prior entries if --ids subset is used)
    manifest_json = os.path.join(SCRIPT_DIR, 'study3_matrix.json')
    manifest_csv = os.path.join(SCRIPT_DIR, 'study3_matrix.csv')
    if id_filter and os.path.exists(manifest_json):
        try:
            with open(manifest_json, 'r') as fj_prev:
                prev_by_id = {item['id']: item for item in json.load(fj_prev) if 'id' in item}
            for c in matrix:
                if c['id'] not in id_filter and c['id'] in prev_by_id:
                    for k in ('nodes', 'elems', 'pbc_pct', 'bonded_inp', 'cohesive_inp',
                              'split_nodes', 'fib_iface_faces', 'mat_iface_faces'):
                        if k in prev_by_id[c['id']]:
                            c[k] = prev_by_id[c['id']][k]
        except Exception:
            pass

    active_cases = [c for c in matrix if (id_filter is None or c['id'] in id_filter)]
    log_lines = []

    def log(msg):
        print(msg)
        log_lines.append(msg)

    log("=" * 80)
    log(" STUDY 3: Vf, FIBER RADIUS (rf), AND MATCHED-LIGAMENT SENSITIVITY SUITE")
    log(" Active geometries: %d / %d | Write INP: %s" % (len(active_cases), len(matrix), not args.no_inp))
    log("=" * 80)

    for case in active_cases:
        b_info = build_bonded_model(case, write_inp=(not args.no_inp))
        case['nodes'] = b_info['nodes']
        case['elems'] = b_info['elems']
        case['pbc_pct'] = round(b_info['pbc_pct'], 2)
        case['bonded_inp'] = os.path.basename(b_info['bonded_inp'])

        if not args.no_inp and not args.bonded_only:
            coh_name = case['name'] + '_Cohesive'
            coh_inp = os.path.join(SCRIPT_DIR, coh_name + '.inp')
            n_split, n_fface, n_mface = convert_bonded_to_cohesive_inp(b_info['bonded_inp'], coh_inp)
            case['cohesive_inp'] = os.path.basename(coh_inp)
            case['split_nodes'] = n_split
            case['fib_iface_faces'] = n_fface
            case['mat_iface_faces'] = n_mface
            log(" [%s] %-24s | Vf=%.4f rf=%.1f g_min=%.3fum seed=%.3fum%s | elems=%d PBC=%.1f%% | split=%d faces=%d/%d" % (
                case['id'], case['name'], case['Vf'], case['rf_um'], case['g_min_um'],
                case['min_seed_um'], ' (biased)' if case['biased_mesh'] else '',
                case['elems'], case['pbc_pct'], n_split, n_fface, n_mface
            ))
        else:
            log(" [%s] %-24s | Vf=%.4f rf=%.1f g_min=%.3fum seed=%.3fum | elems=%d PBC=%.1f%%" % (
                case['id'], case['name'], case['Vf'], case['rf_um'], case['g_min_um'],
                case['min_seed_um'], case['elems'], case['pbc_pct']
            ))

    with open(manifest_json, 'w') as fj:
        json.dump(matrix, fj, indent=2)

    fieldnames = [
        'id', 'name', 'packing', 'blocks', 'Vf', 'rf_um', 'n_fibers', 'area_mm2',
        'g_y_um', 'g_z_um', 'g_diag_um', 'g_min_um', 'min_seed_um', 'max_seed_um',
        'biased_mesh', 'nodes', 'elems', 'pbc_pct', 'bonded_inp', 'cohesive_inp',
        'split_nodes', 'fib_iface_faces', 'mat_iface_faces'
    ]
    with open(manifest_csv, 'w', newline='') as fc:
        w = csv.DictWriter(fc, fieldnames=fieldnames, extrasaction='ignore')
        w.writeheader()
        for c in matrix:
            row = dict(c)
            row['blocks'] = '+'.join(c['blocks'])
            w.writerow(row)

    if not args.no_cae:
        if 'Model-1' in mdb.models:
            del mdb.models['Model-1']
        cae_path = os.path.join(SCRIPT_DIR, 'Study3_FVF_Sensitivity.cae')
        try:
            mdb.saveAs(pathName=cae_path)
            log("[CAE SAVED] %s" % cae_path)
        except Exception as e:
            log("[WARN] Could not save CAE: %s" % e)

    with open(os.path.join(SCRIPT_DIR, 'build_summary.log'), 'w') as fl:
        fl.write('\n'.join(log_lines) + '\n')


if __name__ == '__main__':
    main()
