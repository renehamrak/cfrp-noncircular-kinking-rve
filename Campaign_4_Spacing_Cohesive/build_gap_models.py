# ==============================================================================
# Model Generator: Unified Morphological Transition & Gap Sensitivity Suite
# Parametric suite covering Diamond, Square, Hexagonal, intermediate morphing,
# and the full gap sensitivity sweep in BOTH Configuration Y and Configuration Z.
#
# Features:
#   - Full Rev4 converged discretization (0.32 um transverse, graded AR 10->5->10)
#   - 100% Periodic Boundary Condition (PBC) coupling with 1-to-1 dynamic shear matching
#   - Correct Abaqus BaseSolidSweep axis mapping (Sketch X -> Global Y, Sketch Y -> Global Z)
#   - Configuration Y: narrow matrix ligament parallel to kinking shear plane (worst-case bound)
#   - Configuration Z: narrow matrix ligament perpendicular to kinking shear plane (orthogonal bound)
#   - Overconstraint prevention for nodes on Plane Strain lateral Z boundaries
#   - Controlled INP file generation (WRITE_INP_FILES = False by default)
#
# Usage:
#   abaqus cae noGUI=build_gap_models.py
# ==============================================================================
import os
import sys
import math

try:
    from abaqus import mdb
    from abaqusConstants import *
    import part, mesh, assembly, step, interaction, load
except ImportError:
    pass

try:
    script_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    script_dir = os.getcwd()

root_dir = os.path.abspath(os.path.join(script_dir, '..', '..'))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import shared_abaqus_utils

# ==============================================================================
# CONFIGURATION REGISTRY: UNIFIED STUDY MATRIX (CONFIG Y & CONFIG Z)
# ==============================================================================
CONFIG_REGISTRY = {
    # --------------------------------------------------------------------------
    # 1. Classical Benchmark Packings (Symmetric under 90 deg rotation)
    # --------------------------------------------------------------------------
    'Square': {
        'type': 'square',
        'desc': 'Classical Aligned Square Packing (1-fiber cell, 0.538 um gap at 0 deg & 90 deg, symmetric)'
    },
    'Diamond': {
        'type': 'staggered',
        'aspect_ratio': 1.00,
        'orientation': 'Y',
        'desc': 'Classical Diamond Packing (2-fiber cell, 0.538 um diagonal gap, 3.743 um vertical, symmetric)'
    },
    'Hexagonal_Config_Y': {
        'type': 'staggered',
        'aspect_ratio': math.sqrt(3.0),
        'orientation': 'Y',
        'desc': 'Symmetric Hexagonal Config Y (2-fiber cell, isotropic 1.115 um gap, AR=1.732)'
    },
    'Hexagonal_Config_Z': {
        'type': 'staggered',
        'aspect_ratio': math.sqrt(3.0),
        'orientation': 'Z',
        'desc': 'Symmetric Hexagonal Config Z (2-fiber cell, 90-deg rotated, AR=0.577, close-packed vertical)'
    },

    # --------------------------------------------------------------------------
    # 2. Continuous Morphological Transition (Diamond -> Hexagonal)
    # --------------------------------------------------------------------------
    'Morph_AR_1_25_Config_Y': {
        'type': 'staggered',
        'aspect_ratio': 1.25,
        'orientation': 'Y',
        'desc': 'Morphing Staggered RVE Config Y (AR=1.25, g_diag=0.634 um, g_Y=2.588 um)'
    },
    'Morph_AR_1_25_Config_Z': {
        'type': 'staggered',
        'aspect_ratio': 1.25,
        'orientation': 'Z',
        'desc': 'Morphing Staggered RVE Config Z (AR=0.80, g_diag=0.634 um, g_Y=5.035 um cushion, g_Z=2.588 um)'
    },
    'Morph_AR_1_50_Config_Y': {
        'type': 'staggered',
        'aspect_ratio': 1.50,
        'orientation': 'Y',
        'desc': 'Morphing Staggered RVE Config Y (AR=1.50, g_diag=0.854 um, g_Y=1.735 um)'
    },
    'Morph_AR_1_50_Config_Z': {
        'type': 'staggered',
        'aspect_ratio': 1.50,
        'orientation': 'Z',
        'desc': 'Morphing Staggered RVE Config Z (AR=0.667, g_diag=0.854 um, g_Y=6.202 um cushion, g_Z=1.735 um)'
    },

    # --------------------------------------------------------------------------
    # 3. Vertical Gap Sensitivity Sweep - CONFIGURATION Y (In-Plane Confinement, Critical)
    # --------------------------------------------------------------------------
    'Circ_Gap_1_112_Config_Y': {
        'type': 'staggered',
        'target_gap_y_um': 1.112,
        'orientation': 'Y',
        'desc': 'Model 5 Config Y (Baseline Hexagonal, AR=1.733, g_Y=1.112 um in-plane)'
    },
    'Circ_Gap_0_920_Config_Y': {
        'type': 'staggered',
        'target_gap_y_um': 0.920,
        'orientation': 'Y',
        'desc': 'Model 4 Config Y (Moderate in-plane confinement, AR=1.816, g_Y=0.920 um in-plane)'
    },
    'Circ_Gap_0_720_Config_Y': {
        'type': 'staggered',
        'target_gap_y_um': 0.720,
        'orientation': 'Y',
        'desc': 'Model 3 Config Y (Sub-micron in-plane confinement, AR=1.909, g_Y=0.720 um in-plane)'
    },
    'Circ_Gap_0_534_Config_Y': {
        'type': 'staggered',
        'target_gap_y_um': 0.534,
        'orientation': 'Y',
        'desc': 'Model 2 Config Y (Direct counterpart to Square & Diamond, AR=2.002, g_Y=0.534 um in-plane)'
    },
    'Circ_Gap_0_350_Config_Y': {
        'type': 'staggered',
        'target_gap_y_um': 0.350,
        'orientation': 'Y',
        'desc': 'Model 1 Config Y (Ultra-confined in-plane ligament, AR=2.101, g_Y=0.350 um in-plane)'
    },

    # --------------------------------------------------------------------------
    # 4. Vertical Gap Sensitivity Sweep - CONFIGURATION Z (Rotated 90 deg / Out-of-Plane Confinement)
    # --------------------------------------------------------------------------
    'Circ_Gap_1_112_Config_Z': {
        'type': 'staggered',
        'target_gap_y_um': 1.112,
        'orientation': 'Z',
        'desc': 'Model 5 Config Z (AR=0.577, g_Y=7.207 um soft cushion, g_Z=1.112 um)'
    },
    'Circ_Gap_0_920_Config_Z': {
        'type': 'staggered',
        'target_gap_y_um': 0.920,
        'orientation': 'Z',
        'desc': 'Model 4 Config Z (AR=0.551, g_Y=7.548 um soft cushion, g_Z=0.920 um)'
    },
    'Circ_Gap_0_720_Config_Z': {
        'type': 'staggered',
        'target_gap_y_um': 0.720,
        'orientation': 'Z',
        'desc': 'Model 3 Config Z (AR=0.524, g_Y=7.920 um soft cushion, g_Z=0.720 um)'
    },
    'Circ_Gap_0_534_Config_Z': {
        'type': 'staggered',
        'target_gap_y_um': 0.534,
        'orientation': 'Z',
        'desc': 'Model 2 Config Z (Direct counterpart at 0.534 um, AR=0.499, g_Y=8.284 um cushion, g_Z=0.534 um)'
    },
    'Circ_Gap_0_350_Config_Z': {
        'type': 'staggered',
        'target_gap_y_um': 0.350,
        'orientation': 'Z',
        'desc': 'Model 1 Config Z (AR=0.476, g_Y=8.661 um soft cushion, g_Z=0.350 um)'
    },
}

# Aliases for backward compatibility
ALIASES = {
    'Circ_Gap_0_35': 'Circ_Gap_0_350_Config_Y',
    'Circ_Gap_0_350': 'Circ_Gap_0_350_Config_Y',
    'Circ_Gap_0_534': 'Circ_Gap_0_534_Config_Y',
    'Circ_Gap_0_72': 'Circ_Gap_0_720_Config_Y',
    'Circ_Gap_0_720': 'Circ_Gap_0_720_Config_Y',
    'Circ_Gap_0_92': 'Circ_Gap_0_920_Config_Y',
    'Circ_Gap_0_920': 'Circ_Gap_0_920_Config_Y',
    'Circ_Gap_1_112': 'Circ_Gap_1_112_Config_Y',
    'Morph_AR_1_25': 'Morph_AR_1_25_Config_Y',
    'Morph_AR_1_50': 'Morph_AR_1_50_Config_Y',
}

# Style 2 Unified Naming (Sorted strictly by Aspect Ratio lambda = W / H: 01 to 18)
STYLE2_NAMES = {
    'Circ_Gap_0_350_Config_Z': '01_AR0_48_Gap_0_350_Z',
    'Circ_Gap_0_534_Config_Z': '02_AR0_50_Gap_0_534_Z',
    'Circ_Gap_0_720_Config_Z': '03_AR0_52_Gap_0_720_Z',
    'Circ_Gap_0_920_Config_Z': '04_AR0_55_Gap_0_920_Z',
    'Circ_Gap_1_112_Config_Z': '05_AR0_58_Gap_1_112_Z',
    'Hexagonal_Config_Z':      '06_AR0_58_Hexagonal_Z',
    'Morph_AR_1_50_Config_Z':  '07_AR0_67_Morph_1_50_Z',
    'Morph_AR_1_25_Config_Z':  '08_AR0_80_Morph_1_25_Z',
    'Square':                  '09_AR1_00_Square',
    'Diamond':                 '10_AR1_00_Diamond',
    'Morph_AR_1_25_Config_Y':  '11_AR1_25_Morph_1_25_Y',
    'Morph_AR_1_50_Config_Y':  '12_AR1_50_Morph_1_50_Y',
    'Hexagonal_Config_Y':      '13_AR1_73_Hexagonal_Y',
    'Circ_Gap_1_112_Config_Y': '14_AR1_73_Gap_1_112_Y',
    'Circ_Gap_0_920_Config_Y': '15_AR1_82_Gap_0_920_Y',
    'Circ_Gap_0_720_Config_Y': '16_AR1_91_Gap_0_720_Y',
    'Circ_Gap_0_534_Config_Y': '17_AR2_00_Gap_0_534_Y',
    'Circ_Gap_0_350_Config_Y': '18_AR2_10_Gap_0_350_Y',
}


# ==============================================================================
# UNIFIED PARAMETRIC MODEL BUILDER
# ==============================================================================
def build_parametric_model(config_key, phi_deg=1.0, beta_deg=7.0, Vf=0.68,
                           r_fiber_mm=0.0036, L_mm=0.5, target_aspect_ratio=5.0,
                           transverse_elem_size=0.00032, output_dir=None,
                           write_inp=False):
    """
    Builds a 3D misaligned circular fiber unit cell model for any configuration in CONFIG_REGISTRY.
    Supports Aligned Square (1-fiber cell) and Staggered 5-fiber RVEs in both Configuration Y and Z.
    """
    if output_dir is None:
        output_dir = script_dir

    resolved_key = ALIASES.get(config_key, config_key)
    if resolved_key not in CONFIG_REGISTRY:
        raise ValueError("Unknown config_key '{}'. Available: {}".format(
            config_key, list(CONFIG_REGISTRY.keys())))

    cfg = CONFIG_REGISTRY[resolved_key]
    model_type = cfg['type']
    orientation = cfg.get('orientation', 'Y')

    phi_str = str(phi_deg).replace('.', '_')
    beta_str = str(beta_deg).replace('.', '_')

    # Standardized Model Name (Style 2: Sorted strictly by Aspect Ratio lambda = W / H)
    if resolved_key in STYLE2_NAMES:
        model_name = '{}_P{}_B{}'.format(STYLE2_NAMES[resolved_key], phi_str, beta_str)
    else:
        model_name = 'Circ_{}_P{}_B{}'.format(resolved_key, phi_str, beta_str)

    if model_name in mdb.models:
        del mdb.models[model_name]
    model = mdb.Model(name=model_name)

    r = r_fiber_mm
    L = L_mm
    phi_rad = math.radians(phi_deg)
    beta_rad_max = math.radians(beta_deg)

    # -------------------------------------------------------------------------
    # Geometric Dimensions & Clearance Calculations
    # -------------------------------------------------------------------------
    if model_type == 'square':
        # 1-Fiber Aligned Square Cell: A_cell = pi * r^2 / Vf
        A_cell = (math.pi * r**2) / Vf
        a = math.sqrt(A_cell)
        hy = a / 2.0
        hz = a / 2.0
        lam = 1.0

        actual_gap_y = (a - 2.0 * r) * 1000.0
        actual_gap_z = (a - 2.0 * r) * 1000.0
        actual_gap_diag = (math.sqrt(2.0) * a - 2.0 * r) * 1000.0
        min_gap = min(actual_gap_y, actual_gap_z)
        min_gap_orient = "Vertical & Horizontal (0 deg, 90 deg)"
        is_staggered = False

    elif model_type == 'staggered':
        # 2-Fiber Staggered Cell: A_cell = 2 * pi * r^2 / Vf
        A_cell = (2.0 * math.pi * r**2) / Vf

        if 'target_gap_y_um' in cfg:
            target_gap_mm = cfg['target_gap_y_um'] * 0.001
            hy_base = r + (target_gap_mm / 2.0)
            hz_base = A_cell / (4.0 * hy_base)
        else:
            lam_base = cfg['aspect_ratio']
            hy_base = math.sqrt(A_cell / (4.0 * lam_base))
            hz_base = lam_base * hy_base

        if orientation == 'Z':
            # 90-degree transverse rotation: swap Y and Z
            hy = hz_base
            hz = hy_base
            lam = hz / hy
        else:
            hy = hy_base
            hz = hz_base
            lam = hz / hy

        actual_gap_y = (2.0 * hy - 2.0 * r) * 1000.0
        actual_gap_z = (2.0 * hz - 2.0 * r) * 1000.0
        actual_gap_diag = (math.sqrt(hy**2 + hz**2) - 2.0 * r) * 1000.0
        min_gap = min(actual_gap_y, actual_gap_z, actual_gap_diag)

        if abs(min_gap - actual_gap_diag) < 1e-4:
            min_gap_orient = "Diagonal (+/-45 deg, intra-cell)"
        elif abs(min_gap - actual_gap_y) < 1e-4:
            min_gap_orient = "Vertical (0 deg, in kinking plane)"
        else:
            min_gap_orient = "Horizontal (90 deg, out-of-plane plane strain)"
        is_staggered = True

    # Abaqus BaseSolidSweep maps Sketch X -> Global Y (wavy deflection) and Sketch Y -> Global Z
    sx = hy
    sy = hz

    print("\n" + "="*75)
    print(" BUILDING MODEL: {}".format(model_name))
    print(" -> Configuration Key: {} [Orientation: {}]".format(resolved_key, orientation))
    print(" -> Description: {}".format(cfg['desc']))
    print(" -> Cell Dimensions: Width (Z) = {:.2f} um | Height (Y) = {:.2f} um | Aspect Ratio = {:.3f}".format(
          2.0 * hz * 1000.0, 2.0 * hy * 1000.0, lam))
    print(" -> Inter-Fiber Gaps: g_Y = {:.3f} um | g_Z = {:.3f} um | g_diag = {:.3f} um".format(
          actual_gap_y, actual_gap_z, actual_gap_diag))
    print(" -> Minimum Matrix Ligament: {:.3f} um [{}]".format(min_gap, min_gap_orient))
    print("="*75)

    # -------------------------------------------------------------------------
    # 1. Longitudinal Slicing (Rev4 Graded AR 10 -> 5 -> 10)
    # -------------------------------------------------------------------------
    ref_longitudinal_unit = 0.001  # 1.0 um in mm
    dx_min = target_aspect_ratio * ref_longitudinal_unit
    dx_max = max(10.0 * ref_longitudinal_unit, dx_min)

    L1 = L / 3.0
    N1 = max(1, int(round(2.0 * L1 / (dx_max + dx_min))))
    l_N1 = dx_min
    l_1 = (2.0 * L1 / N1) - dx_min
    d1 = (l_N1 - l_1) / (N1 - 1) if N1 > 1 else 0.0

    L_mid = L / 3.0
    N_mid = max(1, int(round(L_mid / dx_min)))
    l_mid = L_mid / float(N_mid)

    L3 = L - L1 - L_mid
    N3 = N1
    l_1_3 = dx_min
    l_N3 = (2.0 * L3 / N3) - dx_min
    d3 = (l_N3 - l_1_3) / (N3 - 1) if N3 > 1 else 0.0

    x_coordinates = [0.0]
    for i in range(N1):
        x_coordinates.append(x_coordinates[-1] + l_1 + i * d1)
    for i in range(N_mid):
        x_coordinates.append(x_coordinates[-1] + l_mid)
    for i in range(N3):
        x_coordinates.append(x_coordinates[-1] + l_1_3 + i * d3)
    x_coordinates[-1] = L

    # -------------------------------------------------------------------------
    # 2. Sketches & Sweep Parts
    # -------------------------------------------------------------------------
    path_sketch = model.ConstrainedSketch(name='MisalignmentPath', sheetSize=2.0)
    path_pts = [(x, shared_abaqus_utils.get_y_wavy(x, L, phi_rad)) for x in x_coordinates]
    path_sketch.Spline(points=path_pts)

    shared_abaqus_utils.create_materials_and_sections(model, output_dir, include_fiber_plasticity=True)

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

    # Central Circular Fiber: 4 Quadrants for clean structured hex meshing
    fiber_parts = []
    quads = [
        ('FQ1', (r, 0.0), (0.0, r), (0.0, 0.0)),
        ('FQ2', (0.0, r), (-r, 0.0), (0.0, 0.0)),
        ('FQ3', (-r, 0.0), (0.0, -r), (0.0, 0.0)),
        ('FQ4', (0.0, -r), (r, 0.0), (0.0, 0.0))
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
    inst_f_list = [rootAssembly.Instance(name='Fiber-%d' % (i+1), part=p, dependent=ON) for i, p in enumerate(fiber_parts)]

    comp_part = rootAssembly.InstanceFromBooleanMerge(name='Composite',
        instances=tuple([inst_m] + inst_f_list), keepIntersections=ON, originalInstances=DELETE, domain=GEOMETRY).part

    # -------------------------------------------------------------------------
    # 3. Robust Cell Identification (Fiber vs Matrix)
    # -------------------------------------------------------------------------
    mat_cells, fib_cells = [], []
    for c in comp_part.cells:
        p = c.pointOn[0]
        y_w = shared_abaqus_utils.get_y_wavy(p[0], L, phi_rad)
        dy = p[1] - y_w
        dz = p[2]
        rad_center = math.sqrt(dy**2 + dz**2)
        if rad_center < r * 0.98:
            fib_cells.append(c)
        elif is_staggered:
            in_corner = False
            for c_z in [-hz, hz]:
                for c_y in [-hy, hy]:
                    d_c = math.sqrt((dz - c_z)**2 + (dy - c_y)**2)
                    if d_c < r * 0.98:
                        in_corner = True
                        break
                if in_corner: break
            if in_corner: fib_cells.append(c)
            else: mat_cells.append(c)
        else:
            mat_cells.append(c)

    if mat_cells: comp_part.Set(cells=part.CellArray(cells=mat_cells), name='All_Matrix')
    if fib_cells: comp_part.Set(cells=part.CellArray(cells=fib_cells), name='All_Fiber')

    # -------------------------------------------------------------------------
    # 4. Longitudinal Slicing with Kink Band Angle Beta
    # -------------------------------------------------------------------------
    planes = []
    for i in range(1, len(x_coordinates) - 1):
        x_bot = x_coordinates[i]
        theta = shared_abaqus_utils.get_local_beta(x_bot, L, beta_rad_max)
        x_top = x_bot - (2.0 * hy) * math.tan(theta)
        for _ in range(3):
            dy = 2.0 * hy + shared_abaqus_utils.get_y_wavy(x_top, L, phi_rad) - shared_abaqus_utils.get_y_wavy(x_bot, L, phi_rad)
            x_top = x_bot - dy * math.tan(theta)

        y_bot = -hy + shared_abaqus_utils.get_y_wavy(x_bot, L, phi_rad)
        y_top =  hy + shared_abaqus_utils.get_y_wavy(x_top, L, phi_rad)

        pt1 = (x_bot, y_bot, 0.0)
        pt2 = (x_bot, y_bot, 1.0)
        pt3 = (x_top, y_top, 0.0)
        try:
            d_plane = comp_part.DatumPlaneByThreePoints(point1=pt1, point2=pt2, point3=pt3)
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
    max_z = max(z_coords)
    min_z = min(z_coords)

    for f in ext_faces:
        x, y, z = f.pointOn[0]
        if abs(x - 0.0) < tol: left_faces.append(f)
        elif abs(x - L) < tol: right_faces.append(f)
        else:
            if abs(z - max_z) < tol: front_faces.append(f)
            elif abs(z - min_z) < tol: back_faces.append(f)

    if left_faces: comp_part.Set(faces=part.FaceArray(faces=left_faces), name='End_X_0')
    if right_faces: comp_part.Set(faces=part.FaceArray(faces=right_faces), name='End_X_L')
    if front_faces: comp_part.Set(faces=part.FaceArray(faces=front_faces), name='Lateral_Z_Pos')
    if back_faces: comp_part.Set(faces=part.FaceArray(faces=back_faces), name='Lateral_Z_Neg')

    # -------------------------------------------------------------------------
    # 5. Rev4 Edge Seeding & Mesh Generation
    # -------------------------------------------------------------------------
    trans_edges, long_edges, fib_interior_edges = [], [], []
    for e in comp_part.edges:
        v_indices = e.getVertices()
        if len(v_indices) < 2:
            trans_edges.append(e)
        else:
            v1 = comp_part.vertices[v_indices[0]].pointOn[0]
            v2 = comp_part.vertices[v_indices[1]].pointOn[0]
            dx, dy, dz = abs(v1[0] - v2[0]), abs(v1[1] - v2[1]), abs(v1[2] - v2[2])
            edge_len = math.sqrt(dx**2 + dy**2 + dz**2) + 1e-9
            if dx / edge_len > 0.75:
                long_edges.append(e)
            else:
                pm = e.pointOn[0]
                y_w = shared_abaqus_utils.get_y_wavy(pm[0], L, phi_rad)
                dy_m = pm[1] - y_w
                dz_m = pm[2]
                rad_m = math.sqrt(dy_m**2 + dz_m**2)
                if (abs(dy_m) < 1e-4 or abs(dz_m) < 1e-4) and rad_m < r - 1e-5:
                    fib_interior_edges.append(e)
                else:
                    trans_edges.append(e)

    fiber_ratio = 2.8
    fib_interior_seed = min(fiber_ratio * transverse_elem_size, 0.00135)

    if trans_edges:
        comp_part.seedEdgeBySize(edges=part.EdgeArray(edges=trans_edges), size=transverse_elem_size, deviationFactor=0)
    if fib_interior_edges:
        comp_part.seedEdgeBySize(edges=part.EdgeArray(edges=fib_interior_edges), size=fib_interior_seed, constraint=FREE)
    if long_edges:
        comp_part.seedEdgeByNumber(edges=part.EdgeArray(edges=long_edges), number=1, constraint=FIXED)

    comp_part.setMeshControls(regions=comp_part.cells, technique=SWEEP, algorithm=ADVANCING_FRONT)
    elemType1 = mesh.ElemType(elemCode=C3D8R, elemLibrary=STANDARD)
    elemType2 = mesh.ElemType(elemCode=C3D6, elemLibrary=STANDARD)
    comp_part.setElementType(regions=(comp_part.cells,), elemTypes=(elemType1, elemType2))
    comp_part.generateMesh()

    rootAssembly.Instance(name='Composite-1', part=comp_part, dependent=ON)
    inst = rootAssembly.instances['Composite-1']

    # -------------------------------------------------------------------------
    # 6. Periodic Boundary Conditions (Coupled Top & Bottom Y-Faces)
    # -------------------------------------------------------------------------
    rp_y_coord = (L/2.0, (2.0 * hy) + 0.1, 0.0)
    rp_y_feature = rootAssembly.ReferencePoint(point=rp_y_coord)
    rp_y_reg = rootAssembly.Set(referencePoints=(rootAssembly.referencePoints[rp_y_feature.id],), name='RP_Periodic_Y')

    top_f, bot_f = [], []
    for f in ext_faces:
        x, y, z = f.pointOn[0]
        if abs(x - 0.0) < tol or abs(x - L) < tol: continue
        if abs(z - max_z) < tol or abs(z - min_z) < tol: continue
        y_center = shared_abaqus_utils.get_y_wavy(x, L, phi_rad)
        y_loc = y - y_center
        # Threshold at 0.35 * hy captures both flat faces (Square) and arc cutouts (Staggered)
        if y_loc > hy * 0.35: top_f.append(f)
        elif y_loc < -hy * 0.35: bot_f.append(f)

    comp_part.Set(faces=part.FaceArray(faces=top_f), name='Set_Y_Pos')
    comp_part.Set(faces=part.FaceArray(faces=bot_f), name='Set_Y_Neg')

    y_pos_nodes = [n for n in inst.sets['Set_Y_Pos'].nodes if 1e-4 < n.coordinates[0] < (L - 1e-4)]
    y_neg_nodes = [n for n in inst.sets['Set_Y_Neg'].nodes if 1e-4 < n.coordinates[0] < (L - 1e-4)]
    z_pos_nodes_raw = inst.sets['Lateral_Z_Pos'].nodes
    z_neg_nodes_raw = inst.sets['Lateral_Z_Neg'].nodes
    z_claimed_labels = set([n.label for n in z_pos_nodes_raw] + [n.label for n in z_neg_nodes_raw])

    # Spatial binning of top nodes by Z coordinate for fast, robust lookup
    bin_size = max(1e-5, transverse_elem_size * 0.5)
    pos_by_bin = {}
    for np in y_pos_nodes:
        xp, yp, zp = np.coordinates
        b_idx = int(math.floor(zp / bin_size))
        if b_idx not in pos_by_bin:
            pos_by_bin[b_idx] = []
        pos_by_bin[b_idx].append(np)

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

        for np in candidate_pos:
            if np.label in used_np_labels:
                continue
            xp, yp, zp = np.coordinates
            # Shear shift based on candidate actual vertical distance
            expected_xp = xn - (yp - yn) * math.tan(theta)
            dist = math.sqrt((expected_xp - xp)**2 + (zn - zp)**2)
            if dist < min_dist:
                min_dist = dist
                best_match = np

        if min_dist < tol_match and best_match is not None:
            used_np_labels.add(best_match.label)
            sp = 'Y_P_%d' % match_count_y
            sn = 'Y_N_%d' % match_count_y
            rootAssembly.Set(nodes=inst.nodes.sequenceFromLabels((best_match.label,)), name=sp)
            rootAssembly.Set(nodes=inst.nodes.sequenceFromLabels((nn.label,)), name=sn)

            for d_idx in [1, 2, 3]:
                # Skip DOF 3 equation for nodes lying on Lateral Z Plane Strain boundaries
                if d_idx == 3 and (nn.label in z_claimed_labels or best_match.label in z_claimed_labels):
                    continue
                model.Equation(name='EqY_%d_D%d' % (match_count_y, d_idx),
                               terms=((1.0, sp, d_idx), (-1.0, sn, d_idx), (-1.0, 'RP_Periodic_Y', d_idx)))
            match_count_y += 1

    pct = (100.0 * match_count_y / len(y_neg_nodes)) if y_neg_nodes else 0.0
    print("Periodic BCs (Y): Coupled {} node pairs (of {} bottom nodes, {:.2f}%).".format(
          match_count_y, len(y_neg_nodes), pct))

    # ---------------------------------------------------------
    # 7. Local Material Orientations, Steps, and Boundary Conditions
    # ---------------------------------------------------------
    import bisect
    for idx, cell in enumerate(comp_part.cells):
        x_approx = cell.pointOn[0][0]
        seg_index_geo = max(0, min(len(x_coordinates) - 2, bisect.bisect_right(x_coordinates, x_approx) - 1))
        x_start = x_coordinates[seg_index_geo]
        y_face_center = shared_abaqus_utils.get_y_wavy(x_start, L, phi_rad)
        theta_start = math.atan(phi_rad * math.sin(math.pi * x_start / L))

        origin_geo = (x_start, y_face_center, 0.0)
        pt_x_geo = (x_start + math.cos(theta_start), y_face_center + math.sin(theta_start), 0.0)
        pt_y_geo = (x_start - math.sin(theta_start), y_face_center + math.cos(theta_start), 0.0)

        csys = comp_part.DatumCsysByThreePoints(name='Csys_%d' % idx, coordSysType=CARTESIAN, origin=origin_geo, point1=pt_x_geo, point2=pt_y_geo)
        cell_set = comp_part.Set(cells=part.CellArray(cells=[cell]), name='Cell_Set_%d' % idx)
        comp_part.MaterialOrientation(region=cell_set, orientationType=SYSTEM, axis=AXIS_1, localCsys=comp_part.datums[csys.id])

    shared_abaqus_utils.create_compression_step(model, 'Compression_Step', 'Initial')

    # Loading Reference Point at X=L
    y_end_center = shared_abaqus_utils.get_y_wavy(L, L, phi_rad)
    rp_feature = rootAssembly.ReferencePoint(point=(L + 0.01, y_end_center, 0.0))
    rp_reg = rootAssembly.Set(referencePoints=(rootAssembly.referencePoints[rp_feature.id],), name='RP_Load')

    end_L_nodes = inst.sets['End_X_L'].nodes
    set_end_L = rootAssembly.Set(nodes=end_L_nodes, name='AS_End_X_L')

    model.Coupling(name='Load_Coupling', controlPoint=rp_reg, surface=set_end_L,
                   influenceRadius=WHOLE_SURFACE, couplingType=KINEMATIC,
                   localCsys=None, u1=ON, u2=OFF, u3=OFF, ur1=OFF, ur2=OFF, ur3=OFF)

    model.HistoryOutputRequest(name='RF_Output', createStepName='Compression_Step', variables=('RF1', ), region=rp_reg)

    # 1. Axial Fixity at X=0
    end_0_nodes = inst.sets['End_X_0'].nodes
    set_end_0 = rootAssembly.Set(nodes=end_0_nodes, name='AS_End_X_0')
    model.DisplacementBC(name='Fix_X0', createStepName='Initial', region=set_end_0, u1=0.0)

    # 2. Pin Node at X=0 to eliminate rigid body translation/rotation
    min_dist_to_center = 9999.0
    node_pin = None
    for n in end_0_nodes:
        dist = (n.coordinates[1] - shared_abaqus_utils.get_y_wavy(0, L, phi_rad))**2 + n.coordinates[2]**2
        if dist < min_dist_to_center:
            min_dist_to_center = dist
            node_pin = n

    if node_pin:
        set_pin = rootAssembly.Set(nodes=inst.nodes.sequenceFromLabels((node_pin.label,)), name='AS_Pin_Node')
        model.DisplacementBC(name='Fix_RBM', createStepName='Initial', region=set_pin, u2=0.0, u3=0.0)

    # 3. Lock unused DOFs on Load RP
    model.DisplacementBC(name='Lock_RP_Unused_DOFs', createStepName='Initial',
                         region=rp_reg, u2=0.0, u3=0.0, ur1=0.0, ur2=0.0, ur3=0.0)

    # 4. Plane Strain on Lateral Z Faces
    model.DisplacementBC(name='Plane_Strain_Z_Pos', createStepName='Initial', region=inst.sets['Lateral_Z_Pos'], u3=0.0)
    model.DisplacementBC(name='Plane_Strain_Z_Neg', createStepName='Initial', region=inst.sets['Lateral_Z_Neg'], u3=0.0)

    # 5. Lock macroscopic shear on RP_Periodic_Y (u2 free for Poisson expansion)
    model.DisplacementBC(name='Lock_Macro_Shear', createStepName='Initial',
                         region=rp_y_reg, u1=0.0, u3=0.0, ur1=0.0, ur2=0.0, ur3=0.0)

    # 6. Compressive Displacement
    target_strain = -0.03
    disp_u1 = target_strain * L
    model.DisplacementBC(name='Compress', createStepName='Compression_Step', region=rp_reg, u1=disp_u1)

    # -------------------------------------------------------------------------
    # 8. Input File Export & Mesh Healing (Conditional)
    # -------------------------------------------------------------------------
    job_name = model_name
    if write_inp:
        if job_name in mdb.jobs:
            del mdb.jobs[job_name]
        mdb.Job(name=job_name, model=model_name,
                description='Study model: {} (phi={}, beta={})'.format(resolved_key, phi_deg, beta_deg),
                type=ANALYSIS, resultsFormat=ODB, numCpus=4, numDomains=4)

        try:
            mdb.jobs[job_name].writeInput(consistencyChecking=OFF)
            print("[SUCCESS] Written INP: {}.inp".format(job_name))
        except Exception as e:
            print("[ERROR] writeInput: {}".format(e))

        final_inp_path = os.path.abspath(os.path.join(output_dir, '{}.inp'.format(job_name)))
        cwd_inp_path = os.path.abspath(os.path.join(os.getcwd(), '{}.inp'.format(job_name)))
        if os.path.exists(cwd_inp_path) and cwd_inp_path != final_inp_path:
            try:
                import shutil
                shutil.copy2(cwd_inp_path, final_inp_path)
            except Exception:
                pass

        try:
            shared_abaqus_utils.heal_circular_inp_mesh(final_inp_path)
            print("[SUCCESS] Mesh healed for: {}".format(final_inp_path))
        except Exception as e:
            print("[NOTICE] heal_circular_inp_mesh: {}".format(e))
    else:
        print("[NOTICE] Model '{}' built in MDB. INP export paused as requested (write_inp=False).".format(model_name))

    return model_name


# ==============================================================================
# BACKWARD COMPATIBILITY HELPER
# ==============================================================================
def build_circular_gap_model(target_gap_um, phi_deg=1.0, beta_deg=7.0, Vf=0.68,
                             r_fiber_mm=0.0036, L_mm=0.5, target_aspect_ratio=5.0,
                             transverse_elem_size=0.00032, output_dir=None, write_inp=False):
    """
    Backward-compatible wrapper mapping numeric target_gap_um calls to build_parametric_model.
    """
    gap_key = 'Circ_Gap_{}'.format(str(target_gap_um).replace('.', '_'))
    if gap_key not in ALIASES and gap_key not in CONFIG_REGISTRY:
        CONFIG_REGISTRY[gap_key] = {
            'type': 'staggered',
            'target_gap_y_um': target_gap_um,
            'orientation': 'Y',
            'desc': 'Parametric vertical gap model (target_gap = {} um, Config Y)'.format(target_gap_um)
        }
    return build_parametric_model(
        config_key=gap_key,
        phi_deg=phi_deg,
        beta_deg=beta_deg,
        Vf=Vf,
        r_fiber_mm=r_fiber_mm,
        L_mm=L_mm,
        target_aspect_ratio=target_aspect_ratio,
        transverse_elem_size=transverse_elem_size,
        output_dir=output_dir,
        write_inp=write_inp
    )


# ==============================================================================
# MAIN EXECUTION ENTRY POINT
# ==============================================================================
if __name__ == '__main__':
    # -------------------------------------------------------------------------
    # USER CONFIGURATION:
    # Set WRITE_INP_FILES = True when you are ready to export the .inp solver files.
    # Set WRITE_INP_FILES = False to build models in CAE database without generating .inp files.
    # -------------------------------------------------------------------------
    WRITE_INP_FILES = True

    # Models to generate in this run (Ordered strictly 01 to 18 by Aspect Ratio lambda = W / H):
    STUDY_MODELS = [
        'Circ_Gap_0_350_Config_Z',  # 01. AR = 0.476 (Model 1 Z)
        'Circ_Gap_0_534_Config_Z',  # 02. AR = 0.499 (Model 2 Z)
        'Circ_Gap_0_720_Config_Z',  # 03. AR = 0.524 (Model 3 Z)
        'Circ_Gap_0_920_Config_Z',  # 04. AR = 0.551 (Model 4 Z)
        'Circ_Gap_1_112_Config_Z',  # 05. AR = 0.577 (Model 5 Z)
        'Hexagonal_Config_Z',       # 06. AR = 0.577 (Hexagonal Z)
        'Morph_AR_1_50_Config_Z',   # 07. AR = 0.667 (Morph 1.50 Z)
        'Morph_AR_1_25_Config_Z',   # 08. AR = 0.800 (Morph 1.25 Z)
        'Square',                   # 09. AR = 1.000 (Square)
        'Diamond',                  # 10. AR = 1.000 (Diamond)
        'Morph_AR_1_25_Config_Y',   # 11. AR = 1.250 (Morph 1.25 Y)
        'Morph_AR_1_50_Config_Y',   # 12. AR = 1.500 (Morph 1.50 Y)
        'Hexagonal_Config_Y',       # 13. AR = 1.732 (Hexagonal Y)
        'Circ_Gap_1_112_Config_Y',  # 14. AR = 1.733 (Model 5 Y)
        'Circ_Gap_0_920_Config_Y',  # 15. AR = 1.816 (Model 4 Y)
        'Circ_Gap_0_720_Config_Y',  # 16. AR = 1.909 (Model 3 Y)
        'Circ_Gap_0_534_Config_Y',  # 17. AR = 2.002 (Model 2 Y)
        'Circ_Gap_0_350_Config_Y',  # 18. AR = 2.101 (Model 1 Y)
    ]

    phi = 1.0
    beta = 7.0

    print("\n" + "#"*80)
    print(" UNIFIED MORPHOLOGICAL TRANSITION & GAP SENSITIVITY STUDY (CONFIG Y & Z)")
    print(" Baseline Parameters: Phi = {} deg | Beta = {} deg | Vf = 0.68 | R = 3.6 um".format(phi, beta))
    print(" Active Models to Build ({} Total):".format(len(STUDY_MODELS)))
    for m in STUDY_MODELS:
        reg_k = ALIASES.get(m, m)
        print("   * {:<24} -> {}".format(m, CONFIG_REGISTRY[reg_k]['desc']))
    print(" INP File Export Status: {}".format("ENABLED (will write .inp)" if WRITE_INP_FILES else "PAUSED (wait with making .inp files)"))
    print("#"*80 + "\n")

    built_models = []
    for ckey in STUDY_MODELS:
        mname = build_parametric_model(
            config_key=ckey,
            phi_deg=phi,
            beta_deg=beta,
            Vf=0.68,
            r_fiber_mm=0.0036,
            L_mm=0.5,
            target_aspect_ratio=5.0,
            transverse_elem_size=0.00032,
            output_dir=script_dir,
            write_inp=WRITE_INP_FILES
        )
        built_models.append((ckey, mname))

    # Save all models into the CAE database
    cae_path = os.path.join(script_dir, 'Inter_Fiber_Distance_Sensitivity.cae')
    try:
        mdb.saveAs(pathName=cae_path)
        print("\n[CAE SAVED] Successfully saved all {} models to CAE database:".format(len(built_models)))
        print("  -> {}".format(cae_path))
    except Exception as e:
        alt_cae = os.path.join(script_dir, 'Inter_Fiber_Distance_Sensitivity_Updated.cae')
        print("\n[NOTICE] Could not overwrite active {}: {}".format(cae_path, e))
        print("  Saving as {} instead.".format(alt_cae))
        try:
            mdb.saveAs(pathName=alt_cae)
            print("  -> {}".format(alt_cae))
        except Exception as e2:
            print("  Could not save alternative CAE: {}".format(e2))

    print("\n" + "="*80)
    print(" EXECUTION COMPLETE: {} models generated in MDB and saved to CAE.".format(len(built_models)))
    if not WRITE_INP_FILES:
        print(" [NOTE] .inp files were NOT generated (WRITE_INP_FILES = False).")
        print(" To export the .inp files whenever you are ready, set WRITE_INP_FILES = True in build_gap_models.py")
        print(" or run: abaqus cae noGUI=build_gap_models.py after setting the flag.")
    print("="*80 + "\n")
