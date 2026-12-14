# -*- coding: utf-8 -*-
"""
Study 4: Non-Circular Fiber Volume Fraction (Vf) Equivalence Parametric Sweep
=============================================================================
Builds the 32-model 3D Abaqus RVE suite for Triangular and Trilobal fibers
across all 4 non-circular packing/orientation combinations at:
  - Vf in {0.50, 0.55, 0.60, 0.64}  (paired with existing solved Vf=0.68 baselines in 2_Non_Circular/)
  - phi_0 = 1.0 deg, beta_max = 7.0 deg (P1_0_B7_0)
  - Perfectly bonded C3D8R shared-node mesh (100% consistent with 2_Non_Circular production suite)
  - Converged Rev4 discretization: transverse_elem_size = 0.32 um, AR = 5.0 (77 longitudinal slices), L_z = 500 um
  - Constitutive models:
      * Carbon_Fiber: Elastic (Ef = 35 * Em = 109243.896 MPa, nu_f = 0.263) with slice-wise *Orientation
      * Epoxy_Matrix: Elastic (Em = 3121.254 MPa, nu_m = 0.347) + EpoxyMat.inp compression plasticity

Modes (controlled via environment variable STUDY4_MODE or CLI arg after `--`):
  - 2D_VERIFY : Runs 2D meshing & quality audit for all shapes/packings/Vfs (including Vf=0.68 check)
                and dumps study4_2d_mesh_diagnostics.json (no 3D INP generation).
  - BUILD_3D  : Builds all 32 3D .inp files, verifies 100% PBC pairing & pure C3D8R hexes,
                and writes study4_matrix.csv and study4_matrix.json.

Usage:
  abaqus cae noGUI=build_noncircular_vf_study.py -- 2D_VERIFY
  abaqus cae noGUI=build_noncircular_vf_study.py -- BUILD_3D
"""

import os
import sys
import math
import json
import csv
import shutil
import time

# Ensure repository root is importable (Abaqus noGUI does not always define __file__)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from abaqus import *
from abaqusConstants import *
import part
import assembly
import step
import interaction
import load
import mesh
import section
import job

from shared_abaqus_utils import (
    get_shape_parameters,
    get_fiber_polygon,
    get_packing_layout,
    point_in_polygon,
    mirror_2d_mesh_vertically,
    create_materials_and_sections,
    get_local_beta,
    get_y_wavy,
)

# ==============================================================================
# 1. STUDY 4 CONFIGURATION (LOCKED)
# ==============================================================================
VF_LEVELS = [0.50, 0.55, 0.60, 0.64]
SHAPES = ['Triangular', 'Trilobal']
PACKINGS = ['Triangular', 'Hexagonal']
DIRECTIONS = ['Y', 'Z']

PHI_DEG = 1.0
BETA_DEG = 7.0
L_Z = 500.0
TRANSVERSE_ELEM_SIZE = 0.32
TARGET_ASPECT_RATIO = 5.0
NUM_CPUS = 4
R_EQ = 3.6
AREA_FIBER = math.pi * (R_EQ ** 2)


LOG_FILE = os.path.join(SCRIPT_DIR, 'study4_build.log')


def log(msg):
    print(msg)
    sys.stdout.flush()
    try:
        with open(LOG_FILE, 'a') as lf:
            lf.write(str(msg) + '\n')
    except Exception:
        pass


# ==============================================================================
# 2. GEOMETRIC QUALITY & CLEARANCE HELPERS
# ==============================================================================
def compute_min_interfiber_clearance(shape_name, packing_name, Vf):
    """Exact minimum edge-to-edge inter-fiber clearance (um) for periodic unit cell."""
    sp = get_shape_parameters(shape_name)
    W, H, fibers = get_packing_layout(packing_name, shape_name, sp['area_t'], Vf)
    # Interior reference fiber (for Triangular packing: idx 2 at (0, H/6);
    # for Hexagonal packing: idx 0 at (0, -H/6))
    ref_idx = 2 if packing_name == 'Triangular' else 0
    c0x, c0y, r0 = fibers[ref_idx]
    p0 = get_fiber_polygon(shape_name, sp, c0x, c0y, r0, is_half=False)[:-1]

    min_d2 = float('inf')
    for dx_mult in (-1, 0, 1):
        for dy_mult in (-1, 0, 1):
            for (cx, cy, rot) in fibers:
                sx = cx + dx_mult * W
                sy = cy + dy_mult * H
                if math.hypot(sx - c0x, sy - c0y) < 1e-4:
                    continue
                if math.hypot(sx - c0x, sy - c0y) > max(W, H) * 1.1:
                    continue
                q = get_fiber_polygon(shape_name, sp, sx, sy, rot, is_half=False)[:-1]
                for (x1, y1) in p0:
                    for (x2, y2) in q:
                        d2 = (x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2)
                        if d2 < min_d2:
                            min_d2 = d2
    return math.sqrt(min_d2)


def quad_area_and_quality(pts):
    """
    Computes signed area, minimum scaled Jacobian (at 4 corners),
    minimum/maximum interior angle (deg), and aspect ratio for a 2D quad.
    pts: list of 4 (x, y) tuples in CCW order.
    """
    x0, y0 = pts[0]
    x1, y1 = pts[1]
    x2, y2 = pts[2]
    x3, y3 = pts[3]

    # Signed area via shoelace
    area = 0.5 * ((x0 * y1 - x1 * y0) + (x1 * y2 - x2 * y1) +
                  (x2 * y3 - x3 * y2) + (x3 * y0 - x0 * y3))

    # Edge vectors
    e = [
        (x1 - x0, y1 - y0),
        (x2 - x1, y2 - y1),
        (x3 - x2, y3 - y2),
        (x0 - x3, y0 - y3),
    ]
    lens = [math.hypot(vx, vy) for (vx, vy) in e]
    min_len = min(lens)
    max_len = max(lens)
    ar = max_len / min_len if min_len > 1e-12 else 999.0

    # Corner scaled Jacobians & interior angles
    # At corner i, outgoing edges are e[i] and -e[(i-1)%4]
    min_sj = 1.0
    angles = []
    for i in range(4):
        ax, ay = e[i]
        bx, by = -e[(i - 1) % 4][0], -e[(i - 1) % 4][1]
        la = math.hypot(ax, ay)
        lb = math.hypot(bx, by)
        if la < 1e-12 or lb < 1e-12:
            min_sj = -1.0
            angles.append(0.0)
            continue
        cross = ax * by - ay * bx
        dot = ax * bx + ay * by
        sj = cross / (la * lb)
        if sj < min_sj:
            min_sj = sj
        cos_ang = max(-1.0, min(1.0, dot / (la * lb)))
        ang = math.degrees(math.acos(cos_ang))
        if cross < 0:
            ang = 360.0 - ang
        angles.append(ang)

    return area, min_sj, min(angles), max(angles), ar


def audit_2d_mesh(elements_2d, node_coords_2d, W, H, target_Vf):
    """Comprehensive quality & periodicity audit on a 2D pure-quad base mesh."""
    n_quads = len(elements_2d)
    n_nodes = len(node_coords_2d)
    n_fib_quads = 0
    n_mat_quads = 0
    fib_area = 0.0
    mat_area = 0.0
    min_area = float('inf')
    min_sj = float('inf')
    min_ang = 360.0
    max_ang = 0.0
    max_ar = 0.0
    n_neg_jac = 0
    n_non_quad = 0

    for (eid, conn, is_fib) in elements_2d:
        if len(conn) != 4:
            n_non_quad += 1
            continue
        pts = [(node_coords_2d[n][0], node_coords_2d[n][1]) for n in conn]
        area, sj, a_min, a_max, ar = quad_area_and_quality(pts)
        if area <= 0.0 or sj <= 0.0:
            n_neg_jac += 1
        if area < min_area:
            min_area = area
        if sj < min_sj:
            min_sj = sj
        if a_min < min_ang:
            min_ang = a_min
        if a_max > max_ang:
            max_ang = a_max
        if ar > max_ar:
            max_ar = ar
        if is_fib:
            n_fib_quads += 1
            fib_area += area
        else:
            n_mat_quads += 1
            mat_area += area

    tot_area = fib_area + mat_area
    cell_area = W * H
    achieved_Vf = fib_area / tot_area if tot_area > 0 else 0.0

    # Check boundary node 1:1 matching
    tol = 1e-3
    left_y = sorted([y for (_, (x, y, _)) in node_coords_2d.items() if abs(x - (-W / 2.0)) < tol])
    right_y = sorted([y for (_, (x, y, _)) in node_coords_2d.items() if abs(x - (W / 2.0)) < tol])
    bot_x = sorted([x for (_, (x, y, _)) in node_coords_2d.items() if abs(y - (-H / 2.0)) < tol])
    top_x = sorted([x for (_, (x, y, _)) in node_coords_2d.items() if abs(y - (H / 2.0)) < tol])

    lr_match = (len(left_y) == len(right_y))
    lr_max_diff = max([abs(a - b) for a, b in zip(left_y, right_y)]) if lr_match and left_y else 999.0
    bt_match = (len(bot_x) == len(top_x))
    bt_max_diff = max([abs(a - b) for a, b in zip(bot_x, top_x)]) if bt_match and bot_x else 999.0

    return {
        'n_nodes_2d': n_nodes,
        'n_quads_2d': n_quads,
        'n_fib_quads_2d': n_fib_quads,
        'n_mat_quads_2d': n_mat_quads,
        'n_non_quad': n_non_quad,
        'n_neg_jac': n_neg_jac,
        'min_area_um2': min_area,
        'min_scaled_jac': min_sj,
        'min_angle_deg': min_ang,
        'max_angle_deg': max_ang,
        'max_aspect_ratio_2d': max_ar,
        'cell_area_um2': cell_area,
        'mesh_area_um2': tot_area,
        'area_err_pct': 100.0 * abs(tot_area - cell_area) / cell_area,
        'target_Vf': target_Vf,
        'achieved_Vf': achieved_Vf,
        'Vf_err_pct': 100.0 * (achieved_Vf - target_Vf),
        'n_left': len(left_y),
        'n_right': len(right_y),
        'lr_match': lr_match,
        'lr_max_diff': lr_max_diff,
        'n_bot': len(bot_x),
        'n_top': len(top_x),
        'bt_match': bt_match,
        'bt_max_diff': bt_max_diff,
    }


# ==============================================================================
# 3. PARAMETRIC 2D BASE MESH GENERATOR (ARBITRARY Vf FOR TRILOBAL & TRIANGULAR)
# ==============================================================================
def generate_2d_base_mesh_parametric(shape_name, packing_name, Vf=0.68, transverse_elem_size=0.32):
    """
    Generates the converged 2D transverse mesh (100% pure quads) for arbitrary Vf.
    Upgrades Trilobal's Rev4 structural skeleton partition from hardcoded Vf=0.68
    coordinates to exact landmark-based parametric formulas so Vf in [0.50, 0.68]
    partitions and quad-meshes cleanly with 100% exact PBC node matching.

    For Hexagonal packing, generates the Triangular half-cell and vertically
    mirrors it across Y = 0 (exact same construction as shared_abaqus_utils.py).
    """
    if packing_name == 'Hexagonal':
        shape_params = get_shape_parameters(shape_name)
        area_t = shape_params['area_t']
        W_tri, H_tri, _ = get_packing_layout('Triangular', shape_name, area_t, Vf)

        base_elements_2d, base_node_coords_2d = generate_2d_base_mesh_parametric(
            shape_name, 'Triangular', Vf, transverse_elem_size)
        hex_elements_2d, hex_node_coords_2d = mirror_2d_mesh_vertically(
            base_elements_2d, base_node_coords_2d, H_tri)
        return hex_elements_2d, hex_node_coords_2d

    # Base Triangular Mesh Construction
    shape_params = get_shape_parameters(shape_name)
    area_t = shape_params['area_t']
    W, H, fibers = get_packing_layout('Triangular', shape_name, area_t, Vf)

    vf_tag = int(round(Vf * 100))
    model_2d_name = '{}_{}_Vf{}_2D'.format(shape_name[:4], packing_name[:4], vf_tag)
    if model_2d_name in mdb.models:
        del mdb.models[model_2d_name]
    model_2d = mdb.Model(name=model_2d_name)

    sketch_box = model_2d.ConstrainedSketch(name='UnitCell', sheetSize=100.0)
    sketch_box.rectangle(point1=(-W / 2.0, -H / 2.0), point2=(W / 2.0, H / 2.0))

    part_2d = model_2d.Part(name='Composite_2D', dimensionality=TWO_D_PLANAR, type=DEFORMABLE_BODY)
    part_2d.BaseShell(sketch=sketch_box)

    fiber_polygons = []
    for idx, (cx, cy, r_deg) in enumerate(fibers):
        pts = get_fiber_polygon(shape_name, shape_params, cx, cy, r_deg, is_half=False)
        fiber_polygons.append(pts)
        sketch_fib = model_2d.ConstrainedSketch(name='Fiber_%d' % idx, sheetSize=100.0)
        sketch_fib.Spline(points=pts)
        try:
            part_2d.PartitionFaceBySketch(faces=part_2d.faces, sketch=sketch_fib)
        except Exception as e:
            log("  Notice: Fiber partition note: {}".format(e))

    symmetric_2d_elements = []
    node_coords_2d = {}

    if shape_name == 'Trilobal':
        # PARAMETRIC REV4 STRUCTURAL SKELETON PARTITION (ARBITRARY Vf)
        pts_fl = fiber_polygons[0]
        pts_fr = fiber_polygons[1]
        pts_fc = fiber_polygons[2]

        fc_tip_tl = pts_fc[0]
        fc_val_l  = pts_fc[60]
        fc_tip_b  = pts_fc[120]
        fc_val_r  = pts_fc[180]
        fc_tip_tr = pts_fc[240]
        fc_val_t  = pts_fc[300]
        fc_center = (0.0, H / 6.0)

        fl_val_b  = pts_fl[60]
        fl_tip_br = pts_fl[120]
        fl_val_r  = pts_fl[180]
        fl_tip_t  = pts_fl[240]
        fl_center = (-W / 2.0, -H / 6.0)

        fr_tip_bl = pts_fr[0]
        fr_val_b  = pts_fr[60]
        fr_tip_t  = pts_fr[240]
        fr_val_l  = pts_fr[300]
        fr_center = (W / 2.0, -H / 6.0)

        p_top_bridge_l = (0.5 * (fc_tip_tl[0] + fl_tip_t[0]), 0.5 * (fc_tip_tl[1] + fl_tip_t[1]))
        p_bot_bridge_l = (0.5 * (fc_tip_b[0] + fl_tip_br[0]), 0.5 * (fc_tip_b[1] + fl_tip_br[1]))
        p_top_bridge_r = (0.5 * (fc_tip_tr[0] + fr_tip_t[0]), 0.5 * (fc_tip_tr[1] + fr_tip_t[1]))
        p_bot_bridge_r = (0.5 * (fc_tip_b[0] + fr_tip_bl[0]), 0.5 * (fc_tip_b[1] + fr_tip_bl[1]))

        y_top_riser = 0.5 * (fc_tip_tl[1] + H / 2.0)
        pt_riser_l = (fc_tip_tl[0], y_top_riser)
        pt_riser_r = (fc_tip_tr[0], y_top_riser)

        y_bot_drop = 0.5 * (fl_tip_br[1] - H / 2.0)
        pt_drop_l = (fl_tip_br[0], y_bot_drop)
        pt_drop_r = (fr_tip_bl[0], y_bot_drop)

        y_top_bnd = 0.5 * (fl_tip_t[1] + H / 2.0)
        y_top_cline = 0.5 * (fc_val_t[1] + H / 2.0)
        # Parametric replacement of hardcoded -3.6948 -> exact landmark fc_tip_b[1] (= -fl_tip_t[1])
        y_bot_bnd = 0.5 * (fc_tip_b[1] - H / 2.0)
        y_bot_cline = 0.5 * (fc_tip_b[1] - H / 2.0)

        sketch_main = model_2d.ConstrainedSketch(name='Structural_Partition_Sketch', sheetSize=100.0)
        sketch_main.Line(point1=(0.0, -H / 2.0), point2=(0.0, H / 2.0))
        sketch_main.Line(point1=fl_center, point2=fl_val_r)
        sketch_main.Line(point1=fl_val_r, point2=fc_center)
        sketch_main.Line(point1=fc_center, point2=fc_tip_tr)

        sketch_main.Line(point1=fr_center, point2=fr_val_l)
        sketch_main.Line(point1=fr_val_l, point2=fc_center)
        sketch_main.Line(point1=fc_center, point2=fc_tip_tl)

        sketch_main.Line(point1=fc_tip_tl, point2=fl_tip_t)
        sketch_main.Line(point1=fc_tip_tr, point2=fr_tip_t)

        sketch_main.Line(point1=fc_tip_tl, point2=pt_riser_l)
        sketch_main.Line(point1=pt_riser_l, point2=(fc_tip_tl[0], H / 2.0))
        sketch_main.Line(point1=fc_tip_tr, point2=pt_riser_r)
        sketch_main.Line(point1=pt_riser_r, point2=(fc_tip_tr[0], H / 2.0))

        sketch_main.Line(point1=fc_tip_b, point2=fl_tip_br)
        sketch_main.Line(point1=fc_tip_b, point2=fr_tip_bl)

        sketch_main.Line(point1=fl_tip_br, point2=fl_center)
        sketch_main.Line(point1=fr_tip_bl, point2=fr_center)

        sketch_main.Line(point1=fl_tip_br, point2=pt_drop_l)
        sketch_main.Line(point1=pt_drop_l, point2=(fl_tip_br[0], -H / 2.0))
        sketch_main.Line(point1=fr_tip_bl, point2=pt_drop_r)
        sketch_main.Line(point1=pt_drop_r, point2=(fr_tip_bl[0], -H / 2.0))

        sketch_main.Line(point1=p_top_bridge_l, point2=p_bot_bridge_l)
        sketch_main.Line(point1=p_top_bridge_r, point2=p_bot_bridge_r)

        # Matching boundary partitions to guarantee exact top-to-bottom edge symmetry.
        # Compute exact fiber boundary y-intersections at x = fl_tip_br[0] (top) and x = fc_tip_tl[0] (bottom)
        # so the vertical ticks meet the fiber curves cleanly without slivers at any Vf in [0.50, 0.68].
        def poly_y_at_x(poly, x_target, pick='max'):
            ys = []
            for i in range(len(poly) - 1):
                x1, y1 = poly[i]
                x2, y2 = poly[i + 1]
                if (x1 - x_target) * (x2 - x_target) <= 0.0 and x1 != x2:
                    t = (x_target - x1) / (x2 - x1)
                    ys.append(y1 + t * (y2 - y1))
            return max(ys) if pick == 'max' else min(ys)

        y_fc_top_tick = poly_y_at_x(pts_fc, fl_tip_br[0], 'max')
        y_fl_bot_tick = poly_y_at_x(pts_fl, fc_tip_tl[0], 'min')

        try:
            part_2d.PartitionFaceBySketch(faces=part_2d.faces, sketch=sketch_main)
        except Exception as e:
            log("  Notice: Structural partition note: {}".format(e))

        def get_current_matrix_faces():
            mfs = []
            for f in part_2d.faces:
                x_c, y_c, _ = f.pointOn[0]
                if not any([point_in_polygon(x_c, y_c, pts) for pts in fiber_polygons]):
                    mfs.append(f)
            return mfs

        # Apply the boundary-symmetry vertical ticks strictly to MATRIX faces so they terminate
        # cleanly on the fiber spline with zero dangling stubs inside fibers and zero slivers.
        s_sym_ticks = model_2d.ConstrainedSketch(name='S_Sym_Ticks', sheetSize=100.0)
        s_sym_ticks.Line(point1=(fl_tip_br[0], y_fc_top_tick - 0.25), point2=(fl_tip_br[0], H / 2.0))
        s_sym_ticks.Line(point1=(fr_tip_bl[0], y_fc_top_tick - 0.25), point2=(fr_tip_bl[0], H / 2.0))
        s_sym_ticks.Line(point1=(fc_tip_tl[0], y_fl_bot_tick + 0.25), point2=(fc_tip_tl[0], -H / 2.0))
        s_sym_ticks.Line(point1=(fc_tip_tr[0], y_fl_bot_tick + 0.25), point2=(fc_tip_tr[0], -H / 2.0))
        try:
            part_2d.PartitionFaceBySketch(faces=get_current_matrix_faces(), sketch=s_sym_ticks)
        except Exception as e:
            log("  Notice: Symmetry ticks note: {}".format(e))

        # Horizontal ribbon sub-partitions are only needed at extreme Vf >= 0.66 where the lobe hump
        # pinches within < 0.12 um of the unit-cell boundary. At Vf <= 0.64, omitting s_top/s_bot_c
        # eliminates grazing tangent intersections and yields ultra-clean pure-quad blocks.
        if Vf >= 0.66:
            # 1. Top Bay Matrix Ribbon
            top_bay_faces = [
                f for f in get_current_matrix_faces()
                if f.pointOn[0][1] > fc_val_t[1] - 0.05 and abs(f.pointOn[0][0]) < abs(fc_tip_tl[0]) - 0.01
            ]
            if top_bay_faces:
                s_top = model_2d.ConstrainedSketch(name='S_Top_Ribbon', sheetSize=100.0)
                s_top.Line(point1=pt_riser_l, point2=(0.0, y_top_cline))
                s_top.Line(point1=(0.0, y_top_cline), point2=pt_riser_r)
                try:
                    part_2d.PartitionFaceBySketch(faces=top_bay_faces, sketch=s_top)
                except Exception as e:
                    log("  Top bay note: %s" % e)

            # 2. Bottom Bay Matrix Ribbon
            bot_bay_faces = [
                f for f in get_current_matrix_faces()
                if f.pointOn[0][1] < fc_tip_b[1] + 0.05 and abs(f.pointOn[0][0]) < abs(fl_tip_br[0]) - 0.01
            ]
            if bot_bay_faces:
                s_bot = model_2d.ConstrainedSketch(name='S_Bot_Ribbon', sheetSize=100.0)
                s_bot.Line(point1=pt_drop_l, point2=(0.0, y_bot_cline))
                s_bot.Line(point1=(0.0, y_bot_cline), point2=pt_drop_r)
                try:
                    part_2d.PartitionFaceBySketch(faces=bot_bay_faces, sketch=s_bot)
                except Exception as e:
                    log("  Bot bay note: %s" % e)

            # 3. Top Corners Matrix Ribbon
            top_corner_faces = [
                f for f in get_current_matrix_faces()
                if f.pointOn[0][1] > fl_tip_t[1] - 0.05 and abs(f.pointOn[0][0]) > abs(fc_tip_tl[0]) + 0.01
            ]
            if top_corner_faces:
                s_top_c = model_2d.ConstrainedSketch(name='S_Top_Corner', sheetSize=100.0)
                s_top_c.Line(point1=(-W / 2.0, y_top_bnd), point2=pt_riser_l)
                s_top_c.Line(point1=(W / 2.0, y_top_bnd), point2=pt_riser_r)
                try:
                    part_2d.PartitionFaceBySketch(faces=top_corner_faces, sketch=s_top_c)
                except Exception as e:
                    log("  Top corner note: %s" % e)

            # 4. Bottom Corners Matrix Ribbon
            bot_corner_faces = [
                f for f in get_current_matrix_faces()
                if f.pointOn[0][1] < fl_val_b[1] + 0.05 and abs(f.pointOn[0][0]) > abs(fl_tip_br[0]) + 0.01
            ]
            if bot_corner_faces:
                x_bot_c_end = fl_tip_br[0]
                s_bot_c = model_2d.ConstrainedSketch(name='S_Bot_Corner', sheetSize=100.0)
                s_bot_c.Line(point1=(-W / 2.0, y_bot_bnd), point2=(x_bot_c_end, y_bot_bnd))
                s_bot_c.Line(point1=(W / 2.0, y_bot_bnd), point2=(-x_bot_c_end, y_bot_bnd))
                try:
                    part_2d.PartitionFaceBySketch(faces=bot_corner_faces, sketch=s_bot_c)
                except Exception as e:
                    log("  Bot corner note: %s" % e)

        fiber_faces, matrix_faces = [], []
        for f in part_2d.faces:
            x_c, y_c, _ = f.pointOn[0]
            if any(point_in_polygon(x_c, y_c, pts) for pts in fiber_polygons):
                fiber_faces.append(f)
            else:
                matrix_faces.append(f)

        part_2d.Set(faces=part.FaceArray(faces=fiber_faces), name='Set_Fiber')
        part_2d.Set(faces=part.FaceArray(faces=matrix_faces), name='Set_Matrix')

        # Classify edges for coarsened fiber core
        fiber_interior_edges = []
        for e in part_2d.edges:
            pm = e.pointOn[0]
            on_bnd = (abs(pm[0] - (-W / 2.0)) < 1e-3 or abs(pm[0] - (W / 2.0)) < 1e-3 or
                      abs(pm[1] - (-H / 2.0)) < 1e-3 or abs(pm[1] - (H / 2.0)) < 1e-3)
            if on_bnd:
                continue
            adj_f = e.getFaces()
            fib_f = [any([point_in_polygon(part_2d.faces[f_i].pointOn[0][0],
                                           part_2d.faces[f_i].pointOn[0][1], poly)
                          for poly in fiber_polygons]) for f_i in adj_f]
            if all(fib_f):
                fiber_interior_edges.append(e)

        fiber_ratio = 2.8
        fib_interior_seed = min(fiber_ratio * transverse_elem_size, 1.35)

        dx_diag_l = fc_center[0] - fl_val_r[0]
        dy_diag_l = fc_center[1] - fl_val_r[1]
        dx_diag_r = fc_center[0] - fr_val_l[0]
        dy_diag_r = fc_center[1] - fr_val_l[1]

        dx_brg_l = p_bot_bridge_l[0] - p_top_bridge_l[0]
        dy_brg_l = p_bot_bridge_l[1] - p_top_bridge_l[1]
        dx_brg_r = p_bot_bridge_r[0] - p_top_bridge_r[0]
        dy_brg_r = p_bot_bridge_r[1] - p_top_bridge_r[1]

        diag_matrix_edges = []
        bridge_matrix_edges = []
        cline_matrix_edges = []

        for e in part_2d.edges:
            pm = e.pointOn[0]
            on_bnd = (abs(pm[0] - (-W / 2.0)) < 1e-3 or abs(pm[0] - (W / 2.0)) < 1e-3 or
                      abs(pm[1] - (-H / 2.0)) < 1e-3 or abs(pm[1] - (H / 2.0)) < 1e-3)
            if on_bnd:
                continue

            adj_f = e.getFaces()
            fib_f = [any([point_in_polygon(part_2d.faces[f_i].pointOn[0][0],
                                           part_2d.faces[f_i].pointOn[0][1], poly)
                          for poly in fiber_polygons]) for f_i in adj_f]
            if not any(fib_f):
                d_diag_l = abs(dy_diag_l * pm[0] - dx_diag_l * pm[1] + fc_center[0] * fl_val_r[1] - fc_center[1] * fl_val_r[0]) / math.hypot(dx_diag_l, dy_diag_l)
                d_diag_r = abs(dy_diag_r * pm[0] - dx_diag_r * pm[1] + fc_center[0] * fr_val_l[1] - fc_center[1] * fr_val_l[0]) / math.hypot(dx_diag_r, dy_diag_r)
                d_brg_l = abs(dy_brg_l * pm[0] - dx_brg_l * pm[1] + p_bot_bridge_l[0] * p_top_bridge_l[1] - p_bot_bridge_l[1] * p_top_bridge_l[0]) / math.hypot(dx_brg_l, dy_brg_l)
                d_brg_r = abs(dy_brg_r * pm[0] - dx_brg_r * pm[1] + p_bot_bridge_r[0] * p_top_bridge_r[1] - p_bot_bridge_r[1] * p_top_bridge_r[0]) / math.hypot(dx_brg_r, dy_brg_r)

                if (d_diag_l < 1e-3 and pm[0] < -0.5) or (d_diag_r < 1e-3 and pm[0] > 0.5):
                    diag_matrix_edges.append(e)
                elif (d_brg_l < 1e-3 and pm[0] < -0.5) or (d_brg_r < 1e-3 and pm[0] > 0.5):
                    bridge_matrix_edges.append(e)
                elif abs(pm[0]) < 1e-3:
                    cline_matrix_edges.append(e)

        part_2d.seedPart(size=transverse_elem_size, deviationFactor=0.15, minSizeFactor=0.5)

        tol_bnd_edges = 1e-3
        bot_edges_tri = [e for e in part_2d.edges if abs(e.pointOn[0][1] - (-H / 2.0)) < tol_bnd_edges]
        top_edges_tri = [e for e in part_2d.edges if abs(e.pointOn[0][1] - (H / 2.0)) < tol_bnd_edges]
        if bot_edges_tri:
            part_2d.seedEdgeBySize(edges=part.EdgeArray(edges=bot_edges_tri), size=transverse_elem_size, constraint=FIXED)
        if top_edges_tri:
            part_2d.seedEdgeBySize(edges=part.EdgeArray(edges=top_edges_tri), size=transverse_elem_size, constraint=FIXED)
        if fiber_interior_edges:
            part_2d.seedEdgeBySize(edges=part.EdgeArray(edges=fiber_interior_edges),
                                   size=fib_interior_seed, constraint=FREE)
        if cline_matrix_edges:
            part_2d.seedEdgeBySize(edges=part.EdgeArray(edges=cline_matrix_edges),
                                   size=transverse_elem_size, constraint=FIXED)

        part_2d.setMeshControls(regions=part_2d.faces, elemShape=QUAD, algorithm=MEDIAL_AXIS)
        elemType = mesh.ElemType(elemCode=CPE4R, elemLibrary=STANDARD)
        part_2d.setElementType(regions=(part_2d.faces,), elemTypes=(elemType,))
        part_2d.generateMesh()

        if len(part_2d.elements) == 0:
            if cline_matrix_edges:
                part_2d.seedEdgeBySize(edges=part.EdgeArray(edges=cline_matrix_edges),
                                       size=transverse_elem_size, constraint=FINER)
                part_2d.generateMesh()

        if len(part_2d.elements) == 0:
            if diag_matrix_edges:
                part_2d.seedEdgeBySize(edges=part.EdgeArray(edges=diag_matrix_edges),
                                       size=transverse_elem_size, constraint=FINER)
                part_2d.generateMesh()

        nodes_array = part_2d.nodes
        fiber_2d_labels = set([e.label for e in part_2d.sets['Set_Fiber'].elements])

        coord_to_nid = {}
        nid_counter = [1]

        def register_node(x, y):
            k = (round(x, 6), round(y, 6))
            if k not in coord_to_nid:
                cur_id = nid_counter[0]
                nid_counter[0] += 1
                coord_to_nid[k] = cur_id
                node_coords_2d[cur_id] = (k[0], k[1], 0.0)
            return coord_to_nid[k]

        left_2d_quads = []
        for e in part_2d.elements:
            conn = [nodes_array[idx].coordinates for idx in e.connectivity]
            cx = sum([p[0] for p in conn]) / float(len(conn))
            if cx < -1e-4:
                is_fib = (e.label in fiber_2d_labels)
                qnids = [register_node(p[0], p[1]) for p in conn]
                left_2d_quads.append((qnids, is_fib))

        mirror_node_map = {}
        for nid, (x, y, z) in list(node_coords_2d.items()):
            if abs(x) < 1e-4:
                node_coords_2d[nid] = (0.0, y, 0.0)
                mirror_node_map[nid] = nid
            else:
                mir_id = register_node(-x, y)
                mirror_node_map[nid] = mir_id

        right_2d_quads = []
        for qnids, is_fib in left_2d_quads:
            mq = [mirror_node_map[qnids[0]], mirror_node_map[qnids[3]],
                  mirror_node_map[qnids[2]], mirror_node_map[qnids[1]]]
            right_2d_quads.append((mq, is_fib))

        el_counter = 1
        for qnids, is_fib in left_2d_quads + right_2d_quads:
            symmetric_2d_elements.append((el_counter, qnids, is_fib))
            el_counter += 1

    else:
        # TRIANGULAR FIBER SHAPE (TRIANGULAR PACKING — ALREADY FULLY PARAMETRIC)
        def get_triangular_tips(cx, cy, rot_deg):
            corner_r = 1.0
            c1 = math.sqrt(3.0) / 4.0
            c2 = 3.0 * corner_r
            c3 = math.pi * (corner_r ** 2) - area_t
            a_inner = (-c2 + math.sqrt(c2 ** 2 - 4 * c1 * c3)) / (2 * c1)
            R_i = a_inner / math.sqrt(3.0)
            R_tip = R_i + corner_r
            rot_rad = math.radians(rot_deg)
            tips = []
            for k_idx in range(3):
                phi_k = k_idx * 2.0 * math.pi / 3.0
                lx = R_tip * math.cos(phi_k)
                ly = R_tip * math.sin(phi_k)
                gx = lx * math.cos(rot_rad) - ly * math.sin(rot_rad) + cx
                gy = lx * math.sin(rot_rad) + ly * math.cos(rot_rad) + cy
                tips.append((gx, gy))
            return tips

        sketch_fib_parts = model_2d.ConstrainedSketch(name='Fiber_Partitions', sheetSize=100.0)
        c_cx, c_cy, c_rot = fibers[2]
        for tx, ty in get_triangular_tips(c_cx, c_cy, c_rot):
            sketch_fib_parts.Line(point1=(c_cx, c_cy), point2=(tx, ty))

        l_cx, l_cy, l_rot = fibers[0]
        for tx, ty in get_triangular_tips(l_cx, l_cy, l_rot):
            if tx >= -W / 2.0 - 1e-4:
                sketch_fib_parts.Line(point1=(l_cx, l_cy), point2=(tx, ty))

        r_cx, r_cy, r_rot = fibers[1]
        for tx, ty in get_triangular_tips(r_cx, r_cy, r_rot):
            if tx <= W / 2.0 + 1e-4:
                sketch_fib_parts.Line(point1=(r_cx, r_cy), point2=(tx, ty))

        fib_faces = [f for f in part_2d.faces if any(point_in_polygon(f.pointOn[0][0], f.pointOn[0][1], p) for p in fiber_polygons)]
        try:
            part_2d.PartitionFaceBySketch(faces=fib_faces, sketch=sketch_fib_parts)
        except Exception as e:
            log("  Notice: Triangular fiber partition note: {}".format(e))

        s_cline = model_2d.ConstrainedSketch(name='CenterLine', sheetSize=100.0)
        s_cline.Line(point1=(0.0, -H / 2.0), point2=(0.0, H / 2.0))
        try:
            part_2d.PartitionFaceBySketch(faces=part_2d.faces, sketch=s_cline)
        except Exception as e:
            log("  Notice: Centerline partition note: {}".format(e))

        fiber_faces, matrix_faces = [], []
        for f in part_2d.faces:
            x_c, y_c, _ = f.pointOn[0]
            if any(point_in_polygon(x_c, y_c, pts) for pts in fiber_polygons):
                fiber_faces.append(f)
            else:
                matrix_faces.append(f)

        part_2d.Set(faces=part.FaceArray(faces=fiber_faces), name='Set_Fiber')
        part_2d.Set(faces=part.FaceArray(faces=matrix_faces), name='Set_Matrix')

        fiber_interior_edges = []
        cline_edges = []
        for e in part_2d.edges:
            pm = e.pointOn[0]
            on_bnd = (abs(pm[0] - (-W / 2.0)) < 1e-3 or abs(pm[0] - (W / 2.0)) < 1e-3 or
                      abs(pm[1] - (-H / 2.0)) < 1e-3 or abs(pm[1] - (H / 2.0)) < 1e-3)
            if on_bnd:
                continue
            if abs(pm[0]) < 1e-4:
                cline_edges.append(e)
            adj_f = e.getFaces()
            fib_f = [any([point_in_polygon(part_2d.faces[f_i].pointOn[0][0],
                                           part_2d.faces[f_i].pointOn[0][1], poly)
                          for poly in fiber_polygons]) for f_i in adj_f]
            if all(fib_f):
                fiber_interior_edges.append(e)

        fiber_ratio = 2.8
        fib_interior_seed = min(fiber_ratio * transverse_elem_size, 1.35)

        tol = 1e-3
        left_edges, right_edges, bot_edges, top_edges = [], [], [], []
        for e in part_2d.edges:
            x, y, _ = e.pointOn[0]
            if abs(x - (-W / 2.0)) < tol:
                left_edges.append(e)
            elif abs(x - (W / 2.0)) < tol:
                right_edges.append(e)
            elif abs(y - (-H / 2.0)) < tol:
                bot_edges.append(e)
            elif abs(y - (H / 2.0)) < tol:
                top_edges.append(e)

        part_2d.seedPart(size=transverse_elem_size, deviationFactor=0.15, minSizeFactor=0.5)
        if left_edges:
            part_2d.seedEdgeBySize(edges=part.EdgeArray(edges=left_edges), size=transverse_elem_size, constraint=FIXED)
        if right_edges:
            part_2d.seedEdgeBySize(edges=part.EdgeArray(edges=right_edges), size=transverse_elem_size, constraint=FIXED)
        if bot_edges:
            part_2d.seedEdgeBySize(edges=part.EdgeArray(edges=bot_edges), size=transverse_elem_size, constraint=FIXED)
        if top_edges:
            part_2d.seedEdgeBySize(edges=part.EdgeArray(edges=top_edges), size=transverse_elem_size, constraint=FIXED)
        if cline_edges:
            part_2d.seedEdgeBySize(edges=part.EdgeArray(edges=cline_edges), size=transverse_elem_size, constraint=FIXED)
        if fiber_interior_edges:
            part_2d.seedEdgeBySize(edges=part.EdgeArray(edges=fiber_interior_edges),
                                   size=fib_interior_seed, constraint=FREE)

        part_2d.setMeshControls(regions=part_2d.faces, elemShape=QUAD, algorithm=MEDIAL_AXIS)
        elemType = mesh.ElemType(elemCode=CPE4R, elemLibrary=STANDARD)
        part_2d.setElementType(regions=(part_2d.faces,), elemTypes=(elemType,))
        part_2d.generateMesh()

        def extract_tri_symmetric_mesh():
            nodes_arr = part_2d.nodes
            fib_lbls = set([e.label for e in part_2d.sets['Set_Fiber'].elements])
            nc2d = {}
            c2n = {}
            cnt = [1]

            def reg_n(x, y):
                k = (round(x, 6), round(y, 6))
                if k not in c2n:
                    cid = cnt[0]
                    cnt[0] += 1
                    c2n[k] = cid
                    nc2d[cid] = (k[0], k[1], 0.0)
                return c2n[k]

            lq = []
            for e in part_2d.elements:
                conn = [nodes_arr[idx].coordinates for idx in e.connectivity]
                cx = sum([p[0] for p in conn]) / float(len(conn))
                if cx < -1e-4:
                    qn = [reg_n(p[0], p[1]) for p in conn]
                    lq.append((qn, e.label in fib_lbls))

            mmap = {}
            for nid, (x, y, z) in list(nc2d.items()):
                if abs(x) < 1e-4:
                    nc2d[nid] = (0.0, y, 0.0)
                    mmap[nid] = nid
                else:
                    mmap[nid] = reg_n(-x, y)

            rq = [([mmap[q[0]], mmap[q[3]], mmap[q[2]], mmap[q[1]]], isf) for q, isf in lq]
            elems = [(i + 1, q, isf) for i, (q, isf) in enumerate(lq + rq)]
            return elems, nc2d

        symmetric_2d_elements, node_coords_2d = extract_tri_symmetric_mesh()
        check_a = audit_2d_mesh(symmetric_2d_elements, node_coords_2d, W, H, Vf)
        if check_a['n_quads_2d'] == 0 or check_a['min_scaled_jac'] < 0.30 or check_a['n_neg_jac'] > 0:
            log("  Triangular Vf={:.2f}: MEDIAL_AXIS minSJ={:.3f} < 0.30 -> switching matrix to ADVANCING_FRONT...".format(
                Vf, check_a['min_scaled_jac']))
            part_2d.deleteMesh()
            part_2d.setMeshControls(regions=part.FaceArray(faces=matrix_faces), elemShape=QUAD, algorithm=ADVANCING_FRONT)
            part_2d.setMeshControls(regions=part.FaceArray(faces=fiber_faces), elemShape=QUAD, algorithm=MEDIAL_AXIS)
            part_2d.generateMesh()
            cand_elems, cand_coords = extract_tri_symmetric_mesh()
            check_b = audit_2d_mesh(cand_elems, cand_coords, W, H, Vf)
            log("  Triangular Vf={:.2f}: ADVANCING_FRONT minSJ={:.3f}, maxAR={:.2f}".format(
                Vf, check_b['min_scaled_jac'], check_b['max_aspect_ratio_2d']))
            if check_b['n_quads_2d'] > 0 and check_b['n_neg_jac'] == 0 and check_b['min_scaled_jac'] > check_a['min_scaled_jac']:
                symmetric_2d_elements, node_coords_2d = cand_elems, cand_coords

    # Match top and bottom boundary nodes for 100% exact PBC across all shapes
    bot_nodes = sorted([n for n, (x, y, z) in node_coords_2d.items() if abs(y - (-H / 2.0)) < 1e-4],
                       key=lambda n: node_coords_2d[n][0])
    top_nodes = sorted([n for n, (x, y, z) in node_coords_2d.items() if abs(y - (H / 2.0)) < 1e-4],
                       key=lambda n: node_coords_2d[n][0])
    if len(bot_nodes) != len(top_nodes):
        raise RuntimeError(
            "Top/Bottom boundary node mismatch for {} {} Vf={:.2f}: bot={} vs top={}".format(
                shape_name, packing_name, Vf, len(bot_nodes), len(top_nodes)))
    max_bt_shift = max([abs(node_coords_2d[bn][0] - node_coords_2d[tn][0])
                        for bn, tn in zip(bot_nodes, top_nodes)])
    if max_bt_shift > 0.10:
        log("  WARNING: Large top-bottom x shift ({:.4f} um) for {} {} Vf={:.2f}".format(
            max_bt_shift, shape_name, packing_name, Vf))
    for bn, tn in zip(bot_nodes, top_nodes):
        node_coords_2d[bn] = (node_coords_2d[tn][0], -H / 2.0, 0.0)
        node_coords_2d[tn] = (node_coords_2d[tn][0], H / 2.0, 0.0)

    # Clean up 2D model from MDB to save memory
    if model_2d_name in mdb.models:
        del mdb.models[model_2d_name]

    return symmetric_2d_elements, node_coords_2d


# ==============================================================================
# 4. 3D MODEL BUILDER FOR STUDY 4 (EXACT PRODUCTION PARITY + VF IN JOB NAME)
# ==============================================================================
def build_study4_3d_pair(model_idx_start, shape_name, packing_name, Vf,
                         symmetric_2d_elements, node_coords_2d, output_dir):
    """
    Extrudes a verified 2D quad mesh into both Y and Z misaligned 3D C3D8R models
    matching shared_abaqus_utils.py (Rev4 production standard) 1:1.
    Returns list of metadata dicts for study4_matrix.csv.
    """
    phi_str = str(PHI_DEG).replace('.', '_')
    beta_str = str(BETA_DEG).replace('.', '_')
    vf_int = int(round(Vf * 100))
    phi_rad = math.radians(PHI_DEG)
    beta_rad_max = math.radians(BETA_DEG)

    shape_params = get_shape_parameters(shape_name)
    area_t = shape_params['area_t']
    W, H, _ = get_packing_layout(packing_name, shape_name, area_t, Vf)
    d_min = compute_min_interfiber_clearance(shape_name, packing_name, Vf)
    audit_2d = audit_2d_mesh(symmetric_2d_elements, node_coords_2d, W, H, Vf)

    # 1. Longitudinal slice distribution (identical to shared_abaqus_utils.py)
    ref_longitudinal_unit = 1.0
    dz_min = TARGET_ASPECT_RATIO * ref_longitudinal_unit
    dz_max = max(10.0 * ref_longitudinal_unit, dz_min)

    L1 = L_Z / 3.0
    N1 = max(1, int(round(2.0 * L1 / (dz_max + dz_min))))
    l_N1 = dz_min
    l_1 = (2.0 * L1 / N1) - dz_min
    d1 = (l_N1 - l_1) / (N1 - 1) if N1 > 1 else 0.0

    L_mid = L_Z / 3.0
    N_mid = max(1, int(round(L_mid / dz_min)))
    l_mid = L_mid / float(N_mid)

    L3 = L_Z - L1 - L_mid
    N3 = N1
    l_1_3 = dz_min
    l_N3 = (2.0 * L3 / N3) - dz_min
    d3 = (l_N3 - l_1_3) / (N3 - 1) if N3 > 1 else 0.0

    z_coordinates = [0.0]
    for i in range(N1):
        z_coordinates.append(z_coordinates[-1] + l_1 + i * d1)
    for i in range(N_mid):
        z_coordinates.append(z_coordinates[-1] + l_mid)
    for i in range(N3):
        z_coordinates.append(z_coordinates[-1] + l_1_3 + i * d3)
    z_coordinates[-1] = L_Z
    num_slices = N1 + N_mid + N3

    # 2. Extrude 2D pure quads to 3D C3D8R hexes
    active_nodes = {}
    elements_3d_c3d8r = []
    fiber_el_ids = []
    matrix_el_ids = []
    slice_fiber_el_ids = [[] for _ in range(num_slices)]
    counters = [1, 1]

    def get_or_create_node(n2d_id, layer_idx):
        key = (n2d_id, layer_idx)
        if key not in active_nodes:
            active_nodes[key] = counters[0]
            counters[0] += 1
        return active_nodes[key]

    for s in range(num_slices):
        for el_id_2d, conn_2d, is_fib in symmetric_2d_elements:
            el_id_3d = counters[1]
            l1, l2, l3, l4 = conn_2d
            b1 = get_or_create_node(l1, 2 * s)
            b2 = get_or_create_node(l2, 2 * s)
            b3 = get_or_create_node(l3, 2 * s)
            b4 = get_or_create_node(l4, 2 * s)
            t5 = get_or_create_node(l1, 2 * s + 2)
            t6 = get_or_create_node(l2, 2 * s + 2)
            t7 = get_or_create_node(l3, 2 * s + 2)
            t8 = get_or_create_node(l4, 2 * s + 2)
            elements_3d_c3d8r.append((el_id_3d, [b1, b2, b3, b4, t5, t6, t7, t8]))
            if is_fib:
                fiber_el_ids.append(el_id_3d)
                slice_fiber_el_ids[s].append(el_id_3d)
            else:
                matrix_el_ids.append(el_id_3d)
            counters[1] += 1

    def write_elset(f, set_name, id_list):
        if not id_list:
            return
        f.write("*Elset, elset={}\n".format(set_name))
        for i in range(0, len(id_list), 16):
            f.write(", ".join(map(str, id_list[i:i + 16])) + "\n")

    def write_nset(f, set_name, id_list):
        if not id_list:
            return
        f.write("*Nset, nset={}\n".format(set_name))
        for i in range(0, len(id_list), 16):
            f.write(", ".join(map(str, id_list[i:i + 16])) + "\n")

    tol_bnd = 1e-3  # Safe exact boundary tolerance (prevents catching interior nodes)
    records = []

    for dir_offset, direction in enumerate(DIRECTIONS):
        idx_num = model_idx_start + dir_offset
        job_name = '{:02d}_{}_{}_{}_Vf{:02d}_P{}_B{}'.format(
            idx_num, shape_name[:4], packing_name[:4], direction, vf_int, phi_str, beta_str)
        model_3d_name = 'M_' + job_name  # Abaqus model names must start with a letter
        temp_inp = os.path.join(output_dir, '{}_temp.inp'.format(job_name))

        log("\n[{:02d}/32] Building {} (Vf={:.0f}%, W={:.3f}, H={:.3f}, d_min={:.3f} um)...".format(
            idx_num, job_name, Vf * 100.0, W, H, d_min))

        with open(temp_inp, 'w') as f:
            f.write("*Heading\n")
            f.write("** Study 4 Vf-Equivalence: {} {} ({}-dir, Vf={:.2f}, phi={}, beta={})\n".format(
                shape_name, packing_name, direction, Vf, PHI_DEG, BETA_DEG))
            f.write("*Part, name={}_{}_3D_Part\n".format(shape_name, packing_name))
            f.write("*Node\n")

            left_nodes_dict, right_nodes_dict, bottom_nodes_dict, top_nodes_dict = {}, {}, {}, {}
            front_nodes, back_nodes = [], []
            pinned_node = None

            for (n2d_id, layer_idx), nid in sorted(active_nodes.items(), key=lambda x: x[1]):
                s_idx = layer_idx // 2
                z_curr = z_coordinates[s_idx]

                shift_mag_primary = L_Z * (phi_rad / math.pi) * (1.0 - math.cos(math.pi * z_curr / L_Z))
                kink_theta = get_local_beta(z_curr, L_Z, beta_rad_max)

                x_orig, y_orig, _ = node_coords_2d[n2d_id]

                if direction == 'Y':
                    x_val = x_orig + shift_mag_primary
                    y_val = y_orig
                    z_slanted = z_curr - (x_orig - (-W / 2.0)) * math.tan(kink_theta)
                else:
                    x_val = x_orig
                    y_val = y_orig + shift_mag_primary
                    z_slanted = z_curr - (y_orig - (-H / 2.0)) * math.tan(kink_theta)

                f.write(" {}, {}, {}, {}\n".format(nid, z_slanted, x_val, y_val))

                if 0 < layer_idx < 2 * num_slices:
                    if abs(x_orig - (-W / 2.0)) < tol_bnd:
                        left_nodes_dict[(round(y_orig, 5), round(z_curr, 5))] = nid
                    elif abs(x_orig - (W / 2.0)) < tol_bnd:
                        right_nodes_dict[(round(y_orig, 5), round(z_curr, 5))] = nid
                    if abs(y_orig - (-H / 2.0)) < tol_bnd:
                        bottom_nodes_dict[(round(x_orig, 5), round(z_curr, 5))] = nid
                    elif abs(y_orig - (H / 2.0)) < tol_bnd:
                        top_nodes_dict[(round(x_orig, 5), round(z_curr, 5))] = nid

                if layer_idx == 0:
                    back_nodes.append(nid)
                    if abs(x_orig - (-W / 2.0)) < tol_bnd and abs(y_orig - (-H / 2.0)) < tol_bnd:
                        pinned_node = nid
                elif layer_idx == 2 * num_slices:
                    front_nodes.append(nid)

            if pinned_node is None:
                raise RuntimeError("Pinned corner node not found for {}".format(job_name))

            f.write("*Element, type=C3D8R\n")
            for el_id, c in elements_3d_c3d8r:
                f.write(" {}, {}, {}, {}, {}, {}, {}, {}, {}\n".format(
                    el_id, c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]))

            write_elset(f, "All_Elements", fiber_el_ids + matrix_el_ids)
            write_elset(f, "Fiber_Elements", fiber_el_ids)
            write_elset(f, "Matrix_Elements", matrix_el_ids)
            for s in range(num_slices):
                write_elset(f, "Fiber_Slice_{}".format(s), slice_fiber_el_ids[s])

            write_nset(f, "Set_Left", list(left_nodes_dict.values()))
            write_nset(f, "Set_Right", list(right_nodes_dict.values()))
            write_nset(f, "Set_Bottom", list(bottom_nodes_dict.values()))
            write_nset(f, "Set_Top", list(top_nodes_dict.values()))
            write_nset(f, "Set_Back", back_nodes)
            write_nset(f, "Set_Front", front_nodes)
            write_nset(f, "Set_Pinned_Node", [pinned_node])

            f.write("*End Part\n")
            f.write("*Assembly, name=Assembly\n")
            inst_name = "{}_{}_3D_Inst".format(shape_name, packing_name)
            f.write("*Instance, name={}, part={}_{}_3D_Part\n".format(inst_name, shape_name, packing_name))
            f.write("*End Instance\n")
            f.write("*End Assembly\n\n")
            f.write("*Boundary\n")
            if direction == 'Y':
                f.write(" {}.Set_Bottom, 3, 3, 0.0\n".format(inst_name))
                f.write(" {}.Set_Top, 3, 3, 0.0\n".format(inst_name))
            else:
                f.write(" {}.Set_Left, 2, 2, 0.0\n".format(inst_name))
                f.write(" {}.Set_Right, 2, 2, 0.0\n".format(inst_name))
            f.write(" {}.Set_Back, 1, 1, 0.0\n".format(inst_name))
            f.write(" {}.Set_Pinned_Node, 2, 3, 0.0\n".format(inst_name))

        # Import into Abaqus MDB
        if model_3d_name in mdb.models:
            del mdb.models[model_3d_name]
        model_3d = mdb.ModelFromInputFile(name=model_3d_name, inputFileName=temp_inp)

        # Identical constitutive cards to 2_Non_Circular Vf=0.68 baselines
        create_materials_and_sections(model_3d, output_dir, include_fiber_plasticity=False)

        def get_set_ci(container, name):
            for k in container.keys():
                if k.upper() == name.upper():
                    return container[k]
            return container[name]

        part_3d_name = '{}_{}_3D_PART'.format(shape_name, packing_name).upper()
        part_3d = get_set_ci(model_3d.parts, part_3d_name)
        part_3d.SectionAssignment(region=get_set_ci(part_3d.sets, 'Fiber_Elements'), sectionName='Section-Fiber')
        part_3d.SectionAssignment(region=get_set_ci(part_3d.sets, 'Matrix_Elements'), sectionName='Section-Matrix')

        # Slice-wise local fiber material orientations (identical to shared_abaqus_utils.py)
        for s in range(num_slices):
            z_mid = (z_coordinates[s] + z_coordinates[s + 1]) / 2.0
            if direction == 'Y':
                shift_X_old = get_y_wavy(z_mid, L_Z, phi_rad)
                shift_Y_old = 0.0
                A = phi_rad * math.sin(math.pi * z_mid / L_Z)
                B = 0.0
            else:
                shift_X_old = 0.0
                shift_Y_old = get_y_wavy(z_mid, L_Z, phi_rad)
                A = 0.0
                B = phi_rad * math.sin(math.pi * z_mid / L_Z)

            origin = (z_mid, shift_X_old, shift_Y_old)
            pt_x = (origin[0] - A, origin[1] + 1.0, origin[2] + 0.0)
            pt_y = (origin[0] - B, origin[1] - A * B, origin[2] + 1.0 + A ** 2)

            csys = part_3d.DatumCsysByThreePoints(
                name='Csys_Slice_{}'.format(s),
                coordSysType=CARTESIAN,
                origin=origin, point1=pt_x, point2=pt_y)
            slice_set = get_set_ci(part_3d.sets, 'Fiber_Slice_{}'.format(s))
            part_3d.MaterialOrientation(
                region=slice_set, orientationType=SYSTEM,
                axis=AXIS_3, localCsys=part_3d.datums[csys.id])

        # Riks Step & Field/History Outputs (identical to 2_Non_Circular)
        model_3d.StaticRiksStep(
            name='Compression', previous='Initial',
            nlgeom=ON, maxNumInc=200, initialArcInc=0.01,
            minArcInc=1e-15, maxArcInc=0.05, maxLPF=1.0)
        model_3d.steps['Compression'].control.setValues(
            allowPropagation=OFF, resetDefaultValues=OFF,
            timeIncrementation=(8, 10, 9, 16, 10, 4, 12, 15, 6, 3))

        out_vars = ('S', 'PE', 'PEEQ', 'PEMAG', 'LE', 'U', 'RF', 'CF', 'CSTRESS', 'CDISP', 'NFORC')
        if 'F-Output-1' in model_3d.fieldOutputRequests:
            model_3d.fieldOutputRequests['F-Output-1'].setValues(variables=out_vars)
        else:
            model_3d.FieldOutputRequest(name='F-Output-1', createStepName='Compression', variables=out_vars)

        # Shifted Periodic Boundary Conditions
        a = model_3d.rootAssembly
        inst_name_cae = a.instances.keys()[0]
        inst = a.instances[inst_name_cae]

        rp_periodic = a.ReferencePoint(point=(L_Z / 2.0, H * 1.5, 0.0))
        rp_periodic_reg = a.Set(referencePoints=(a.referencePoints[rp_periodic.id],), name='RP_Periodic')

        match_count = 0
        expected_pairs = 0
        if direction == 'Y':
            expected_pairs = len(left_nodes_dict)
            if len(left_nodes_dict) != len(right_nodes_dict):
                raise RuntimeError("Left/Right node count mismatch in {}: {} vs {}".format(
                    job_name, len(left_nodes_dict), len(right_nodes_dict)))
            y_bottom_rnd = round(-H / 2.0, 5)
            y_top_rnd = round(H / 2.0, 5)
            for (y_val, z_val), left_nid in left_nodes_dict.items():
                right_nid = right_nodes_dict.get((y_val, z_val))
                if right_nid is not None:
                    match_count += 1
                    y_val_rnd = round(y_val, 5)
                    sp, sn = 'Y_P_%d' % match_count, 'Y_N_%d' % match_count
                    a.Set(nodes=inst.nodes.sequenceFromLabels((right_nid,)), name=sp)
                    a.Set(nodes=inst.nodes.sequenceFromLabels((left_nid,)), name=sn)
                    for dof in [1, 2, 3]:
                        if dof == 3 and (y_val_rnd == y_bottom_rnd or y_val_rnd == y_top_rnd):
                            continue
                        model_3d.Equation(
                            name='EqY_%d_D%d' % (match_count, dof),
                            terms=((1.0, sp, dof), (-1.0, sn, dof), (-1.0, 'RP_Periodic', dof)))
        else:
            expected_pairs = len(bottom_nodes_dict)
            if len(bottom_nodes_dict) != len(top_nodes_dict):
                raise RuntimeError("Bottom/Top node count mismatch in {}: {} vs {}".format(
                    job_name, len(bottom_nodes_dict), len(top_nodes_dict)))
            x_left_rnd = round(-W / 2.0, 5)
            x_right_rnd = round(W / 2.0, 5)
            for (x_val, z_val), bottom_nid in bottom_nodes_dict.items():
                top_nid = top_nodes_dict.get((x_val, z_val))
                if top_nid is not None:
                    match_count += 1
                    x_val_rnd = round(x_val, 5)
                    sp, sn = 'Z_P_%d' % match_count, 'Z_N_%d' % match_count
                    a.Set(nodes=inst.nodes.sequenceFromLabels((top_nid,)), name=sp)
                    a.Set(nodes=inst.nodes.sequenceFromLabels((bottom_nid,)), name=sn)
                    for dof in [1, 2, 3]:
                        if dof == 2 and (x_val_rnd == x_left_rnd or x_val_rnd == x_right_rnd):
                            continue
                        model_3d.Equation(
                            name='EqZ_%d_D%d' % (match_count, dof),
                            terms=((1.0, sp, dof), (-1.0, sn, dof), (-1.0, 'RP_Periodic', dof)))

        pbc_pct = 100.0 * match_count / float(expected_pairs) if expected_pairs > 0 else 0.0
        if match_count != expected_pairs:
            raise RuntimeError("Incomplete PBC pairing for {}: {}/{} ({:.2f}%)".format(
                job_name, match_count, expected_pairs, pbc_pct))

        # Reference Point & Kinematic Coupling
        end_shift_mag = get_y_wavy(L_Z, L_Z, phi_rad)
        rp_coord = (L_Z + 10.0, end_shift_mag, 0.0) if direction == 'Y' else (L_Z + 10.0, 0.0, end_shift_mag)

        rp = a.ReferencePoint(point=rp_coord)
        rp_region = a.Set(referencePoints=(a.referencePoints[rp.id],), name='RP_Load')

        front_nodes_cae = inst.sets['SET_FRONT'].nodes
        surface_region = a.Set(nodes=front_nodes_cae, name='Coupling_Surface_Front')

        model_3d.Coupling(
            name='Compression_Coupling', controlPoint=rp_region,
            surface=surface_region, influenceRadius=WHOLE_SURFACE, couplingType=KINEMATIC,
            localCsys=None, u1=ON, u2=OFF, u3=OFF, ur1=OFF, ur2=OFF, ur3=OFF)

        model_3d.HistoryOutputRequest(
            name='RF_Output', createStepName='Compression',
            variables=('RF1',), region=rp_region)

        # Boundary Conditions
        model_3d.DisplacementBC(
            name='Lock_RP_Unused_DOFs', createStepName='Initial',
            region=rp_region, u2=0.0, u3=0.0, ur1=0.0, ur2=0.0, ur3=0.0)
        if direction == 'Y':
            model_3d.DisplacementBC(
                name='Lock_Periodic_RP', createStepName='Initial',
                region=rp_periodic_reg, u1=0.0, u3=0.0, ur1=0.0, ur2=0.0, ur3=0.0)
        else:
            model_3d.DisplacementBC(
                name='Lock_Periodic_RP', createStepName='Initial',
                region=rp_periodic_reg, u1=0.0, u2=0.0, ur1=0.0, ur2=0.0, ur3=0.0)

        disp_x = -0.03 * L_Z
        model_3d.DisplacementBC(
            name='Comp_Disp', createStepName='Compression', region=rp_region, u1=disp_x)

        # Write final .inp file (DO NOT SUBMIT locally)
        if job_name in mdb.jobs:
            del mdb.jobs[job_name]
        mdb.Job(
            name=job_name, model=model_3d_name,
            description='Study4 {} {} {} Vf={:.2f} phi={} beta={}'.format(
                shape_name, packing_name, direction, Vf, PHI_DEG, BETA_DEG),
            type=ANALYSIS, resultsFormat=ODB, numCpus=NUM_CPUS, numDomains=NUM_CPUS,
            memory=90, memoryUnits=PERCENTAGE, explicitPrecision=SINGLE, nodalOutputPrecision=SINGLE,
            echoPrint=OFF, modelPrint=OFF, contactPrint=OFF, historyPrint=OFF,
            userSubroutine='', scratch='', multiprocessingMode=DEFAULT)

        mdb.jobs[job_name].writeInput(consistencyChecking=OFF)

        final_inp = os.path.abspath(os.path.join(output_dir, '{}.inp'.format(job_name)))
        cwd_inp = os.path.abspath(os.path.join(os.getcwd(), '{}.inp'.format(job_name)))
        if os.path.exists(cwd_inp) and cwd_inp != final_inp:
            shutil.move(cwd_inp, final_inp)
        if not os.path.exists(final_inp):
            raise RuntimeError("Failed to generate {}".format(final_inp))

        # Remove temp INP & free MDB memory
        if os.path.exists(temp_inp):
            os.remove(temp_inp)
        del mdb.jobs[job_name]
        del mdb.models[model_3d_name]

        inp_size_mb = os.path.getsize(final_inp) / (1024.0 * 1024.0)
        n_nodes_3d = len(active_nodes)
        n_elems_3d = len(elements_3d_c3d8r)

        log("  -> OK: {}.inp ({:.1f} MB) | Nodes: {:,} | C3D8R: {:,} | PBC: {}/{} ({:.1f}%) | Vf_mesh={:.4f}".format(
            job_name, inp_size_mb, n_nodes_3d, n_elems_3d, match_count, expected_pairs, pbc_pct, audit_2d['achieved_Vf']))

        equiv_fibers = 2.0 if packing_name == 'Triangular' else 4.0
        Em = 3121.2541703
        Ef = 35.0 * Em
        E_rom = Vf * Ef + (1.0 - Vf) * Em

        records.append({
            'id': '{:02d}'.format(idx_num),
            'job_name': job_name,
            'inp_file': '{}.inp'.format(job_name),
            'shape': shape_name,
            'packing': packing_name,
            'direction': direction,
            'Vf_target': Vf,
            'Vf_mesh': round(audit_2d['achieved_Vf'], 6),
            'Vf_err_pct': round(audit_2d['Vf_err_pct'], 4),
            'phi_deg': PHI_DEG,
            'beta_deg': BETA_DEG,
            'L_z_um': L_Z,
            'W_um': round(W, 6),
            'H_um': round(H, 6),
            'cell_area_um2': round(W * H, 6),
            'equiv_fibers': equiv_fibers,
            'd_min_um': round(d_min, 6),
            'E_ROM_MPa': round(E_rom, 2),
            'seed_2d_um': TRANSVERSE_ELEM_SIZE,
            'target_AR': TARGET_ASPECT_RATIO,
            'num_slices': num_slices,
            'nodes_2d': audit_2d['n_nodes_2d'],
            'quads_2d': audit_2d['n_quads_2d'],
            'min_scaled_jac_2d': round(audit_2d['min_scaled_jac'], 4),
            'min_angle_2d_deg': round(audit_2d['min_angle_deg'], 2),
            'max_angle_2d_deg': round(audit_2d['max_angle_deg'], 2),
            'nodes_3d': n_nodes_3d,
            'elems_3d_c3d8r': n_elems_3d,
            'pbc_pairs': match_count,
            'pbc_pct': round(pbc_pct, 2),
            'inp_size_mb': round(inp_size_mb, 2),
        })

    return records


# ==============================================================================
# 5. MAIN ENTRYPOINT
# ==============================================================================
def main():
    os.chdir(SCRIPT_DIR)
    if os.path.exists(LOG_FILE):
        try:
            os.remove(LOG_FILE)
        except Exception:
            pass
    mode = os.environ.get('STUDY4_MODE', 'BUILD_3D').upper()
    for arg in sys.argv[1:]:
        if arg.upper() in ('2D_VERIFY', 'BUILD_3D'):
            mode = arg.upper()

    t0 = time.time()
    log("========================================================================")
    log("STUDY 4: NON-CIRCULAR Vf-EQUIVALENCE PARAMETRIC SWEEP | MODE = {}".format(mode))
    log("Output directory: {}".format(SCRIPT_DIR))
    log("========================================================================")

    if mode == '2D_VERIFY':
        # Test all 4 new Vf levels + Vf=0.68 regression baseline across both shapes & packings
        test_vfs = VF_LEVELS + [0.68]
        diag_list = []
        meshes_dump = {}

        for shape in SHAPES:
            for packing in PACKINGS:
                for Vf in test_vfs:
                    sp = get_shape_parameters(shape)
                    W, H, _ = get_packing_layout(packing, shape, sp['area_t'], Vf)
                    elems_2d, coords_2d = generate_2d_base_mesh_parametric(
                        shape, packing, Vf, TRANSVERSE_ELEM_SIZE)
                    audit = audit_2d_mesh(elems_2d, coords_2d, W, H, Vf)
                    d_min = compute_min_interfiber_clearance(shape, packing, Vf)
                    audit['shape'] = shape
                    audit['packing'] = packing
                    audit['W'] = W
                    audit['H'] = H
                    audit['d_min_um'] = d_min
                    diag_list.append(audit)

                    status = 'PASS'
                    if (audit['n_non_quad'] > 0 or audit['n_neg_jac'] > 0 or
                            not audit['lr_match'] or not audit['bt_match'] or
                            audit['area_err_pct'] > 0.5 or abs(audit['Vf_err_pct']) > 0.5):
                        status = 'FAIL'

                    log("[{}] {:10s} {:10s} Vf={:.2f} | Q={:4d} | minSJ={:.3f} | ang=[{:4.1f},{:5.1f}] | "
                        "Vf_m={:.4f} ({:+.2f}%) | LR={}/{} BT={}/{} | d_min={:.3f} um".format(
                            status, shape, packing, Vf, audit['n_quads_2d'],
                            audit['min_scaled_jac'], audit['min_angle_deg'], audit['max_angle_deg'],
                            audit['achieved_Vf'], audit['Vf_err_pct'],
                            audit['n_left'], audit['n_right'], audit['n_bot'], audit['n_top'], d_min))

                    # Dump Triangular packing meshes (and Hex at 0.50 & 0.64) for visual plotting
                    if packing == 'Triangular' or Vf in (0.50, 0.64):
                        key = '{}_{}_Vf{:02d}'.format(shape, packing, int(round(Vf * 100)))
                        meshes_dump[key] = {
                            'W': W, 'H': H, 'Vf': Vf, 'd_min': d_min,
                            'coords': {str(k): [v[0], v[1]] for k, v in coords_2d.items()},
                            'elements': [[conn, 1 if is_fib else 0] for (_, conn, is_fib) in elems_2d],
                        }

        out_json = os.path.join(SCRIPT_DIR, 'study4_2d_mesh_diagnostics.json')
        with open(out_json, 'w') as fj:
            json.dump({'summary': diag_list, 'meshes': meshes_dump}, fj)
        log("\n2D verification complete in {:.1f} s -> {}".format(time.time() - t0, out_json))

    else:
        # BUILD_3D: Generate all 32 .inp models
        all_records = []
        idx_counter = 1

        # Cache Triangular 2D mesh per (shape, Vf) so Hexagonal mirrors it identically & saves time!
        base_tri_cache = {}

        for shape in SHAPES:
            for packing in PACKINGS:
                for Vf in VF_LEVELS:
                    cache_key = (shape, Vf)
                    if packing == 'Triangular':
                        elems_2d, coords_2d = generate_2d_base_mesh_parametric(
                            shape, 'Triangular', Vf, TRANSVERSE_ELEM_SIZE)
                        base_tri_cache[cache_key] = (elems_2d, coords_2d)
                    else:
                        if cache_key in base_tri_cache:
                            sp = get_shape_parameters(shape)
                            _, H_tri, _ = get_packing_layout('Triangular', shape, sp['area_t'], Vf)
                            base_elems, base_coords = base_tri_cache[cache_key]
                            elems_2d, coords_2d = mirror_2d_mesh_vertically(base_elems, base_coords, H_tri)
                        else:
                            elems_2d, coords_2d = generate_2d_base_mesh_parametric(
                                shape, 'Hexagonal', Vf, TRANSVERSE_ELEM_SIZE)

                    pair_records = build_study4_3d_pair(
                        idx_counter, shape, packing, Vf, elems_2d, coords_2d, SCRIPT_DIR)
                    all_records.extend(pair_records)
                    idx_counter += 2

        # Write study4_matrix.csv and study4_matrix.json
        csv_path = os.path.join(SCRIPT_DIR, 'study4_matrix.csv')
        json_path = os.path.join(SCRIPT_DIR, 'study4_matrix.json')
        fieldnames = list(all_records[0].keys())
        csv_kwargs = {'newline': ''} if sys.version_info[0] >= 3 else {}
        with open(csv_path, 'w', **csv_kwargs) as fc:
            writer = csv.DictWriter(fc, fieldnames=fieldnames)
            writer.writeheader()
            for r in all_records:
                writer.writerow(r)
        with open(json_path, 'w') as fj:
            json.dump(all_records, fj, indent=2)

        log("\n========================================================================")
        log("SUCCESS: Generated all {} Study 4 .inp models in {:.1f} s!".format(
            len(all_records), time.time() - t0))
        log("Manifest CSV : {}".format(csv_path))
        log("Manifest JSON: {}".format(json_path))
        log("========================================================================")


if __name__ == '__main__':
    main()
