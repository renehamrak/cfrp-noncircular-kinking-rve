import sys
import os
import math

try:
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
    if 'mdb' not in globals():
        mdb = Mdb()
except Exception:
    pass

# ==============================================================================
# 1. SHAPE PARAMETERS & GEOMETRICAL HELPER FUNCTIONS
# ==============================================================================
def get_shape_parameters(shape_name):
    if shape_name == 'Trilobal':
        return {
            'h': 1.348,
            'S': 3.0,
            'R': 1.0,
            'n': 5.0,
            'k': 3.0,
            'area_t': math.pi * (3.6)**2
        }
    elif shape_name == 'Triangular':
        return {
            'h': 1.348,
            'S': 3.0,
            'R': 1.0, 
            'n': 5.0, 
            'k': 3.0, 
            'area_t': math.pi * (3.6)**2
        }
    else:
        raise ValueError("Unknown shape: {}".format(shape_name))

def pt_to_seg_dist(px, py, x1, y1, x2, y2):
    l2 = (x2-x1)**2 + (y2-y1)**2
    if l2 == 0: return math.hypot(px-x1, py-y1)
    t = max(0, min(1, ((px-x1)*(x2-x1) + (py-y1)*(y2-y1)) / l2))
    return math.hypot(px - (x1 + t*(x2-x1)), py - (y1 + t*(y2-y1)))

def dist_to_poly(px, py, poly):
    min_d = float('inf')
    n = len(poly)
    for i in range(n):
        d = pt_to_seg_dist(px, py, poly[i][0], poly[i][1], poly[(i+1)%n][0], poly[(i+1)%n][1])
        if d < min_d: min_d = d
    return min_d

def point_in_polygon(x, y, polygon):
    n = len(polygon)
    inside = False
    p1x, p1y = polygon[0]
    for i in range(n + 1):
        p2x, p2y = polygon[i % n]
        if y > min(p1y, p2y):
            if y <= max(p1y, p2y):
                if x <= max(p1x, p2x):
                    if p1y != p2y:
                        xints = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                        if p1x == p2x or x <= xints:
                            inside = not inside
        p1x, p1y = p2x, p2y
    return inside

def get_fiber_polygon(shape_name, shape_params, cx, cy, rotation_deg, is_half=False):
    pts = []
    rot_rad = math.radians(rotation_deg)
    # 360 steps ensures landmark points snap exactly at multiples of 60 degrees (Rev4 standard)
    steps = 180 if is_half else 360
    
    if shape_name == 'Trilobal':
        h = shape_params['h']
        S = shape_params['S']
        R = shape_params['R']
        n_p = shape_params['n']
        k = shape_params['k']
        
        for i in range(steps):
            t = (2.0 * math.pi * i) / float(steps)
            cos_val = math.cos(k * t / 4.0)
            sin_val = math.sin(k * t / 4.0)
            term1 = math.pow(cos_val**2, n_p)
            term2 = R * math.pow(sin_val**2, n_p)
            r = h * (1.0 + S * (term1 + term2))
            
            x = cx + r * math.cos(t + rot_rad)
            y = cy + r * math.sin(t + rot_rad)
            pts.append((x, y))
            
    elif shape_name == 'Triangular':
        corner_r = 1.0 
        area_t = shape_params['area_t']
        
        c1 = math.sqrt(3.0) / 4.0
        c2 = 3.0 * corner_r
        c3 = math.pi * (corner_r**2) - area_t
        
        a_inner = (-c2 + math.sqrt(c2**2 - 4*c1*c3)) / (2*c1)
        R_i = a_inner / math.sqrt(3.0)
        
        points_x = []
        points_y = []
        corner_steps = steps // 3 if steps else 50
        for k_idx in range(3):
            phi_k = k_idx * 2.0 * math.pi / 3.0
            vk_x = R_i * math.cos(phi_k)
            vk_y = R_i * math.sin(phi_k)
            
            angle_start = phi_k - math.pi/3.0
            angle_end = phi_k + math.pi/3.0
            for i in range(corner_steps):
                alpha = angle_start + (angle_end - angle_start) * i / float(corner_steps - 1)
                points_x.append(vk_x + corner_r * math.cos(alpha))
                points_y.append(vk_y + corner_r * math.sin(alpha))
        
        for px, py in zip(points_x, points_y):
            xr = px * math.cos(rot_rad) - py * math.sin(rot_rad) + cx
            yr = px * math.sin(rot_rad) + py * math.cos(rot_rad) + cy
            pts.append((xr, yr))
            
    pts.append(pts[0])
    return pts

def get_packing_layout(packing_name, shape_name, area_t, Vf):
    if packing_name == 'Triangular':
        aspect_ratio = 2.0 / math.sqrt(3.0)
        rve_area = 2.0 * area_t / Vf
        
        H = math.sqrt(rve_area / aspect_ratio)
        W = aspect_ratio * H
        
        rot_up_deg = 150.0
        rot_down_deg = -150.0

        fibers = [
            (-W/2.0, -H/6.0, rot_down_deg),
            (W/2.0, -H/6.0, rot_down_deg),
            (0.0, H/6.0, rot_up_deg)
        ]
        return W, H, fibers
    elif packing_name == 'Hexagonal':
        equiv_fibers = 4.0
        rve_area = equiv_fibers * area_t / Vf
        aspect_ratio = 1.0 / math.sqrt(3.0)
        H = math.sqrt(rve_area / aspect_ratio)
        W = aspect_ratio * H
        if shape_name == 'Triangular':
            rot_up_deg = 90.0
            rot_down_deg = -90.0
            fibers = [
                (0.0, -H/6.0, rot_down_deg),
                (0.0, H/6.0, rot_up_deg),
                (-W/2.0, -H/3.0, rot_up_deg),
                (-W/2.0, H/3.0, rot_down_deg),
                (W/2.0, -H/3.0, rot_up_deg),
                (W/2.0, H/3.0, rot_down_deg)
            ]
        else:
            rot_up_deg = 150.0
            rot_down_deg = -150.0
            fibers = [
                (0.0, -H/6.0, rot_up_deg),
                (0.0, H/6.0, rot_down_deg),
                (-W/2.0, -H/3.0, rot_down_deg),
                (-W/2.0, H/3.0, rot_up_deg),
                (W/2.0, -H/3.0, rot_down_deg),
                (W/2.0, H/3.0, rot_up_deg)
            ]
        return W, H, fibers
    else:
        raise ValueError("Unknown packing: {}".format(packing_name))

def clean_inp_files(target_dir, max_per_config=1):
    if not os.path.exists(target_dir):
        return
    config_groups = {}
    for f in os.listdir(target_dir):
        if f.lower().endswith('.inp') and f.lower() != 'epoxymat.inp':
            full_path = os.path.join(target_dir, f)
            if os.path.isfile(full_path):
                mtime = os.path.getmtime(full_path)
                name_without_ext = os.path.splitext(f)[0].lower()
                cfg = name_without_ext
                if cfg not in config_groups:
                    config_groups[cfg] = []
                config_groups[cfg].append((full_path, mtime))
    
    for cfg, files in config_groups.items():
        files.sort(key=lambda x: x[1], reverse=True)
        to_delete = files[max_per_config:]
        for file_path, _ in to_delete:
            try:
                os.remove(file_path)
                print("Cleaned up old .inp file ({}) : {}".format(cfg, file_path))
            except Exception:
                pass

# ==============================================================================
# 2. MATERIALS & SECTIONS DEFINITIONS
# ==============================================================================
def create_materials_and_sections(model, output_dir=None, include_fiber_plasticity=False):
    base_dir = output_dir if output_dir else os.getcwd()
    epoxy_paths_to_try = [
        os.path.join(base_dir, 'EpoxyMat.inp'),
        os.path.join(base_dir, '..', 'EpoxyMat.inp'),
        os.path.join(base_dir, '..', '..', 'EpoxyMat.inp'),
        os.path.join(base_dir, '..', '..', '..', 'EpoxyMat.inp')
    ]
    epoxy_inp_path = None
    for p in epoxy_paths_to_try:
        if os.path.exists(p):
            epoxy_inp_path = p
            break

    plasticity_data = []
    if epoxy_inp_path and os.path.exists(epoxy_inp_path):
        import time
        for attempt in range(5):
            try:
                with open(epoxy_inp_path, 'r') as f:
                    for line in f:
                        line = line.strip()
                        if not line or line.startswith('*') or line.startswith('**'):
                            continue
                        parts = line.replace(',', ' ').split()
                        if len(parts) == 2:
                            try:
                                plasticity_data.append((float(parts[0]), float(parts[1])))
                            except ValueError:
                                continue
                break
            except Exception:
                if attempt < 4: time.sleep(1.0)
    
    Em = 3121.2541703
    nu_m = 0.347
    model.Material(name='Epoxy_Matrix')
    model.materials['Epoxy_Matrix'].Elastic(table=((Em, nu_m),))
    if plasticity_data:
        model.materials['Epoxy_Matrix'].Plastic(table=tuple(plasticity_data))
    else:
        model.materials['Epoxy_Matrix'].Plastic(table=((65.0, 0.0), (80.0, 0.1)))

    Ef1 = 35.0 * Em 
    nu_f = 0.263
    model.Material(name='Carbon_Fiber')
    model.materials['Carbon_Fiber'].Elastic(table=((Ef1, nu_f),))

    if include_fiber_plasticity:
        sy_f = 0.019 * Ef1
        n_f = 1.9
        fiber_plasticity = [(sy_f, 0.0)]
        for i in range(1, 21):
            sigma = sy_f * (1.0 + (i * 0.05))
            e_pl = (sy_f / Ef1) * math.pow((sigma / sy_f), n_f)
            fiber_plasticity.append((sigma, e_pl))
        model.materials['Carbon_Fiber'].Plastic(table=tuple(fiber_plasticity))

    model.HomogeneousSolidSection(name='Section-Matrix', material='Epoxy_Matrix', thickness=None)
    model.HomogeneousSolidSection(name='Section-Fiber', material='Carbon_Fiber', thickness=None)

def create_compression_step(model, step_name, previous_step):
    model.StaticRiksStep(name=step_name, previous=previous_step, 
                         nlgeom=ON, maxNumInc=10000, initialArcInc=0.01,       
                         minArcInc=1e-15, maxArcInc=0.05, maxLPF=1.0)

def get_local_beta(x_val, L, beta_rad_max):
    L1 = L / 3.0
    L2 = 2.0 * L / 3.0
    if x_val < L1:
        return beta_rad_max * (math.sin(math.pi / 2.0 * (x_val / L1)))**2
    elif x_val <= L2:
        return beta_rad_max
    else:
        return beta_rad_max * (math.cos(math.pi / 2.0 * ((x_val - L2) / (L - L2))))**2

def get_y_wavy(x_val, L, phi_rad):
    return L * (phi_rad / math.pi) * (1.0 - math.cos(math.pi * x_val / L))

def mirror_2d_mesh_vertically(base_elements_2d, base_node_coords_2d, H_tri):
    """
    Takes the 2D quad mesh of a Triangular unit cell (height H_tri, centered at y=0,
    so y in [-H_tri/2, +H_tri/2]), shifts it down to the lower half
    y in [-H_tri, 0] = [-H_hex/2, 0], and mirrors it across Y=0 to form
    the complete Hexagonal unit cell y in [-H_hex/2, +H_hex/2].
    Guarantees 100% pure quads, exact boundary node matching, and positive Jacobians.
    """
    shift_y = -H_tri / 2.0
    
    coord_to_nid = {}
    nid_counter = [1]
    hex_node_coords_2d = {}

    def register_node(x, y):
        k = (round(x, 6), round(y, 6))
        if k not in coord_to_nid:
            cur_id = nid_counter[0]
            nid_counter[0] += 1
            coord_to_nid[k] = cur_id
            hex_node_coords_2d[cur_id] = (k[0], k[1], 0.0)
        return coord_to_nid[k]

    lower_quads = []
    old_to_lower = {}
    for old_nid, (x, y, z) in base_node_coords_2d.items():
        new_y = y + shift_y
        old_to_lower[old_nid] = register_node(x, new_y)

    for el_id, conn, is_fib in base_elements_2d:
        qnids = [old_to_lower[n] for n in conn]
        lower_quads.append((qnids, is_fib))

    mirror_node_map = {}
    for lower_nid, (x, y, z) in list(hex_node_coords_2d.items()):
        if abs(y) < 1e-4:
            hex_node_coords_2d[lower_nid] = (x, 0.0, 0.0)
            mirror_node_map[lower_nid] = lower_nid
        else:
            mir_id = register_node(x, -y)
            mirror_node_map[lower_nid] = mir_id

    upper_quads = []
    for qnids, is_fib in lower_quads:
        # Invert quad connectivity winding order [0, 3, 2, 1] to preserve positive Jacobian
        mq = [mirror_node_map[qnids[0]], 
              mirror_node_map[qnids[3]], 
              mirror_node_map[qnids[2]], 
              mirror_node_map[qnids[1]]]
        upper_quads.append((mq, is_fib))

    hex_elements_2d = []
    el_counter = 1
    for qnids, is_fib in lower_quads + upper_quads:
        hex_elements_2d.append((el_counter, qnids, is_fib))
        el_counter += 1

    return hex_elements_2d, hex_node_coords_2d


def generate_2d_base_mesh(shape_name, packing_name, Vf=0.68, transverse_elem_size=0.32):
    """
    Generates the converged 2D transverse mesh (100% pure quads).
    For Hexagonal packing, generates the Triangular half-cell and mirrors it
    across the horizontal centerline Y = 0 to guarantee perfect symmetry,
    zero distortion, and exact periodic node matching.
    """
    if packing_name == 'Hexagonal':
        shape_params = get_shape_parameters(shape_name)
        area_t = shape_params['area_t']
        W_tri, H_tri, _ = get_packing_layout('Triangular', shape_name, area_t, Vf)
        
        base_elements_2d, base_node_coords_2d = generate_2d_base_mesh(shape_name, 'Triangular', Vf, transverse_elem_size)
        hex_elements_2d, hex_node_coords_2d = mirror_2d_mesh_vertically(base_elements_2d, base_node_coords_2d, H_tri)
        return hex_elements_2d, hex_node_coords_2d

    # Base Triangular Mesh Construction
    shape_params = get_shape_parameters(shape_name)
    area_t = shape_params['area_t']
    W, H, fibers = get_packing_layout('Triangular', shape_name, area_t, Vf)

    model_2d_name = '{}_{}_2D_Base'.format(shape_name[:4], packing_name[:4])
    if model_2d_name in mdb.models:
        del mdb.models[model_2d_name]
    model_2d = mdb.Model(name=model_2d_name)

    sketch_box = model_2d.ConstrainedSketch(name='UnitCell', sheetSize=100.0)
    sketch_box.rectangle(point1=(-W/2.0, -H/2.0), point2=(W/2.0, H/2.0))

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
            print("Notice: Fiber partition note: {}".format(e))

    symmetric_2d_elements = []
    node_coords_2d = {}

    if shape_name == 'Trilobal':
        # SPECIALIZED REV4 STRUCTURAL SKELETON PARTITION (TRILOBAL TRIANGULAR)
        pts_fl = fiber_polygons[0]
        pts_fr = fiber_polygons[1]
        pts_fc = fiber_polygons[2]

        fc_tip_tl = pts_fc[0]
        fc_val_l  = pts_fc[60]
        fc_tip_b  = pts_fc[120]
        fc_val_r  = pts_fc[180]
        fc_tip_tr = pts_fc[240]
        fc_val_t  = pts_fc[300]
        fc_center = (0.0, H/6.0)

        fl_tip_br = pts_fl[120]
        fl_val_r  = pts_fl[180]
        fl_tip_t  = pts_fl[240]
        fl_center = (-W/2.0, -H/6.0)

        fr_tip_bl = pts_fr[0]
        fr_tip_t  = pts_fr[240]
        fr_val_l  = pts_fr[300]
        fr_center = (W/2.0, -H/6.0)

        p_top_bridge_l = (0.5*(fc_tip_tl[0] + fl_tip_t[0]), 0.5*(fc_tip_tl[1] + fl_tip_t[1]))
        p_bot_bridge_l = (0.5*(fc_tip_b[0] + fl_tip_br[0]), 0.5*(fc_tip_b[1] + fl_tip_br[1]))
        p_top_bridge_r = (0.5*(fc_tip_tr[0] + fr_tip_t[0]), 0.5*(fc_tip_tr[1] + fr_tip_t[1]))
        p_bot_bridge_r = (0.5*(fc_tip_b[0] + fr_tip_bl[0]), 0.5*(fc_tip_b[1] + fr_tip_bl[1]))

        y_top_riser = 0.5 * (fc_tip_tl[1] + H/2.0)
        pt_riser_l = (fc_tip_tl[0], y_top_riser)
        pt_riser_r = (fc_tip_tr[0], y_top_riser)

        y_bot_drop = 0.5 * (fl_tip_br[1] - H/2.0)
        pt_drop_l = (fl_tip_br[0], y_bot_drop)
        pt_drop_r = (fr_tip_bl[0], y_bot_drop)

        y_top_bnd = 0.5 * (fl_tip_t[1] + H/2.0)
        y_top_cline = 0.5 * (fc_val_t[1] + H/2.0)
        y_bot_bnd = 0.5 * (-3.6948 - H/2.0)
        y_bot_cline = 0.5 * (fc_tip_b[1] - H/2.0)

        sketch_main = model_2d.ConstrainedSketch(name='Structural_Partition_Sketch', sheetSize=100.0)
        sketch_main.Line(point1=(0.0, -H/2.0), point2=(0.0, H/2.0))
        sketch_main.Line(point1=fl_center, point2=fl_val_r)
        sketch_main.Line(point1=fl_val_r, point2=fc_center)
        sketch_main.Line(point1=fc_center, point2=fc_tip_tr)

        sketch_main.Line(point1=fr_center, point2=fr_val_l)
        sketch_main.Line(point1=fr_val_l, point2=fc_center)
        sketch_main.Line(point1=fc_center, point2=fc_tip_tl)

        sketch_main.Line(point1=fc_tip_tl, point2=fl_tip_t)
        sketch_main.Line(point1=fc_tip_tr, point2=fr_tip_t)

        sketch_main.Line(point1=fc_tip_tl, point2=pt_riser_l)
        sketch_main.Line(point1=pt_riser_l, point2=(fc_tip_tl[0], H/2.0))
        sketch_main.Line(point1=fc_tip_tr, point2=pt_riser_r)
        sketch_main.Line(point1=pt_riser_r, point2=(fc_tip_tr[0], H/2.0))

        sketch_main.Line(point1=fc_tip_b, point2=fl_tip_br)
        sketch_main.Line(point1=fc_tip_b, point2=fr_tip_bl)

        sketch_main.Line(point1=fl_tip_br, point2=fl_center)
        sketch_main.Line(point1=fr_tip_bl, point2=fr_center)

        sketch_main.Line(point1=fl_tip_br, point2=pt_drop_l)
        sketch_main.Line(point1=pt_drop_l, point2=(fl_tip_br[0], -H/2.0))
        sketch_main.Line(point1=fr_tip_bl, point2=pt_drop_r)
        sketch_main.Line(point1=pt_drop_r, point2=(fr_tip_bl[0], -H/2.0))

        sketch_main.Line(point1=p_top_bridge_l, point2=p_bot_bridge_l)
        sketch_main.Line(point1=p_top_bridge_r, point2=p_bot_bridge_r)

        # Matching boundary partitions to guarantee exact top-to-bottom edge symmetry
        sketch_main.Line(point1=(fl_tip_br[0], y_top_cline), point2=(fl_tip_br[0], H/2.0))
        sketch_main.Line(point1=(fr_tip_bl[0], y_top_cline), point2=(fr_tip_bl[0], H/2.0))
        sketch_main.Line(point1=(fc_tip_tl[0], y_bot_bnd), point2=(fc_tip_tl[0], -H/2.0))
        sketch_main.Line(point1=(fc_tip_tr[0], y_bot_bnd), point2=(fc_tip_tr[0], -H/2.0))

        try:
            part_2d.PartitionFaceBySketch(faces=part_2d.faces, sketch=sketch_main)
            print("Structural Multi-Block Partitioning Succeeded!")
        except Exception as e:
            print("Notice: Structural partition note: {}".format(e))

        def get_current_matrix_faces():
            mfs = []
            for f in part_2d.faces:
                x_c, y_c, _ = f.pointOn[0]
                if not any([point_in_polygon(x_c, y_c, pts) for pts in fiber_polygons]):
                    mfs.append(f)
            return mfs

        # 1. Top Bay Matrix Ribbon
        top_bay_faces = [f for f in get_current_matrix_faces() if f.pointOn[0][1] > 3.4 and abs(f.pointOn[0][0]) < 4.6]
        if top_bay_faces:
            s_top = model_2d.ConstrainedSketch(name='S_Top_Ribbon', sheetSize=100.0)
            s_top.Line(point1=pt_riser_l, point2=(0.0, y_top_cline))
            s_top.Line(point1=(0.0, y_top_cline), point2=pt_riser_r)
            try: part_2d.PartitionFaceBySketch(faces=top_bay_faces, sketch=s_top)
            except Exception as e: print("Top bay note: %s" % e)

        # 2. Bottom Bay Matrix Ribbon
        bot_bay_faces = [f for f in get_current_matrix_faces() if f.pointOn[0][1] < -3.6 and abs(f.pointOn[0][0]) < 1.3]
        if bot_bay_faces:
            s_bot = model_2d.ConstrainedSketch(name='S_Bot_Ribbon', sheetSize=100.0)
            s_bot.Line(point1=pt_drop_l, point2=(0.0, y_bot_cline))
            s_bot.Line(point1=(0.0, y_bot_cline), point2=pt_drop_r)
            try: part_2d.PartitionFaceBySketch(faces=bot_bay_faces, sketch=s_bot)
            except Exception as e: print("Bot bay note: %s" % e)

        # 3. Top Corners Matrix Ribbon
        top_corner_faces = [f for f in get_current_matrix_faces() if f.pointOn[0][1] > 3.6 and abs(f.pointOn[0][0]) > 4.6]
        if top_corner_faces:
            s_top_c = model_2d.ConstrainedSketch(name='S_Top_Corner', sheetSize=100.0)
            s_top_c.Line(point1=(-W/2.0, y_top_bnd), point2=pt_riser_l)
            s_top_c.Line(point1=(W/2.0, y_top_bnd), point2=pt_riser_r)
            try: part_2d.PartitionFaceBySketch(faces=top_corner_faces, sketch=s_top_c)
            except Exception as e: print("Top corner note: %s" % e)

        # 4. Bottom Corners Matrix Ribbon
        bot_corner_faces = [f for f in get_current_matrix_faces() if f.pointOn[0][1] < -3.6 and abs(f.pointOn[0][0]) > 1.0]
        if bot_corner_faces:
            s_bot_c = model_2d.ConstrainedSketch(name='S_Bot_Corner', sheetSize=100.0)
            s_bot_c.Line(point1=(-W/2.0, y_bot_bnd), point2=(-3.5, y_bot_bnd))
            s_bot_c.Line(point1=(W/2.0, y_bot_bnd), point2=(3.5, y_bot_bnd))
            try: part_2d.PartitionFaceBySketch(faces=bot_corner_faces, sketch=s_bot_c)
            except Exception as e: print("Bot corner note: %s" % e)

        fiber_faces, matrix_faces = [], []
        for f in part_2d.faces:
            x_c, y_c, _ = f.pointOn[0]
            if any(point_in_polygon(x_c, y_c, pts) for pts in fiber_polygons):
                fiber_faces.append(f)
            else:
                matrix_faces.append(f)

        part_2d.Set(faces=part.FaceArray(faces=fiber_faces), name='Set_Fiber')
        part_2d.Set(faces=part.FaceArray(faces=matrix_faces), name='Set_Matrix')

        # Classify edges for coarsened fiber core (relaxed interior)
        fiber_interior_edges = []
        for e in part_2d.edges:
            pm = e.pointOn[0]
            on_bnd = (abs(pm[0] - (-W/2.0)) < 1e-3 or abs(pm[0] - (W/2.0)) < 1e-3 or
                      abs(pm[1] - (-H/2.0)) < 1e-3 or abs(pm[1] - (H/2.0)) < 1e-3)
            if on_bnd: continue
            
            adj_f = e.getFaces()
            fib_f = [any([point_in_polygon(part_2d.faces[f_i].pointOn[0][0], part_2d.faces[f_i].pointOn[0][1], poly) for poly in fiber_polygons]) for f_i in adj_f]
            if all(fib_f):
                fiber_interior_edges.append(e)

        fiber_ratio = 2.8 # Coarsen fiber core
        fib_interior_seed = min(fiber_ratio * transverse_elem_size, 1.35)

        # Identify all line segments in the matrix throat bays (diagonal and bridge cuts)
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
            on_bnd = (abs(pm[0] - (-W/2.0)) < 1e-3 or abs(pm[0] - (W/2.0)) < 1e-3 or
                      abs(pm[1] - (-H/2.0)) < 1e-3 or abs(pm[1] - (H/2.0)) < 1e-3)
            if on_bnd: continue

            adj_f = e.getFaces()
            fib_f = [any([point_in_polygon(part_2d.faces[f_i].pointOn[0][0], part_2d.faces[f_i].pointOn[0][1], poly) for poly in fiber_polygons]) for f_i in adj_f]
            if not any(fib_f):
                d_diag_l = abs(dy_diag_l*pm[0] - dx_diag_l*pm[1] + fc_center[0]*fl_val_r[1] - fc_center[1]*fl_val_r[0]) / math.hypot(dx_diag_l, dy_diag_l)
                d_diag_r = abs(dy_diag_r*pm[0] - dx_diag_r*pm[1] + fc_center[0]*fr_val_l[1] - fc_center[1]*fr_val_l[0]) / math.hypot(dx_diag_r, dy_diag_r)
                d_brg_l = abs(dy_brg_l*pm[0] - dx_brg_l*pm[1] + p_bot_bridge_l[0]*p_top_bridge_l[1] - p_bot_bridge_l[1]*p_top_bridge_l[0]) / math.hypot(dx_brg_l, dy_brg_l)
                d_brg_r = abs(dy_brg_r*pm[0] - dx_brg_r*pm[1] + p_bot_bridge_r[0]*p_top_bridge_r[1] - p_bot_bridge_r[1]*p_top_bridge_r[0]) / math.hypot(dx_brg_r, dy_brg_r)

                if (d_diag_l < 1e-3 and pm[0] < -0.5) or (d_diag_r < 1e-3 and pm[0] > 0.5):
                    diag_matrix_edges.append(e)
                elif (d_brg_l < 1e-3 and pm[0] < -0.5) or (d_brg_r < 1e-3 and pm[0] > 0.5):
                    bridge_matrix_edges.append(e)
                elif abs(pm[0]) < 1e-3:
                    cline_matrix_edges.append(e)

        part_2d.seedPart(size=transverse_elem_size, deviationFactor=0.15, minSizeFactor=0.5)

        tol_bnd_edges = 1e-3
        bot_edges_tri = [e for e in part_2d.edges if abs(e.pointOn[0][1] - (-H/2.0)) < tol_bnd_edges]
        top_edges_tri = [e for e in part_2d.edges if abs(e.pointOn[0][1] - (H/2.0)) < tol_bnd_edges]
        if bot_edges_tri: part_2d.seedEdgeBySize(edges=part.EdgeArray(edges=bot_edges_tri), size=transverse_elem_size, constraint=FIXED)
        if top_edges_tri: part_2d.seedEdgeBySize(edges=part.EdgeArray(edges=top_edges_tri), size=transverse_elem_size, constraint=FIXED)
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
            mq = [mirror_node_map[qnids[0]], mirror_node_map[qnids[3]], mirror_node_map[qnids[2]], mirror_node_map[qnids[1]]]
            right_2d_quads.append((mq, is_fib))

        el_counter = 1
        for qnids, is_fib in left_2d_quads + right_2d_quads:
            symmetric_2d_elements.append((el_counter, qnids, is_fib))
            el_counter += 1

    else:
        # TRIANGULAR FIBER SHAPE (TRIANGULAR PACKING)
        def get_triangular_tips(cx, cy, rot_deg):
            corner_r = 1.0 
            area_t = math.pi * (3.6)**2
            c1 = math.sqrt(3.0) / 4.0
            c2 = 3.0 * corner_r
            c3 = math.pi * (corner_r**2) - area_t
            a_inner = (-c2 + math.sqrt(c2**2 - 4*c1*c3)) / (2*c1)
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
        # Center fiber (idx 2)
        c_cx, c_cy, c_rot = fibers[2]
        for tx, ty in get_triangular_tips(c_cx, c_cy, c_rot):
            sketch_fib_parts.Line(point1=(c_cx, c_cy), point2=(tx, ty))

        # Left fiber (idx 0)
        l_cx, l_cy, l_rot = fibers[0]
        for tx, ty in get_triangular_tips(l_cx, l_cy, l_rot):
            if tx >= -W/2.0 - 1e-4:
                sketch_fib_parts.Line(point1=(l_cx, l_cy), point2=(tx, ty))

        # Right fiber (idx 1)
        r_cx, r_cy, r_rot = fibers[1]
        for tx, ty in get_triangular_tips(r_cx, r_cy, r_rot):
            if tx <= W/2.0 + 1e-4:
                sketch_fib_parts.Line(point1=(r_cx, r_cy), point2=(tx, ty))

        fib_faces = [f for f in part_2d.faces if any(point_in_polygon(f.pointOn[0][0], f.pointOn[0][1], p) for p in fiber_polygons)]
        try:
            part_2d.PartitionFaceBySketch(faces=fib_faces, sketch=sketch_fib_parts)
        except Exception as e:
            print("Notice: Triangular fiber partition note: {}".format(e))

        # Partition along centerline x = 0 to enable exact left-to-right mirroring
        s_cline = model_2d.ConstrainedSketch(name='CenterLine', sheetSize=100.0)
        s_cline.Line(point1=(0.0, -H/2.0), point2=(0.0, H/2.0))
        try:
            part_2d.PartitionFaceBySketch(faces=part_2d.faces, sketch=s_cline)
        except Exception as e:
            print("Notice: Centerline partition note: {}".format(e))

        fiber_faces, matrix_faces = [], []
        for f in part_2d.faces:
            x_c, y_c, _ = f.pointOn[0]
            if any(point_in_polygon(x_c, y_c, pts) for pts in fiber_polygons):
                fiber_faces.append(f)
            else:
                matrix_faces.append(f)

        part_2d.Set(faces=part.FaceArray(faces=fiber_faces), name='Set_Fiber')
        part_2d.Set(faces=part.FaceArray(faces=matrix_faces), name='Set_Matrix')

        # Identify fiber interior edges
        fiber_interior_edges = []
        cline_edges = []
        for e in part_2d.edges:
            pm = e.pointOn[0]
            on_bnd = (abs(pm[0] - (-W/2.0)) < 1e-3 or abs(pm[0] - (W/2.0)) < 1e-3 or
                      abs(pm[1] - (-H/2.0)) < 1e-3 or abs(pm[1] - (H/2.0)) < 1e-3)
            if on_bnd: continue
            if abs(pm[0]) < 1e-4:
                cline_edges.append(e)
            adj_f = e.getFaces()
            fib_f = [any([point_in_polygon(part_2d.faces[f_i].pointOn[0][0], part_2d.faces[f_i].pointOn[0][1], poly) for poly in fiber_polygons]) for f_i in adj_f]
            if all(fib_f):
                fiber_interior_edges.append(e)

        fiber_ratio = 2.8
        fib_interior_seed = min(fiber_ratio * transverse_elem_size, 1.35)

        tol = 1e-3
        left_edges, right_edges, bot_edges, top_edges = [], [], [], []
        for e in part_2d.edges:
            x, y, _ = e.pointOn[0]
            if abs(x - (-W/2.0)) < tol: left_edges.append(e)
            elif abs(x - (W/2.0)) < tol: right_edges.append(e)
            elif abs(y - (-H/2.0)) < tol: bot_edges.append(e)
            elif abs(y - (H/2.0)) < tol: top_edges.append(e)

        part_2d.seedPart(size=transverse_elem_size, deviationFactor=0.15, minSizeFactor=0.5)
        if left_edges: part_2d.seedEdgeBySize(edges=part.EdgeArray(edges=left_edges), size=transverse_elem_size, constraint=FIXED)
        if right_edges: part_2d.seedEdgeBySize(edges=part.EdgeArray(edges=right_edges), size=transverse_elem_size, constraint=FIXED)
        if bot_edges: part_2d.seedEdgeBySize(edges=part.EdgeArray(edges=bot_edges), size=transverse_elem_size, constraint=FIXED)
        if top_edges: part_2d.seedEdgeBySize(edges=part.EdgeArray(edges=top_edges), size=transverse_elem_size, constraint=FIXED)
        if cline_edges: part_2d.seedEdgeBySize(edges=part.EdgeArray(edges=cline_edges), size=transverse_elem_size, constraint=FIXED)

        if fiber_interior_edges:
            part_2d.seedEdgeBySize(edges=part.EdgeArray(edges=fiber_interior_edges), 
                                   size=fib_interior_seed, constraint=FREE)

        part_2d.setMeshControls(regions=part_2d.faces, elemShape=QUAD, algorithm=MEDIAL_AXIS)
        elemType = mesh.ElemType(elemCode=CPE4R, elemLibrary=STANDARD)
        part_2d.setElementType(regions=(part_2d.faces,), elemTypes=(elemType,))
        part_2d.generateMesh()

        # Mirror left half (x <= 0) to right half (x >= 0) to guarantee
        # 100% exact left-right symmetry and perfect 1:1 periodic matching.
        nodes_array = part_2d.nodes
        fiber_2d_labels = set([e.label for e in part_2d.sets['Set_Fiber'].elements])

        node_coords_2d = {}
        coord_to_nid = {}
        nid_counter = [1]

        def register_node_tri(x, y):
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
                qnids = [register_node_tri(p[0], p[1]) for p in conn]
                left_2d_quads.append((qnids, is_fib))

        mirror_node_map = {}
        for nid, (x, y, z) in list(node_coords_2d.items()):
            if abs(x) < 1e-4:
                node_coords_2d[nid] = (0.0, y, 0.0)
                mirror_node_map[nid] = nid
            else:
                mir_id = register_node_tri(-x, y)
                mirror_node_map[nid] = mir_id

        right_2d_quads = []
        for qnids, is_fib in left_2d_quads:
            mq = [mirror_node_map[qnids[0]], mirror_node_map[qnids[3]], mirror_node_map[qnids[2]], mirror_node_map[qnids[1]]]
            right_2d_quads.append((mq, is_fib))

        el_counter = 1
        for qnids, is_fib in left_2d_quads + right_2d_quads:
            symmetric_2d_elements.append((el_counter, qnids, is_fib))
            el_counter += 1

    # Match top and bottom boundary nodes for 100% exact PBC across all shapes
    bot_nodes = sorted([n for n, (x, y, z) in node_coords_2d.items() if abs(y - (-H/2.0)) < 1e-4], key=lambda n: node_coords_2d[n][0])
    top_nodes = sorted([n for n, (x, y, z) in node_coords_2d.items() if abs(y - (H/2.0)) < 1e-4], key=lambda n: node_coords_2d[n][0])
    if len(bot_nodes) == len(top_nodes):
        for bn, tn in zip(bot_nodes, top_nodes):
            node_coords_2d[bn] = (node_coords_2d[tn][0], -H/2.0, 0.0)

    return symmetric_2d_elements, node_coords_2d


# ==============================================================================
# 3. NON-CIRCULAR 3D MISALIGNED MODEL BUILDER (REV4 CONVERGED STANDARDS)
# ==============================================================================
def build_3d_misaligned_model(shape_name, packing_name, Vf=0.68, L_z=500.0, 
                              phi_deg=3.0, beta_deg=6.0, target_aspect_ratio=5.0, 
                              transverse_elem_size=0.32, directions=None, 
                              num_cpus=4, submit_jobs=False, output_dir=None):
    """
    Builds non-circular RVE with 1D fiber misalignment using the verified
    Revision 4 (Rev4) converged mesh settings:
      - Transverse seed: 0.32 um (optimal Pareto efficiency frontier)
      - Longitudinal AR: 5.0 (calibrated dz_min=5.0 um, dz_max=10.0 um, 112 slices)
      - 100% symmetric medial-axis quad meshing for Trilobal Triangular
      - Calibrated concentric matrix grid for other configurations
      - Generates both Y and Z misalignment directions by default (or user specified)
    """
    if directions is None:
        directions = ['Y', 'Z']
    elif isinstance(directions, str):
        directions = [directions]

    if output_dir is None:
        output_dir = os.getcwd()

    phi_str = str(phi_deg).replace('.', '_')
    beta_str = str(beta_deg).replace('.', '_')
    phi_rad = math.radians(phi_deg)
    beta_rad_max = math.radians(beta_deg)

    shape_params = get_shape_parameters(shape_name)
    area_t = shape_params['area_t']
    W, H, fibers = get_packing_layout(packing_name, shape_name, area_t, Vf)

    # -------------------------------------------------------------------------
    # 1. LONGITUDINAL ASPECT RATIO & SLICE DISTRIBUTION (CALIBRATED REV4)
    # -------------------------------------------------------------------------
    ref_longitudinal_unit = 1.0
    dz_min = target_aspect_ratio * ref_longitudinal_unit
    dz_max = max(10.0 * ref_longitudinal_unit, dz_min)
    
    L1 = L_z / 3.0
    N1 = max(1, int(round(2.0 * L1 / (dz_max + dz_min))))
    l_N1 = dz_min
    l_1 = (2.0 * L1 / N1) - dz_min
    d1 = (l_N1 - l_1) / (N1 - 1) if N1 > 1 else 0.0
    
    L_mid = L_z / 3.0
    N_mid = max(1, int(round(L_mid / dz_min)))
    l_mid = L_mid / float(N_mid)
    
    L3 = L_z - L1 - L_mid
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
        
    z_coordinates[-1] = L_z # Eliminate floating point drift
    num_slices = N1 + N_mid + N3
    
    print("\n--- Building Model: {} {} (Vf={:.1f}%) ---".format(shape_name, packing_name, Vf*100.0))
    print("Geometry: Cell W = {:.2f} um | H = {:.2f} um | L_z = {:.1f} um".format(W, H, L_z))
    print("Discretization: Transverse Size = {:.2f} um | AR = {:.1f} | Slices = {}".format(
          transverse_elem_size, target_aspect_ratio, num_slices))

    # -------------------------------------------------------------------------
    # 2. 2D BASE MESH GENERATION (WITH REVERSIBLE VERTICAL MIRRORING FOR HEXAGONAL)
    # -------------------------------------------------------------------------
    symmetric_2d_elements, node_coords_2d = generate_2d_base_mesh(
        shape_name, packing_name, Vf, transverse_elem_size)

    # -------------------------------------------------------------------------
    # 3. EXTRUSION TO 3D INP (SLANTED KINK BAND & WAVY SHIFT - 100% PURE QUADS)
    # -------------------------------------------------------------------------
    active_nodes = {}
    elements_3d_c3d8r = []
    elements_3d_c3d6 = []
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
            b1 = get_or_create_node(l1, 2*s)
            b2 = get_or_create_node(l2, 2*s)
            b3 = get_or_create_node(l3, 2*s)
            b4 = get_or_create_node(l4, 2*s)
            t5 = get_or_create_node(l1, 2*s+2)
            t6 = get_or_create_node(l2, 2*s+2)
            t7 = get_or_create_node(l3, 2*s+2)
            t8 = get_or_create_node(l4, 2*s+2)
            conn_3d = [b1, b2, b3, b4, t5, t6, t7, t8]
            elements_3d_c3d8r.append((el_id_3d, conn_3d))
            
            if is_fib:
                fiber_el_ids.append(el_id_3d)
                slice_fiber_el_ids[s].append(el_id_3d)
            else:
                matrix_el_ids.append(el_id_3d)
            counters[1] += 1

    # Helpers for INP sets
    def write_elset(f, set_name, id_list):
        if not id_list: return
        f.write("*Elset, elset={}\n".format(set_name))
        for i in range(0, len(id_list), 16):
            f.write(", ".join(map(str, id_list[i:i+16])) + "\n")

    def write_nset(f, set_name, id_list):
        if not id_list: return
        f.write("*Nset, nset={}\n".format(set_name))
        for i in range(0, len(id_list), 16):
            f.write(", ".join(map(str, id_list[i:i+16])) + "\n")

    generated_jobs = []
    tol_bnd = 0.05

    # -------------------------------------------------------------------------
    # 5. DIRECTIONAL SWEEP (Y AND/OR Z DIRECTIONS)
    # -------------------------------------------------------------------------
    for direction in directions:
        # Standard clean naming convention (e.g. Tria_Hexa_Y_P10_0_B12_0)
        model_3d_name = '{}_{}_{}_P{}_B{}'.format(
            shape_name[:4], packing_name[:4], direction, phi_str, beta_str)
        inp_filename = os.path.join(output_dir, '{}_temp.inp'.format(model_3d_name))
        
        with open(inp_filename, 'w') as f:
            f.write("*Heading\n")
            f.write("** Converged 3D Misaligned {} {} Mesh ({}-direction)\n".format(shape_name, packing_name, direction))
            f.write("*Part, name={}_{}_3D_Part\n".format(shape_name, packing_name))
            f.write("*Node\n")
            
            left_nodes_dict, right_nodes_dict, bottom_nodes_dict, top_nodes_dict = {}, {}, {}, {}
            front_nodes, back_nodes = [], []
            pinned_node = None
            
            for (n2d_id, layer_idx), nid in sorted(active_nodes.items(), key=lambda x: x[1]):
                s_idx = layer_idx // 2
                z_curr = z_coordinates[s_idx]
                
                shift_mag_primary = L_z * (phi_rad / math.pi) * (1.0 - math.cos(math.pi * z_curr / L_z))
                shift_mag_secondary = 0.0
                kink_theta = get_local_beta(z_curr, L_z, beta_rad_max)
                    
                x_orig, y_orig, _ = node_coords_2d[n2d_id]
                
                if direction == 'Y':
                    x_val = x_orig + shift_mag_primary
                    y_val = y_orig + shift_mag_secondary
                    z_slanted = z_curr - (x_orig - (-W/2.0)) * math.tan(kink_theta)
                elif direction == 'Z':
                    x_val = x_orig + shift_mag_secondary
                    y_val = y_orig + shift_mag_primary
                    z_slanted = z_curr - (y_orig - (-H/2.0)) * math.tan(kink_theta)
                    
                x_final = z_slanted
                y_final = x_val
                z_final = y_val
                f.write(" {}, {}, {}, {}\n".format(nid, x_final, y_final, z_final))
                
                if 0 < layer_idx < 2 * num_slices:
                    if abs(x_orig - (-W/2.0)) < tol_bnd: left_nodes_dict[(round(y_orig, 5), round(z_curr, 5))] = nid
                    elif abs(x_orig - (W/2.0)) < tol_bnd: right_nodes_dict[(round(y_orig, 5), round(z_curr, 5))] = nid
                    if abs(y_orig - (-H/2.0)) < tol_bnd: bottom_nodes_dict[(round(x_orig, 5), round(z_curr, 5))] = nid
                    elif abs(y_orig - (H/2.0)) < tol_bnd: top_nodes_dict[(round(x_orig, 5), round(z_curr, 5))] = nid
                    
                if layer_idx == 0:
                    back_nodes.append(nid)
                    if abs(x_orig - (-W/2.0)) < tol_bnd and abs(y_orig - (-H/2.0)) < tol_bnd:
                        pinned_node = nid
                elif layer_idx == 2 * num_slices:
                    front_nodes.append(nid)
                
            f.write("*Element, type=C3D8R\n")
            for el_id, c in elements_3d_c3d8r:
                f.write(" {}, {}, {}, {}, {}, {}, {}, {}, {}\n".format(
                        el_id, c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]))
            
            if elements_3d_c3d6:
                f.write("*Element, type=C3D6\n")
                for el_id, c in elements_3d_c3d6:
                    f.write(" {}, {}, {}, {}, {}, {}, {}\n".format(
                            el_id, c[0], c[1], c[2], c[3], c[4], c[5]))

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
            if pinned_node is not None:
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
            elif direction == 'Z':
                f.write(" {}.Set_Left, 2, 2, 0.0\n".format(inst_name))
                f.write(" {}.Set_Right, 2, 2, 0.0\n".format(inst_name))
            f.write(" {}.Set_Back, 1, 1, 0.0\n".format(inst_name))
            if pinned_node is not None:
                f.write(" {}.Set_Pinned_Node, 2, 3, 0.0\n".format(inst_name))

        # IMPORT TO ABAQUS MDB
        if model_3d_name in mdb.models:
            del mdb.models[model_3d_name]
        model_3d = mdb.ModelFromInputFile(name=model_3d_name, inputFileName=inp_filename)

        create_materials_and_sections(model_3d, output_dir, include_fiber_plasticity=False)

        def get_set_ci(container, name):
            for k in container.keys():
                if k.upper() == name.upper(): return container[k]
            return container[name]

        part_3d_name = '{}_{}_3D_PART'.format(shape_name, packing_name).upper()
        part_3d = get_set_ci(model_3d.parts, part_3d_name)
        part_3d.SectionAssignment(region=get_set_ci(part_3d.sets, 'Fiber_Elements'), sectionName='Section-Fiber')
        part_3d.SectionAssignment(region=get_set_ci(part_3d.sets, 'Matrix_Elements'), sectionName='Section-Matrix')
        
        # ---------------------------------------------------------------------
        # 6. LOCAL MATERIAL ORIENTATIONS
        # ---------------------------------------------------------------------
        for s in range(num_slices):
            z_mid = (z_coordinates[s] + z_coordinates[s+1]) / 2.0
            if direction == 'Y':
                shift_X_old = get_y_wavy(z_mid, L_z, phi_rad)
                shift_Y_old = 0.0
                A = phi_rad * math.sin(math.pi * z_mid / L_z)
                B = 0.0
            else:
                shift_X_old = 0.0
                shift_Y_old = get_y_wavy(z_mid, L_z, phi_rad)
                A = 0.0
                B = phi_rad * math.sin(math.pi * z_mid / L_z)
                
            origin = (z_mid, shift_X_old, shift_Y_old)
            pt_x = (origin[0] - A, origin[1] + 1.0, origin[2] + 0.0)
            pt_y = (origin[0] - B, origin[1] - A*B, origin[2] + 1.0 + A**2)
                
            csys = part_3d.DatumCsysByThreePoints(name='Csys_Slice_{}'.format(s), 
                                                  coordSysType=CARTESIAN, 
                                                  origin=origin, point1=pt_x, point2=pt_y)
            slice_set_name = 'Fiber_Slice_{}'.format(s)
            try:
                slice_set = get_set_ci(part_3d.sets, slice_set_name)
                part_3d.MaterialOrientation(region=slice_set, orientationType=SYSTEM, 
                                            axis=AXIS_3, localCsys=part_3d.datums[csys.id])
            except KeyError:
                pass
        
        # ---------------------------------------------------------------------
        # 7. STEP DEFINITION (RIKS) & OUTPUT REQUESTS
        # ---------------------------------------------------------------------
        model_3d.StaticRiksStep(name='Compression', previous='Initial', 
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

        # ---------------------------------------------------------------------
        # 8. SHIFTED PERIODIC BOUNDARY CONDITIONS
        # ---------------------------------------------------------------------
        a = model_3d.rootAssembly
        inst_name_cae = a.instances.keys()[0]
        inst = a.instances[inst_name_cae]

        rp_periodic = a.ReferencePoint(point=(L_z/2.0, H*1.5, 0.0))
        rp_periodic_reg = a.Set(referencePoints=(a.referencePoints[rp_periodic.id],), name='RP_Periodic')

        match_count = 0
        if direction == 'Y':
            y_bottom_rnd = round(-H/2.0, 5)
            y_top_rnd = round(H/2.0, 5)
            for (y_val, z_val), left_nid in left_nodes_dict.items():
                right_nid = right_nodes_dict.get((y_val, z_val))
                if right_nid is not None:
                    match_count += 1
                    y_val_rnd = round(y_val, 5)
                    sp, sn = 'Y_P_%d' % match_count, 'Y_N_%d' % match_count
                    a.Set(nodes=inst.nodes.sequenceFromLabels((right_nid,)), name=sp)
                    a.Set(nodes=inst.nodes.sequenceFromLabels((left_nid,)), name=sn)
                    for dof in [1, 2, 3]:
                        if dof == 3 and (y_val_rnd == y_bottom_rnd or y_val_rnd == y_top_rnd): continue
                        model_3d.Equation(name='EqY_%d_D%d' % (match_count, dof), 
                                          terms=((1.0, sp, dof), (-1.0, sn, dof), (-1.0, 'RP_Periodic', dof)))
        elif direction == 'Z':
            x_left_rnd = round(-W/2.0, 5)
            x_right_rnd = round(W/2.0, 5)
            for (x_val, z_val), bottom_nid in bottom_nodes_dict.items():
                top_nid = top_nodes_dict.get((x_val, z_val))
                if top_nid is not None:
                    match_count += 1
                    x_val_rnd = round(x_val, 5)
                    sp, sn = 'Z_P_%d' % match_count, 'Z_N_%d' % match_count
                    a.Set(nodes=inst.nodes.sequenceFromLabels((top_nid,)), name=sp)
                    a.Set(nodes=inst.nodes.sequenceFromLabels((bottom_nid,)), name=sn)
                    for dof in [1, 2, 3]:
                        if dof == 2 and (x_val_rnd == x_left_rnd or x_val_rnd == x_right_rnd): continue
                        model_3d.Equation(name='EqZ_%d_D%d' % (match_count, dof), 
                                          terms=((1.0, sp, dof), (-1.0, sn, dof), (-1.0, 'RP_Periodic', dof)))

        print("Periodic BCs: Coupled {} exact node pairs (direction={}).".format(match_count, direction))

        # ---------------------------------------------------------------------
        # 9. REFERENCE POINT & KINEMATIC COUPLING
        # ---------------------------------------------------------------------
        end_shift_mag = get_y_wavy(L_z, L_z, phi_rad)
        rp_coord = (L_z + 10.0, end_shift_mag, 0.0) if direction == 'Y' else (L_z + 10.0, 0.0, end_shift_mag)

        rp = a.ReferencePoint(point=rp_coord)
        rp_region = a.Set(referencePoints=(a.referencePoints[rp.id],), name='RP_Load')

        front_nodes_cae = inst.sets['SET_FRONT'].nodes
        surface_region = a.Set(nodes=front_nodes_cae, name='Coupling_Surface_Front')

        model_3d.Coupling(name='Compression_Coupling', controlPoint=rp_region, 
                          surface=surface_region, influenceRadius=WHOLE_SURFACE, couplingType=KINEMATIC, 
                          localCsys=None, u1=ON, u2=OFF, u3=OFF, ur1=OFF, ur2=OFF, ur3=OFF)

        model_3d.HistoryOutputRequest(name='RF_Output', createStepName='Compression', 
                                      variables=('RF1', ), region=rp_region)

        # ---------------------------------------------------------------------
        # 10. BOUNDARY CONDITIONS
        # ---------------------------------------------------------------------
        model_3d.DisplacementBC(name='Lock_RP_Unused_DOFs', createStepName='Initial', 
                                region=rp_region, u2=0.0, u3=0.0, ur1=0.0, ur2=0.0, ur3=0.0)
        if direction == 'Y':
            model_3d.DisplacementBC(name='Lock_Periodic_RP', createStepName='Initial', 
                                    region=rp_periodic_reg, u1=0.0, u3=0.0, ur1=0.0, ur2=0.0, ur3=0.0)
        elif direction == 'Z':
            model_3d.DisplacementBC(name='Lock_Periodic_RP', createStepName='Initial', 
                                    region=rp_periodic_reg, u1=0.0, u2=0.0, ur1=0.0, ur2=0.0, ur3=0.0)

        disp_x = -0.03 * L_z
        model_3d.DisplacementBC(name='Comp_Disp', createStepName='Compression', region=rp_region, u1=disp_x)

        # ---------------------------------------------------------------------
        # 11. JOB CREATION & INPUT FILE GENERATION
        # ---------------------------------------------------------------------
        job_name = model_3d_name
        if job_name in mdb.jobs:
            del mdb.jobs[job_name]
        mdb.Job(name=job_name, model=model_3d_name, 
                description='Converged run for phi={} beta={} H={} ar={}'.format(
                    phi_deg, beta_deg, transverse_elem_size, target_aspect_ratio), 
                type=ANALYSIS, resultsFormat=ODB, numCpus=num_cpus, numDomains=num_cpus,
                memory=90, memoryUnits=PERCENTAGE, explicitPrecision=SINGLE, nodalOutputPrecision=SINGLE, 
                echoPrint=OFF, modelPrint=OFF, contactPrint=OFF, historyPrint=OFF, 
                userSubroutine='', scratch='', multiprocessingMode=DEFAULT)
        
        try:
            mdb.jobs[job_name].writeInput(consistencyChecking=OFF)
            print("Successfully written INP file: {}.inp".format(job_name))
            if submit_jobs:
                mdb.jobs[job_name].submit()
                print("Submitted Job: {}".format(job_name))
        except Exception as e:
            print("Notice: writeInput note: {}".format(e))
            aif_path = '_{}.aif'.format(job_name)
            inp_path = '{}.inp'.format(job_name)
            if os.path.exists(aif_path) and not os.path.exists(inp_path):
                try:
                    import shutil
                    shutil.copy2(aif_path, inp_path)
                    print("Recovered INP file from AIF: {}".format(inp_path))
                except Exception as e_rec:
                    print("AIF recovery note: {}".format(e_rec))
            
        cae_name = '{}_{}'.format(shape_name, packing_name)
        cae_path = os.path.abspath(os.path.join(output_dir, '{}.cae'.format(cae_name)))
        try:
            mdb.saveAs(pathName=cae_path)
        except Exception as e:
            print("Notice: CAE save note: {}".format(e))
            
        # Ensure INP file resides in output_dir
        final_inp_path = os.path.abspath(os.path.join(output_dir, '{}.inp'.format(job_name)))
        cwd_inp_path = os.path.abspath(os.path.join(os.getcwd(), '{}.inp'.format(job_name)))
        if os.path.exists(cwd_inp_path) and cwd_inp_path != final_inp_path:
            try:
                import shutil
                shutil.copy2(cwd_inp_path, final_inp_path)
            except Exception: pass

        if os.path.exists(inp_filename) and os.path.abspath(inp_filename) != final_inp_path:
            try: os.remove(inp_filename)
            except Exception: pass
            
        generated_jobs.append(job_name)

    clean_inp_files(output_dir, max_per_config=1)
    return generated_jobs


# ==============================================================================
# 4. CIRCULAR 3D MISALIGNED MODEL BUILDER
# ==============================================================================
def heal_circular_inp_mesh(fpath):
    """
    Scans the written circular .inp file for duplicate interface nodes (<50 nm)
    and collapsed degenerate elements caused by 3D CAD swept quadrant boolean merges.
    Merges duplicate nodes, removes degenerate slivers, and cleanly preserves all
    NSET, ELSET, and equation definitions.
    """
    if not os.path.exists(fpath):
        return
    import numpy as np
    import shutil
    
    with open(fpath, 'r') as f:
        lines = f.readlines()
        
    nodes = {}
    elems = {}
    sec = None
    for line in lines:
        ls = line.strip()
        if ls.upper().startswith('*NODE'): sec = 'NODE'; continue
        elif ls.upper().startswith('*ELEMENT'): sec = 'ELEMENT'; continue
        elif ls.startswith('*'): sec = None; continue
        if sec == 'NODE':
            p = [x.strip() for x in ls.split(',')]
            if len(p) >= 4:
                try: nodes[int(p[0])] = np.array([float(x) for x in p[1:4]])
                except: pass
        elif sec == 'ELEMENT':
            p = [x.strip() for x in ls.split(',')]
            if len(p) >= 9:
                try: elems[int(p[0])] = [int(x) for x in p[1:9]]
                except: pass

    # Find duplicate nodes (< 50 nm)
    sorted_nids = sorted(nodes.keys(), key=lambda n: nodes[n][0])
    node_map = {}
    for idx_i, ni in enumerate(sorted_nids):
        if ni in node_map: continue
        ci = nodes[ni]
        idx_j = idx_i + 1
        while idx_j < len(sorted_nids) and (nodes[sorted_nids[idx_j]][0] - ci[0]) < 0.00005:
            nj = sorted_nids[idx_j]
            if nj not in node_map:
                cj = nodes[nj]
                if np.linalg.norm(ci - cj) < 0.00005:
                    node_map[nj] = ni
            idx_j += 1
            
    if not node_map:
        return

    print("Healing INP: Found %d duplicate interface nodes to merge in %s..." % (len(node_map), os.path.basename(fpath)))
    degenerate_elems = set()
    updated_elems = {}
    for eid, conn in elems.items():
        new_conn = [node_map.get(n, n) for n in conn]
        if len(set(new_conn)) < len(new_conn):
            degenerate_elems.add(eid)
        else:
            updated_elems[eid] = new_conn

    temp_out = fpath + ".tmp"
    with open(temp_out, 'w') as f_out:
        current_section = 'OTHER'
        for line in lines:
            ls = line.strip()
            if ls.startswith('*'):
                kw = ls.split(',')[0].upper()
                if kw == '*NODE': current_section = 'NODE'
                elif kw == '*ELEMENT': current_section = 'ELEMENT'
                elif kw == '*NSET': current_section = 'NSET'
                elif kw == '*ELSET': current_section = 'ELSET'
                else: current_section = 'OTHER'
                f_out.write(line)
                continue
                
            if current_section == 'NODE':
                p = [x.strip() for x in ls.split(',')]
                if len(p) >= 4:
                    try:
                        nid = int(p[0])
                        if nid in node_map:
                            continue
                        f_out.write(line)
                    except:
                        f_out.write(line)
                else:
                    f_out.write(line)
                    
            elif current_section == 'ELEMENT':
                p = [x.strip() for x in ls.split(',')]
                if len(p) >= 9:
                    try:
                        eid = int(p[0])
                        if eid in degenerate_elems:
                            continue
                        new_conn = updated_elems[eid]
                        f_out.write('%d, %s\n' % (eid, ', '.join(str(n) for n in new_conn)))
                    except:
                        f_out.write(line)
                else:
                    f_out.write(line)
                    
            elif current_section == 'NSET':
                p = [x.strip() for x in ls.split(',') if x.strip()]
                mapped_nums = []
                for x in p:
                    try:
                        n = int(x)
                        mn = node_map.get(n, n)
                        if mn not in mapped_nums:
                            mapped_nums.append(mn)
                    except ValueError:
                        mapped_nums.append(x)
                if mapped_nums:
                    f_out.write(', '.join(str(n) for n in mapped_nums) + '\n')
                    
            elif current_section == 'ELSET':
                p = [x.strip() for x in ls.split(',') if x.strip()]
                surv_nums = []
                for x in p:
                    try:
                        e = int(x)
                        if e not in degenerate_elems:
                            surv_nums.append(e)
                    except ValueError:
                        surv_nums.append(x)
                if surv_nums:
                    f_out.write(', '.join(str(e) for e in surv_nums) + '\n')
            else:
                f_out.write(line)

    shutil.move(temp_out, fpath)
    print("Successfully healed INP file: %s (Removed %d duplicate nodes, %d degenerate elements)" % (
        os.path.basename(fpath), len(node_map), len(degenerate_elems)))


def build_circular_model(packing_name, phi_deg, beta_deg, config=None, Vf=0.68, L=0.5, 
                         target_aspect_ratio=5.0, transverse_elem_size=0.00032, output_dir=None):
    """
    Builds circular fiber RVE with 1D fiber misalignment using the verified
    Revision 4 (Rev4) converged mesh settings:
      - Transverse seed: 0.32 um (0.00032 mm)
      - Longitudinal AR: 5.0 in the central kink band (L/3 to 2L/3)
      - Graded ends: starting at AR = 10.0 at X=0 and X=L, transitioning to AR=5.0 at L/3 and 2L/3
      - Pure C3D8R hex elements with advancing front sweep
    """
    if output_dir is None:
        output_dir = os.getcwd()

    phi_str = str(phi_deg).replace('.', '_')
    beta_str = str(beta_deg).replace('.', '_')
    pack_map = {'Square': 'Squa', 'Diamond': 'Diam', 'Hexagonal': 'Hexa'}
    pack_code = pack_map.get(packing_name, packing_name[:4])

    if packing_name == 'Hexagonal':
        orient = 'Y' if config in ['XY1', 'Y'] else ('Z' if config in ['XY2', 'Z'] else (config or 'Y'))
        model_name = 'Circ_{}_{}_P{}_B{}'.format(pack_code, orient, phi_str, beta_str)
    else:
        orient = ''
        model_name = 'Circ_{}_P{}_B{}'.format(pack_code, phi_str, beta_str)
    
    if model_name in mdb.models:
        del mdb.models[model_name]
    model = mdb.Model(name=model_name)
    
    d = 0.0072 
    r = d / 2.0
    phi_rad = math.radians(phi_deg)
    beta_rad_max = math.radians(beta_deg)
    
    if packing_name == 'Square':
        a = math.sqrt((math.pi * r**2) / Vf)
        hx = a / 2.0
        hy = a / 2.0
        transverse_seed_count = max(1, int(round(a / transverse_elem_size)))
    elif packing_name == 'Hexagonal':
        if config in ['XY1', 'Y']:
            h2 = math.sqrt((2.0 * math.pi * r**2) / (math.sqrt(3.0) * Vf))
            h3 = h2 * math.sqrt(3.0)
        elif config in ['XY2', 'Z']:
            h3 = math.sqrt((2.0 * math.pi * r**2) / (math.sqrt(3.0) * Vf))
            h2 = h3 * math.sqrt(3.0)
        else:
            raise ValueError("Hexagonal packing requires config='Y'/'XY1' or 'Z'/'XY2'")
        hx = h2 / 2.0
        hy = h3 / 2.0
        transverse_seed_count = max(1, int(round((2.0*hx) / transverse_elem_size)))
    elif packing_name == 'Diamond':
        h = math.sqrt((math.pi * r**2) / (2.0 * Vf))
        hx = h
        hy = h
        transverse_seed_count = max(1, int(round((2.0*hx) / transverse_elem_size)))
    else:
        raise ValueError("Unsupported packing_name: {}".format(packing_name))
        
    # -------------------------------------------------------------------------
    # 1. LONGITUDINAL ASPECT RATIO & SLICE DISTRIBUTION (REV4 CONVERGED STANDARDS)
    # -------------------------------------------------------------------------
    # Central section (L/3 to 2L/3): AR = 5.0 (dx_min)
    # Ends (0 to L/3 and 2L/3 to L): graded from AR = 10.0 (dx_max) down to AR = 5.0 (dx_min)
    ref_longitudinal_unit = 0.001  # 1.0 um in mm (consistent with Rev4 standards)
    dx_min = target_aspect_ratio * ref_longitudinal_unit  # 5.0 um at AR=5.0
    dx_max = max(10.0 * ref_longitudinal_unit, dx_min)   # 10.0 um at AR=10.0
    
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
        
    x_coordinates[-1] = L  # Eliminate floating point drift
    num_slices = N1 + N_mid + N3
    
    print("\n--- Building Circular Model: {} {} (Phi={} deg, Beta={} deg) ---".format(
          packing_name, orient, phi_deg, beta_deg))
    print("Mesh: {:.2f} um Transverse | Longitudinal AR: 10 -> {} -> 10 | Slices = {}".format(
          transverse_elem_size*1000.0, target_aspect_ratio, num_slices))

    path_sketch = model.ConstrainedSketch(name='MisalignmentPath', sheetSize=2.0)
    path_pts = [(x, get_y_wavy(x, L, phi_rad)) for x in x_coordinates]
    path_sketch.Spline(points=path_pts)

    create_materials_and_sections(model, output_dir, include_fiber_plasticity=True)

    matrix_sketch = model.ConstrainedSketch(name='MatrixProfile', sheetSize=0.1)
    
    sx = hy
    sy = hx
    
    if packing_name == 'Square':
        matrix_sketch.rectangle(point1=(-sx, -sy), point2=(sx, sy))
        matrix_sketch.ArcByCenterEnds(center=(0.0, 0.0), point1=(r, 0.0), point2=(0.0, r))
        matrix_sketch.ArcByCenterEnds(center=(0.0, 0.0), point1=(0.0, r), point2=(-r, 0.0))
        matrix_sketch.ArcByCenterEnds(center=(0.0, 0.0), point1=(-r, 0.0), point2=(0.0, -r))
        matrix_sketch.ArcByCenterEnds(center=(0.0, 0.0), point1=(0.0, -r), point2=(r, 0.0))
        
    elif packing_name in ['Hexagonal', 'Diamond']:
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
    
    # 4 Quadrants for central circular fiber
    fiber_parts = []
    # Q1: [0, pi/2]
    s1 = model.ConstrainedSketch(name='FQ1', sheetSize=0.1)
    s1.ArcByCenterEnds(center=(0.0, 0.0), point1=(r, 0.0), point2=(0.0, r))
    s1.Line(point1=(0.0, r), point2=(0.0, 0.0))
    s1.Line(point1=(0.0, 0.0), point2=(r, 0.0))
    p1 = model.Part(name='FQ1', dimensionality=THREE_D, type=DEFORMABLE_BODY)
    p1.BaseSolidSweep(sketch=s1, path=path_sketch)
    fiber_parts.append(p1)

    # Q2: [pi/2, pi]
    s2 = model.ConstrainedSketch(name='FQ2', sheetSize=0.1)
    s2.ArcByCenterEnds(center=(0.0, 0.0), point1=(0.0, r), point2=(-r, 0.0))
    s2.Line(point1=(-r, 0.0), point2=(0.0, 0.0))
    s2.Line(point1=(0.0, 0.0), point2=(0.0, r))
    p2 = model.Part(name='FQ2', dimensionality=THREE_D, type=DEFORMABLE_BODY)
    p2.BaseSolidSweep(sketch=s2, path=path_sketch)
    fiber_parts.append(p2)

    # Q3: [pi, 3pi/2]
    s3 = model.ConstrainedSketch(name='FQ3', sheetSize=0.1)
    s3.ArcByCenterEnds(center=(0.0, 0.0), point1=(-r, 0.0), point2=(0.0, -r))
    s3.Line(point1=(0.0, -r), point2=(0.0, 0.0))
    s3.Line(point1=(0.0, 0.0), point2=(-r, 0.0))
    p3 = model.Part(name='FQ3', dimensionality=THREE_D, type=DEFORMABLE_BODY)
    p3.BaseSolidSweep(sketch=s3, path=path_sketch)
    fiber_parts.append(p3)

    # Q4: [3pi/2, 2pi]
    s4 = model.ConstrainedSketch(name='FQ4', sheetSize=0.1)
    s4.ArcByCenterEnds(center=(0.0, 0.0), point1=(0.0, -r), point2=(r, 0.0))
    s4.Line(point1=(r, 0.0), point2=(0.0, 0.0))
    s4.Line(point1=(0.0, 0.0), point2=(0.0, -r))
    p4 = model.Part(name='FQ4', dimensionality=THREE_D, type=DEFORMABLE_BODY)
    p4.BaseSolidSweep(sketch=s4, path=path_sketch)
    fiber_parts.append(p4)

    if packing_name in ['Hexagonal', 'Diamond']:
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

    mat_cells, fib_cells = [], []
    for c in comp_part.cells:
        p = c.pointOn[0]
        y_w = get_y_wavy(p[0], L, phi_rad)
        dy = p[1] - y_w
        dz = p[2]
        rad_center = math.sqrt(dy**2 + dz**2)
        if rad_center < r * 0.98:
            fib_cells.append(c)
        elif packing_name in ['Hexagonal', 'Diamond']:
            in_corner = False
            for csx in [-sx, sx]:
                for csy in [-sy, sy]:
                    d_c = math.sqrt((dz - csx)**2 + (dy - csy)**2)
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

    planes = []
    for i in range(1, len(x_coordinates) - 1):
        x_bot = x_coordinates[i]
        theta = get_local_beta(x_bot, L, beta_rad_max)
        x_top = x_bot - (2.0 * hy) * math.tan(theta)
        for _ in range(3):
            dy = 2.0 * hy + get_y_wavy(x_top, L, phi_rad) - get_y_wavy(x_bot, L, phi_rad)
            x_top = x_bot - dy * math.tan(theta)
            
        y_bot = -hy + get_y_wavy(x_bot, L, phi_rad)
        y_top =  hy + get_y_wavy(x_top, L, phi_rad)
        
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
                y_w = get_y_wavy(pm[0], L, phi_rad)
                dy_m = pm[1] - y_w
                dz_m = pm[2]
                rad_m = math.sqrt(dy_m**2 + dz_m**2)
                # Central fiber interior cross partition lines
                if (abs(dy_m) < 1e-4 or abs(dz_m) < 1e-4) and rad_m < r - 1e-5:
                    fib_interior_edges.append(e)
                else:
                    trans_edges.append(e)

    fiber_ratio = 2.8
    fib_interior_seed = min(fiber_ratio * transverse_elem_size, 0.00135)

    # Unified Rev4 converged discretization across all circular models:
    # 1. Transverse edges seeded by size
    if trans_edges:
        comp_part.seedEdgeBySize(edges=part.EdgeArray(edges=trans_edges), size=transverse_elem_size, deviationFactor=0)
    # 2. Coarsened fiber interior cross lines
    if fib_interior_edges:
        comp_part.seedEdgeBySize(edges=part.EdgeArray(edges=fib_interior_edges), size=fib_interior_seed, constraint=FREE)
    # 3. Longitudinal edges seeded with exactly 1 element per slice (AR = 5.0)
    if long_edges:
        comp_part.seedEdgeByNumber(edges=part.EdgeArray(edges=long_edges), number=1, constraint=FIXED)

    comp_part.setMeshControls(regions=comp_part.cells, technique=SWEEP, algorithm=ADVANCING_FRONT)
    elemType1 = mesh.ElemType(elemCode=C3D8R, elemLibrary=STANDARD)
    elemType2 = mesh.ElemType(elemCode=C3D6, elemLibrary=STANDARD)
    comp_part.setElementType(regions=(comp_part.cells,), elemTypes=(elemType1, elemType2))
    comp_part.generateMesh()

    rootAssembly.Instance(name='Composite-1', part=comp_part, dependent=ON)
    inst = rootAssembly.instances['Composite-1']

    rp_y_coord = (L/2.0, (2.0 * hy) + 0.1, 0.0)
    rp_y_feature = rootAssembly.ReferencePoint(point=rp_y_coord)
    rp_y_reg = rootAssembly.Set(referencePoints=(rootAssembly.referencePoints[rp_y_feature.id],), name='RP_Periodic_Y')

    top_f, bot_f = [], []
    for f in ext_faces:
        x, y, z = f.pointOn[0]
        if abs(x - 0.0) < tol or abs(x - L) < tol: continue
        if abs(z - max_z) < tol or abs(z - min_z) < tol: continue
        y_center = get_y_wavy(x, L, phi_rad)
        y_loc = y - y_center
        if y_loc > hy * 0.5: top_f.append(f)
        elif y_loc < -hy * 0.5: bot_f.append(f)

    comp_part.Set(faces=part.FaceArray(faces=top_f), name='Set_Y_Pos')
    comp_part.Set(faces=part.FaceArray(faces=bot_f), name='Set_Y_Neg')

    y_pos_nodes = [n for n in inst.sets['Set_Y_Pos'].nodes if 1e-4 < n.coordinates[0] < (L - 1e-4)]
    y_neg_nodes = [n for n in inst.sets['Set_Y_Neg'].nodes if 1e-4 < n.coordinates[0] < (L - 1e-4)]
    z_pos_nodes_raw = inst.sets['Lateral_Z_Pos'].nodes
    z_neg_nodes_raw = inst.sets['Lateral_Z_Neg'].nodes
    z_claimed_labels = set([n.label for n in z_pos_nodes_raw] + [n.label for n in z_neg_nodes_raw])
    
    match_count_y = 0
    # At large phi (e.g. 10 deg) and beta, the 3D swept path curvature causes a ~24 um offset from 1D projection.
    # Longitudinal slices have dx_min = 5.0 um, so tol_match = max(1e-4, 0.25 * dx_min)
    # is orders of magnitude finer than neighboring slices while easily absorbing 3D sweep curvature.
    tol_match = max(1e-4, 0.25 * dx_min)
    used_np_labels = set() 

    # Spatial binning of top nodes by Z coordinate for fast, robust candidate lookup
    bin_size = max(1e-5, transverse_elem_size * 0.5)
    pos_by_bin = {}
    for np in y_pos_nodes:
        xp, yp, zp = np.coordinates
        b_idx = int(math.floor(zp / bin_size))
        if b_idx not in pos_by_bin:
            pos_by_bin[b_idx] = []
        pos_by_bin[b_idx].append((np, xp, yp, zp))
    
    for nn in y_neg_nodes:
        xn, yn, zn = nn.coordinates
        theta = get_local_beta(xn, L, beta_rad_max)
        expected_xp = xn - (2.0 * hy) * math.tan(theta)
        for _ in range(3):
            dy = 2.0 * hy + get_y_wavy(expected_xp, L, phi_rad) - get_y_wavy(xn, L, phi_rad)
            expected_xp = xn - dy * math.tan(theta)
            
        if expected_xp < 1e-4 or expected_xp > (L - 1e-4): continue
            
        b_idx = int(math.floor(zn / bin_size))
        candidate_pos = []
        for delta in [-1, 0, 1]:
            candidate_pos.extend(pos_by_bin.get(b_idx + delta, []))

        best_match, min_dist = None, 9999.0
        for np, xp, yp, zp in candidate_pos:
            if np.label in used_np_labels: continue
            dist = math.sqrt((expected_xp - xp)**2 + (zn - zp)**2)
            if dist < min_dist:
                min_dist = dist
                best_match = np
                
        if min_dist < tol_match and best_match is not None:
            used_np_labels.add(best_match.label)
            sp, sn = 'Y_P_%d' % match_count_y, 'Y_N_%d' % match_count_y
            rootAssembly.Set(nodes=inst.nodes.sequenceFromLabels((best_match.label,)), name=sp)
            rootAssembly.Set(nodes=inst.nodes.sequenceFromLabels((nn.label,)), name=sn)
            
            for d_idx in [1, 2, 3]:
                if d_idx == 3 and (nn.label in z_claimed_labels or best_match.label in z_claimed_labels):
                    continue
                model.Equation(name='EqY_%d_D%d' % (match_count_y, d_idx), 
                                terms=((1.0, sp, d_idx), (-1.0, sn, d_idx), (-1.0, 'RP_Periodic_Y', d_idx)))
            match_count_y += 1

    print("Periodic BCs (Y): Successfully coupled {} node pairs (out of {} candidate bottom nodes).".format(
          match_count_y, len(y_neg_nodes)))

    import bisect
    for idx, cell in enumerate(comp_part.cells):
        x_approx = cell.pointOn[0][0]
        seg_index_geo = max(0, min(len(x_coordinates) - 2, bisect.bisect_right(x_coordinates, x_approx) - 1))
        x_start = x_coordinates[seg_index_geo]
        y_face_center = get_y_wavy(x_start, L, phi_rad)
        theta_start = math.atan(phi_rad * math.sin(math.pi * x_start / L))
        
        origin_geo = (x_start, y_face_center, 0.0)
        pt_x_geo = (x_start + math.cos(theta_start), y_face_center + math.sin(theta_start), 0.0)
        pt_y_geo = (x_start - math.sin(theta_start), y_face_center + math.cos(theta_start), 0.0)
        
        csys = comp_part.DatumCsysByThreePoints(name='Csys_%d' % idx, coordSysType=CARTESIAN, origin=origin_geo, point1=pt_x_geo, point2=pt_y_geo)
        cell_set = comp_part.Set(cells=part.CellArray(cells=[cell]), name='Cell_Set_%d' % idx)
        comp_part.MaterialOrientation(region=cell_set, orientationType=SYSTEM, axis=AXIS_1, localCsys=comp_part.datums[csys.id])

    create_compression_step(model, 'Compression_Step', 'Initial')               

    y_end_center = get_y_wavy(L, L, phi_rad)
    rp_feature = rootAssembly.ReferencePoint(point=(L + 0.01, y_end_center, 0.0))
    rp_reg = rootAssembly.Set(referencePoints=(rootAssembly.referencePoints[rp_feature.id],), name='RP_Load')

    end_L_nodes = inst.sets['End_X_L'].nodes
    set_end_L = rootAssembly.Set(nodes=end_L_nodes, name='AS_End_X_L')

    model.Coupling(name='Load_Coupling', controlPoint=rp_reg, surface=set_end_L, 
                   influenceRadius=WHOLE_SURFACE, couplingType=KINEMATIC, 
                   localCsys=None, u1=ON, u2=OFF, u3=OFF, ur1=OFF, ur2=OFF, ur3=OFF)

    model.HistoryOutputRequest(name='RF_Output', createStepName='Compression_Step', variables=('RF1', ), region=rp_reg)

    end_0_nodes = inst.sets['End_X_0'].nodes
    set_end_0 = rootAssembly.Set(nodes=end_0_nodes, name='AS_End_X_0')
    model.DisplacementBC(name='Fix_X0', createStepName='Initial', region=set_end_0, u1=0.0)

    min_dist_to_center = 9999.0
    node_pin = None
    for n in end_0_nodes:
        dist = (n.coordinates[1] - get_y_wavy(0, L, phi_rad))**2 + n.coordinates[2]**2
        if dist < min_dist_to_center:
            min_dist_to_center = dist
            node_pin = n
            
    if node_pin:
        set_pin = rootAssembly.Set(nodes=inst.nodes.sequenceFromLabels((node_pin.label,)), name='AS_Pin_Node')
        model.DisplacementBC(name='Fix_RBM', createStepName='Initial', region=set_pin, u2=0.0, u3=0.0)

    model.DisplacementBC(name='Lock_RP_Unused_DOFs', createStepName='Initial', 
                         region=rp_reg, u2=0.0, u3=0.0, ur1=0.0, ur2=0.0, ur3=0.0)

    model.DisplacementBC(name='Plane_Strain_Z_Pos', createStepName='Initial', region=inst.sets['Lateral_Z_Pos'], u3=0.0)
    model.DisplacementBC(name='Plane_Strain_Z_Neg', createStepName='Initial', region=inst.sets['Lateral_Z_Neg'], u3=0.0)

    model.DisplacementBC(name='Lock_Macro_Shear', createStepName='Initial', 
                         region=rp_y_reg, u1=0.0, u3=0.0, ur1=0.0, ur2=0.0, ur3=0.0)

    target_strain = -0.03 
    disp_u1 = target_strain * L
    model.DisplacementBC(name='Compress', createStepName='Compression_Step', region=rp_reg, u1=disp_u1)

    job_name = model_name
    if job_name in mdb.jobs:
        del mdb.jobs[job_name]
    mdb.Job(name=job_name, model=model_name, 
            description='Circ {} sweep for phi={}'.format(packing_name, phi_deg), 
            type=ANALYSIS, resultsFormat=ODB, numCpus=4, numDomains=4)
            
    try:
        mdb.jobs[job_name].writeInput(consistencyChecking=OFF)
        print("Successfully written INP file: {}.inp".format(job_name))
    except Exception as e:
        print("Notice: writeInput note: {}".format(e))
        
    cae_name = 'Circular_{}'.format(packing_name)
    if output_dir:
        cae_path = os.path.abspath(os.path.join(output_dir, '{}.cae'.format(cae_name)))
        try:
            mdb.saveAs(pathName=cae_path)
        except Exception:
            pass

    # Ensure INP file resides in output_dir
    final_inp_path = os.path.abspath(os.path.join(output_dir, '{}.inp'.format(job_name)))
    cwd_inp_path = os.path.abspath(os.path.join(os.getcwd(), '{}.inp'.format(job_name)))
    if os.path.exists(cwd_inp_path) and cwd_inp_path != final_inp_path:
        try:
            import shutil
            shutil.copy2(cwd_inp_path, final_inp_path)
        except Exception:
            pass

    try:
        heal_circular_inp_mesh(final_inp_path)
    except Exception as e:
        print("Notice: heal_circular_inp_mesh note: {}".format(e))

    return job_name
