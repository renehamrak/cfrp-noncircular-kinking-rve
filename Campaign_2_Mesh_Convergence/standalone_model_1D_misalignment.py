import sys
import os
import math

try:
    from abaqus import *
    from abaqusConstants import *
    import part
    import mesh
    import section
    if 'mdb' not in globals():
        mdb = Mdb()
except Exception:
    pass

def get_y_wavy(x_val, L_z, phi_rad):
    return L_z * (phi_rad / math.pi) * (1.0 - math.cos(math.pi * x_val / L_z))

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
    steps = 360  # 360 steps ensures landmark points snap exactly at multiples of 60
    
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
        for k_idx in range(3):
            phi_k = k_idx * 2.0 * math.pi / 3.0
            vk_x = R_i * math.cos(phi_k)
            vk_y = R_i * math.sin(phi_k)
            
            angle_start = phi_k - math.pi/3.0
            angle_end = phi_k + math.pi/3.0
            corner_steps = 60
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
            except Exception as e:
                pass


def build_standalone_model(shape_name, packing_name, Vf=0.68, L_z=500.0, 
                           phi_deg=3.0, beta_deg=6.0, target_aspect_ratio=5.0, 
                           transverse_elem_size=0.5, num_cpus=4, submit_jobs=False, output_dir=None):
    # ---------------------------------------------------------
    # 1. PARAMETERS & DYNAMIC MESH INITIALIZATION
    # ---------------------------------------------------------
    phi_str = str(phi_deg).replace('.', '_')
    beta_str = str(beta_deg).replace('.', '_')
    size_str = str(transverse_elem_size).replace('.', '_')
    ar_str = str(target_aspect_ratio).replace('.', '_')
    
    # 2D model name
    model_name = 'Tril_Tria_Phi{}_B{}_M{}_AR{}'.format(phi_str, beta_str, size_str, ar_str)
    if model_name in mdb.models:
        del mdb.models[model_name]
    model = mdb.Model(name=model_name)
    
    shape_params = get_shape_parameters(shape_name)
    area_t = shape_params['area_t']
    W, H, fibers = get_packing_layout(packing_name, shape_name, area_t, Vf)
    phi_rad = math.radians(phi_deg)
    beta_rad_max = math.radians(beta_deg)
    
    # ASPECT RATIO & TRANSVERSE ELEMENT SIZE CONTROL (ALIGNED WITH REV3)
    # The nominal transverse unit is 1.0 um for longitudinal slice thickness calculation.
    # At AR=5.0, dz_min=5.0 um, dz_max=10.0 um (112 slices), perfectly isolating transverse refinement.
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
        
    z_coordinates[-1] = L_z # Fix floating point drift
    num_slices = N1 + N_mid + N3
    
    print("Building model {} - {}. Area: {:.2f}, Cell W: {:.2f}, Cell H: {:.2f}".format(shape_name, packing_name, area_t, W, H))
    print("Mesh Target: {}um Transverse | AR transitions 10 -> {} -> 10 | Slices: {}".format(transverse_elem_size, target_aspect_ratio, num_slices))

    # ---------------------------------------------------------
    # 2. 2D UNIT CELL & FIBER SKETCHING
    # ---------------------------------------------------------
    sketch_box = model.ConstrainedSketch(name='UnitCell', sheetSize=100.0)
    sketch_box.rectangle(point1=(-W/2.0, -H/2.0), point2=(W/2.0, H/2.0))
    
    part_2d = model.Part(name='Composite_2D', dimensionality=TWO_D_PLANAR, type=DEFORMABLE_BODY)
    part_2d.BaseShell(sketch=sketch_box)

    fiber_polygons = []
    for idx, (cx, cy, r_deg) in enumerate(fibers):
        pts = get_fiber_polygon(shape_name, shape_params, cx, cy, r_deg, is_half=False)
        fiber_polygons.append(pts)
        
        sketch_name = 'Fiber_%d' % idx
        sketch_fib = model.ConstrainedSketch(name=sketch_name, sheetSize=100.0)
        sketch_fib.Spline(points=pts)
        
        try:
            part_2d.PartitionFaceBySketch(faces=part_2d.faces, sketch=sketch_fib)
        except Exception as e:
            print("Fiber partition note: {}".format(e))

    # ---------------------------------------------------------
    # 3. TOPOLOGICAL MULTI-BLOCK PARTITION (USER V2 TEMPLATE)
    # ---------------------------------------------------------
    pts_fl = fiber_polygons[0]
    pts_fr = fiber_polygons[1]
    pts_fc = fiber_polygons[2]

    # Center Fiber landmarks
    fc_tip_tl = pts_fc[0]
    fc_val_l  = pts_fc[60]
    fc_tip_b  = pts_fc[120]
    fc_val_r  = pts_fc[180]
    fc_tip_tr = pts_fc[240]
    fc_val_t  = pts_fc[300]
    fc_center = (0.0, H/6.0)

    # Left Fiber landmarks
    fl_tip_br = pts_fl[120]
    fl_val_r  = pts_fl[180]
    fl_tip_t  = pts_fl[240]
    fl_center = (-W/2.0, -H/6.0)

    # Right Fiber landmarks
    fr_tip_bl = pts_fr[0]
    fr_tip_t  = pts_fr[240]
    fr_val_l  = pts_fr[300]
    fr_center = (W/2.0, -H/6.0)

    # Midpoints for thin ligament partition lines and matrix ribbons
    p_top_bridge_l = (0.5*(fc_tip_tl[0] + fl_tip_t[0]), 0.5*(fc_tip_tl[1] + fl_tip_t[1]))
    p_bot_bridge_l = (0.5*(fc_tip_b[0] + fl_tip_br[0]), 0.5*(fc_tip_b[1] + fl_tip_br[1]))

    p_top_bridge_r = (0.5*(fc_tip_tr[0] + fr_tip_t[0]), 0.5*(fc_tip_tr[1] + fr_tip_t[1]))
    p_bot_bridge_r = (0.5*(fc_tip_b[0] + fr_tip_bl[0]), 0.5*(fc_tip_b[1] + fr_tip_bl[1]))

    # Exact connection vertices for matrix ribbons to eliminate micro-slivers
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

    # ---------------------------------------------------------
    # 3. TOPOLOGICAL MULTI-BLOCK PARTITION (STRUCTURAL SKELETON)
    # ---------------------------------------------------------
    sketch_main = model.ConstrainedSketch(name='Structural_Partition_Sketch', sheetSize=100.0)

    # 1. Center Vertical Spine
    sketch_main.Line(point1=(0.0, -H/2.0), point2=(0.0, H/2.0))

    # 2. Main Diagonals through Center Fiber Center
    sketch_main.Line(point1=fl_center, point2=fl_val_r)
    sketch_main.Line(point1=fl_val_r, point2=fc_center)
    sketch_main.Line(point1=fc_center, point2=fc_tip_tr)

    sketch_main.Line(point1=fr_center, point2=fr_val_l)
    sketch_main.Line(point1=fr_val_l, point2=fc_center)
    sketch_main.Line(point1=fc_center, point2=fc_tip_tl)

    # 3. Top Lobe Bridges
    sketch_main.Line(point1=fc_tip_tl, point2=fl_tip_t)
    sketch_main.Line(point1=fc_tip_tr, point2=fr_tip_t)

    # 4. Top Risers (Segmented at exact midpoint pt_riser so ribbons snap cleanly without slivers)
    sketch_main.Line(point1=fc_tip_tl, point2=pt_riser_l)
    sketch_main.Line(point1=pt_riser_l, point2=(fc_tip_tl[0], H/2.0))
    sketch_main.Line(point1=fc_tip_tr, point2=pt_riser_r)
    sketch_main.Line(point1=pt_riser_r, point2=(fc_tip_tr[0], H/2.0))

    # 5. Bottom Throat Bridges
    sketch_main.Line(point1=fc_tip_b, point2=fl_tip_br)
    sketch_main.Line(point1=fc_tip_b, point2=fr_tip_bl)

    # 6. Bottom Diagonal Returns
    sketch_main.Line(point1=fl_tip_br, point2=fl_center)
    sketch_main.Line(point1=fr_tip_bl, point2=fr_center)

    # 7. Bottom Drops (Segmented at exact midpoint pt_drop)
    sketch_main.Line(point1=fl_tip_br, point2=pt_drop_l)
    sketch_main.Line(point1=pt_drop_l, point2=(fl_tip_br[0], -H/2.0))
    sketch_main.Line(point1=fr_tip_bl, point2=pt_drop_r)
    sketch_main.Line(point1=pt_drop_r, point2=(fr_tip_bl[0], -H/2.0))

    # 8. Extra Thin Ligament Partition Lines (throat bisectors)
    sketch_main.Line(point1=p_top_bridge_l, point2=p_bot_bridge_l)
    sketch_main.Line(point1=p_top_bridge_r, point2=p_bot_bridge_r)

    try:
        part_2d.PartitionFaceBySketch(faces=part_2d.faces, sketch=sketch_main)
        print("Structural Multi-Block Partitioning Succeeded!")
    except Exception as e:
        print("Structural partition error: {}".format(e))

    # ---------------------------------------------------------
    # 3B. MATRIX-ONLY RIBBONS (PARTITION ONLY MATRIX FACES, NEVER CLIPPING FIBERS)
    # ---------------------------------------------------------
    def get_current_matrix_faces():
        mfs = []
        for f in part_2d.faces:
            x_c, y_c, _ = f.pointOn[0]
            if not any([point_in_polygon(x_c, y_c, pts) for pts in fiber_polygons]):
                mfs.append(f)
        return mfs

    # 1. Top Bay Matrix Ribbon (between risers, crossing centerline)
    top_bay_faces = [f for f in get_current_matrix_faces() if f.pointOn[0][1] > 3.4 and abs(f.pointOn[0][0]) < 4.6]
    if top_bay_faces:
        s_top = model.ConstrainedSketch(name='S_Top_Ribbon', sheetSize=100.0)
        s_top.Line(point1=pt_riser_l, point2=(0.0, y_top_cline))
        s_top.Line(point1=(0.0, y_top_cline), point2=pt_riser_r)
        try: part_2d.PartitionFaceBySketch(faces=top_bay_faces, sketch=s_top)
        except Exception as e: print("Top bay note: %s" % e)

    # 2. Bottom Bay Matrix Ribbon (between drops, crossing centerline)
    bot_bay_faces = [f for f in get_current_matrix_faces() if f.pointOn[0][1] < -3.6 and abs(f.pointOn[0][0]) < 1.3]
    if bot_bay_faces:
        s_bot = model.ConstrainedSketch(name='S_Bot_Ribbon', sheetSize=100.0)
        s_bot.Line(point1=pt_drop_l, point2=(0.0, y_bot_cline))
        s_bot.Line(point1=(0.0, y_bot_cline), point2=pt_drop_r)
        try: part_2d.PartitionFaceBySketch(faces=bot_bay_faces, sketch=s_bot)
        except Exception as e: print("Bot bay note: %s" % e)

    # 3. Top Corners Matrix Ribbon (outer boundary to fiber riser)
    top_corner_faces = [f for f in get_current_matrix_faces() if f.pointOn[0][1] > 3.6 and abs(f.pointOn[0][0]) > 4.6]
    if top_corner_faces:
        s_top_c = model.ConstrainedSketch(name='S_Top_Corner', sheetSize=100.0)
        s_top_c.Line(point1=(-W/2.0, y_top_bnd), point2=pt_riser_l)
        s_top_c.Line(point1=(W/2.0, y_top_bnd), point2=pt_riser_r)
        try: part_2d.PartitionFaceBySketch(faces=top_corner_faces, sketch=s_top_c)
        except Exception as e: print("Top corner note: %s" % e)

    # 4. Bottom Corners Matrix Ribbon (outer boundary to fiber boundary)
    bot_corner_faces = [f for f in get_current_matrix_faces() if f.pointOn[0][1] < -3.6 and abs(f.pointOn[0][0]) > 1.0]
    if bot_corner_faces:
        s_bot_c = model.ConstrainedSketch(name='S_Bot_Corner', sheetSize=100.0)
        s_bot_c.Line(point1=(-W/2.0, y_bot_bnd), point2=(-3.5, y_bot_bnd))
        s_bot_c.Line(point1=(W/2.0, y_bot_bnd), point2=(3.5, y_bot_bnd))
        try: part_2d.PartitionFaceBySketch(faces=bot_corner_faces, sketch=s_bot_c)
        except Exception as e: print("Bot corner note: %s" % e)

    # ---------------------------------------------------------
    # 4. MATERIALS & SECTIONS
    # ---------------------------------------------------------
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

    Ef1 = 35.0 * Em 
    nu_f = 0.263
    model.Material(name='Carbon_Fiber')
    model.materials['Carbon_Fiber'].Elastic(table=((Ef1, nu_f),))

    model.HomogeneousSolidSection(name='Section-Matrix', material='Epoxy_Matrix', thickness=None)
    model.HomogeneousSolidSection(name='Section-Fiber', material='Carbon_Fiber', thickness=None)

    # Classify 2D faces into Fiber vs Matrix
    fiber_faces = []
    matrix_faces = []
    for f in part_2d.faces:
        x_c, y_c, _ = f.pointOn[0]
        is_fiber = False
        for pts in fiber_polygons:
            if point_in_polygon(x_c, y_c, pts):
                is_fiber = True
                break
        if is_fiber:
            fiber_faces.append(f)
        else:
            matrix_faces.append(f)

    part_2d.Set(faces=part.FaceArray(faces=fiber_faces), name='Set_Fiber')
    part_2d.Set(faces=part.FaceArray(faces=matrix_faces), name='Set_Matrix')

    # --------------------------------------------------------- 
    # 5. MESHING 2D UNIT CELL & EXACT CENTERLINE MIRRORING
    # ---------------------------------------------------------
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
    if fiber_interior_edges:
        part_2d.seedEdgeBySize(edges=part.EdgeArray(edges=fiber_interior_edges), 
                               size=fib_interior_seed, constraint=FREE)
    if diag_matrix_edges:
        part_2d.seedEdgeBySize(edges=part.EdgeArray(edges=diag_matrix_edges),
                               size=2.0 * transverse_elem_size, constraint=FIXED)
    if bridge_matrix_edges:
        part_2d.seedEdgeBySize(edges=part.EdgeArray(edges=bridge_matrix_edges),
                               size=2.0 * transverse_elem_size, constraint=FINER)
    if cline_matrix_edges:
        part_2d.seedEdgeBySize(edges=part.EdgeArray(edges=cline_matrix_edges),
                               size=transverse_elem_size, constraint=FIXED)

    part_2d.setMeshControls(regions=part_2d.faces, elemShape=QUAD, algorithm=MEDIAL_AXIS)
    elemType = mesh.ElemType(elemCode=CPE4R, elemLibrary=STANDARD)
    part_2d.setElementType(regions=(part_2d.faces,), elemTypes=(elemType,))
    part_2d.generateMesh()
    
    if len(part_2d.elements) == 0:
        # Fallback 1: try FINER on centerline edges if FIXED caused odd loop seed count
        if cline_matrix_edges:
            print("Notice: Retrying 2D mesh with constraint=FINER on centerline edges...")
            part_2d.seedEdgeBySize(edges=part.EdgeArray(edges=cline_matrix_edges),
                                   size=transverse_elem_size, constraint=FINER)
            part_2d.generateMesh()

    if len(part_2d.elements) == 0:
        # Fallback 2: try FINER on diagonal edges as well if still overconstrained
        if diag_matrix_edges:
            print("Notice: Retrying 2D mesh with constraint=FINER on diagonal edges...")
            part_2d.seedEdgeBySize(edges=part.EdgeArray(edges=diag_matrix_edges),
                                   size=transverse_elem_size, constraint=FINER)
            part_2d.generateMesh()

    if len(part_2d.elements) == 0:
        print("WARNING: 2D mesh generation failed for element size {}. Skipping.".format(transverse_elem_size))
        return None

    # Mirror left half (x <= 0) to right half (x >= 0) to guarantee
    # 100% exact left-right symmetry and perfect 1:1 periodic matching.
    nodes_array = part_2d.nodes
    fiber_2d_labels = set([e.label for e in part_2d.sets['Set_Fiber'].elements])
    
    node_coords_2d = {}   # nid -> (x, y, 0.0)
    coord_to_nid = {}     # (round(x,6), round(y,6)) -> nid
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
        if cx < -1e-4:  # left half element
            is_fib = (e.label in fiber_2d_labels)
            qnids = [register_node(p[0], p[1]) for p in conn]
            left_2d_quads.append((qnids, is_fib))
            
    mirror_node_map = {}
    for nid, (x, y, z) in list(node_coords_2d.items()):
        if abs(x) < 1e-4:
            node_coords_2d[nid] = (0.0, y, 0.0) # snap exact zero on centerline
            mirror_node_map[nid] = nid
        else:
            mir_id = register_node(-x, y)
            mirror_node_map[nid] = mir_id
            
    right_2d_quads = []
    for qnids, is_fib in left_2d_quads:
        # reverse winding [m0, m3, m2, m1] to maintain outward CCW normal
        mq = [mirror_node_map[qnids[0]], mirror_node_map[qnids[3]], mirror_node_map[qnids[2]], mirror_node_map[qnids[1]]]
        right_2d_quads.append((mq, is_fib))
        
    symmetric_2d_elements = [] # list of (el_id, [n1,n2,n3,n4], is_fib)
    el_counter = 1
    for qnids, is_fib in left_2d_quads + right_2d_quads:
        symmetric_2d_elements.append((el_counter, qnids, is_fib))
        el_counter += 1

    print("2D Symmetric Mesh: {} elements ({} left, {} right), {} nodes (100% pure quads).".format(
        len(symmetric_2d_elements), len(left_2d_quads), len(right_2d_quads), len(node_coords_2d)))

    # Save 100% symmetric 2D mesh into CAE model database as Composite_2D_Symmetric
    part_2d_sym_name = 'Composite_2D_Symmetric'
    if part_2d_sym_name in model.parts:
        del model.parts[part_2d_sym_name]
    part_2d_sym = model.Part(name=part_2d_sym_name, dimensionality=TWO_D_PLANAR, type=DEFORMABLE_BODY)
    node_objs = {}
    for nid, (nx, ny, nz) in node_coords_2d.items():
        node_objs[nid] = part_2d_sym.Node(coordinates=(nx, ny, 0.0))

    fib_sym_elements = []
    mat_sym_elements = []
    for qnids, is_fib in left_2d_quads + right_2d_quads:
        el_nodes = tuple([node_objs[nid] for nid in qnids])
        el_obj = part_2d_sym.Element(nodes=el_nodes, elemShape=QUAD4)
        if is_fib:
            fib_sym_elements.append(el_obj)
        else:
            mat_sym_elements.append(el_obj)

    part_2d_sym.Set(elements=mesh.MeshElementArray(elements=fib_sym_elements), name='Set_Fiber')
    part_2d_sym.Set(elements=mesh.MeshElementArray(elements=mat_sym_elements), name='Set_Matrix')

    # ---------------------------------------------------------
    # 6. BETA KINK BAND SEGMENTATION (EXTRUDE TO 3D INP)
    # ---------------------------------------------------------
    if output_dir is None:
        output_dir = os.getcwd()
        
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

    # ---------------------------------------------------------
    # 7. EXTERNAL FACE SET HELPERS
    # ---------------------------------------------------------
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

    # ---------------------------------------------------------
    # 8. WRITE 3D INP FILE & IMPORT TO ABAQUS
    # ---------------------------------------------------------
    generated_jobs = []
    tol_bnd = 0.05
    
    for direction in ['Y']:
        # Exact naming convention matching rev3 and Plotting.py (35-36 chars <= 38 limit)
        model_3d_name = '{}_{}_{}_Phi{}_B{}_M{}_AR{}'.format(
            shape_name[:4], packing_name[:4], direction, phi_str, beta_str, size_str, ar_str)
        inp_filename = os.path.join(output_dir, '{}_temp.inp'.format(model_3d_name))
        
        with open(inp_filename, 'w') as f:
            f.write("*Heading\n")
            f.write("** Symmetric Multi-Block 3D Misaligned {} {} Mesh ({}-direction)\n".format(shape_name, packing_name, direction))
            f.write("*Part, name={}_{}_3D_Part\n".format(shape_name, packing_name))
            f.write("*Node\n")
            
            left_nodes_dict, right_nodes_dict, bottom_nodes_dict, top_nodes_dict = {}, {}, {}, {}
            front_nodes, back_nodes = [], []
            pinned_node = None
            
            for (n2d_id, layer_idx), nid in sorted(active_nodes.items(), key=lambda x: x[1]):
                s_idx = layer_idx // 2
                z_curr = z_coordinates[s_idx]
                
                # Misalignment shifts
                shift_mag_primary = L_z * (phi_rad / math.pi) * (1.0 - math.cos(math.pi * z_curr / L_z))
                shift_mag_secondary = 0.0
                
                # Local beta angle for kink band slant
                L1 = L_z / 3.0
                L2 = 2.0 * L_z / 3.0
                if z_curr < L1:
                    kink_theta = beta_rad_max * (math.sin(math.pi / 2.0 * (z_curr / L1)))**2
                elif z_curr <= L2:
                    kink_theta = beta_rad_max
                else:
                    kink_theta = beta_rad_max * (math.cos(math.pi / 2.0 * ((z_curr - L2) / (L_z - L2))))**2
                    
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
                
                if layer_idx > 0 and layer_idx < 2 * num_slices:
                    if abs(x_orig - (-W/2.0)) < tol_bnd: left_nodes_dict[(round(y_orig, 5), round(z_curr, 5))] = nid
                    elif abs(x_orig - (W/2.0)) < tol_bnd: right_nodes_dict[(round(y_orig, 5), round(z_curr, 5))] = nid
                    if abs(y_orig - (-H/2.0)) < tol_bnd: bottom_nodes_dict[(round(x_orig, 5), round(z_curr, 5))] = nid
                    elif abs(y_orig - (H/2.0)) < tol_bnd: top_nodes_dict[(round(x_orig, 5), round(z_curr, 5))] = nid
                    
                if layer_idx == 0:
                    back_nodes.append(nid)
                    if abs(x_orig - (-W/2.0)) < tol_bnd and abs(y_orig - (-H/2.0)) < tol_bnd: pinned_node = nid
                elif layer_idx == 2 * num_slices:
                    front_nodes.append(nid)
                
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
            if pinned_node is not None: write_nset(f, "Set_Pinned_Node", [pinned_node])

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

        f.close()

        # IMPORT TO ABAQUS
        if model_3d_name in mdb.models:
            del mdb.models[model_3d_name]
        model_3d = mdb.ModelFromInputFile(name=model_3d_name, inputFileName=inp_filename)

        # Apply Materials to imported 3D part
        model_3d.Material(name='Epoxy_Matrix')
        model_3d.materials['Epoxy_Matrix'].Elastic(table=((Em, nu_m),))
        if plasticity_data:
            model_3d.materials['Epoxy_Matrix'].Plastic(table=tuple(plasticity_data))

        model_3d.Material(name='Carbon_Fiber')
        model_3d.materials['Carbon_Fiber'].Elastic(table=((Ef1, nu_f),))

        model_3d.HomogeneousSolidSection(name='Section-Matrix', material='Epoxy_Matrix', thickness=None)
        model_3d.HomogeneousSolidSection(name='Section-Fiber', material='Carbon_Fiber', thickness=None)

        def get_set_ci(container, name):
            for k in container.keys():
                if k.upper() == name.upper():
                    return container[k]
            return container[name]

        part_3d_name = '{}_{}_3D_PART'.format(shape_name, packing_name).upper()
        part_3d = get_set_ci(model_3d.parts, part_3d_name)
        
        part_3d.SectionAssignment(region=get_set_ci(part_3d.sets, 'Fiber_Elements'), sectionName='Section-Fiber')
        part_3d.SectionAssignment(region=get_set_ci(part_3d.sets, 'Matrix_Elements'), sectionName='Section-Matrix')
        
        # ---------------------------------------------------------
        # 9. LOCAL MATERIAL ORIENTATIONS
        # ---------------------------------------------------------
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
        
        # ---------------------------------------------------------
        # 10. STEP DEFINITION (RIKS)
        # ---------------------------------------------------------
        model_3d.StaticRiksStep(name='Compression', previous='Initial', 
                                nlgeom=ON, maxNumInc=200, initialArcInc=0.01,       
                                minArcInc=1e-15, maxArcInc=0.05, maxLPF=1.0)
                                
        model_3d.steps['Compression'].control.setValues(
            allowPropagation=OFF,
            resetDefaultValues=OFF,
            timeIncrementation=(8, 10, 9, 16, 10, 4, 12, 15, 6, 3)) 
        
        if 'F-Output-1' in model_3d.fieldOutputRequests:
            model_3d.fieldOutputRequests['F-Output-1'].setValues(variables=('S', 'PE', 'PEEQ', 'PEMAG', 'LE', 'U', 'RF', 'CF', 'CSTRESS', 'CDISP', 'NFORC'))
        else:
            model_3d.FieldOutputRequest(name='F-Output-1', createStepName='Compression', 
                                        variables=('S', 'PE', 'PEEQ', 'PEMAG', 'LE', 'U', 'RF', 'CF', 'CSTRESS', 'CDISP', 'NFORC'))

        # ---------------------------------------------------------
        # 11. SHIFTED PERIODIC BOUNDARY CONDITIONS (PYTHON API)
        # ---------------------------------------------------------
        a = model_3d.rootAssembly
        inst_name_cae = a.instances.keys()[0]
        inst = a.instances[inst_name_cae]

        rp_periodic = a.ReferencePoint(point=(L_z/2.0, H*1.5, 0.0))
        rp_periodic_reg = a.Set(referencePoints=(a.referencePoints[rp_periodic.id],), name='RP_Periodic')

        match_count = 0
        if direction == 'Y':
            y_bottom_rnd = round(-H/2.0, 5)
            y_top_rnd = round(H/2.0, 5)
            # Exact 1-to-1 key lookup because left and right nodes are mirrored with identical y and z!
            for (y_val, z_val), left_nid in left_nodes_dict.items():
                right_nid = right_nodes_dict.get((y_val, z_val))
                if right_nid is not None:
                    match_count += 1
                    y_val_rnd = round(y_val, 5)
                    
                    sp = 'Y_P_%d' % match_count
                    sn = 'Y_N_%d' % match_count
                    a.Set(nodes=inst.nodes.sequenceFromLabels((right_nid,)), name=sp)
                    a.Set(nodes=inst.nodes.sequenceFromLabels((left_nid,)), name=sn)
                    
                    for dof in [1, 2, 3]:
                        if dof == 3 and (y_val_rnd == y_bottom_rnd or y_val_rnd == y_top_rnd):
                            continue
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
                    
                    sp = 'Z_P_%d' % match_count
                    sn = 'Z_N_%d' % match_count
                    a.Set(nodes=inst.nodes.sequenceFromLabels((top_nid,)), name=sp)
                    a.Set(nodes=inst.nodes.sequenceFromLabels((bottom_nid,)), name=sn)
                    
                    for dof in [1, 2, 3]:
                        if dof == 2 and (x_val_rnd == x_left_rnd or x_val_rnd == x_right_rnd):
                            continue
                        model_3d.Equation(name='EqZ_%d_D%d' % (match_count, dof), 
                                          terms=((1.0, sp, dof), (-1.0, sn, dof), (-1.0, 'RP_Periodic', dof)))

        print("Coupled {} exact node pairs for Periodic Boundary Conditions.".format(match_count))

        # ---------------------------------------------------------
        # 12. REFERENCE POINT & COUPLING
        # ---------------------------------------------------------
        end_shift_mag = get_y_wavy(L_z, L_z, phi_rad)
        if direction == 'Y':
            rp_coord = (L_z + 10.0, end_shift_mag, 0.0)
        elif direction == 'Z':
            rp_coord = (L_z + 10.0, 0.0, end_shift_mag)

        rp = a.ReferencePoint(point=rp_coord)
        rp_region = a.Set(referencePoints=(a.referencePoints[rp.id],), name='RP_Load')

        inst_name = a.instances.keys()[0]
        inst = a.instances[inst_name]
        front_nodes = inst.sets['SET_FRONT'].nodes
        surface_region = a.Set(nodes=front_nodes, name='Coupling_Surface_Front')

        model_3d.Coupling(name='Compression_Coupling', controlPoint=rp_region, \
                       surface=surface_region, influenceRadius=WHOLE_SURFACE, couplingType=KINEMATIC, \
                       localCsys=None, u1=ON, u2=OFF, u3=OFF, ur1=OFF, ur2=OFF, ur3=OFF)

        model_3d.HistoryOutputRequest(name='RF_Output', createStepName='Compression', \
                                      variables=('RF1', ), region=rp_region)

        # ---------------------------------------------------------
        # 13. BOUNDARY CONDITIONS
        # ---------------------------------------------------------
        model_3d.DisplacementBC(name='Lock_RP_Unused_DOFs', createStepName='Initial', \
                             region=rp_region,u2=0.0, u3=0.0, ur1=0.0, ur2=0.0, ur3=0.0)
        if direction == 'Y':
            model_3d.DisplacementBC(name='Lock_Periodic_RP', createStepName='Initial', \
                                    region=rp_periodic_reg, u1=0.0, u3=0.0, ur1=0.0, ur2=0.0, ur3=0.0)
        elif direction == 'Z':
            model_3d.DisplacementBC(name='Lock_Periodic_RP', createStepName='Initial', \
                                    region=rp_periodic_reg, u1=0.0, u2=0.0, ur1=0.0, ur2=0.0, ur3=0.0)

        disp_x = -0.03 * L_z
        model_3d.DisplacementBC(name='Comp_Disp', createStepName='Compression', region=rp_region, u1=disp_x)

        # ---------------------------------------------------------
        # 14. JOB CREATION
        # ---------------------------------------------------------
        job_name = model_3d_name
        if job_name in mdb.jobs:
            del mdb.jobs[job_name]
        mdb.Job(name=job_name, model=model_3d_name, 
                description='Convergence run for phi={} beta={} H={} ar={}'.format(phi_deg, beta_deg, transverse_elem_size, target_aspect_ratio), 
                type=ANALYSIS, resultsFormat=ODB, numCpus=num_cpus, numDomains=num_cpus,
                memory=90, memoryUnits=PERCENTAGE, explicitPrecision=SINGLE, nodalOutputPrecision=SINGLE, echoPrint=OFF, modelPrint=OFF, contactPrint=OFF, historyPrint=OFF, userSubroutine='', scratch='', multiprocessingMode=DEFAULT)
        
        try:
            mdb.jobs[job_name].writeInput(consistencyChecking=OFF)
            print("Successfully written INP file for Job: {}".format(job_name))
            if submit_jobs:
                mdb.jobs[job_name].submit()
                print("Submitted Job: {}".format(job_name))
        except Exception as e:
            print("Job writeInput/submit error: {}".format(e))
            
        cae_name = '{}_{}'.format(shape_name, packing_name)
        cae_path = os.path.abspath(os.path.join(output_dir, '{}.cae'.format(cae_name)))
        try:
            mdb.saveAs(pathName=cae_path)
        except Exception as e:
            print("CAE save note: {}".format(e))
            
        if os.path.exists(inp_filename) and os.path.abspath(inp_filename) != os.path.abspath(os.path.join(output_dir, '{}.inp'.format(job_name))):
            try: os.remove(inp_filename)
            except Exception: pass
            
        generated_jobs.append(job_name)

    clean_inp_files(output_dir, max_per_config=1)

    return generated_jobs


# =========================================================
# MASTER EXECUTION LOOP (CONVERGENCE STUDY)
# =========================================================
if __name__ == '__main__':
    try:
        script_dir = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        script_dir = os.getcwd()

    os.chdir(script_dir)

    # Fixed physics parameters for the convergence study
    fixed_phi = 3.0
    fixed_beta = 6.0
    
    # -------------------------------------------------------------------------
    # PARAMETERIZED MESH CONVERGENCE CONFIGURATIONS (ALIGNED WITH REV3)
    # Format: (transverse_elem_size, target_aspect_ratio)
    #
    # 1. Transverse mesh convergence (fixed longitudinal AR = 5.0):
    #    - 0.85 um (Coarsest)
    #    - 0.46 um (Medium-coarse)
    #    - 0.32 um (Medium)
    #    - 0.24 um (Baseline)
    #    - 0.16 um (Finest)
    # 2. Longitudinal AR convergence (fixed transverse size = 0.24 um):
    #    - AR 2.5  (dz_min = 2.5 um)
    #    - AR 7.5  (dz_min = 7.5 um)
    #    - AR 10.0 (dz_min = 10.0 um)
    # Note: M = 0.16 um and AR = 1.0 removed for computational efficiency
    # (diminishing returns, high cost >6-8h, AR already converged by AR 2.5).
    # -------------------------------------------------------------------------
    mesh_configs = [
        # Transverse mesh convergence (constant AR = 5.0)
        (0.85, 5.0),
        (0.46, 5.0),
        (0.32, 5.0),
        (0.24, 5.0),  # Baseline model
        # Longitudinal AR convergence (constant transverse size = 0.24 um)
        (0.24, 2.5),
        (0.24, 7.5),
        (0.24, 10.0),
    ]
    
    queued_jobs = []
    
    print("\n=======================================================")
    print(" RUNNING STREAMLINED MESH CONVERGENCE STUDY ({} CONFIGS)".format(len(mesh_configs)))
    print(" Fixed Physics: Phi = {} deg, Beta = {} deg".format(fixed_phi, fixed_beta))
    print("=======================================================\n")
    
    for (elem_size, ar) in mesh_configs:
        print(" -> Generating Mesh Config: Transverse Size = {} um | AR = {}".format(elem_size, ar))
        job_names = build_standalone_model(
            shape_name='Trilobal',
            packing_name='Triangular',
            Vf=0.68,
            L_z=500.0,
            phi_deg=fixed_phi,
            beta_deg=fixed_beta,
            target_aspect_ratio=ar,
            transverse_elem_size=elem_size,
            num_cpus=4,
            submit_jobs=False,
            output_dir=script_dir
        )
        if job_names:
            queued_jobs.extend(job_names)

    # Final save of master CAE containing all accumulated models
    cae_name = 'Trilobal_Triangular'
    cae_path = os.path.abspath(os.path.join(script_dir, '{}.cae'.format(cae_name)))
    try:
        if 'Model-1' in mdb.models and len(mdb.models) > 1:
            del mdb.models['Model-1']
        mdb.saveAs(pathName=cae_path)
        print("\n[SUCCESS] Master CAE database containing all {} models saved to: {}".format(len(mdb.models), cae_path))
    except Exception as e:
        print("Notice: Could not perform final CAE save: {}".format(e))

    print("\n[DONE] All requested mesh convergence jobs generated:")
    for j in queued_jobs:
        print("  - {}".format(j))