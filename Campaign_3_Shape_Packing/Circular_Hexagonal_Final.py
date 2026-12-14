from abaqus import *
from abaqusConstants import *
import part
import assembly
import mesh
import math
import os

def build_hexangular_model(phi_deg, beta_deg, config):
    # ---------------------------------------------------------
    # 1. PARAMETERS & DYNAMIC MESH INITIALIZATION
    # ---------------------------------------------------------
    angle_str = str(phi_deg).replace('.', '_')
    beta_str = str(beta_deg).replace('.', '_')
    
    model_name = 'Hex_Final_{}_{}deg_Beta{}'.format(config, angle_str, beta_str)
    if model_name in mdb.models:
        del mdb.models[model_name]
    model = mdb.Model(name=model_name)
    
    Vf = 0.68
    d = 0.0072 
    r = d / 2.0
    L = 0.5   
    phi_rad = math.radians(phi_deg)
    beta_rad_max = math.radians(beta_deg)
    
    # HEXANGULAR DIMENSIONS BASED ON CONFIGURATION
    if config == 'XY1':
        h2 = math.sqrt((2.0 * math.pi * r**2) / (math.sqrt(3.0) * Vf))
        h3 = h2 * math.sqrt(3.0)
    elif config == 'XY2':
        h3 = math.sqrt((2.0 * math.pi * r**2) / (math.sqrt(3.0) * Vf))
        h2 = h3 * math.sqrt(3.0)
    else:
        raise ValueError("Config must be 'XY1' or 'XY2'")

    # hx is depth (Z), hy is height (Y)
    hx = h2 / 2.0
    hy = h3 / 2.0
    total_h = hy * 2.0
    
    # ---------------------------------------------------------
    # ASPECT RATIO & 0.5 MICRON CONVERGENCE CONTROL
    # ---------------------------------------------------------
    target_aspect_ratio = 5.0
    transverse_elem_size = 0.0005  # 0.5 microns
    
    target_seg_length = target_aspect_ratio * transverse_elem_size
    num_segs = max(10, int(round(L / target_seg_length)))
    seg_length = L / float(num_segs)
    
    print("Mesh Target [{}]: 0.5um Transverse | AR: {} | Segments: {}".format(
          config, target_aspect_ratio, num_segs))

    def get_local_beta(x_val):
        L1 = L / 3.0
        L2 = 2.0 * L / 3.0
        if x_val < L1:
            return beta_rad_max * (math.sin(math.pi / 2.0 * (x_val / L1)))**2
        elif x_val <= L2:
            return beta_rad_max
        else:
            return beta_rad_max * (math.cos(math.pi / 2.0 * ((x_val - L2) / (L - L2))))**2

    # ---------------------------------------------------------
    # 2. PATH CREATION 
    # ---------------------------------------------------------
    path_sketch = model.ConstrainedSketch(name='MisalignmentPath', sheetSize=2.0)
    path_pts = []
    for i in range(num_segs + 1):
        x = L * i / float(num_segs)
        y = L * (phi_rad / math.pi) * (1.0 - math.cos(math.pi * x / L))
        path_pts.append((x, y))
    path_sketch.Spline(points=path_pts)

    # ---------------------------------------------------------
    # 3. MATERIALS & SECTIONS 
    # ---------------------------------------------------------
    mat_matrix = model.Material(name='Epoxy_Matrix')
    epoxy_inp_path = 'EpoxyMat.inp' 
    plasticity_data = []
    
    try:
        with open(epoxy_inp_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('*') or line.startswith('**'):
                    continue
                parts = line.replace(',', ' ').split()
                if len(parts) == 2:
                    try:
                        stress = float(parts[0])
                        strain = float(parts[1])
                        plasticity_data.append((stress, strain))
                    except ValueError:
                        continue
    except IOError:
        print("WARNING: Could not open {}. Ensure the file exists in the working directory.".format(epoxy_inp_path))

    Em = 3121.2541703
    nu_m = 0.347
    mat_matrix.Elastic(table=((Em, nu_m),))
    if plasticity_data:
        mat_matrix.Plastic(table=tuple(plasticity_data))
    else:
        mat_matrix.Plastic(table=((65.0, 0.0), (80.0, 0.1)))

    mat_fiber = model.Material(name='AS4_Fiber')
    Ef = 35.0 * Em 
    nu_f = 0.263
    mat_fiber.Elastic(table=((Ef, nu_f), ))
    
    sy_f = 0.019 * Ef
    n_f = 1.9
    fiber_plasticity = [(sy_f, 0.0)]
    for i in range(1, 21):
        sigma = sy_f * (1.0 + (i * 0.05))
        e_pl = (sy_f / Ef) * math.pow((sigma / sy_f), n_f)
        fiber_plasticity.append((sigma, e_pl))
        
    mat_fiber.Plastic(table=tuple(fiber_plasticity))

    model.HomogeneousSolidSection(name='Fiber_Section', material='AS4_Fiber')
    model.HomogeneousSolidSection(name='Matrix_Section', material='Epoxy_Matrix')

    # ---------------------------------------------------------
    # 4. PROFILE SKETCHES & EARLY ASSIGNMENT
    # ---------------------------------------------------------
    matrix_sketch = model.ConstrainedSketch(name='MatrixProfile', sheetSize=0.1)
    fiber_sketch = model.ConstrainedSketch(name='FiberProfile', sheetSize=0.1)
    
    BL = (-hx, -hy); BR = (hx, -hy); TR = (hx, hy); TL = (-hx, hy)
    p_bl_1 = (-hx + r, -hy); p_bl_2 = (-hx, -hy + r)
    p_br_1 = (hx, -hy + r); p_br_2 = (hx - r, -hy)
    p_tr_1 = (hx - r, hy); p_tr_2 = (hx, hy - r)
    p_tl_1 = (-hx, hy - r); p_tl_2 = (-hx + r, hy)

    # Matrix Sketch
    matrix_sketch.Line(point1=p_bl_1, point2=p_br_2)
    matrix_sketch.ArcByCenterEnds(center=BR, point1=p_br_1, point2=p_br_2)
    matrix_sketch.Line(point1=p_br_1, point2=p_tr_2)
    matrix_sketch.ArcByCenterEnds(center=TR, point1=p_tr_1, point2=p_tr_2)
    matrix_sketch.Line(point1=p_tr_1, point2=p_tl_2)
    matrix_sketch.ArcByCenterEnds(center=TL, point1=p_tl_1, point2=p_tl_2)
    matrix_sketch.Line(point1=p_tl_1, point2=p_bl_2)
    matrix_sketch.ArcByCenterEnds(center=BL, point1=p_bl_1, point2=p_bl_2)
    matrix_sketch.CircleByCenterPerimeter(center=(0.0, 0.0), point1=(r, 0.0))

    # Fiber Sketch
    fiber_sketch.CircleByCenterPerimeter(center=(0.0, 0.0), point1=(r, 0.0))
    fiber_sketch.Line(point1=BL, point2=p_bl_1)
    fiber_sketch.ArcByCenterEnds(center=BL, point1=p_bl_1, point2=p_bl_2)
    fiber_sketch.Line(point1=p_bl_2, point2=BL)
    fiber_sketch.Line(point1=BR, point2=p_br_2)
    fiber_sketch.ArcByCenterEnds(center=BR, point1=p_br_1, point2=p_br_2)
    fiber_sketch.Line(point1=p_br_1, point2=BR)
    fiber_sketch.Line(point1=TR, point2=p_tr_2)
    fiber_sketch.ArcByCenterEnds(center=TR, point1=p_tr_1, point2=p_tr_2)
    fiber_sketch.Line(point1=p_tr_1, point2=TR)
    fiber_sketch.Line(point1=TL, point2=p_tl_1)
    fiber_sketch.ArcByCenterEnds(center=TL, point1=p_tl_1, point2=p_tl_2)
    fiber_sketch.Line(point1=p_tl_2, point2=TL)

    matrix_part = model.Part(name='Matrix', dimensionality=THREE_D, type=DEFORMABLE_BODY)
    matrix_part.BaseSolidSweep(sketch=matrix_sketch, path=path_sketch)
    
    fiber_part = model.Part(name='Fiber', dimensionality=THREE_D, type=DEFORMABLE_BODY)
    fiber_part.BaseSolidSweep(sketch=fiber_sketch, path=path_sketch)

    matrix_part.SectionAssignment(region=matrix_part.Set(cells=matrix_part.cells, name='All_Matrix'), sectionName='Matrix_Section')
    fiber_part.SectionAssignment(region=fiber_part.Set(cells=fiber_part.cells, name='All_Fiber'), sectionName='Fiber_Section')

    # ---------------------------------------------------------
    # 5. BOOLEAN MERGE (Perfectly Bonded, No Cohesive Elements)
    # ---------------------------------------------------------
    rootAssembly = model.rootAssembly
    inst_m = rootAssembly.Instance(name='Matrix-1', part=matrix_part, dependent=ON)
    inst_f = rootAssembly.Instance(name='Fiber-1', part=fiber_part, dependent=ON)
    
    comp_part = rootAssembly.InstanceFromBooleanMerge(name='Composite', 
        instances=(inst_m, inst_f), keepIntersections=ON, originalInstances=DELETE, domain=GEOMETRY).part

    # ---------------------------------------------------------
    # 6. BETA KINK BAND SEGMENTATION 
    # ---------------------------------------------------------
    planes = []
    for i in range(1, num_segs):
        x_bot = i * seg_length
        theta = get_local_beta(x_bot)
        # Shift top coordinate by the total maximum height
        x_top = x_bot - total_h * math.tan(theta)
        
        pt1 = (x_bot, -hy, 0.0)
        pt2 = (x_bot, -hy, hx)
        pt3 = (x_top, hy, 0.0)
        
        try:
            d_plane = comp_part.DatumPlaneByThreePoints(point1=pt1, point2=pt2, point3=pt3)
            planes.append(comp_part.datums[d_plane.id])
        except: pass
            
    for plane in planes:
        try: comp_part.PartitionCellByDatumPlane(datumPlane=plane, cells=comp_part.cells)
        except: pass

    # ---------------------------------------------------------
    # 7. EXTERNAL FACE SETS
    # ---------------------------------------------------------
    tol = 1e-4
    left_faces, right_faces, front_faces, back_faces = [], [], [], [] 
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

    # ---------------------------------------------------------
    # 8. MESHING
    # ---------------------------------------------------------
    trans_edges, long_edges = [], []
    for e in comp_part.edges:
        v_indices = e.getVertices()
        
        # Handle closed loop edges (like full circles) which only have 1 vertex
        if len(v_indices) == 1:
            trans_edges.append(e)
            continue
            
        v1 = comp_part.vertices[v_indices[0]].pointOn[0]
        v2 = comp_part.vertices[v_indices[1]].pointOn[0]
        
        dx = abs(v1[0] - v2[0])
        edge_len = e.getSize() + 1e-9
        
        if dx / edge_len > 0.75: 
            long_edges.append(e)
        else: 
            trans_edges.append(e)

    # Use 'size' for transverse to handle small hex corner segments safely
    if trans_edges: 
        comp_part.seedEdgeBySize(edges=part.EdgeArray(edges=trans_edges), size=transverse_elem_size, deviationFactor=0)
    if long_edges: 
        comp_part.seedEdgeByNumber(edges=part.EdgeArray(edges=long_edges), number=1, constraint=FIXED)
    
    comp_part.setMeshControls(regions=comp_part.cells, technique=SWEEP, algorithm=ADVANCING_FRONT)
    elemType = mesh.ElemType(elemCode=C3D8R, elemLibrary=STANDARD)
    comp_part.setElementType(regions=(comp_part.cells,), elemTypes=(elemType,))
    comp_part.generateMesh()

    # ---------------------------------------------------------
    # 9. SHIFTED PERIODIC BOUNDARY CONDITIONS (WITH DUMMY NODE)
    # ---------------------------------------------------------
    rootAssembly.Instance(name='Composite-1', part=comp_part, dependent=ON)
    inst = rootAssembly.instances['Composite-1']

    # Dummy Node (Reference Point) to absorb macroscopic strain/shear
    rp_y_coord = (L/2.0, total_h + 0.1, 0.0)
    rp_y_feature = rootAssembly.ReferencePoint(point=rp_y_coord)
    rp_y_reg = rootAssembly.Set(referencePoints=(rootAssembly.referencePoints[rp_y_feature.id],), name='RP_Periodic_Y')

    top_f, bot_f = [], []
    
    # Robust Face Isolation: Centroids above hy/2 are Top boundaries
    for f in ext_faces:
        x, y, z = f.pointOn[0]
        
        # Exclude X ends
        if abs(x - 0.0) < tol or abs(x - L) < tol:
            continue
            
        # Exclude Z lateral faces explicitly to prevent side nodes from coupling
        if abs(z - max_z) < tol or abs(z - min_z) < tol:
            continue
            
        y_center = L * (phi_rad / math.pi) * (1.0 - math.cos(math.pi * x / L))
        y_loc = y - y_center
        
        # Using 50% of the half-height to safely capture the top/bottom arc centroids
        if y_loc > hy * 0.5:
            top_f.append(f)
        elif y_loc < -hy * 0.5:
            bot_f.append(f)

    comp_part.Set(faces=part.FaceArray(faces=top_f), name='Set_Y_Pos')
    comp_part.Set(faces=part.FaceArray(faces=bot_f), name='Set_Y_Neg')

    y_pos_nodes = inst.sets['Set_Y_Pos'].nodes
    y_neg_nodes = [n for n in inst.sets['Set_Y_Neg'].nodes if 1e-4 < n.coordinates[0] < (L - 1e-4)]
    
    # --- CRITICAL FIX 1: Claimed Labels to prevent Z-Boundary Overconstraints ---
    z_pos_nodes_raw = inst.sets['Lateral_Z_Pos'].nodes
    z_neg_nodes_raw = inst.sets['Lateral_Z_Neg'].nodes
    z_claimed_labels = set([n.label for n in z_pos_nodes_raw] + [n.label for n in z_neg_nodes_raw])
    
    match_count_y = 0
    # --- CRITICAL FIX 2: 1-to-1 Node Mapping to prevent Duplicate Equations ---
    used_np_labels = set()
    
    for nn in y_neg_nodes:
        xn, yn, zn = nn.coordinates
        theta = get_local_beta(xn)
        
        best_match, min_dist = None, 9999.0
        for np in y_pos_nodes:
            # Skip this top node if it has already been matched to a bottom node
            if np.label in used_np_labels:
                continue
                
            xp, yp, zp = np.coordinates
            
            # The X-shift is dependent on the actual local vertical distance (yp - yn)
            expected_xp = xn - (yp - yn) * math.tan(theta)
            
            dist = math.sqrt((expected_xp - xp)**2 + (zn - zp)**2)
            if dist < min_dist:
                min_dist = dist
                best_match = np
                
        if min_dist < 1e-3 and best_match is not None:
            # Register this node as claimed so it cannot be matched again
            used_np_labels.add(best_match.label)
            
            sp, sn = 'Y_P_%d' % match_count_y, 'Y_N_%d' % match_count_y
            rootAssembly.Set(nodes=inst.nodes.sequenceFromLabels((best_match.label,)), name=sp)
            rootAssembly.Set(nodes=inst.nodes.sequenceFromLabels((nn.label,)), name=sn)
            
            for d_idx in [1, 2, 3]:
                # Skip the Z-equation if the node is already constrained by Plane Strain BCs
                if d_idx == 3 and (nn.label in z_claimed_labels or best_match.label in z_claimed_labels):
                    continue
                    
                model.Equation(name='EqY_%d_D%d' % (match_count_y, d_idx), 
                               terms=((1.0, sp, d_idx), (-1.0, sn, d_idx), (-1.0, 'RP_Periodic_Y', d_idx)))
            match_count_y += 1
            
    print("Coupled {} node pairs for Periodic Boundary Conditions on config {}.".format(match_count_y, config))

    # ---------------------------------------------------------
    # 10. LOCAL MATERIAL ORIENTATIONS
    # ---------------------------------------------------------
    for idx, cell in enumerate(comp_part.cells):
        x_approx = cell.pointOn[0][0]
        seg_index_geo = math.floor((x_approx + 1e-6) / seg_length)
        x_start = seg_index_geo * seg_length
        y_face_center = L * (phi_rad / math.pi) * (1.0 - math.cos(math.pi * x_start / L))
        theta_start = math.atan(phi_rad * math.sin(math.pi * x_start / L))
        
        origin_geo = (x_start, y_face_center, 0.0)
        pt_x_geo = (x_start + math.cos(theta_start), y_face_center + math.sin(theta_start), 0.0)
        pt_y_geo = (x_start - math.sin(theta_start), y_face_center + math.cos(theta_start), 0.0)
        
        csys = comp_part.DatumCsysByThreePoints(name='Csys_%d' % idx, coordSysType=CARTESIAN, origin=origin_geo, point1=pt_x_geo, point2=pt_y_geo)
        cell_set = comp_part.Set(cells=part.CellArray(cells=[cell]), name='Cell_Set_%d' % idx)
        comp_part.MaterialOrientation(region=cell_set, orientationType=SYSTEM, axis=AXIS_1, localCsys=comp_part.datums[csys.id])

    # ---------------------------------------------------------
    # 11. STEP DEFINITION (RIKS)
    # ---------------------------------------------------------
    model.StaticRiksStep(name='Compression_Step', previous='Initial', 
                         nlgeom=ON, maxNumInc=10000, initialArcInc=0.01,       
                         minArcInc=1e-15, maxArcInc=0.05, maxLPF=1.0)               

    # ---------------------------------------------------------
    # 12. REFERENCE POINT & COUPLING
    # ---------------------------------------------------------
    y_end_center = L * (phi_rad / math.pi) * (1.0 - math.cos(math.pi * L / L))
    rp_feature = rootAssembly.ReferencePoint(point=(L + 0.01, y_end_center, 0.0))
    rp_reg = rootAssembly.Set(referencePoints=(rootAssembly.referencePoints[rp_feature.id],), name='RP_Load')

    end_L_nodes = inst.sets['End_X_L'].nodes
    set_end_L = rootAssembly.Set(nodes=end_L_nodes, name='AS_End_X_L')

    model.Coupling(name='Load_Coupling', controlPoint=rp_reg, surface=set_end_L, 
                   influenceRadius=WHOLE_SURFACE, couplingType=KINEMATIC, 
                   localCsys=None, u1=ON, u2=OFF, u3=OFF, ur1=OFF, ur2=OFF, ur3=OFF)

    model.HistoryOutputRequest(name='RF_Output', createStepName='Compression_Step', 
                               variables=('RF1', ), region=rp_reg)

    # ---------------------------------------------------------
    # 13. BOUNDARY CONDITIONS
    # ---------------------------------------------------------
    end_0_nodes = inst.sets['End_X_0'].nodes
    set_end_0 = rootAssembly.Set(nodes=end_0_nodes, name='AS_End_X_0')
    model.DisplacementBC(name='Fix_X0', createStepName='Initial', region=set_end_0, u1=0.0)

    node_pin = end_0_nodes[0]
    set_pin = rootAssembly.Set(nodes=inst.nodes.sequenceFromLabels((node_pin.label,)), name='AS_Pin_Node')
    model.DisplacementBC(name='Fix_RBM', createStepName='Initial', region=set_pin, u2=0.0, u3=0.0)

    model.DisplacementBC(name='Lock_RP_Unused_DOFs', createStepName='Initial', 
                         region=rp_reg, u2=0.0, u3=0.0, ur1=0.0, ur2=0.0, ur3=0.0)

    model.DisplacementBC(name='Plane_Strain_Z_Pos', createStepName='Initial', region=inst.sets['Lateral_Z_Pos'], u3=0.0)
    model.DisplacementBC(name='Plane_Strain_Z_Neg', createStepName='Initial', region=inst.sets['Lateral_Z_Neg'], u3=0.0)

    # Dummy Node constraints -> U2 intentionally left free for Poisson effects
    model.DisplacementBC(name='Lock_Macro_Shear', createStepName='Initial', 
                         region=rp_y_reg, u1=0.0, u3=0.0, ur1=0.0, ur2=0.0, ur3=0.0)

    target_strain = -0.03 
    disp_u1 = target_strain * L
    model.DisplacementBC(name='Compress', createStepName='Compression_Step', region=rp_reg, u1=disp_u1)

    # ---------------------------------------------------------
    # 14. JOB CREATION
    # ---------------------------------------------------------
    job_name = model_name
    mdb.Job(name=job_name, model=model_name, description='Final run sweep config {} for phi={}'.format(config, phi_deg), 
            type=ANALYSIS, resultsFormat=ODB, numCpus=4, numDomains=4)
    
    return job_name


# =========================================================
# MASTER EXECUTION LOOP (XY1 and XY2 configs)
# =========================================================
if __name__ == '__main__':
    target_pairs = [
        (0.5, 15.0),
        (1.0, 10.0),
        (1.5, 10.0),
        (2.0, 10.0),
        (2.5, 10.0),
        (3.0, 10.0)
    ]
    
    queued_jobs = []
    
    print("\n=======================================================")
    print(" GENERATING FINAL HEXAGONAL MODEL SWEEP ({} PAIRS)".format(len(target_pairs)))
    print("=======================================================\n")
    
    for (phi, beta) in target_pairs:
        print(" -> Generating Model: Phi = {} deg | Beta = {} deg | Config = XY1".format(phi, beta))
        queued_jobs.append(build_hexangular_model(phi_deg=phi, beta_deg=beta, config='XY1'))
        
        print(" -> Generating Model: Phi = {} deg | Beta = {} deg | Config = XY2".format(phi, beta))
        queued_jobs.append(build_hexangular_model(phi_deg=phi, beta_deg=beta, config='XY2'))
            
    # Uncomment to execute immediately upon script run:
    print("\n=======================================================")
    print(" EXECUTING SIMULATIONS")
    print("=======================================================\n")
    for job_name in queued_jobs:
        print("Submitting {}...".format(job_name))
        mdb.jobs[job_name].submit()
        mdb.jobs[job_name].waitForCompletion()
        print(" -> Finished!")