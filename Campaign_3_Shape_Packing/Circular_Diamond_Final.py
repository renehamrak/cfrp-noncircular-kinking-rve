from abaqus import *
from abaqusConstants import *
import part
import assembly
import mesh
import math
import os

def build_final_diamond_model(phi_deg, beta_deg):
    # ---------------------------------------------------------
    # 1. PARAMETERS & DYNAMIC MESH INITIALIZATION
    # ---------------------------------------------------------
    angle_str = str(phi_deg).replace('.', '_')
    beta_str = str(beta_deg).replace('.', '_')
    
    model_name = 'DiamondModel_Final_{}deg_Beta{}'.format(angle_str, beta_str)
    if model_name in mdb.models:
        del mdb.models[model_name]
    model = mdb.Model(name=model_name)
    
    Vf = 0.68
    d = 0.0072 
    r = d / 2.0
    L = 0.5   
    phi_rad = math.radians(phi_deg)
    beta_rad_max = math.radians(beta_deg)
    
    # Diamond Dimensions (1 central + 4 quarters = 2 fibers total)
    h = math.sqrt((math.pi * r**2) / (2.0 * Vf))
    hx = h
    hy = h
    
    target_aspect_ratio = 5.0
    transverse_elem_size = 0.0005  
    target_seg_length = target_aspect_ratio * transverse_elem_size
    num_segs = max(10, int(round(L / target_seg_length)))
    seg_length = L / float(num_segs)

    def get_local_beta(x_val):
        L1 = L / 3.0
        L2 = 2.0 * L / 3.0
        if x_val < L1:
            return beta_rad_max * (math.sin(math.pi / 2.0 * (x_val / L1)))**2
        elif x_val <= L2:
            return beta_rad_max
        else:
            return beta_rad_max * (math.cos(math.pi / 2.0 * ((x_val - L2) / (L - L2))))**2

    # CRITICAL FIX: Explicit mathematical calculation for the RVE's vertical waviness
    def get_y_wavy(x_val):
        return L * (phi_rad / math.pi) * (1.0 - math.cos(math.pi * x_val / L))

    # ---------------------------------------------------------
    # 2. PATH CREATION 
    # ---------------------------------------------------------
    path_sketch = model.ConstrainedSketch(name='MisalignmentPath', sheetSize=2.0)
    path_pts = []
    for i in range(num_segs + 1):
        x = L * i / float(num_segs)
        y = get_y_wavy(x)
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
                        plasticity_data.append((float(parts[0]), float(parts[1])))
                    except ValueError:
                        continue
    except IOError:
        pass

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
    # 4. PROFILE SKETCHES 
    # ---------------------------------------------------------
    matrix_sketch = model.ConstrainedSketch(name='MatrixProfile', sheetSize=0.1)
    fiber_sketch = model.ConstrainedSketch(name='FiberProfile', sheetSize=0.1)
    
    p_b1, p_b2 = (-hx + r, -hy), (hx - r, -hy)
    p_r1, p_r2 = (hx, -hy + r), (hx, hy - r)
    p_t1, p_t2 = (hx - r, hy), (-hx + r, hy)
    p_l1, p_l2 = (-hx, hy - r), (-hx, -hy + r)

    matrix_sketch.Line(point1=p_b1, point2=p_b2)
    matrix_sketch.ArcByCenterEnds(center=(hx, -hy), point1=p_r1, point2=p_b2)
    matrix_sketch.Line(point1=p_r1, point2=p_r2)
    matrix_sketch.ArcByCenterEnds(center=(hx, hy), point1=p_t1, point2=p_r2)
    matrix_sketch.Line(point1=p_t1, point2=p_t2)
    matrix_sketch.ArcByCenterEnds(center=(-hx, hy), point1=p_l1, point2=p_t2)
    matrix_sketch.Line(point1=p_l1, point2=p_l2)
    matrix_sketch.ArcByCenterEnds(center=(-hx, -hy), point1=p_b1, point2=p_l2)
    matrix_sketch.CircleByCenterPerimeter(center=(0.0, 0.0), point1=(r, 0.0))

    fiber_sketch.CircleByCenterPerimeter(center=(0.0, 0.0), point1=(r, 0.0))
    fiber_sketch.Line(point1=(-hx, -hy), point2=p_b1)
    fiber_sketch.ArcByCenterEnds(center=(-hx, -hy), point1=p_b1, point2=p_l2)
    fiber_sketch.Line(point1=p_l2, point2=(-hx, -hy))
    
    fiber_sketch.Line(point1=(hx, -hy), point2=p_r1)
    fiber_sketch.ArcByCenterEnds(center=(hx, -hy), point1=p_r1, point2=p_b2)
    fiber_sketch.Line(point1=p_b2, point2=(hx, -hy))
    
    fiber_sketch.Line(point1=(hx, hy), point2=p_t1)
    fiber_sketch.ArcByCenterEnds(center=(hx, hy), point1=p_t1, point2=p_r2)
    fiber_sketch.Line(point1=p_r2, point2=(hx, hy))
    
    fiber_sketch.Line(point1=(-hx, hy), point2=p_l1)
    fiber_sketch.ArcByCenterEnds(center=(-hx, hy), point1=p_l1, point2=p_t2)
    fiber_sketch.Line(point1=p_t2, point2=(-hx, hy))

    matrix_part = model.Part(name='Matrix', dimensionality=THREE_D, type=DEFORMABLE_BODY)
    matrix_part.BaseSolidSweep(sketch=matrix_sketch, path=path_sketch)
    
    fiber_part = model.Part(name='Fiber', dimensionality=THREE_D, type=DEFORMABLE_BODY)
    fiber_part.BaseSolidSweep(sketch=fiber_sketch, path=path_sketch)

    matrix_part.SectionAssignment(region=matrix_part.Set(cells=matrix_part.cells, name='All_Matrix'), sectionName='Matrix_Section')
    fiber_part.SectionAssignment(region=fiber_part.Set(cells=fiber_part.cells, name='All_Fiber'), sectionName='Fiber_Section')

    # ---------------------------------------------------------
    # 5. BOOLEAN MERGE
    # ---------------------------------------------------------
    rootAssembly = model.rootAssembly
    inst_m = rootAssembly.Instance(name='Matrix-1', part=matrix_part, dependent=ON)
    inst_f = rootAssembly.Instance(name='Fiber-1', part=fiber_part, dependent=ON)
    
    comp_part = rootAssembly.InstanceFromBooleanMerge(name='Composite', 
        instances=(inst_m, inst_f), keepIntersections=ON, originalInstances=DELETE, domain=GEOMETRY).part

    # ---------------------------------------------------------
    # 6. DYNAMIC SEGMENTATION (WAVINESS-CORRECTED PLANES)
    # ---------------------------------------------------------
    planes = []
    for i in range(1, num_segs):
        x_bot = i * seg_length
        theta = get_local_beta(x_bot)
        
        # Iteratively solve for the exact x_top that accounts for the RVE curving upwards
        x_top = x_bot - (2.0 * hy) * math.tan(theta)
        for _ in range(3):
            dy = 2.0 * hy + get_y_wavy(x_top) - get_y_wavy(x_bot)
            x_top = x_bot - dy * math.tan(theta)
            
        y_bot = -hy + get_y_wavy(x_bot)
        y_top =  hy + get_y_wavy(x_top)
        
        pt1 = (x_bot, y_bot, 0.0)
        pt2 = (x_bot, y_bot, 1.0)
        pt3 = (x_top, y_top, 0.0)
        
        try:
            d_plane = comp_part.DatumPlaneByThreePoints(point1=pt1, point2=pt2, point3=pt3)
            planes.append(comp_part.datums[d_plane.id])
        except:
            pass
            
    for plane in planes:
        try: 
            comp_part.PartitionCellByDatumPlane(datumPlane=plane, cells=comp_part.cells)
        except: 
            pass

    # ---------------------------------------------------------
    # 7. EXTERNAL FACE SETS
    # ---------------------------------------------------------
    tol = 1e-4
    front_faces, back_faces, left_faces, right_faces = [], [], [], [] 
    
    for f in comp_part.faces:
        x, y, z = f.pointOn[0]
        if abs(x - 0.0) < tol: left_faces.append(f)
        elif abs(x - L) < tol: right_faces.append(f)
        elif abs(z - hx) < tol: front_faces.append(f)
        elif abs(z - (-hx)) < tol: back_faces.append(f)
    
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
        if len(v_indices) < 2:
            trans_edges.append(e)
        else:
            v1 = comp_part.vertices[v_indices[0]].pointOn[0]
            v2 = comp_part.vertices[v_indices[1]].pointOn[0]
            dx = abs(v1[0] - v2[0])
            dy = abs(v1[1] - v2[1])
            dz = abs(v1[2] - v2[2])
            edge_len = math.sqrt(dx**2 + dy**2 + dz**2) + 1e-9
            
            if dx / edge_len > 0.75: long_edges.append(e)
            else: trans_edges.append(e)

    if trans_edges: comp_part.seedEdgeBySize(edges=part.EdgeArray(edges=trans_edges), size=transverse_elem_size, deviationFactor=0)
    if long_edges: comp_part.seedEdgeByNumber(edges=part.EdgeArray(edges=long_edges), number=1, constraint=FIXED)
    
    comp_part.setMeshControls(regions=comp_part.cells, technique=SWEEP, algorithm=ADVANCING_FRONT)
    elemType1 = mesh.ElemType(elemCode=C3D8R, elemLibrary=STANDARD)
    elemType2 = mesh.ElemType(elemCode=C3D6, elemLibrary=STANDARD)
    comp_part.setElementType(regions=(comp_part.cells,), elemTypes=(elemType1, elemType2))
    comp_part.generateMesh()

    # ---------------------------------------------------------
    # 9. SHIFTED PERIODIC BOUNDARY CONDITIONS (WAVINESS-CORRECTED)
    # ---------------------------------------------------------
    rootAssembly.Instance(name='Composite-1', part=comp_part, dependent=ON)
    inst = rootAssembly.instances['Composite-1']

    rp_y_coord = (L/2.0, (2.0 * hy) + 0.1, 0.0)
    rp_y_feature = rootAssembly.ReferencePoint(point=rp_y_coord)
    rp_y_reg = rootAssembly.Set(referencePoints=(rootAssembly.referencePoints[rp_y_feature.id],), name='RP_Periodic_Y')

    top_f, bot_f = [], []
    for f in comp_part.faces:
        x, y, z = f.pointOn[0]
        y_center = get_y_wavy(x)
        if abs(y - (y_center + hy)) < 1e-4: top_f.append(f)
        elif abs(y - (y_center - hy)) < 1e-4: bot_f.append(f)

    comp_part.Set(faces=part.FaceArray(faces=top_f), name='Set_Y_Pos')
    comp_part.Set(faces=part.FaceArray(faces=bot_f), name='Set_Y_Neg')

    # CRITICAL FIX: Explicitly exclude X=L and X=0 from the Top Face search to prevent Kinematic Coupling clashes!
    y_pos_nodes = [n for n in inst.sets['Set_Y_Pos'].nodes if 1e-4 < n.coordinates[0] < (L - 1e-4)]
    y_neg_nodes = [n for n in inst.sets['Set_Y_Neg'].nodes if 1e-4 < n.coordinates[0] < (L - 1e-4)]
    
    match_count_y = 0
    tol_match = 1e-5
    used_np_labels = set() 
    
    for nn in y_neg_nodes:
        xn, yn, zn = nn.coordinates
        theta = get_local_beta(xn)
        
        # Iteratively find the exact mapped node location accounting for RVE waviness
        expected_xp = xn - (2.0 * hy) * math.tan(theta)
        for _ in range(3):
            dy = 2.0 * hy + get_y_wavy(expected_xp) - get_y_wavy(xn)
            expected_xp = xn - dy * math.tan(theta)
            
        if expected_xp < 1e-4 or expected_xp > (L - 1e-4): 
            continue
            
        best_match, min_dist = None, 9999.0
        for np in y_pos_nodes:
            if np.label in used_np_labels: continue
            xp, yp, zp = np.coordinates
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
                # Skip u3 equation if the node is already constrained by Z Plane Strain BC
                on_z_boundary = (abs(abs(zn) - hx) < 1e-4) or (abs(abs(zp) - hx) < 1e-4)
                if d_idx == 3 and on_z_boundary: continue
                    
                model.Equation(name='EqY_%d_D%d' % (match_count_y, d_idx), 
                               terms=((1.0, sp, d_idx), (-1.0, sn, d_idx), (-1.0, 'RP_Periodic_Y', d_idx)))
            match_count_y += 1

    # ---------------------------------------------------------
    # 10. LOCAL MATERIAL ORIENTATIONS
    # ---------------------------------------------------------
    for idx, cell in enumerate(comp_part.cells):
        x_approx = cell.pointOn[0][0]
        seg_index_geo = math.floor((x_approx + 1e-6) / seg_length)
        x_start = seg_index_geo * seg_length
        y_face_center = get_y_wavy(x_start)
        theta_start = math.atan(phi_rad * math.sin(math.pi * x_start / L))
        
        origin_geo = (x_start, y_face_center, 0.0)
        pt_x_geo = (x_start + math.cos(theta_start), y_face_center + math.sin(theta_start), 0.0)
        pt_y_geo = (x_start - math.sin(theta_start), y_face_center + math.cos(theta_start), 0.0)
        
        csys = comp_part.DatumCsysByThreePoints(name='Csys_%d' % idx, coordSysType=CARTESIAN, origin=origin_geo, point1=pt_x_geo, point2=pt_y_geo)
        cell_set = comp_part.Set(cells=part.CellArray(cells=[cell]), name='Cell_Set_%d' % idx)
        comp_part.MaterialOrientation(region=cell_set, orientationType=SYSTEM, axis=AXIS_1, localCsys=comp_part.datums[csys.id])

    # ---------------------------------------------------------
    # 11. STEP DEFINITION
    # ---------------------------------------------------------
    model.StaticRiksStep(name='Compression_Step', previous='Initial', 
                         nlgeom=ON, maxNumInc=10000, initialArcInc=0.01,       
                         minArcInc=1e-15, maxArcInc=0.05, maxLPF=1.0)               

    # ---------------------------------------------------------
    # 12. REFERENCE POINT & COUPLING
    # ---------------------------------------------------------
    y_end_center = get_y_wavy(L)
    rp_feature = rootAssembly.ReferencePoint(point=(L + 0.01, y_end_center, 0.0))
    rp_reg = rootAssembly.Set(referencePoints=(rootAssembly.referencePoints[rp_feature.id],), name='RP_Load')

    end_L_nodes = inst.sets['End_X_L'].nodes
    set_end_L = rootAssembly.Set(nodes=end_L_nodes, name='AS_End_X_L')

    model.Coupling(name='Load_Coupling', controlPoint=rp_reg, surface=set_end_L, 
                   influenceRadius=WHOLE_SURFACE, couplingType=KINEMATIC, 
                   localCsys=None, u1=ON, u2=OFF, u3=OFF, ur1=OFF, ur2=OFF, ur3=OFF)

    model.HistoryOutputRequest(name='RF_Output', createStepName='Compression_Step', variables=('RF1', ), region=rp_reg)

    # ---------------------------------------------------------
    # 13. BOUNDARY CONDITIONS
    # ---------------------------------------------------------
    end_0_nodes = inst.sets['End_X_0'].nodes
    set_end_0 = rootAssembly.Set(nodes=end_0_nodes, name='AS_End_X_0')
    model.DisplacementBC(name='Fix_X0', createStepName='Initial', region=set_end_0, u1=0.0)

    min_dist_to_center = 9999.0
    node_pin = None
    for n in end_0_nodes:
        dist = (n.coordinates[1] - get_y_wavy(0))**2 + n.coordinates[2]**2
        if dist < min_dist_to_center:
            min_dist_to_center = dist
            node_pin = n
            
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

    # ---------------------------------------------------------
    # 14. JOB CREATION
    # ---------------------------------------------------------
    job_name = 'DiamondModel_Final_{}deg_Beta{}'.format(angle_str, beta_str)
    mdb.Job(name=job_name, model=model_name, description='Final run sweep', 
            type=ANALYSIS, resultsFormat=ODB, numCpus=4, numDomains=4)
    
    return job_name

# =========================================================
# MASTER EXECUTION LOOP (RESTORED TARGET PAIRS)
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
    total_models = len(target_pairs)
    
    print("\n=======================================================")
    print(" GENERATING FINAL MODEL SWEEP ({} MODELS)".format(total_models))
    print("=======================================================\n")
    
    for (phi, beta) in target_pairs:
        print(" -> Generating Model: Phi = {} deg | Beta = {} deg".format(phi, beta))
        queued_jobs.append(build_final_diamond_model(phi_deg=phi, beta_deg=beta))
            
    print("\n=======================================================")
    print(" EXECUTING SIMULATIONS")
    print("=======================================================\n")
    for job_name in queued_jobs:
        print("Submitting {}...".format(job_name))
        mdb.jobs[job_name].submit()
        mdb.jobs[job_name].waitForCompletion()
        print(" -> Finished!")