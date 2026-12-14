from abaqus import *
from abaqusConstants import *
import part
import assembly
import mesh
import math

def build_circular_square(phi_deg, beta_deg=10.0):
    # ---------------------------------------------------------
    # 1. PARAMETERS & DYNAMIC MESH INITIALIZATION (FIXED)
    # ---------------------------------------------------------
    angle_str = str(phi_deg).replace('.', '_')
    beta_str = str(beta_deg).replace('.', '_')
    
    model_name = 'CircSq_{}deg_Beta{}'.format(angle_str, beta_str)
    if model_name in mdb.models:
        del mdb.models[model_name]
    model = mdb.Model(name=model_name)
    
    Vf = 0.60
    d = 0.0072 
    r = d / 2.0
    L = 0.5    
    phi_rad = math.radians(phi_deg)
    beta_rad = math.radians(beta_deg) 
    
    a = math.sqrt((math.pi * r**2) / Vf)
    
    # --- DYNAMIC MESH CALCULATOR ---
    # We must ensure the shift distance is an exact multiple of seg_length
    if beta_deg == 0.0:
        num_segs = 100
        shift_x = 0.0
        actual_beta_deg = 0.0
    else:
        target_shift = a * math.tan(beta_rad)
        num_segs_raw = L / target_shift
        
        # Keep total elements longitudinally between 150 - 300 for good aspect ratios
        k = max(1, int(round(200.0 / num_segs_raw))) 
        num_segs = int(round(num_segs_raw * k))
        
        seg_length = L / float(num_segs)
        shift_x = k * seg_length
        actual_beta_deg = math.degrees(math.atan(shift_x / a))
        
    seg_length = L / float(num_segs)

    print("Target Beta: {} deg | Actual Simulated Beta: {:.2f} deg".format(beta_deg, actual_beta_deg))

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
    mat_matrix.Elastic(table=((3000.0, 0.356), ))
    mat_matrix.Plastic(table=(
        (39.00, 0.0), (41.00, 0.001234), (46.00, 0.005212), (51.00, 0.010721),
        (56.00, 0.018113), (61.00, 0.027773), (66.00, 0.040125), (71.00, 0.055627),
        (76.00, 0.074774), (81.00, 0.098097), (86.00, 0.126164), (91.00, 0.159577),
        (96.00, 0.198976), (101.00, 0.245036), (106.00, 0.298469), (111.00, 0.360023),
        (116.00, 0.430482),
    ))

    mat_fiber = model.Material(name='PX35_Fiber')
    mat_fiber.Elastic(table=((105000.0, 0.263), ))

    model.HomogeneousSolidSection(name='Fiber_Section', material='PX35_Fiber')
    model.HomogeneousSolidSection(name='Matrix_Section', material='Epoxy_Matrix')

    # ---------------------------------------------------------
    # 4. PROFILE SKETCHES, SWEEPS & EARLY ASSIGNMENT
    # ---------------------------------------------------------
    matrix_sketch = model.ConstrainedSketch(name='MatrixProfile', sheetSize=0.1)
    matrix_sketch.rectangle(point1=(-a/2.0, -a/2.0), point2=(a/2.0, a/2.0))
    matrix_sketch.ArcByCenterEnds(center=(0.0, 0.0), point1=(r, 0.0), point2=(0.0, r))
    matrix_sketch.ArcByCenterEnds(center=(0.0, 0.0), point1=(0.0, r), point2=(-r, 0.0))
    matrix_sketch.ArcByCenterEnds(center=(0.0, 0.0), point1=(-r, 0.0), point2=(0.0, -r))
    matrix_sketch.ArcByCenterEnds(center=(0.0, 0.0), point1=(0.0, -r), point2=(r, 0.0))

    fiber_sketch = model.ConstrainedSketch(name='FiberProfile', sheetSize=0.1)
    fiber_sketch.ArcByCenterEnds(center=(0.0, 0.0), point1=(r, 0.0), point2=(0.0, r))
    fiber_sketch.ArcByCenterEnds(center=(0.0, 0.0), point1=(0.0, r), point2=(-r, 0.0))
    fiber_sketch.ArcByCenterEnds(center=(0.0, 0.0), point1=(-r, 0.0), point2=(0.0, -r))
    fiber_sketch.ArcByCenterEnds(center=(0.0, 0.0), point1=(0.0, -r), point2=(r, 0.0))

    matrix_part = model.Part(name='Matrix', dimensionality=THREE_D, type=DEFORMABLE_BODY)
    matrix_part.BaseSolidSweep(sketch=matrix_sketch, path=path_sketch)
    
    fiber_part = model.Part(name='Fiber', dimensionality=THREE_D, type=DEFORMABLE_BODY)
    fiber_part.BaseSolidSweep(sketch=fiber_sketch, path=path_sketch)

    matrix_part.SectionAssignment(region=matrix_part.Set(cells=matrix_part.cells, name='All_Matrix'), sectionName='Matrix_Section')
    fiber_part.SectionAssignment(region=fiber_part.Set(cells=fiber_part.cells, name='All_Fiber'), sectionName='Fiber_Section')

    # ---------------------------------------------------------
    # 5. BOOLEAN MERGE & SEGMENTATION
    # ---------------------------------------------------------
    rootAssembly = model.rootAssembly
    inst_m = rootAssembly.Instance(name='Matrix-1', part=matrix_part, dependent=ON)
    inst_f = rootAssembly.Instance(name='Fiber-1', part=fiber_part, dependent=ON)
    
    comp_part = rootAssembly.InstanceFromBooleanMerge(name='Composite', 
        instances=(inst_m, inst_f), keepIntersections=ON, originalInstances=DELETE, domain=GEOMETRY).part

    planes = []
    for i in range(1, num_segs):
        x_val = i * seg_length
        d_plane = comp_part.DatumPlaneByPrincipalPlane(principalPlane=YZPLANE, offset=x_val)
        planes.append(comp_part.datums[d_plane.id])

    for plane in planes:
        try:
            comp_part.PartitionCellByDatumPlane(datumPlane=plane, cells=comp_part.cells)
        except:
            pass 

    # ---------------------------------------------------------
    # 6. EXTERNAL FACE SETS
    # ---------------------------------------------------------
    tol = 1e-4
    front_faces, back_faces, left_faces, right_faces = [], [], [], [] 
    
    for f in comp_part.faces:
        x, y, z = f.pointOn[0]
        if abs(x - 0.0) < tol: left_faces.append(f)
        elif abs(x - L) < tol: right_faces.append(f)
        elif abs(z - a/2.0) < tol: front_faces.append(f)
        elif abs(z - (-a/2.0)) < tol: back_faces.append(f)
    
    if left_faces: comp_part.Set(faces=part.FaceArray(faces=left_faces), name='End_X_0')
    if right_faces: comp_part.Set(faces=part.FaceArray(faces=right_faces), name='End_X_L')
    if front_faces: comp_part.Set(faces=part.FaceArray(faces=front_faces), name='Lateral_Z_Pos')
    if back_faces: comp_part.Set(faces=part.FaceArray(faces=back_faces), name='Lateral_Z_Neg')

    # ---------------------------------------------------------
    # 7. MESHING (ROBUST VECTOR SORTING)
    # ---------------------------------------------------------
    trans_size = a / 12.0 
    trans_edges, long_edges = [], []
    
    # Sort edges safely by checking if the vertices share an X coordinate
    for e in comp_part.edges:
        v_indices = e.getVertices()
        v1 = comp_part.vertices[v_indices[0]].pointOn[0]
        v2 = comp_part.vertices[v_indices[1]].pointOn[0]
        dx = abs(v1[0] - v2[0])
        
        if dx < 1e-4:
            trans_edges.append(e)
        else:
            long_edges.append(e)

    if trans_edges:
        comp_part.seedEdgeBySize(edges=part.EdgeArray(edges=trans_edges), size=trans_size, deviationFactor=0)
    if long_edges:
        comp_part.seedEdgeByNumber(edges=part.EdgeArray(edges=long_edges), number=1, constraint=FIXED)
    
    comp_part.setMeshControls(regions=comp_part.cells, technique=SWEEP, algorithm=ADVANCING_FRONT)
    elemType = mesh.ElemType(elemCode=C3D8R, elemLibrary=STANDARD)
    comp_part.setElementType(regions=(comp_part.cells,), elemTypes=(elemType,))
    comp_part.generateMesh()

    # ---------------------------------------------------------
    # 8. SHIFTED PERIODIC BOUNDARY CONDITIONS
    # ---------------------------------------------------------
    rootAssembly.Instance(name='Composite-1', part=comp_part, dependent=ON)
    inst = rootAssembly.instances['Composite-1']

    top_f, bot_f = [], []
    for f in comp_part.faces:
        x, y, z = f.pointOn[0]
        y_center = L * (phi_rad / math.pi) * (1.0 - math.cos(math.pi * x / L))
        if abs(y - (y_center + a/2.0)) < 1e-4: top_f.append(f)
        elif abs(y - (y_center - a/2.0)) < 1e-4: bot_f.append(f)

    comp_part.Set(faces=part.FaceArray(faces=top_f), name='Set_Y_Pos')
    comp_part.Set(faces=part.FaceArray(faces=bot_f), name='Set_Y_Neg')

    y_pos_nodes_raw = comp_part.sets['Set_Y_Pos'].nodes
    y_neg_nodes_raw = comp_part.sets['Set_Y_Neg'].nodes
    
    y_pos_nodes = [n for n in y_pos_nodes_raw if 1e-4 < n.coordinates[0] < (L - 1e-4)]
    y_neg_nodes = [n for n in y_neg_nodes_raw if 1e-4 < n.coordinates[0] < (L - 1e-4)]
    
    match_count_y = 0
    tol_match = 1e-4 
    
    for np in y_pos_nodes:
        xp, yp, zp = np.coordinates
        target_xn = xp + shift_x
        
        if target_xn > (L - 1e-4):
            continue
            
        best_match = None
        min_dist = 9999.0
        
        for nn in y_neg_nodes:
            xn, yn, zn = nn.coordinates
            dist = math.sqrt((target_xn - xn)**2 + (zp - zn)**2)
            if dist < min_dist:
                min_dist = dist
                best_match = nn
                
        if min_dist < tol_match and best_match is not None:
            sp = 'Y_P_%d' % match_count_y
            sn = 'Y_N_%d' % match_count_y
            rootAssembly.Set(nodes=mesh.MeshNodeArray(nodes=[inst.nodes[np.label-1]]), name=sp)
            rootAssembly.Set(nodes=mesh.MeshNodeArray(nodes=[inst.nodes[best_match.label-1]]), name=sn)
            for d_idx in [1, 2, 3]:
                model.Equation(name='EqY_%d_D%d' % (match_count_y, d_idx), terms=((1.0, sp, d_idx), (-1.0, sn, d_idx)))
            match_count_y += 1

    print("--- SHIFTED Y-AXIS REPORT ---")
    print("Shift distance (Delta X): {:.6f}".format(shift_x))
    print("Successfully Paired: {} nodes.".format(match_count_y))

    # ---------------------------------------------------------
    # 9. LOCAL MATERIAL ORIENTATIONS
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
    # 10. STEP DEFINITION
    # ---------------------------------------------------------
    model.StaticRiksStep(name='Compression_Step', previous='Initial', 
                         nlgeom=ON, maxNumInc=10000, initialArcInc=0.01,       
                         minArcInc=1e-15, maxArcInc=0.05, maxLPF=1.0)               

    # ---------------------------------------------------------
    # 11. REFERENCE POINT & COUPLING
    # ---------------------------------------------------------
    y_end_center = L * (phi_rad / math.pi) * (1.0 - math.cos(math.pi * L / L))
    rp_feature = rootAssembly.ReferencePoint(point=(L + 0.01, y_end_center, 0.0))
    rp_key = rootAssembly.referencePoints.keys()[-1]
    rp_reg = rootAssembly.Set(referencePoints=(rootAssembly.referencePoints[rp_key],), name='RP_Load')

    end_L_nodes = inst.sets['End_X_L'].nodes
    set_end_L = rootAssembly.Set(nodes=end_L_nodes, name='AS_End_X_L')

    model.Coupling(name='Load_Coupling', controlPoint=rp_reg, surface=set_end_L, 
                   influenceRadius=WHOLE_SURFACE, couplingType=KINEMATIC, 
                   localCsys=None, u1=ON, u2=OFF, u3=OFF, ur1=OFF, ur2=OFF, ur3=OFF)

    model.HistoryOutputRequest(name='RF_Output', createStepName='Compression_Step', 
                               variables=('RF1', ), region=rp_reg)

    # ---------------------------------------------------------
    # 12. BOUNDARY CONDITIONS
    # ---------------------------------------------------------
    end_0_nodes = inst.sets['End_X_0'].nodes
    set_end_0 = rootAssembly.Set(nodes=end_0_nodes, name='AS_End_X_0')
    model.DisplacementBC(name='Fix_X0', createStepName='Initial', region=set_end_0, u1=0.0)

    node_pin = end_0_nodes[0]
    set_pin = rootAssembly.Set(nodes=mesh.MeshNodeArray(nodes=[inst.nodes[node_pin.label-1]]), name='AS_Pin_Node')
    model.DisplacementBC(name='Fix_RBM', createStepName='Initial', region=set_pin, u2=0.0, u3=0.0)

    model.DisplacementBC(name='Lock_RP_Unused_DOFs', createStepName='Initial', 
                         region=rp_reg, u2=0.0, u3=0.0, ur1=0.0, ur2=0.0, ur3=0.0)

    model.DisplacementBC(name='Plane_Strain_Z_Pos', createStepName='Initial', region=inst.sets['Lateral_Z_Pos'], u3=0.0)
    model.DisplacementBC(name='Plane_Strain_Z_Neg', createStepName='Initial', region=inst.sets['Lateral_Z_Neg'], u3=0.0)

    target_strain = -0.05 
    disp_u1 = target_strain * L
    model.DisplacementBC(name='Compress', createStepName='Compression_Step', region=rp_reg, u1=disp_u1)


    # ---------------------------------------------------------
    # 13. JOB CREATION (EXECUTION REMOVED)
    # ---------------------------------------------------------
    job_name = 'Sim_CircSq_{}deg_Beta{}'.format(angle_str, beta_str)
    mdb.Job(name=job_name, model=model_name, description='Beta sweep', 
            type=ANALYSIS, resultsFormat=ODB, numCpus=4, numDomains=4)
    
    print("  -> Model built and Job '%s' created." % job_name)
    
    # Return the job name to the master loop
    return job_name


# =========================================================
# MASTER EXECUTION LOOP (TWO-PHASE PARAMETRIC SWEEP)
# =========================================================
if __name__ == '__main__':
    phi_list = [5.0, 10.0]
    beta_list = [0.0, 10.0, 15.0, 20.0, 25.0, 30.0] 
    
    # Store the names of all the jobs we create
    queued_jobs = []
    total_models = len(phi_list) * len(beta_list)
    current_model = 1
    
    # ---------------------------------------------------------
    # PHASE 1: GENERATE ALL MODELS
    # ---------------------------------------------------------
    print("\n=======================================================")
    print(" PHASE 1: GENERATING ALL {} MODELS".format(total_models))
    print("=======================================================\n")
    
    for phi in phi_list:
        for beta in beta_list:
            print("Generating {} of {}: Phi = {} deg | Beta = {} deg".format(current_model, total_models, phi, beta))
            
            # Build the model and save the job name to our queue
            created_job_name = build_circular_square(phi_deg=phi, beta_deg=beta)
            queued_jobs.append(created_job_name)
            
            current_model += 1
            
    print("\nAll {} models successfully generated!".format(total_models))
    
    # OPTIONAL BUT RECOMMENDED: Save the database before running
    # mdb.saveAs(pathName='Beta_Sweep_Master_Database.cae')
    
    # ---------------------------------------------------------
    # PHASE 2: EXECUTE ALL JOBS SEQUENTIALLY
    # ---------------------------------------------------------
    print("\n=======================================================")
    print(" PHASE 2: EXECUTING ALL JOBS")
    print("=======================================================\n")
    
    for i, job_name in enumerate(queued_jobs):
        print("Submitting Job {} of {}: '{}'...".format(i + 1, total_models, job_name))
        
        # Submit the job
        mdb.jobs[job_name].submit()
        
        # Wait for it to finish completely before starting the next one 
        # (This prevents Abaqus from crashing your CPU by running 36 jobs at once)
        mdb.jobs[job_name].waitForCompletion()
        
        print("  -> Finished '{}'!".format(job_name))
        
    print("\n=======================================================")
    print(" SWEEP COMPLETE: All {} models generated and simulated!".format(total_models))
    print("=======================================================")