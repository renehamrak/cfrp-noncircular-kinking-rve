from abaqus import *
from abaqusConstants import *
import part
import assembly
import mesh
import math
import os
import interaction
import step
import load
import job

def build_final_model(phi_deg, beta_deg):
    # ---------------------------------------------------------
    # 1. PARAMETERS & DYNAMIC MESH INITIALIZATION
    # ---------------------------------------------------------
    angle_str = str(phi_deg).replace('.', '_')
    beta_str = str(beta_deg).replace('.', '_')
    
    model_name = 'FinalModel_{}deg_Beta{}'.format(angle_str, beta_str)
    if model_name in mdb.models:
        del mdb.models[model_name]
    model = mdb.Model(name=model_name)
    
    Vf = 0.68
    d = 0.0072 
    r = d / 2.0
    L = 0.5   
    phi_rad = math.radians(phi_deg)
    beta_rad_max = math.radians(beta_deg)
    
    # Calculate square dimensions for 0.68 Vf
    a = math.sqrt((math.pi * r**2) / Vf)
    
    # ---------------------------------------------------------
    # ASPECT RATIO & 0.5 MICRON CONVERGENCE CONTROL
    # ---------------------------------------------------------
    target_aspect_ratio = 5.0
    transverse_elem_size = 0.0005  # 0.5 microns in mm (Based on Colleague's Convergence Study)
    
    # Dynamically calculate required seeds to hit 0.5 micron size
    transverse_seed_count = int(round(a / transverse_elem_size))
    
    # Calculate segments needed to hit AR = 5 based on the 0.5 micron transverse size
    target_seg_length = target_aspect_ratio * transverse_elem_size
    num_segs = max(10, int(round(L / target_seg_length)))
    seg_length = L / float(num_segs)
    
    print("Mesh Target: 0.5um Transverse | AR: {} | Seeds/Edge: {} | Segments: {}".format(
          target_aspect_ratio, transverse_seed_count, num_segs))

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
        print("WARNING: No plasticity data parsed. Adding simple arbitrary yield.")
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
    # 5. BOOLEAN MERGE
    # ---------------------------------------------------------
    rootAssembly = model.rootAssembly
    inst_m = rootAssembly.Instance(name='Matrix-1', part=matrix_part, dependent=ON)
    inst_f = rootAssembly.Instance(name='Fiber-1', part=fiber_part, dependent=ON)
    
    comp_part = rootAssembly.InstanceFromBooleanMerge(name='Composite', 
        instances=(inst_m, inst_f), keepIntersections=ON, originalInstances=DELETE, domain=GEOMETRY).part

    # ---------------------------------------------------------
    # 6. SEGMENTATION (APPLIED TO MERGED PART)
    # ---------------------------------------------------------
    planes = []
    for i in range(1, num_segs):
        x_bot = i * seg_length
        theta = get_local_beta(x_bot)
        x_top = x_bot - a * math.tan(theta)
        
        pt1 = (x_bot, -a/2.0, 0.0)
        pt2 = (x_bot, -a/2.0, 1.0)
        pt3 = (x_top, a/2.0, 0.0)
        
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
        elif abs(z - a/2.0) < tol: front_faces.append(f)
        elif abs(z - (-a/2.0)) < tol: back_faces.append(f)
    
    if left_faces: comp_part.Set(faces=part.FaceArray(faces=left_faces), name='End_X_0')
    if right_faces: comp_part.Set(faces=part.FaceArray(faces=right_faces), name='End_X_L')
    if front_faces: comp_part.Set(faces=part.FaceArray(faces=front_faces), name='Lateral_Z_Pos')
    if back_faces: comp_part.Set(faces=part.FaceArray(faces=back_faces), name='Lateral_Z_Neg')

    # ---------------------------------------------------------
    # 8. MESHING
    # ---------------------------------------------------------
    trans_outer, trans_inner, long_edges = [], [], []
    for e in comp_part.edges:
        v_indices = e.getVertices()
        v1 = comp_part.vertices[v_indices[0]].pointOn[0]
        v2 = comp_part.vertices[v_indices[1]].pointOn[0]
        
        dx = abs(v1[0] - v2[0])
        dy = abs(v1[1] - v2[1])
        dz = abs(v1[2] - v2[2])
        edge_len = math.sqrt(dx**2 + dy**2 + dz**2) + 1e-9
        
        if dx / edge_len > 0.75:
            long_edges.append(e)
        else:
            if edge_len > 0.85 * a:
                trans_outer.append(e)
            else:
                trans_inner.append(e)

    if trans_outer: comp_part.seedEdgeByNumber(edges=part.EdgeArray(edges=trans_outer), number=transverse_seed_count, constraint=FIXED)
    if trans_inner: comp_part.seedEdgeByNumber(edges=part.EdgeArray(edges=trans_inner), number=transverse_seed_count, constraint=FIXED)
    if long_edges: comp_part.seedEdgeByNumber(edges=part.EdgeArray(edges=long_edges), number=1, constraint=FIXED)
    
    comp_part.setMeshControls(regions=comp_part.cells, technique=SWEEP, algorithm=ADVANCING_FRONT)
    
    elemType = mesh.ElemType(elemCode=C3D8R, elemLibrary=STANDARD)
    comp_part.setElementType(regions=(comp_part.cells,), elemTypes=(elemType,))
    comp_part.generateMesh()

    # ---------------------------------------------------------
    # 9. SHIFTED PERIODIC BOUNDARY CONDITIONS (WITH DUMMY NODE)
    # ---------------------------------------------------------
    rootAssembly.Instance(name='Composite-1', part=comp_part, dependent=ON)
    inst = rootAssembly.instances['Composite-1']

    # Create a Dummy Node (Reference Point) to absorb the macroscopic strain/shear
    rp_y_coord = (L/2.0, a + 0.1, 0.0)
    rp_y_feature = rootAssembly.ReferencePoint(point=rp_y_coord)
    # Grab it strictly by its exact ID, NOT keys()[-1]
    rp_y_reg = rootAssembly.Set(referencePoints=(rootAssembly.referencePoints[rp_y_feature.id],), name='RP_Periodic_Y')

    top_f, bot_f = [], []
    for f in comp_part.faces:
        x, y, z = f.pointOn[0]
        y_center = L * (phi_rad / math.pi) * (1.0 - math.cos(math.pi * x / L))
        if abs(y - (y_center + a/2.0)) < 1e-4: top_f.append(f)
        elif abs(y - (y_center - a/2.0)) < 1e-4: bot_f.append(f)

    comp_part.Set(faces=part.FaceArray(faces=top_f), name='Set_Y_Pos')
    comp_part.Set(faces=part.FaceArray(faces=bot_f), name='Set_Y_Neg')

    y_pos_nodes = [n for n in inst.sets['Set_Y_Pos'].nodes]
    y_neg_nodes = [n for n in inst.sets['Set_Y_Neg'].nodes if 1e-4 < n.coordinates[0] < (L - 1e-4)]
    
    match_count_y = 0
    for nn in y_neg_nodes:
        xn, yn, zn = nn.coordinates
        
        theta = get_local_beta(xn)
        expected_xp = xn - a * math.tan(theta)
        
        if expected_xp < 1e-4 or expected_xp > (L - 1e-4): 
            continue
            
        best_match, min_dist = None, 9999.0
        
        for np in y_pos_nodes:
            xp, yp, zp = np.coordinates
            dist = math.sqrt((expected_xp - xp)**2 + (zn - zp)**2)
            if dist < min_dist:
                min_dist = dist
                best_match = np
                
        if min_dist < 1e-3 and best_match is not None:
            sp, sn = 'Y_P_%d' % match_count_y, 'Y_N_%d' % match_count_y
            rootAssembly.Set(nodes=mesh.MeshNodeArray(nodes=[inst.nodes[best_match.label-1]]), name=sp)
            rootAssembly.Set(nodes=mesh.MeshNodeArray(nodes=[inst.nodes[nn.label-1]]), name=sn)
            
            # The Dummy Node allows the top surface to move relative to the bottom uniformly (Poisson & Shear)
            for d_idx in [1, 2, 3]:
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
        y_face_center = L * (phi_rad / math.pi) * (1.0 - math.cos(math.pi * x_start / L))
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
    y_end_center = L * (phi_rad / math.pi) * (1.0 - math.cos(math.pi * L / L))
    rp_feature = rootAssembly.ReferencePoint(point=(L + 0.01, y_end_center, 0.0))
    # Grab it strictly by its exact ID, NOT keys()[-1]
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
    set_pin = rootAssembly.Set(nodes=mesh.MeshNodeArray(nodes=[inst.nodes[node_pin.label-1]]), name='AS_Pin_Node')
    model.DisplacementBC(name='Fix_RBM', createStepName='Initial', region=set_pin, u2=0.0, u3=0.0)

    # Re-locked u2=0.0 to prevent global bending and force localized kinking
    model.DisplacementBC(name='Lock_RP_Unused_DOFs', createStepName='Initial', 
                         region=rp_reg, u2=0.0, u3=0.0, ur1=0.0, ur2=0.0, ur3=0.0)

    model.DisplacementBC(name='Plane_Strain_Z_Pos', createStepName='Initial', region=inst.sets['Lateral_Z_Pos'], u3=0.0)
    model.DisplacementBC(name='Plane_Strain_Z_Neg', createStepName='Initial', region=inst.sets['Lateral_Z_Neg'], u3=0.0)

    # Lock the Dummy Node's macroscopic shear (u1) and out-of-plane (u3)
    # u2 is intentionally left UNSET to allow for vertical Poisson expansion!
    model.DisplacementBC(name='Lock_Macro_Shear', createStepName='Initial', 
                         region=rp_y_reg, u1=0.0, u3=0.0, ur1=0.0, ur2=0.0, ur3=0.0)

    target_strain = -0.03 
    disp_u1 = target_strain * L
    model.DisplacementBC(name='Compress', createStepName='Compression_Step', region=rp_reg, u1=disp_u1)

    # ---------------------------------------------------------
    # 14. JOB CREATION
    # ---------------------------------------------------------
    job_name = 'FinalModel_Remeshed_{}deg_Beta{}'.format(angle_str, beta_str)
    mdb.Job(name=job_name, model=model_name, description='Final run sweep', 
            type=ANALYSIS, resultsFormat=ODB, numCpus=4, numDomains=4)
            
    try:
        mdb.jobs[job_name].writeInput(consistencyChecking=OFF)
        print(" -> Generated INP file for {}".format(job_name))
    except Exception as e:
        pass
    
    return job_name

# =========================================================
# MASTER EXECUTION LOOP (HIGH-RESOLUTION TARGETED SWEEP)
# =========================================================
if __name__ == '__main__':
    
    # Define custom Beta sweeps for each individual Phi angle.
    # Adjust these arrays based on where you expect the new minimum to fall.
    target_sweep_matrix = {
        5.0: [7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0], # Expected around 10
        10.0: [12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0]    # Expected around 15   
    }
    
    queued_jobs = []
    
    # Calculate total models for the print statement
    total_models = sum([len(betas) for betas in target_sweep_matrix.values()])
    
    print("\n=======================================================")
    print(" GENERATING HIGH-RES MODEL SWEEP ({} MODELS)".format(total_models))
    print("=======================================================\n")
    
    # Iterate through the dictionary keys (phi) and their specific lists (beta)
    for phi, specific_beta_list in target_sweep_matrix.items():
        print(f"\n--- Starting sequence for Phi = {phi} deg ---")
        for beta in specific_beta_list:
            print(" -> Generating Model: Phi = {} deg | Beta = {} deg".format(phi, beta))
            queued_jobs.append(build_final_model(phi_deg=phi, beta_deg=beta))