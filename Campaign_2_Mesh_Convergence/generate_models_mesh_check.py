# ==============================================================================
# 0_Model_Preprocessing: Generate All 7 Model Families at (Phi=10.0, Beta=12.0)
# Saves all models into a single unified CAE database: Models_Mesh_Check.cae
# Usage in Abaqus: abaqus cae noGUI=generate_models_mesh_check.py
# ==============================================================================
import os
import sys

try:
    from abaqus import mdb
except ImportError:
    pass

try:
    script_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    script_dir = os.getcwd()

os.chdir(script_dir)

# Add workspace root to sys.path to access shared_abaqus_utils
ws_root = os.path.abspath(os.path.join(script_dir, '..'))
if ws_root not in sys.path:
    sys.path.insert(0, ws_root)

import shared_abaqus_utils
if sys.version_info[0] >= 3:
    import importlib
    importlib.reload(shared_abaqus_utils)
else:
    reload(shared_abaqus_utils)

if __name__ == '__main__':
    phi_val = 10.0
    beta_val = 12.0
    
    # Unified Rev4 Discretization
    # Transverse seed: 0.32 um (0.00032 mm for circular)
    # Longitudinal AR: 5.0 (graded from AR=10 at ends down to AR=5 in kink band)
    transverse_seed_nc = 0.32       # um
    transverse_seed_circ = 0.00032   # mm (0.32 um)
    target_ar = 5.0
    
    print("\n================================================================================")
    print(" PREPROCESSING: GENERATING ALL 7 MODEL FAMILIES AT (Phi={}, Beta={})".format(phi_val, beta_val))
    print(" Unified Discretization: Transverse Seed = 0.32 um | Longitudinal AR = 10 -> 5 -> 10")
    print(" Output Directory: {}".format(script_dir))
    print("================================================================================\n")

    generated_models = []

    # -------------------------------------------------------------------------
    # 1. NON-CIRCULAR MODELS (Asymmetric: generate both Y and Z directions)
    # -------------------------------------------------------------------------
    nc_families = [
        ('Triangular', 'Triangular'),
        ('Triangular', 'Hexagonal'),
        ('Trilobal', 'Hexagonal'),
        ('Trilobal', 'Triangular')
    ]
    
    for shape, packing in nc_families:
        print("\n>>> Building Non-Circular: {} {} (Directions: Y & Z)...".format(shape, packing))
        jobs = shared_abaqus_utils.build_3d_misaligned_model(
            shape_name=shape,
            packing_name=packing,
            Vf=0.68,
            L_z=500.0,
            phi_deg=phi_val,
            beta_deg=beta_val,
            target_aspect_ratio=target_ar,
            transverse_elem_size=transverse_seed_nc,
            directions=['Y', 'Z'],
            num_cpus=4,
            submit_jobs=False,
            output_dir=script_dir
        )
        if jobs:
            generated_models.extend(jobs)
            for j in jobs:
                print("    - Model created: {}".format(j))

    # -------------------------------------------------------------------------
    # 2. CIRCULAR MODELS
    # -------------------------------------------------------------------------
    # Square (Symmetric)
    print("\n>>> Building Circular: Square...")
    job_sq = shared_abaqus_utils.build_circular_model(
        packing_name='Square',
        phi_deg=phi_val,
        beta_deg=beta_val,
        target_aspect_ratio=target_ar,
        transverse_elem_size=transverse_seed_circ,
        output_dir=script_dir
    )
    generated_models.append(job_sq)
    print("    - Model created: {}".format(job_sq))

    # Hexagonal (Asymmetric: generate both Y and Z configurations)
    print("\n>>> Building Circular: Hexagonal (Y)...")
    job_hex_y = shared_abaqus_utils.build_circular_model(
        packing_name='Hexagonal',
        phi_deg=phi_val,
        beta_deg=beta_val,
        config='Y',
        target_aspect_ratio=target_ar,
        transverse_elem_size=transverse_seed_circ,
        output_dir=script_dir
    )
    generated_models.append(job_hex_y)
    print("    - Model created: {}".format(job_hex_y))

    print("\n>>> Building Circular: Hexagonal (Z)...")
    job_hex_z = shared_abaqus_utils.build_circular_model(
        packing_name='Hexagonal',
        phi_deg=phi_val,
        beta_deg=beta_val,
        config='Z',
        target_aspect_ratio=target_ar,
        transverse_elem_size=transverse_seed_circ,
        output_dir=script_dir
    )
    generated_models.append(job_hex_z)
    print("    - Model created: {}".format(job_hex_z))

    # Diamond (Symmetric)
    print("\n>>> Building Circular: Diamond...")
    job_dia = shared_abaqus_utils.build_circular_model(
        packing_name='Diamond',
        phi_deg=phi_val,
        beta_deg=beta_val,
        target_aspect_ratio=target_ar,
        transverse_elem_size=transverse_seed_circ,
        output_dir=script_dir
    )
    generated_models.append(job_dia)
    print("    - Model created: {}".format(job_dia))

    # -------------------------------------------------------------------------
    # 3. SAVE ALL MODELS INTO UNIFIED CAE DATABASE: Models_Mesh_Check.cae
    # -------------------------------------------------------------------------
    unified_cae_path = os.path.abspath(os.path.join(script_dir, 'Models_Mesh_Check.cae'))
    try:
        mdb.saveAs(pathName=unified_cae_path)
        print("\n================================================================================")
        print("[SUCCESS] ALL {} MODELS SAVED TO UNIFIED CAE:".format(len(generated_models)))
        print("  -> {}".format(unified_cae_path))
        print("================================================================================\n")
    except Exception as e:
        print("Notice: Primary CAE locked (likely open in Abaqus GUI): {}".format(e))
        alt_path = os.path.abspath(os.path.join(script_dir, 'Models_Mesh_Check_Updated.cae'))
        try:
            mdb.saveAs(pathName=alt_path)
            print("Saved updated models to: {}".format(alt_path))
        except Exception as e2:
            print("Fallback save error: {}".format(e2))

    # Clean up intermediate individual .cae/.jnl files
    for item in os.listdir(script_dir):
        if (item.endswith('.cae') or item.endswith('.jnl')) and item not in ['Models_Mesh_Check.cae', 'Models_Mesh_Check_Updated.cae']:
            try:
                os.remove(os.path.join(script_dir, item))
            except Exception:
                pass

    print("Generated models in Models_Mesh_Check.cae:")
    for m in generated_models:
        print("  * {}".format(m))
