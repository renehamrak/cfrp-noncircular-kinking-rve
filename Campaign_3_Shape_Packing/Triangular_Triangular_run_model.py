import sys
import os

# Add the parent directory to sys.path so we can import shared_abaqus_utils
try:
    script_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    cwd = os.getcwd()
    if os.path.basename(cwd) == 'Triangular_Triangular':
        script_dir = cwd
    else:
        script_dir = os.path.join(cwd, 'Triangular_Triangular')

os.chdir(script_dir)
parent_dir = os.path.abspath(os.path.join(script_dir, '..'))
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

import shared_abaqus_utils
if sys.version_info[0] >= 3:
    import importlib
    importlib.reload(shared_abaqus_utils)
else:
    reload(shared_abaqus_utils)

if __name__ == '__main__':
    target_pairs = [
        (0.5, 16.0),
        (1.0, 7.0),
        (1.5, 7.0),
        (2.0, 6.0),
        (2.5, 6.0),
        (3.0, 6.0)
    ]
    
    print("\n=======================================================")
    print(" GENERATING Triangular-Triangular MODEL SWEEP ({} PAIRS)".format(len(target_pairs)))
    print("=======================================================\n")
    
    for (phi, beta) in target_pairs:
        print(" -> Generating Model: Phi = {} deg | Beta = {} deg".format(phi, beta))
        shared_abaqus_utils.build_3d_misaligned_model(
            shape_name='Triangular',
            packing_name='Triangular',
            Vf=0.68,
            L_z=500.0,
            phi_deg=phi,
            beta_deg=beta,
            target_aspect_ratio=5.0,
            transverse_elem_size=1.0,
            num_squares=20,
            output_dir=script_dir
        )

