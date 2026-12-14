"""
run_extraction_circular.py

Batch extraction runner for the complete 32-model Circular Comparison Suite.
Runs parallel SMAPython workers to extract 3D interface meshes and traction
evolution fields (t_n, tau_s, tau_long, tau_circ, |t|) up to failure onset.
Generates data_circular/<model_id>.js and data_circular/manifest.js.
"""

import os
import re
import sys
import glob
import json
import time
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

SMAPYTHON = r'C:\ProgramData\DassaultSystemes\EstProducts\2025\win_b64\code\bin\SMAPython.exe'
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WORKER_SCRIPT = os.path.join(SCRIPT_DIR, 'extract_single_circular_odb.py')
DATA_DIR = os.path.join(SCRIPT_DIR, 'data_circular')
BASE_CIRC = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))

CIRC_DIRS = [
    {
        'dir': os.path.join(BASE_CIRC, 'Circular_Square', '3_Comparison_Model'),
        'packing': 'Square',
        'config': 'Y'
    },
    {
        'dir': os.path.join(BASE_CIRC, 'Circular_Diamond', '3_Comparison_Model'),
        'packing': 'Diamond',
        'config': 'Y'
    },
    {
        'dir': os.path.join(BASE_CIRC, 'Circular_Hexagonal', '3_Comparison_Model'),
        'packing': 'Hexagonal',
        'config': 'AUTO' # determined by filename (_Y_ vs _Z_)
    }
]

def parse_filename(fn):
    # e.g. Circ_Squa_P0_5_B16_0.odb or Circ_Hexa_Y_P0_5_B16_0.odb
    base = os.path.splitext(fn)[0]
    m_phi = re.search(r'P(\d+)_(\d+)', base)
    phi_deg = float(m_phi.group(1) + '.' + m_phi.group(2)) if m_phi else 0.5

    m_beta = re.search(r'B(\d+)_(\d+)', base)
    beta_deg = float(m_beta.group(1) + '.' + m_beta.group(2)) if m_beta else 16.0

    config = 'Z' if '_Z_' in base else 'Y'
    
    if 'Circ_Squa' in base:
        pack = 'Square'
        m_id = 'Circ_Squa_P' + str(phi_deg).replace('.', '_')
    elif 'Circ_Diam' in base:
        pack = 'Diamond'
        m_id = 'Circ_Diam_P' + str(phi_deg).replace('.', '_')
    elif 'Circ_Hexa' in base:
        pack = 'Hexagonal'
        m_id = 'Circ_Hexa_{}_P{}'.format(config, str(phi_deg).replace('.', '_'))
    else:
        pack = 'Circular'
        m_id = base

    return m_id, pack, config, phi_deg, beta_deg

def process_model(model_info):
    m_id = model_info['model_id']
    odb_path = model_info['odb_path']
    out_js = os.path.join(DATA_DIR, m_id + '.js')
    
    # Check if already extracted and valid
    if os.path.exists(out_js) and os.path.getsize(out_js) > 500000:
        print("[SKIP] {} already extracted ({:.2f} MB)".format(m_id, os.path.getsize(out_js)/(1024*1024)))
        return {'status': 'skipped', 'model_id': m_id, 'out_js': out_js}

    cmd = [
        SMAPYTHON,
        WORKER_SCRIPT,
        odb_path,
        m_id,
        model_info['packing'],
        model_info['config'],
        str(model_info['phi_deg']),
        str(model_info['beta_deg']),
        out_js,
        '26'
    ]
    
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out, err = proc.communicate()
    dt = time.time() - t0
    
    if proc.returncode != 0:
        print("[ERROR] Failed to extract {}: \n{}".format(m_id, err.decode(errors='ignore')))
        return {'status': 'error', 'model_id': m_id, 'error': err.decode(errors='ignore')}
        
    print("[DONE] Extracted {} in {:.1f} s ({:.2f} MB)".format(m_id, dt, os.path.getsize(out_js)/(1024*1024)))
    return {'status': 'success', 'model_id': m_id, 'out_js': out_js, 'time': dt}

def main():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)

    all_models = []
    for entry in CIRC_DIRS:
        d = entry['dir']
        odbs = sorted(glob.glob(os.path.join(d, '*.odb')))
        for o in odbs:
            fn = os.path.basename(o)
            m_id, pack, cfg, phi, beta = parse_filename(fn)
            if entry['config'] != 'AUTO':
                cfg = entry['config']
            all_models.append({
                'odb_path': o,
                'model_id': m_id,
                'packing': pack,
                'config': cfg,
                'phi_deg': phi,
                'beta_deg': beta,
                'filename': fn
            })

    print("Found {} circular models across 4 packings/orientations.".format(len(all_models)))
    print("Launching parallel extraction with 4 workers...")
    
    t_start = time.time()
    results = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(process_model, m): m for m in all_models}
        for f in as_completed(futures):
            res = f.result()
            results.append(res)

    print("="*70)
    print("Circular extraction completed in {:.1f} s".format(time.time() - t_start))
    print("="*70)

    # Build manifest
    manifest = []
    for m in all_models:
        m_id = m['model_id']
        out_js = os.path.join(DATA_DIR, m_id + '.js')
        entry_meta = {
            'model_id': m_id,
            'packing': m['packing'],
            'config': m['config'],
            'phi_deg': m['phi_deg'],
            'beta_deg': m['beta_deg'],
            'file': 'data_circular/{}.js'.format(m_id),
            'available': os.path.exists(out_js) and os.path.getsize(out_js) > 1000
        }
        manifest.append(entry_meta)

    manifest_path = os.path.join(DATA_DIR, 'manifest.js')
    with open(manifest_path, 'w') as f:
        f.write("window.CIRCULAR_MANIFEST = " + json.dumps(manifest, indent=2) + ";\n")
    print("Wrote manifest to: {}".format(manifest_path))

if __name__ == '__main__':
    main()

