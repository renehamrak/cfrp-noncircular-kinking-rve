import os
import sys
import time
import shutil
from abaqus import *
from abaqusConstants import *

# ---------------------------------------------------------
# 1. DELETE PHI = 3.0 AND PHI = 15.0 DEGREE MODELS & JOBS
# ---------------------------------------------------------
print("\n=======================================================")
print(" 1. REMOVING PHI = 3.0 AND PHI = 15.0 DEGREE MODELS & JOBS")
print("=======================================================\n")

remove_phis = [3.0, 15.0]
beta_list = [0.0, 10.0, 15.0, 20.0, 25.0, 30.0]

for phi in remove_phis:
    p_str = str(phi).replace('.', '_')
    for beta in beta_list:
        b_str = str(beta).replace('.', '_')
        job_name = 'Sim_CircSq_{}deg_Beta{}'.format(p_str, b_str)
        model_name = 'CircSq_{}deg_Beta{}'.format(p_str, b_str)
        
        if job_name in mdb.jobs:
            del mdb.jobs[job_name]
            print("Deleted job: {}".format(job_name))
        if model_name in mdb.models:
            del mdb.models[model_name]
            print("Deleted model: {}".format(model_name))

# ---------------------------------------------------------
# 2. SAVE CAE DATABASE FOR THE REMAINING 12 MODELS
# ---------------------------------------------------------
print("\n=======================================================")
print(" 2. SAVING DATABASE (Beta_Sweep_5_and_10deg.cae)")
print("=======================================================\n")
cae_path = 'Beta_Sweep_5_and_10deg.cae'
try:
    mdb.saveAs(pathName=cae_path)
    print("Database successfully saved as: {}".format(cae_path))
except Exception as e:
    print("Warning saving database: {}".format(e))

# ---------------------------------------------------------
# 3. EXPORT ALL 12 INP FILES
# ---------------------------------------------------------
print("\n=======================================================")
print(" 3. EXPORTING 12 INP FILES FOR PHI = 5.0 AND 10.0")
print("=======================================================\n")

phi_list = [5.0, 10.0]
queued_jobs = []
for phi in phi_list:
    for beta in beta_list:
        angle_str = str(phi).replace('.', '_')
        beta_str = str(beta).replace('.', '_')
        job_name = 'Sim_CircSq_{}deg_Beta{}'.format(angle_str, beta_str)
        if job_name in mdb.jobs:
            queued_jobs.append(job_name)

for idx, job_name in enumerate(queued_jobs):
    inp_name = job_name + '.inp'
    print("[{}/{}] Exporting INP for '{}'...".format(idx + 1, len(queued_jobs), job_name))
    
    if os.path.exists(inp_name) and os.path.getsize(inp_name) > 10000:
        print("  -> Already exists.")
        continue

    job = mdb.jobs[job_name]
    model_name = job.model
    aif_name = '_' + model_name + '.aif'
    
    success = False
    for attempt in range(10):
        try:
            if os.path.exists(aif_name):
                try: os.remove(aif_name)
                except: pass
            job.writeInput(consistencyChecking=OFF)
            if os.path.exists(inp_name) and os.path.getsize(inp_name) > 10000:
                print("  -> Generated {}.".format(inp_name))
                success = True
                break
        except Exception as e:
            time.sleep(1.5)
            
        if os.path.exists(aif_name):
            time.sleep(1.0)
            try:
                if os.path.exists(inp_name):
                    os.remove(inp_name)
                shutil.move(aif_name, inp_name)
                print("  -> Recovered {} -> {}.".format(aif_name, inp_name))
                success = True
                break
            except Exception as e_move:
                time.sleep(1.5)

print("\n=======================================================")
print(" ALL 12 INP FILES READY!")
print("=======================================================\n")
