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
# 3. QUEUE JOBS FOR PHI = 5.0 AND 10.0
# ---------------------------------------------------------
active_phis = [5.0, 10.0]
queued_jobs = []
for phi in active_phis:
    for beta in beta_list:
        angle_str = str(phi).replace('.', '_')
        beta_str = str(beta).replace('.', '_')
        job_name = 'Sim_CircSq_{}deg_Beta{}'.format(angle_str, beta_str)
        if job_name in mdb.jobs:
            queued_jobs.append(job_name)
        else:
            print("WARNING: Job '{}' not found in mdb.jobs!".format(job_name))

print("\nQueued {} jobs to run: {}".format(len(queued_jobs), queued_jobs))

# ---------------------------------------------------------
# 4. ROBUST INP EXPORT & SEQUENTIAL EXECUTION
# ---------------------------------------------------------
print("\n=======================================================")
print(" 3. EXECUTING 12 SIMULATION JOBS SEQUENTIALLY")
print("=======================================================\n")

for i, job_name in enumerate(queued_jobs):
    print("-------------------------------------------------------")
    print("Job {} of {}: '{}'".format(i + 1, len(queued_jobs), job_name))
    print("-------------------------------------------------------")
    
    # Check if ODB already exists and is complete
    odb_name = job_name + '.odb'
    lck_name = job_name + '.lck'
    if os.path.exists(odb_name) and not os.path.exists(lck_name):
        print("  -> ODB {} already exists, skipping.".format(odb_name))
        continue

    job = mdb.jobs[job_name]
    model_name = job.model
    inp_name = job_name + '.inp'
    aif_name = '_' + model_name + '.aif'
    
    # Safe writeInput with Windows retry
    if not os.path.exists(inp_name):
        print("  -> Generating INP file...")
        for attempt in range(10):
            try:
                if os.path.exists(aif_name):
                    try: os.remove(aif_name)
                    except: pass
                job.writeInput(consistencyChecking=OFF)
                if os.path.exists(inp_name):
                    break
            except Exception as e:
                time.sleep(1.5)
            if os.path.exists(aif_name):
                time.sleep(1.0)
                try:
                    shutil.move(aif_name, inp_name)
                    break
                except:
                    time.sleep(1.5)
                    
    # Submit job
    print("  -> Submitting job '{}'...".format(job_name))
    submitted = False
    for attempt in range(5):
        try:
            job.submit()
            submitted = True
            break
        except Exception as e_sub:
            print("  -> Submit attempt {} failed: {}. Retrying in 2s...".format(attempt + 1, e_sub))
            time.sleep(2.0)
            
    if submitted:
        print("  -> Waiting for '{}' to complete...".format(job_name))
        job.waitForCompletion()
        print("  -> Finished '{}'!".format(job_name))
    else:
        print("  -> ERROR: Failed to submit '{}'".format(job_name))

print("\n=======================================================")
print(" ALL 12 MODELS FINISHED SIMULATION!")
print("=======================================================\n")
