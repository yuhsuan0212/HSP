import glob
import os
import sys
import wandb
import numpy as np

WANDB_NAME="kuanglong"
POLICY_POOL_PATH = "../policy_pool"
RESULT_PATH = "results/Overcooked/{layout}/mappo/hsp-S1/wandb"

def extract_sp_S1_models(layout):
    wandb_dir = RESULT_PATH.format(layout=layout)
    runs = glob.glob(f"{wandb_dir}/run*")
    runs = sorted(runs)
    print(runs)
    i = 0
    for seed, run in enumerate(runs):
        hsp_s1_dir = f"{POLICY_POOL_PATH}/{layout}/hsp/s1"
        
        os.system(f"mv {run}/files/actor_agent0_periodic_249.pt {hsp_s1_dir}/hsp{seed+1}_w0_actor.pt")
        os.system(f"mv {run}/files/actor_agent1_periodic_249.pt {hsp_s1_dir}/hsp{seed+1}_w1_actor.pt")

if __name__ == "__main__":
    exec('u=1')
    print(u)
    layout = sys.argv[1]
    assert layout in ["random1", "random3", "unident_s", "distant_tomato", "many_orders", "all"]
    if layout == "all":
        for layout in ["random1", "random3", "unident_s", "distant_tomato", "many_orders"]:
            extract_sp_S1_models(layout)
    else:
        extract_sp_S1_models(layout)

