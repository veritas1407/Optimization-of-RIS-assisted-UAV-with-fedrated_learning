"""Re-score the saved heterogeneous-FL models on the 8 unseen areas with either scheduler (no retraining).

    python -m v9.recheck_fedhet fedavg_p0.5 0 bits
"""
import sys,json,re,torch,numpy as np
torch.set_num_threads(1)
from dataclasses import replace
from pathlib import Path
from v9.config import HET_TEST,hetero_area
from v9.multiarea import eval_on_areas
from v9.trainers import Learner,TrainConfig
from v9.env import RISUAVEnv
from v9.baselines import TEST_SEED_BASE
mode,seed,sched=sys.argv[1],sys.argv[2],sys.argv[3]
d=Path(f'results_v9/fedhet/{mode}/seed{seed}');cfgs=[replace(hetero_area(s),sched=sched) for s in HET_TEST]
a = Learner(RISUAVEnv(cfgs[0]),TrainConfig(algo='ctde')).actors[0];ee=[]
for f in sorted(d.glob('best_*.pt')):
    a.load_state_dict(torch.load(f));ee.append(eval_on_areas(a,cfgs,12,TEST_SEED_BASE,RISUAVEnv(cfgs[0]).lam)['ee'])
print(json.dumps(dict(mode=mode,seed=int(seed),sched=sched,ee=float(np.mean(ee)),saved=json.load(open(d/'test.json'))['test_ee'])),flush=True)
