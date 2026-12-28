# RIS-assisted drones with federated learning

Three drones collect data from 24 ground sensors in a 500 m city area. Six of the sensors sit in a
courtyard whose buildings block their signal. A reconfigurable intelligent surface (RIS), a 1 m panel
of 256 tiny reflectors, bounces that signal over the roofs to the drones. This repository simulates the
whole system, trains the drones' flight policy with multi-agent reinforcement learning (MAPPO), and
trains it across many city areas with federated learning so raw flight data never leaves an area.

> **Correction in progress.** The scheduler behind the published v9 results always serves the most urgent
> sensor, even over a nearly dead link. That wastes airtime, mostly when there is no panel, and overstates
> the panel's efficiency gain. A better rule is now available (`sched="bits"`). Policies are being retrained
> with it, and [`docs/v9_results.md`](docs/v9_results.md) still shows the original numbers.

## What we found

All numbers are simulated: 5 training seeds and 96–100 test missions. The policies were trained with the
original scheduler.

| Question | Answer |
|---|---|
| Does the panel reach blocked sensors? | Yes. Courtyard data delivered rises from **66 % to 81 %** with learned flight and the better scheduler (51 % to 70 % with the original one) |
| Does it save energy? | A little. About **+3 %** bits per joule with the better scheduler. The +12.8 % published earlier came mostly from the scheduling flaw |
| Where can a drone serve a courtyard sensor in time? | From **3.4 %** of the area without the panel, **90 %** with it |
| Does federated learning help? | Across 12 different city areas, **+9.7 %** on 8 unseen areas compared with each area learning alone, and level with pooling all raw data while using 13× less cross-area traffic. Original scheduler, being rechecked |
| Does it help three drones inside one area? | No. FedAvg and FedProx end 2 to 5 % below the same drones learning independently |
| Should a fourth drone carry the panel? | No. Its flight energy lowers efficiency by **38 %** (original scheduler) |
| Does learned flight beat good rules? | No. It is about 1 % below a tuned rule-based planner with the same information, and 6 % below one that sees everything (original scheduler) |

## Try it

```bash
pip install -r requirements_v9.txt
python -m pytest v9/tests -q
```

Fly the trained policy with and without the panel, for a wall material and carrier frequency you choose:

```bash
python -m v9.scenarios --band 3.5 --material concrete --policy ctde --seed 0 --sched urgent
```

Training, sweeps and figures are described in [`v9/README.md`](v9/README.md). One training run takes about
9 minutes on one CPU core; no GPU is needed.

## What you can change

| Setting | Options today |
|---|---|
| City layout | Built-in scene, or any number of generated areas (`config.random_area`, `config.hetero_area`) |
| Walls and band | Glass, wood, concrete, coated glass; 0.7 to 3.5 GHz (`v9/scenarios.py`) |
| Sensors | Count, position, data volume, power, wake windows |
| Panel | Size, phase bits, phase errors, channel-estimate errors, on a building or carried by a drone |
| Flight policy | Straight line, tuned rules, MAPPO, independent PPO |
| Training | FedAvg, FedProx, FedPer, partial participation, 8-bit and top-10 % compressed updates |

Not supported yet: several panels at once, moving obstacles, variable altitude, mmWave. The plan is in
[`docs/ROADMAP.md`](docs/ROADMAP.md).

## Where things are

| Path | Contents |
|---|---|
| `v9/` | Simulator, training code and tests |
| `results_v9/` | Every checkpoint, log and figure behind the results |
| [`docs/v9_explained.md`](docs/v9_explained.md) | The system explained from the ground up |
| [`docs/v9_results.md`](docs/v9_results.md) | Full results and limitations |
| `video3d/` | Source of the 146 s explainer video (original numbers) |
| `ris_uav_mappo_v4.py` to `v8.py` | Earlier versions, kept for history. Their results are **not valid**; [the audit](docs/analysis/01-technical-audit.md) says why. The old README is [here](docs/README_v8_legacy.md) |

## Authors

Pratyaksh Agrawal and Vibhu Bharadwaj, B.Tech project.

The starting point was the system model of Jiang et al., "RIS-Assisted UAV-Enabled IoT Network,"
*IEEE Internet of Things Journal*, vol. 12, no. 20, 2025.
