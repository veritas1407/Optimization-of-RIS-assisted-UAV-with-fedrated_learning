# RIS-assisted drones with federated learning

Three drones collect data from 24 ground sensors in a 500 m city area. Six of the sensors sit in a
courtyard whose buildings block their signal. A reconfigurable intelligent surface (RIS), a 1 m panel
of 256 tiny reflectors, bounces that signal over the roofs to the drones. This repository simulates the
whole system, trains the drones' flight policy with multi-agent reinforcement learning (MAPPO), and
trains it across many city areas with federated learning so raw flight data never leaves an area.

[![Still from the film: the rooftop panel reflects a signal to a drone](media/film/cover.png)](media/film/ris-uav-film.mp4)

*Click for the 52 s film. Drone paths, links and counters replay one recorded mission.*

## What we found

All numbers are simulated: 5 training seeds, 60 to 100 test missions, ± is a 95 % confidence interval.

| Question | Answer |
|---|---|
| Does the panel reach blocked sensors? | Yes. Courtyard data collected rises from **70 % to 81 %** (+11 ± 10 points) with learned flight |
| From where can a drone serve a courtyard sensor in time? | **3 %** of the area without the panel, **90 %** with it |
| Does the panel save energy? | A little: **+3.6 ± 3.1 %** bits per joule |
| Do building materials matter? | Yes. The harder the wall is to penetrate, the more the panel helps (table below) |
| Does federated learning help? | Yes, across different city areas: **+7.2 ± 1.2 %** on 8 unseen areas compared with each area learning alone, and level with pooling all raw data |
| Does learned flight beat good rules? | Not yet. It is 15 % better than flying straight, but 6 % below a tuned rule-based planner with the same information |
| Should a fourth drone carry the panel? | No. Its flight energy lowered efficiency by 38 % (tested with the original scheduler only) |

### 5G and wall materials

Learned flight at 3.5 GHz, a common 5G band. Policies were trained on the default scene and not retrained.

| Wall | Loss on a blocked link | Courtyard data, no panel | With panel | Gain (points) |
|---|---|---|---|---|
| Glass | 5 dB | 81 % | 87 % | +6 ± 7 (within noise) |
| Wood | 11 dB | 73 % | 83 % | +11 ± 8 |
| Concrete | 38 dB | 56 % | 74 % | +18 ± 12 |
| Coated glass | 45 dB | 55 % | 73 % | +18 ± 14 |

At 0.7 GHz the signal passes concrete far more easily, and the panel made no measurable difference there.
Wall losses follow 3GPP TR 38.901.

### If you saw our earlier numbers

We used to report +12.8 % energy efficiency for the panel. That came mostly from a scheduling flaw: drones
always listened to the most urgent sensor, even over a nearly dead link, which hurt the no-panel case most.
Serving the sensor that can deliver the most data (`sched="bits"`) raises learned flight by 15 % and shrinks
the panel's share. Details are in [`docs/v9_results.md`](docs/v9_results.md).

## Try it

```bash
pip install -r requirements_v9.txt
python -m pytest v9/tests -q
```

Fly the trained policy with and without the panel, for a wall material and carrier frequency you choose:

```bash
python -m v9.scenarios --band 3.5 --material concrete --policy ctde --seed 0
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
| `media/` | The film, its source, and stills |
| `video3d/` | Source of an earlier 146 s explainer. Its numbers use the original scheduler |
| `ris_uav_mappo_v4.py` to `v8.py` | Earlier versions, kept for history. Their results are **not valid**; [the audit](docs/analysis/01-technical-audit.md) says why. The old README is [here](docs/README_v8_legacy.md) |

## Authors

Pratyaksh Agrawal and Vibhu Bharadwaj, B.Tech project.

The starting point was the system model of Jiang et al., "RIS-Assisted UAV-Enabled IoT Network,"
*IEEE Internet of Things Journal*, vol. 12, no. 20, 2025.

## License

[MIT](LICENSE)
