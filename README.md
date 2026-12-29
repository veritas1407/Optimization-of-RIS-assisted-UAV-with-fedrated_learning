# RIS-assisted drones with federated learning

Three drones collect data from 24 ground sensors in a 500 m city area. Six of the sensors sit in a
courtyard whose buildings block their signal. A reconfigurable intelligent surface (RIS), a 1 m panel
of 256 tiny reflectors, bounces that signal over the roofs to the drones. This repository simulates the
whole system, trains the drones' flight policy with multi-agent reinforcement learning (MAPPO), and
trains it across many city areas with federated learning so raw flight data never leaves an area.

[![Still from the film: the rooftop panel reflects a signal to a drone](media/film/cover.png)](media/film/ris-uav-film.mp4)

*Click for the 52 s film. Drone paths, links and counters replay one recorded mission.*

## New: any scenario, any team size

[`v10/`](v10/README.md) generalises the project from one city block to almost any situation. A scenario is one
JSON file: 1 to 10 drones, up to 80 sensors, any number of panels and buildings, concrete to coated glass,
0.7 to 28 GHz, indoor and moving sensors, wind, batteries, no-fly zones.

[![Four drones among towers up to 160 m high](media/v10/high-rise.jpg)](v10/README.md)

- **It beats the tuned rule-based planner**, which v9 did not: **+6.0 %** bits per joule [5.2, 6.8] on 240
  unseen scenarios. The drones simulate a few changes of plan, proposed by a neural network, before
  choosing one. Most of the gain comes from that look-ahead; the network adds 1.4 %.
- **It works beyond its training.** With 7 to 10 drones, after training on 1 to 6, it stays 1.7 % ahead [1.2, 2.2].
- **Panels help most where sensors are indoors:** +10.8 % [7.4, 14.7] on campuses with panels in the
  walls, +4.9 % [3.6, 6.4] over all kinds of place.
- **Where a panel hangs is now computed, not guessed.** `python -m v10 place` searches walls, roofs and angles.
  Tested against alternatives, a storage box with a small antenna array helps the drones more than a panel does.
  [`docs/ris_panel.md`](docs/ris_panel.md) explains how panels work, how to place them and when to use something else.
- **Federated learning matters less here than in v9.** Eight areas with different team sizes can share one
  network, but it flies only about 0.5 % better than learning alone, because every area starts from a good planner.

```bash
pip install -r requirements_v10.txt
```

```bash
python -m v10 view campus-5g --policy look-ahead
```

The second command writes a 3D replay you can open in any browser. The rest of this page describes v9, the
detailed study of one city block, whose numbers can't be compared with v10's.

## What we found (v9)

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

## Try v9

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

## What you can change in v9

| Setting | Options today |
|---|---|
| City layout | Built-in scene, or any number of generated areas (`config.random_area`, `config.hetero_area`) |
| Walls and band | Glass, wood, concrete, coated glass; 0.7 to 3.5 GHz (`v9/scenarios.py`) |
| Sensors | Count, position, data volume, power, wake windows |
| Panel | Size, phase bits, phase errors, channel-estimate errors, on a building or carried by a drone |
| Flight policy | Straight line, tuned rules, MAPPO, independent PPO |
| Training | FedAvg, FedProx, FedPer, partial participation, 8-bit and top-10 % compressed updates |

Several panels, variable altitude, moving sensors and mmWave are in [`v10/`](v10/README.md). What comes next is
in [`docs/ROADMAP.md`](docs/ROADMAP.md).

## Where things are

| Path | Contents |
|---|---|
| [`v10/`](v10/README.md) | The general version: any scenario, any team size |
| `results_v10/` | Its test results |
| `v9/` | Simulator, training code and tests for one city block |
| `results_v9/` | Every checkpoint, log and figure behind the results |
| [`docs/v9_explained.md`](docs/v9_explained.md) | The system explained from the ground up |
| [`docs/v9_results.md`](docs/v9_results.md) | Full results and limitations |
| `media/` | The film, its source, stills, and a 3D replay from v10 |
| `video3d/` | Source of an earlier 146 s explainer. Its numbers use the original scheduler |
| `ris_uav_mappo_v4.py` to `v8.py` | Earlier versions, kept for history. Their results are **not valid**; [the audit](docs/analysis/01-technical-audit.md) says why. The old README is [here](docs/README_v8_legacy.md) |

## Authors

Pratyaksh Agrawal and Vibhu Bharadwaj, B.Tech project.

The starting point was the system model of Jiang et al., "RIS-Assisted UAV-Enabled IoT Network,"
*IEEE Internet of Things Journal*, vol. 12, no. 20, 2025.

## License

[MIT](LICENSE)
