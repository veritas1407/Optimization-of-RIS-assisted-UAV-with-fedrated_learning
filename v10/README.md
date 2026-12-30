# v10: any scenario, any team size

> [v11](../v11/README.md) checked this version and found loopholes in flight and radio ([list](../docs/audit_v10.md)). The simulator here is unchanged so that
> its numbers can be reproduced, but take v11's for conclusions about panels.

One simulator and one flight policy for many situations: 1 to 10 drones, up to 80 sensors, any number of
buildings and panels, 0.7 to 28 GHz. A scenario is one JSON file.

![Four drones among towers up to 160 m high](../media/v10/high-rise.jpg)

*A replay made with `python -m v10 view high-rise --policy look-ahead`. Download
[`media/v10/high-rise.html`](../media/v10/high-rise.html) and open it to turn, zoom and play it.*

## Quick start

```bash
pip install -r requirements_v10.txt
```

```bash
python -m v10 run campus-5g --policy straight planner look-ahead --without-panels
```

```bash
python -m v10 view campus-5g --policy look-ahead
```

| Command | What it does |
|---|---|
| `list` | Shows the eight scenarios that come with the project |
| `run` | Flies a scenario many times and prints averages, optionally also without its panels |
| `view` | Writes one mission as a 3D replay, a single HTML file that works offline |
| `new` | Makes a random scenario file to edit |
| `map` | Makes a scenario from an OpenStreetMap or GeoJSON file |
| `place` | Finds the best walls or roofs and angles for a scenario's panels |
| `check` | Checks scenario files and says what is wrong |
| `tune`, `train`, `test` | Repeat the tuning, training and full test |

## What a scenario can contain

| Part | Options |
|---|---|
| Buildings | Any number, turned at any angle, of concrete, wood, glass or coated glass |
| Panels | Any number, any size and tilt; reflecting, or in a wall passing signals through; 1-bit, 2-bit or continuous phases |
| Sensors | On the ground, indoors or moving; data, power and waking hours per group |
| Drones | Number, speed, climb, height range, spacing, battery, sensors served at once |
| Surroundings | Wind, no-fly zones, start and landing place |
| Radio | Carrier frequency, bandwidth, noise, antenna gain |

Ready-made: `courtyard`, `campus-5g`, `high-rise`, `warehouse`, `disaster-area`, `mmwave-plaza` (28 GHz),
`moving-vehicles` and `large-fleet` (8 drones, 80 sensors, 25 buildings, 4 panels).

## How the drones decide

1. **Planner.** Simple rules give each drone a target sensor: much data left, near, awake, hard to serve
   from here. No two drones take the same one. The rules are tuned on 100 validation scenarios.
2. **Network.** It proposes changes to that plan: another target, or flying lower, faster or wider, or
   holding position. It uses attention over sensors, drones, panels and obstacles, so their number does not matter.
3. **Look-ahead.** Every third slot the team simulates the rest of the mission with the network's eight best
   proposals and adopts one only if the forecast improves. The forecast uses average link quality. It
   never sees the real future fading, and a test checks this.

The network learns from **what-if flights**. We fly a mission, rewind it to one moment, change one drone's
choice, and fly the rest again with the same fading. The difference is what that choice was worth. The
three networks here learned from 131,000 such differences.

We first tried PPO, the method used in v9, starting from the planner. Three trial runs of 9 minutes stayed
between −1.0 % and +0.4 % of the planner on validation scenarios, so we dropped it. Longer runs might do better.

## Results

Simulated missions on random scenarios that were used for neither training nor tuning. Gains are in bits
per joule against the tuned planner on the same missions, averaged over three training seeds. Brackets
hold 95 % confidence intervals over scenarios. "Data collected" refers to the 240 unseen scenarios.

| Policy | 240 unseen scenarios (1–6 drones) | Data collected | 60 larger ones (7–10 drones) |
|---|---|---|---|
| Straight line | −25.8 % [−29.0, −22.7] | 53.5 % | −28.1 % [−33.4, −22.5] |
| Tuned planner | 0 | 67.9 % | 0 |
| Network alone | +1.2 % [0.6, 1.7] | 68.8 % | **−1.2 %** [−1.7, −0.7] |
| Look-ahead, rule proposals | +4.4 % [3.7, 5.2] | 70.4 % | +1.3 % [0.8, 1.8] |
| **Look-ahead, network proposals** | **+6.0 %** [5.2, 6.8] | 71.3 % | **+1.7 %** [1.2, 2.2] |

- **Most of the gain comes from looking ahead.** The network adds 1.4 % [1.1, 1.8] to it.
- **The network alone does not carry over to larger teams.** It ends below the planner there. Checking its
  proposals first repairs that, but the network's own share is then no longer clear (+0.4 % [−0.1, 0.8]).
- The full policy is ahead in all five kinds of place: +4.4 % in open fields to +7.8 % on campuses.
- Every drone came home in 99.7 % of the full policy's missions on unseen scenarios, and no battery ran empty.

**Do panels help?** The planner flew the 151 unseen scenarios that have panels with and without them:

| Place | Bits per joule with panels |
|---|---|
| Campus, sensors indoors, panels in the walls | +10.8 % [7.4, 14.7] |
| Courtyard | +5.4 % [2.4, 9.2] |
| Between towers | +2.2 % [1.4, 3.1] |
| Street grid | +2.1 % [1.1, 3.2] |
| All | +4.9 % [3.6, 6.4] |

Shadowed sensors deliver 9.1 points [5.4, 13.1] more of their data.

**Where to hang a panel, and is it the right tool?** Choosing walls and angles with `place` raises the gain
from +4.5 % to +5.5 %. A battery box that stores data for the drones does better still if it has 64 antennas (+17.7 %), and a
receiver with a network cable does best (+28.8 %). [`docs/ris_panel.md`](../docs/ris_panel.md) has the physics, the
method and all comparisons.

**Does federated learning help?** Eight areas with different layouts and 1 to 6 drones each keep their own
12,000 what-if flights and share only network weights. "Explained" is how much of the effect of a change
the network predicts on flights it has not seen; the best network above, with far more data, reaches 0.16.
The last column is the network flying without look-ahead. Three seeds.

| Training | Exchanges | Explained | Bits per joule against the planner |
|---|---|---|---|
| Each area alone | none | 0.090 | −0.2 % |
| Federated | 30 | 0.075 | 0.0 % |
| Federated | 120 | **0.103** | +0.3 % |
| Federated, half of the areas per round, 20 % of updates lost, 20 % late | 120 | 0.101 | 0.0 % |
| All data in one place | none | 0.109 | +0.4 % |

- **It takes many exchanges.** With 30, federated learning was worse than learning alone. With 120 it
  predicts better in 7 of 8 areas (+0.013 [0.007, 0.019]). We added the longer run after seeing the shorter one fail.
- **The effect on flying is small:** +0.45 points [0.1, 0.8] over learning alone, where v9 found 7 %. Here every
  policy starts from a good planner, so there is less left to learn.
- **Lost and late updates** hardly change the predictions, but the flying advantage is then no longer clear.
- **With 4,000 flights per area** no way of training helped, not even pooling all data.
- **Real privacy is out of reach with eight areas.** Noise at half the clipping norm already ruins the
  network (−11 %), and its formal guarantee is still weak (ε = 113 over 30 rounds). Noise small enough
  to be harmless guarantees nothing (ε above 1,700). Keeping raw data local is not a privacy guarantee either.

All numbers are in `results_v10/`. They can't be compared with v9's: scenarios, rate model and planner differ.

## The radio model

- **Walls:** each link is traced through the actual buildings. It loses the 3GPP TR 38.901 amount per wall
  plus 0.5 dB per metre indoors, or bends over the roof (ITU-R P.526 knife edge), and the two paths add up.
- **Panels:** gain of all elements with aligned phases, minus the loss from phase steps. A test compares
  this formula with v9's element-by-element sum; they agree within 3 %.
- **Rate:** 0.75 × Shannon, at most 7.4 bit/s/Hz, a common approximation of 5G NR.

## Limits

- Panel phases are ideal: no channel-estimation errors and no beam search. At 28 GHz that is optimistic: if the
  drone's position is off by 3 m, the panel's gain falls from +11.3 % to +6.2 %.
- Channels don't interfere, and movement causes no Doppler loss.
- A look-ahead decision takes up to 1.3 s on one CPU core for 8 drones and 80 sensors. That fits the 2.5 s slot
  here, but we have not tried a drone's own computer.
- The drones know the map, the data left, waking hours and wind, and share their plans without delay.
- Map import turns every outline into a rectangle and reports how much area that adds. It was tested with
  small made-up files in three formats, not with a downloaded city: this environment could not reach OpenStreetMap.
- Nothing has been checked against a ray tracer or real hardware.

## Repeat it

```bash
python -m pytest v10/tests -q
```

```bash
python -m v10 train my_models --minutes 13 --seeds 3
```

```bash
python -m v10 federated areas --collect 1.3 --rounds 120
```

```bash
python -m v10 test v10/models/seed0.pt v10/models/seed1.pt v10/models/seed2.pt --out results_v10/test.json
```
