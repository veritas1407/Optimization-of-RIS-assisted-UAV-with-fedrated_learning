# v11: real cities, checked radio, and what to install

v10 could simulate almost any situation, but nobody had checked whether its answers hold outside its own simulator.
v11 checks them. It flies in real streets, uses a ray tracer as the judge, removes the loopholes we
found, and answers a wider question than "where does the panel go": **what should you install at all, for a given budget?**

[![Two drones and three storage boxes in Hong Kong](../media/v11/hong-kong.jpg)](../media/v11/hong-kong.html)

*Hong Kong: two drones, 20 street sensors, and three storage boxes (purple) that the design search placed. Download
[the replay](../media/v11/hong-kong.html) and open it in a browser.*

## Results

**1. What is worth installing.** The drones alone collect 68 % of the data at 3.5 GHz and 58 % at 28 GHz.

![More data collected per installation, at 3.5 and 28 GHz](../media/v11/installations.png)

- For the same budget, panels add 1.3 points [0.8, 1.9], storage boxes 7.8 [6.8, 8.8] and the best mix **19.1 points [16.7, 21.4]**.
- The search bought 122 boxes, 64 wired receivers and 2 panels in 52 missions. In 16 missions it found no panel worth buying at all.
- Panels do more at 28 GHz (+1.1 points for 1 m, +2.1 for 2 m) than at 3.5 GHz (+0.2 and +0.8).
- The fast model is good enough to choose with: its gains and the ray tracer's correlate at 0.98.

**2. Smart flying still pays.** Ray-traced world, nothing installed, 52 missions with 16 flights each:

| Policy | Bits per joule | Collected |
|---|---|---|
| Straight lines | -43.7 % [-49.3, -37.7] | 37.5 % |
| v10's planner | -2.0 % [-3.3, -0.6] | 62.9 % |
| Planner, tuned again on training cities | reference | 62.3 % |
| Planner with network (3 seeds) | +1.0 % [0.3, 1.6] | 63.3 % |
| v10's look-ahead | +2.4 % [0.7, 4.2] | 65.3 % |
| Look-ahead, changes drawn at random among good targets | +4.8 % [3.9, 5.7] | 64.8 % |
| **Look-ahead with network (3 seeds)** | +6.2 % [5.1, 7.3] | 65.4 % |

Most of the gain comes from the look-ahead. The network adds little by itself; as a source of proposals for the look-ahead it adds about
1.4 %. With the best mix installed, the look-ahead still gains 3.6 % [3.0, 4.3], and the share collected reaches 82.9 %.
In 0.1 to 0.6 % of the look-ahead flights without installations a drone was still on its way home at the end.

**3. The radio is right on average.** v10 made blocked links 27 dB too weak. v11 is within 1 dB at 3.5 GHz and 3 dB at 28 GHz.
A single blocked link is still off by about 10 dB. [How we checked](../docs/radio_check.md).

**4. No collisions in the model.** 1,280 audited flights, 1,040 of them in real cities, have no crossing of a building and no breach of the
separation. v10 had 158 breaches in 240 missions. [All loopholes](../docs/audit_v10.md).

## A use case: after a flood

The mobile network is down and 24 street sensors in the Fort district of Mumbai hold 10 to 30 MB each. Three drones have 200 seconds. Only
equipment that needs no outside power or network is allowed, so panels and wired receivers are out and three battery boxes are in.

| Collected, judged by the ray tracer | Drones only | With 3 boxes |
|---|---|---|
| Straight lines | 66.6 % [64.7, 68.7] | 78.4 % [75.1, 81.6] |
| Planner | 86.9 % [86.3, 87.5] | 92.1 % [90.7, 93.3] |
| Look-ahead | 89.6 % [89.1, 90.0] | 92.9 % [91.3, 94.4] |

Means over 8 sensor layouts with 20 flights each; intervals resample layouts. All drones got home. With 3 to 9 MB per sensor the fast model
says that the drones alone collect everything, so boxes only pay off when there is a lot of data. In one of the 8 layouts the boxes did not help the
look-ahead. The flood itself is an assumption: no data from a real one is used, and water is not in the radio model. Most buildings here have no height
on the map and get the usual height of their neighbours.

```bash
python -m v11.flood plan data/flood && python -m v11.flood trace data/flood && python -m v11.flood fly data/flood flood.json
```

## How it is tested

1. **Places.** 66 neighbourhoods of 600 x 600 m from Overture Maps: 40 for training, 26 for testing. Nothing was fitted or trained on the 26.
2. **Two worlds.** The drones and the design search know only a fast radio model. The bits that arrive are computed
   from maps made by a ray tracer (Sionna RT), which neither of them ever sees.
3. **Missions.** Each test neighbourhood has one mission at 3.5 GHz and one at 28 GHz, with 2 to 5 drones and 20 sensors at street
   level. The data volume is chosen so that the drones usually cannot collect everything.
4. **Intervals.** Brackets are 95 % intervals that resample whole neighbourhoods, because two missions in one place are not independent.

## Try it

```bash
pip install -r requirements_v11.txt
```

What to install in Chicago for a budget of 8, and where:

```bash
python -m v11 design chicago-loop 8 --out items.json
```

Watch a mission with it:

```bash
python -m v11 view chicago-loop --items items.json
```

Any place on Earth that has buildings on the map (the first call reads an index and takes about half a minute):

```bash
python -m v11 city 48.8606 2.3376 louvre.json
```

`python -m v11 design louvre.json 8` then works the same way. Set your own prices with `--price panel=1 box=2`.

## What is new inside

| File | What it does |
|---|---|
| `overture.py`, `shapes.py`, `cities.py` | Building outlines for any place, cut into boxes; missions with sensors in the streets |
| `radio.py` | Fast links: reflections, corners, roofs, ground and walls. About 0.25 ms per link |
| `raytrace.py` | The same links and maps from Sionna RT (`requirements_raytrace.txt`, no graphics card needed) |
| `atlas.py` | Radio maps of a neighbourhood at three heights, from either model |
| `world.py` | The simulator: flight that always keeps a clear braking path, storage boxes, wired receivers, limited spectrum |
| `design.py` | Buys the item with the most extra data per unit of money until the budget is spent |
| `train.py`, `evaluate.py` | Tuning, what-if training and the paired tests |
| `flood.py` | The flood use case, from planning the boxes to the flights |
| `check_radio.py`, `audit.py`, `recheck.py`, `study.py`, `summary.py`, `figures.py` | Every number on this page |

What v10 got wrong: [docs/audit_v10.md](../docs/audit_v10.md). The radio check: [docs/radio_check.md](../docs/radio_check.md).

## Reproduce

```bash
python -m pytest v11/tests -q
```

The full study takes a few hours on four cores:

```bash
python -m v11.data train data/train && python -m v11.data test data/test
```

```bash
python -m v11.study choose data/test
```

```bash
python -m v11.study trace data/test
```

```bash
python -m v11.train data/train data/fit 35
```

```bash
python -m v11.study fly data/test raw.json && python -m v11.summary raw.json summary.json
```

## Limits

- **Everything is simulated.** The ray tracer is a better judge than our own model, but it is not a measurement. It has no trees, cars or rough walls.
- **Prices are our assumptions** (panel 2, box 1, wired receiver 4, drone 8), not quotes. The ranking per item does not depend on them; the mix does.
- **Drones know a lot:** where every sensor is, how much data it holds and when it wakes up.
- **No interference** between channels. `World(bands=n)` can limit how many links run at once, but the results here do not use it.
- **Sensors stand outdoors in streets.** Panels helped most in v10 where sensors were indoors, and that case is not in this study.
- **Installations were chosen before the last fix of the way home** between towers, and with v10's planner. All flights reported here use the final version.
- The map gives no height for part of the buildings. They get the usual height of their neighbours, and all walls are concrete.
