# Checking the radio model against a ray tracer

**Question:** how far are the simulator's links from what a ray tracer computes in real streets?

**Reference:** NVIDIA's open-source [Sionna RT](https://github.com/NVlabs/sionna-rt), with up to three reflections, one diffraction, and passage through walls. Buildings are the outlines and heights from Overture Maps, with 20 cm concrete walls. Sensors stand 1.5 m above the street; drones fly at 40 to 100 m.

**Data:** 26 test neighbourhoods on six continents with 1,800 links each, at 3.5 and 28 GHz. One correction factor was fitted on 14 *other* neighbourhoods.

Extra loss over free space, compared with the ray tracer (losses above 60 dB count as 60; averages over the 26 test neighbourhoods):

| | v10 | v11 |
|---|---|---|
| Clear links, average error, 3.5 GHz | +13.9 dB | +1.7 dB |
| Clear links, average error, 28 GHz | +18.1 dB | +4.4 dB |
| Blocked links, average error, 3.5 GHz | +27.4 dB | +1.0 dB |
| Blocked links, average error, 28 GHz | +27.1 dB | +3.0 dB |
| Blocked links, typical miss of a single link, 3.5 GHz | 27.5 dB | 10.0 dB |
| Blocked links, typical miss of a single link, 28 GHz | 27.1 dB | 11.2 dB |

A positive error means that the model makes the link too weak. The middle blocked link at 3.5 GHz loses 24 dB in the ray tracer, 55 dB in v10 and 29 dB in v11. At 28 GHz it is 29, 59 and 38 dB, so v11 is
still too pessimistic there. The ray tracer and v11 agree in 97.6 % of the links on whether the straight path is clear.

**Why v10 was off.** Behind a building, most of the signal that arrives has bounced off another building. v10 had no such paths. It also charged the statistical city loss of Al-Hourani et al., which is an average *over* buildings, although the buildings were already there.

**What v11 does** (`v11/radio.py`): the straight path, single and double reflections (image method, ITU-R P.2040 materials), ground reflection, the nearest roof and corner edges (ITU-R P.526) and the way through the walls (3GPP TR 38.901).

**What remains.** Averages are right to a few dB, single links are not: whether a bounce just hits a wall or just misses it depends on details that boxes do not have. The drones therefore *plan* with this fast model, but the results in [v11/README.md](../v11/README.md) are flown in ray-traced radio maps the drones do not know. The ray tracer is a model as well: it was not compared with measurements here, and it leaves out rough walls, trees and traffic.

Raw numbers: [results_v11/radio_check.json](../results_v11/radio_check.json). To repeat the check:

```bash
pip install -r requirements_v11.txt -r requirements_raytrace.txt
```

```bash
mkdir -p data/radio && python -m v11.check_radio trace data/radio
```

```bash
python -m v11.check_radio compare data/radio check.json
```
