# The panel: how it works, where to hang it, and whether to use one

Three questions, answered with physics and with simulated flights on the 151 unseen v10 scenarios that have
panels. Every comparison flies the same missions with the same tuned planner. Brackets are 95 % intervals over scenarios.

> **Update from v11.** These numbers come from v10's radio model, which a ray tracer later showed to be far too pessimistic about
> blocked links: it had no reflections off other buildings. A weak direct link flatters a panel. In the corrected world the
> same panels gain +1.7 % [1.0, 2.6] bits per joule, compared with +4.9 % before. The method for location and angle still holds, and so does the ranking:
> boxes and wired receivers beat panels, now also on real streets judged by the ray tracer. See [v11](../v11/README.md) and [the radio check](radio_check.md).

**Short answers**

1. **Location and angle.** Until now a rule of thumb placed our panels: on the wall facing the map centre, slightly tilted.
   `python -m v10 place` now searches walls, roofs and angles. It gains 0.9 % [0.5, 1.4] in bits per joule
   over that rule and 3.9 % [3.0, 5.0] over a random place and angle. Choose the wall first; after that a roughly right angle is enough.
2. **Is the use case valid?** A panel does help the drones: +5.4 % [4.1, 7.0] bits per joule. But it is not the
   best thing to hang on that wall. A battery box that stores data until a drone fetches it does better, if
   it has a small antenna array: +17.7 % [14.8, 20.9]. The general problem stands; the panel is one option in it.
3. **Is the panel model believable?** Up to 3.5 GHz, yes: it tolerates slow and inaccurate aiming. At 28 GHz the
   benefit depends on knowing the drone's position to about a metre.

## 1. How a panel works

A 1 m panel at 3.5 GHz has 23 × 23 elements, half a wavelength apart. Element *n* receives the sensor's signal with
phase −k·d₁ₙ and passes it on with an extra phase φₙ that we choose. With φₙ = k(d₁ₙ + d₂ₙ), all copies reach the drone
in step. Amplitudes add, so N elements give N² times the power of one.

- **The phases aim the beam. The mounting angle does not.** Phases change by software, many times per
  second. The location and the angle are fixed when the panel is mounted.
- **The angle sets how much the panel catches.** Seen from the side it looks smaller. In our model the power per hop falls
  with cos^0.57 θ, a gentle pattern; a flat opening gives cos θ and narrow elements up to about cos³ θ. We test all three below. Behind the panel there is nothing, unless
  it is built to pass signals through a wall.
- **A plain metal plate** has no φₙ. It only works where angle in equals angle out.

## 2. Deciding the location and the angle

**One sensor, one drone** has a formula.

- *Location.* Power falls with (d₁·d₂)². For a fixed d₁ + d₂ the middle is the worst place, so hang the panel near one
  end. Drones move, so that means near the blocked sensors, in view of both them and the sky.
- *Angle.* We want the unit normal **n** that maximises (**n·u**)(**n·v**), where **u** and **v** point to the sensor and the drone,
  ψ apart. Write **n** = α**b** + β**c**, with **b** along the bisector and **c** across it in the same plane. The product is
  α² cos²(ψ/2) − β² sin²(ψ/2), which is largest at α = 1. So **the panel should face the bisector**, and
  the best product is cos²(ψ/2).
- *Tolerance.* Loss in dB when turned away from the bisector, in the plane of both directions:

| Angle between sensor and drone | 10° off | 20° off | 30° off | 40° off | No link from |
|---|---|---|---|---|---|
| 30° | 0.1 | 0.3 | 0.8 | 1.4 | 75° |
| 60° | 0.1 | 0.4 | 1.0 | 2.0 | 60° |
| 90° | 0.2 | 0.7 | 1.7 | 4.3 | 45° |
| 120° | 0.3 | 1.6 | none | none | 30° |

These use cos^0.57. For a flat opening multiply by 1.75, for cos³ by 5.3.

**Many sensors and moving drones** have no formula, so [`v10/placement.py`](../v10/placement.py) searches:

1. List every free spot on walls and roofs, with 56 angles on a wall and 96 on a roof.
2. Fly example missions without panels to learn where drones go. Half of the test points are there, half anywhere.
3. Trace each path through the real walls. The value of a pose is min(rate × waking time / data, 1), averaged over sensors and test points.
4. Fly the six best spots and keep the most efficient. Repeat for the next panel, counting only what it adds.

The value in step 3 is monotone and submodular when each link uses its best panel: a panel adds less when others already
hang. One spot holds one panel, so for equal panels the greedy order gains at least half of the best possible
gain on this grid. Step 4 gives up that guarantee to optimise flight efficiency directly.

```bash
python -m v10 place campus-5g my-campus.json
```

**Tested in flight** (24 missions per scenario, not used by the search):

| Panels | Bits per joule | Shadowed sensors, data collected |
|---|---|---|
| None | 0 | 0 |
| Random place, random angle | +1.5 % [0.9, 2.2] | +2.4 points |
| Random place, best angle | +2.1 % [1.4, 2.9] | +3.2 points |
| Best place, random angle | +3.6 % [2.6, 4.7] | +9.1 points |
| Our old rule of thumb | +4.5 % [3.5, 5.7] | +12.6 points |
| Best place, flat on the wall | +5.3 % [4.1, 6.7] | +14.9 points |
| **Best place, best angle** | **+5.5 % [4.3, 6.9]** | **+15.6 points** |

The old rule is the one in `v10/generate.py`: a wall facing the map centre, tilted slightly.

- **Location first, unless the elements are narrow.** What a wrong choice costs, against the optimised panel:

| Element pattern, power per hop | Panel gain when optimised | Random place | Random angle | Flat on the wall |
|---|---|---|---|---|
| cos^0.57 (v10) | +5.5 % | −3.2 % [−4.1, −2.5] | −1.8 % [−2.3, −1.4] | −0.5 % [−0.8, −0.2] |
| cos (flat opening) | +4.7 % | −2.7 % [−3.4, −2.0] | −1.8 % [−2.3, −1.4] | −0.3 % [−0.4, 0.0] |
| cos³ (narrow) | +3.4 % | −2.1 % [−2.8, −1.5] | −2.0 % [−2.8, −1.4] | −0.5 % [−0.7, −0.3] |

- **Flat mounting costs at most about half a percent**, if the place is chosen for it. Turned 30° sideways from its best angle, the panel loses 0.6 % [0.4, 0.8].
- **What the search picks.** On façades, mostly a tilt of 0 or −15° (slightly down) at about 37 m. Panels that pass
  signals out of a building sit at about 12 m and mostly face 15° to 45° upwards, to the drones.

## 3. Is the use case valid?

We compared the panel, at its optimised place, with what else could solve the problem.

| Instead of nothing | Bits per joule | Data collected |
|---|---|---|
| No panel | 0 | 66.8 % |
| One more drone | −16.5 % [−18.2, −14.9] | 75.7 % |
| Flat metal plate, same place and angle | +0.4 % [0.2, 0.7] | 67.1 % |
| **Panel** | **+5.4 % [4.1, 7.0]** | **69.9 %** |
| Storage box, one antenna | +4.7 % [2.3, 7.2] | 70.2 % |
| Storage box, 64 antennas | +17.7 % [14.8, 20.9] | 77.4 % |
| Receiver with a network cable | +28.8 % [24.9, 33.2] | 83.9 % |
| The same receiver, no drones at all | – | 46.6 % |

Receivers and boxes hang exactly where the panel would, and serve one sensor at a time.

**What holds**

- *The drones are needed* when no receiver has a network connection. One wired receiver per panel spot collects 47 % alone, the drones alone 67 %, both together 84 %. More receivers would need fewer drones; we did not test how many.
- *Steering is needed.* The plate does almost nothing, even with its own best angle (+0.2 %).
- *Panels help in a recognisable regime:* at least 3.5 GHz and more than a fifth of the sensors shadowed, +14.0 % [9.5, 19.6] (34 scenarios). Elsewhere +3.1 % [2.2, 3.9]. We chose this split after seeing the results, so treat it as a hypothesis.

**What does not hold**

- *"A panel is the best aid for the drones."* The panel is 6 to 16 % behind a box with 64 antennas at each frequency we tested. At
  28 GHz that array is 4 cm wide; at 3.5 GHz about 34 cm; at 0.7 GHz 1.7 m, which is no longer small. With a single antenna the box still wins at 0.7 and 3.5 GHz, ties at 2.4 GHz and loses at 28 GHz.
- *"Panels help everywhere."* In 28 % of the scenarios the gain is below 1 %.
- *Disaster areas.* Nobody has mounted a panel there. Panels suit places visited again and again, such as campuses, plants and depots.

**What could still justify a panel:** it needs no receiver, stores no data and adds no delay, and prototypes report very
low power. We have not modelled power, price, privacy or upkeep of any of these devices, so this is an argument, not a result.

**What we recommend.** Present the project as *drone data collection where walls block sensors*, with panels, boxes and receivers as
options, and let the method choose what to install, where, and at what angle. That question is more general, and the answer is not fixed in advance.

## 4. Can the panel follow a flying drone?

The beam of a 1 m panel at 3.5 GHz is 7.6 m wide at 100 m; a drone at 14 m/s leaves its half in 0.27 s. For 0.5 m at 28 GHz it is
1.9 m and 0.07 s. The simulator assumed perfect aim. Without that assumption:

| | Up to 3.5 GHz (113 scenarios) | 28 GHz (38 scenarios) |
|---|---|---|
| Perfect aim | +3.5 % | +11.3 % |
| Aimed 5 times per second | +3.5 % | +11.1 % |
| Aimed once per 2.5 s | +3.1 % | +6.8 % |
| Drone position off by 1 m | +3.5 % | +8.9 % |
| Off by 3 m | +3.4 % | +6.2 % |
| Off by 10 m | +2.9 % | +1.7 % |

Errors are standard deviations per axis. Street clutter between sensor and panel, which v10 leaves out, lowers the panel from +5.4 to +4.1 %.

## 5. Published work

We read abstracts and search summaries only. Read the papers in full before citing them.

- [Zeng et al.](https://arxiv.org/abs/2009.08038): closed-form best orientation, then the best distance, for cell coverage.
- [Cheng et al.](https://arxiv.org/pdf/2202.05569): location and orientation should be optimised together.
- [Esmaeilbeig et al.](https://arxiv.org/pdf/2310.14443): greedy placement with a guarantee, for sensing.
- [Björnson et al.](https://arxiv.org/abs/1906.03949): a panel needs very high rates or very many elements to beat a decode-and-forward relay. Our boxes and receivers agree.
- [TU Dortmund study](https://eldorado.tu-dortmund.de/bitstream/2003/42441/1/Holistic_Enlightening_of_Blackspots_With_Passive_Tailorable_Reflecting_Surfaces_for_Efficient_Urban_mmWave_Networks.pdf): shaped passive reflectors reach similar coverage for fixed areas, using more wall.
- [Field trials](https://arxiv.org/abs/2308.03263): 4 to 7 dB indoors in a live 2.6 GHz network, over 35 dB in controlled outdoor tests.
- [Repeaters and panels compared](https://arxiv.org/pdf/2603.19999). Network-controlled repeaters are in 3GPP Release 18, panels are not.

We found papers on façade panels with drone flight, and on orientation for panels carried by drones, but none that chooses
wall, angle and flight together. That may be a gap; a proper literature review has to confirm it.

## 6. Limits

- Simulation only. No panel, wall or drone was measured.
- Finding the channel costs time and signalling, which we do not charge. With thousands of elements that may be large.
- Real elements change behaviour at steep angles; several published designs are specified to about 45°.
- Energy is the drones' only.
- The search never sees the test missions, but it does know the buildings and the sensors' groups, as a planner on site would.

Repeat everything (about half an hour on four cores):

```bash
python -m v10.panel_study alternatives results_v10/panel_alternatives.json
```

```bash
python -m v10.panel_study placement results_v10/panel_placement.json
```

```bash
python -m v10.panel_study optimised results_v10/panel_optimised.json
```

```bash
python -m v10.panel_study separate results_v10/panel_separate.json
```

`panel_alternatives.json` repeats section 3 with panels where the old rule put them. `panel_separate_cos1.json` and `_cos3.json` hold the other element patterns; add `151 4 1.0` or `151 4 3.0` to the last command.
