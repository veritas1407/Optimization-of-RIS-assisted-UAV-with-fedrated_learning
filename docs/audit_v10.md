# What v10 got wrong

Before adding anything, v10 was searched for places where the simulator is kinder than reality. Everything below is measured on v10's own 240 test scenarios with the same planner (`python -m v11.audit`, `python -m v11.recheck`). v10's simulator is unchanged, so its published numbers can still be reproduced.

## Flight

| Checked along the whole flight path | v10 | v11 |
|---|---|---|
| Missions in which a drone crosses a building | 2 | 0 |
| Missions with two drones closer than the scenario's separation | 158 | 0 |
| Missions with two drones closer than a quarter of it | 34 | 0 |
| Slots with more acceleration than the drone has | 161 of 35,628 | 0 |
| Hardest acceleration | 1.85 x the limit | the limit |
| Energy spent with nothing left to collect | 5.1 % | 1.5 % |
| Missions with every drone home | 100 % | 100 % |

v10 checked positions at the end and in the middle of a slot, but a drone covers up to 50 m in between. It also halved the separation around the base on purpose, which explains part of the second row, and let evasive moves stop a drone on the spot.

v11 replaces the check by a rule that cannot run out of options. Every drone always owns a full-braking path that is clear of buildings, no-fly zones and all other drones' braking paths. It may take a new move only if that move also ends in such a path. If nothing else is allowed, it brakes along the path it already owns, which is known to be clear. A test lets a mad pilot steer drones into each other at full speed; they still never break the separation. The rule assumes that drones follow their commands and know each other's positions. Gusts and position errors are not modelled.

Between skyscrapers, drones find their way home on a map of everything too high to fly over. The same audit on 1,040
flights over 26 real neighbourhoods (`results_v11/audit_cities.json`) finds no crossing, no breach of the separation and
every drone home. In the larger installation study, 10 of 20,800 flights ended with a drone still on its way, mostly
between towers in Manhattan, where it can hesitate between two ways round.

Drones also land when there is nothing left for them, swap landing pads so that their ways home do not cross, and pay for take-off and landing.

## Radio

| v10 assumed | v11 |
|---|---|
| Signals only travel straight, over a roof or through walls | Reflections off walls and ground, corners, roofs and walls; see [radio_check.md](radio_check.md) |
| A statistical city loss on top of the real buildings, so the city was counted twice | Buildings only |
| The scheduler knew the lucky moments of fading and picked them | Fading averages out within a 2.5 s slot |
| A panel's signal arrives exactly in step with the direct one | The two add in power, which only needs the drone's position |

The first two made the direct link far too weak, and a weak direct link makes a panel look good. The same 151 scenarios with panels, with and without them:

| | Gain from the panels, bits per joule | Collected with / without |
|---|---|---|
| v10's world | +4.9 % [3.6, 6.3] | 69.5 % / 66.8 % |
| v11's world | +1.7 % [1.0, 2.6] | 75.9 % / 74.8 % | |

## What is still kinder than reality

- Drones know where every sensor is, how much data it has and when it will wake up.
- Every drone channel has its own spectrum. `World(bands=n)` limits how many links the whole team may use at once, but interference between links is not modelled.
- Buildings are bare concrete boxes unless the map says otherwise; there are no trees, cars or people.
- Wind is constant, and the energy model is one published rotary-wing model, not a measured drone.
