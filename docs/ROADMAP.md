# Roadmap

What would make this project more useful and more realistic, in the order we would do it. Each item says
what is there today, so nothing here should be read as a finished feature.

Version 10 ([`v10/`](../v10/README.md)) built most of sections 1 to 4. What is left is listed below.

## 1. Radio that behaves like 5G

**Today (v10):** any carrier from 0.7 to 28 GHz and any bandwidth. Links are traced through the actual walls,
with 3GPP losses per material, and over the roofs. Rates follow a common 5G NR approximation.

- Panels at 28 GHz have thousands of elements. Replace ideal phases with beam codebooks and
  channel-estimation errors.
- Model interference between channels, real numerology and scheduling, and Doppler for moving users.

## 2. One simulator, many situations

**Today (v10):** one JSON file describes a scenario: buildings with materials, any number of drones, sensors
and panels, panels that pass signals through walls, flight height, wind, batteries, no-fly zones, moving
sensors. Building outlines can be imported from map files.

- Fly real cities. The import has only been tested with small made-up files.
- Keep L-shaped and curved buildings instead of turning them into rectangles; add terrain.

- Choose what to install, not only where. A panel is one option; storage boxes and receivers often do better
  ([`ris_panel.md`](ris_panel.md)). Give the search a budget with real prices and power draws, and let it mix them.
- Include panel placement in training, so that the flight policy and the installation suit each other.

## 3. A policy that handles any team size

**Today (v10):** one policy for any number of drones, sensors and panels. It starts from the rule-based
planner and beats it by 6.0 % on unseen scenarios, mostly by simulating a few changes of plan before
choosing one. On teams larger than in training it is 1.7 % ahead, and the network without that
check falls 1.2 % behind.

- Train on larger teams, and give larger teams more changes per slot.
- Repeat the what-if training around the improved policy; so far it was done once, around the planner.
- Let drones decide with delayed or missing messages from each other.

## 4. Federated learning closer to deployment

**Today (v10):** eight areas with 1 to 6 drones train one network, with drop-outs, late updates and optional
privacy noise. After 120 exchanges it predicts better than areas training alone, but flies only about
0.5 % better, and useful privacy noise ruins it.

- Many more areas. Privacy noise is shared among them, so its cost falls as their number grows.
- Fewer exchanges for the same result, for example with a server-side optimiser.
- Secure aggregation, so the server never sees a single area's update.
- Personal layers per area. This helps only if areas really differ, so measure against plain FedAvg.

## 5. From simulation to hardware

- Check the link model against a ray tracer such as Sionna RT.
- Run the policy in a flight simulator (PX4 or Gazebo).
- Measure one real panel and one drone, and compare with the simulated link.

## Related work from 2026

We found these through search and have read only abstracts or summaries. Read them in full before citing
them or claiming anything is new.

| Paper | Why it matters here |
|---|---|
| Wu, Du, Qu, *Joint Trajectory, RIS, and Computation Offloading Optimization via Decentralized Model-Based PPO in Urban Multi-UAV Mobile Edge Computing*, [arXiv 2603.20238](https://arxiv.org/abs/2603.20238) | Closest setting: urban, several drones, one shared panel whose controller merges the drones' requests |
| Wang et al., *Two-Layer Reinforcement Learning-Assisted Joint Beamforming and Trajectory Optimization for Multi-UAV Downlink Communications*, [arXiv 2601.12659](https://arxiv.org/abs/2601.12659) | Graph network with MAPPO, an alternative to v10's attention network |
| Yang, Lyu, Jamalipour, personalised federated reinforcement learning for RIS-assisted aerial relays, [arXiv 2603.04788](https://arxiv.org/abs/2603.04788) | Closest on federated learning with a panel, for a space-air-ground network |
| Kodra et al., transmissive RIS for outdoor-to-indoor coverage, [doi 10.1017/S1759078726103328](https://doi.org/10.1017/S1759078726103328) | Panels that pass signals into buildings (built in v10) |

The first and third overlap with parts of this project. What we have not seen in those summaries is a
measured comparison of federated, local and pooled training on unseen city areas together with a tuned
rule-based baseline. That is a lead to check, not a novelty claim.
