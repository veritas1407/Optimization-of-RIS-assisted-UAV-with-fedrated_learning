# Roadmap

What would make this project more useful and more realistic, in the order we would do it. Each item says
what is there today, so nothing here should be read as a finished feature.

## 1. Radio that behaves like 5G

**Today:** the published results use 2.4 GHz and one fixed 20 dB loss for any blocked link.
`v9/scenarios.py` adds wall material and carrier frequency from 0.7 to 3.5 GHz, flown with the policies
trained on the original scene.

- Retrain for each band and material, so policies can use routes the walls open or close.
- Trace rays through the actual walls a link crosses. The scenario tool charges every blocked link two
  walls, plus one representative path over the roof.
- Add mmWave (28 GHz). A 1 m panel then has about 35,000 elements, so it needs beam codebooks and
  near-field focusing, not just a changed frequency.
- Use a 5G carrier: 100 MHz bandwidth, real numerology and scheduling instead of a 180 kHz channel.

## 2. One simulator, many situations

**Today:** city layouts, sensors, power, data volume and panel size can be generated at random. There is
always one panel, three drones and fixed altitude.

- Describe a scenario in one config file: buildings with materials, any number of drones, sensors and panels.
- Several panels per area, including panels that pass signals through a wall into a building.
- Variable altitude, wind, battery limits and no-fly zones.
- Moving users and vehicles in addition to fixed sensors.
- Import real building footprints from OpenStreetMap.

## 3. A policy that handles any team size

**Today:** the network is tied to three drones and 24 sensors, and it ends about 6 % below a tuned rule-based
planner.

- Replace the fixed input with attention or a graph network over sensors, drones and panels.
- Train one policy across many scenarios and test it on unseen ones.
- Start training from the rule-based planner and learn corrections to it. This is the most direct way to
  try to beat it.

## 4. Federated learning closer to deployment

**Today:** 12 different areas, half taking part each round, with 8-bit updates.

- Drop-outs, late updates and lossy links.
- Personal layers per area. This helps only if areas really differ, so measure against plain FedAvg.
- Privacy: secure aggregation and differential privacy, with the efficiency cost reported. Keeping raw
  data local is not a privacy guarantee by itself.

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
| Wang et al., *Two-Layer Reinforcement Learning-Assisted Joint Beamforming and Trajectory Optimization for Multi-UAV Downlink Communications*, [arXiv 2601.12659](https://arxiv.org/abs/2601.12659) | Graph network with MAPPO, the approach suggested in section 3 |
| Yang, Lyu, Jamalipour, personalised federated reinforcement learning for RIS-assisted aerial relays, [arXiv 2603.04788](https://arxiv.org/abs/2603.04788) | Closest on federated learning with a panel, for a space-air-ground network |
| Kodra et al., transmissive RIS for outdoor-to-indoor coverage, [doi 10.1017/S1759078726103328](https://doi.org/10.1017/S1759078726103328) | Panels that pass signals into buildings (section 2) |

The first and third overlap with parts of this project. What we have not seen in those summaries is a
measured comparison of federated, local and pooled training on unseen city areas together with a tuned
rule-based baseline. That is a lead to check, not a novelty claim.
