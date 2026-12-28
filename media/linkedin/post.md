# LinkedIn post

Attach `media/film/ris-uav-film.mp4`. Tag Pratyaksh Agrawal by typing @ in LinkedIn.

---

A drone can fly right over a sensor and still not hear it, because a building is in the way.

For our B.Tech project, Pratyaksh Agrawal and I simulated a fix: a 1 metre panel on a rooftop that bounces the signal around the building. It is called a reconfigurable intelligent surface, or RIS.

Three drones collect data from 24 sensors in a 500 m city area. Six of those sensors are stuck in a walled courtyard. The drones learned their flight paths with multi-agent reinforcement learning.

What we found in simulation:

• A drone can serve a courtyard sensor from 90% of the area with the panel. Without it, 3%.
• The panel raises the share of courtyard data we collect from 70% to 81%.
• At 3.5 GHz, a common 5G band, walls decide how much it helps. The gain is about 18 points for concrete, but within noise for plain glass.
• 12 city areas trained together with federated learning, without sharing raw flight data. The shared policy did 7% better on new areas than policies trained alone.

And what didn't work:

• We first measured a 13% energy efficiency gain from the panel. Most of it came from a flaw in how our drones chose which sensor to listen to. After the fix it is about 4%, and the whole system collects 15% more data per joule.
• The policy we trained for this one city block ended 6% behind a well-tuned rule-based planner.

So we built a general version. It takes any layout as one file: 1 to 10 drones, several panels, indoor and moving sensors, wind, no-fly zones, 0.7 to 28 GHz. Here the drones simulate a few changes of plan, suggested by a neural network, before choosing one. On 240 scenarios they had never seen, that beat the rule-based planner by 6%.

The code, trained models and tests are all public, including an audit of the mistakes in our earlier versions:
github.com/veritas1407/Optimization-of-RIS-assisted-UAV-with-fedrated_learning

If you work on drones, 5G/6G or reinforcement learning, tell us what you would test next.

#6G #ReinforcementLearning #FederatedLearning #UAV #OpenSource
