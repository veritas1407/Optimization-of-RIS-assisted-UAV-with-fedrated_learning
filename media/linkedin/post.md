# LinkedIn post

Attach `media/film_v11/flood-film.mp4`. Tag Pratyaksh Agrawal by typing @ in LinkedIn.

---

A flood takes down the mobile network. The street sensors keep recording, but nobody can reach them.

What if drones went and fetched the data?

For our B.Tech project, Pratyaksh Agrawal and I simulated exactly that on the real buildings of a Mumbai neighbourhood: 3 drones, 24 sensors, 200 seconds in the air.

Share of the data collected:

• Flying straight from sensor to sensor: 67%
• Planning ahead: 90%
• Planning ahead, plus 3 battery boxes that store data until a drone flies by: 93%

Now the part that hurt.

This project began with a different idea: a smart panel on a roof that bounces the signal around buildings (a RIS, one of the big 6G topics). Our early results looked good.

Then we checked our radio model against a ray tracer. It made blocked signals 27 dB too weak, because it ignored bounces off other buildings. The city was already doing part of the panel's job.

So we retested in 26 real neighbourhoods, from Manhattan to Nairobi. For the price of one extra drone (the prices are our assumptions):

• Panels only: +1.3 points of data collected
• Storage boxes only: +7.8
• The best mix, mostly boxes and wired receivers: +19.1

Our favourite idea came last. Finding that out taught us more than the good early numbers did.

It is all simulation, and no real drone has flown yet. The code, trained models and tests are public, along with a list of what our older versions got wrong. You can run it on your own city:
github.com/veritas1407/Optimization-of-RIS-assisted-UAV-with-fedrated_learning

If you work in disaster response, drones or 5G/6G: what would stop this from working in a real flood?

#Drones #DisasterResponse #6G #ReinforcementLearning #OpenSource
