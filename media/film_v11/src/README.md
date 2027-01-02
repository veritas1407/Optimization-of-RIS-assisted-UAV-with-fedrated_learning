# Source of the flood film

Renders the 54 s film offline with Three.js. Flight paths, links and counters replay one recorded flight of `v11/flood.py`
(sensor layout 0, seed 8), judged by ray-traced maps. The rays in the third scene are the paths Sionna RT finds for one blocked link of
the flight without boxes. Buildings are real outlines; where the map has no height, the usual height of the neighbours is used.
Drones, sensors and boxes are drawn larger than life. The flood, the rain and the water are scenery and change nothing in the radio model.

The recorded data is in the JSON files here. To make it again, run this in the main folder (`rays.py` needs `requirements_raytrace.txt`):

```bash
python -m v11.flood plan data/flood && python -m v11.flood trace data/flood
```

```bash
python media/film_v11/src/export.py data/flood 0 8 && python media/film_v11/src/rays.py
```

Rendering needs Node, Playwright with Chromium (path at the top of `shot.mjs`), NumPy and ffmpeg. In this folder:

```bash
npm install && bash build.sh && python audio.py
```

```bash
node shot.mjs frames r0,1620,1
```

```bash
ffmpeg -framerate 30 -i frames/%05d.jpg -i audio.wav -c:v libx264 -crf 20 -pix_fmt yuv420p -c:a aac -shortest film.mp4
```

Buildings: Overture Maps, © OpenStreetMap contributors and others, ODbL.
