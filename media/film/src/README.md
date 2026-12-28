# Film source

Renders the 52 s film offline with Three.js. Drone paths, links and live counters replay `trace.json`, one
recorded mission (`python -m v9.export_trace --case building:ctde_bits:0 --seed 5000002`). Drones, sensors
and the panel are drawn larger than life, and the buildings outside the 500 m area are scenery.

Needs Node, a Playwright install with Chromium, Python with NumPy and SciPy, and ffmpeg. The path to Playwright is at the
top of `shot.mjs`; change it for your machine.

```bash
npm install && mkdir -p dist && bash build.sh && python audio.py
```

```bash
node shot.mjs frames r0,1560,1
```

```bash
ffmpeg -framerate 30 -i frames/%05d.jpg -i audio.wav -c:v libx264 -crf 20 -pix_fmt yuv420p -c:a aac -shortest film.mp4
```
