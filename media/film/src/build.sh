cat p_head.js p_world.js p_drone.js p_beam.js p_mats.js p_scene.js p_render.js > src9.js
npx esbuild src9.js --bundle --minify --loader:.woff2=dataurl --loader:.woff=dataurl --outfile=dist/film.js --log-level=warning
