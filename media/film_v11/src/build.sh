set -e
mkdir -p dist
cat p_head.js p_city.js p_drone.js p_beam.js p_scene.js p_render.js > dist/all.js
sed -i "s#'\./\([a-z]*\)\.json'#'../\1.json'#g" dist/all.js
npx esbuild dist/all.js --bundle --minify --loader:.woff2=dataurl --loader:.woff=dataurl --outfile=dist/film.js --log-level=warning
