`viewer.js` is `view.js` bundled with three.js 0.188 (MIT licence, © three.js authors). To rebuild it:

```bash
npm install three@0.188 esbuild@0.28 && npx esbuild view.js --bundle --minify --legal-comments=inline --outfile=viewer.js
```
