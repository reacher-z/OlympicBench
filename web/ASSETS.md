# Third-party assets

Every third-party file shipped in `web/` is listed here with its source and license.
Only CC0, MIT, BSD, or first-party assets are allowed on the public site.

| Asset | Files | Source | License |
|---|---|---|---|
| three.js (library, incl. GLTFLoader, OrbitControls, meshopt decoder) | bundled into `dist/app/*.js` | https://github.com/mrdoob/three.js (r187, npm `three@0.187.0`) | MIT |
| simple-icons mark: `googlegemini` (team logo) | inlined SVG path in `dist/app/*.js` (from npm `simple-icons@16.40.0`, `icons/googlegemini.svg`) | https://github.com/simple-icons/simple-icons | CC0-1.0 (brand marks remain trademarks of their owners) |
| Unitree G1 meshes (converted) | `public/assets/g1.glb` | MuJoCo Menagerie `unitree_g1` (Unitree Robotics), built by `scripts/build_web_assets.py` | BSD-3-Clause |

Procedural geometry and materials generated in code are not listed. The OpenAI badge is a
typographic wordmark drawn in code; logos dropped at `public/logos/<provider>.svg` (`openai`,
`google`, `baseline`) replace the default mark at build time and must be listed here.

First-party assets: `public/brand/wordmark-light.svg` and `public/brand/wordmark-dark.svg` are the
OlympicBench wordmarks. `public/thumbs/<event>.jpg` (640x360 event-card thumbnails) and `public/og.jpg`
(1200x630 share image) are frames rendered by this app from the recorded replays in `public/replays/`.
