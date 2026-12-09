## What this changes

## How it was checked

- [ ] `pytest` for the touched suites and `ruff check src tests scripts`
- [ ] `web/`: `npx tsc --noEmit`, `npx vitest run`, `npx vite build` (viewer changes only)
- [ ] Frozen benchmark code is unchanged, or `benchmark_manifest.json` is regenerated and the reason is above
