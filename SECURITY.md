# Security

OlympicBench grades code written by agents, so the verifier's isolation is part of the benchmark. Report privately anything that lets a policy:

- read simulator state outside its `obs` dictionary and `meta`, such as `MjModel`, `MjData` or the held-out seeds;
- leave the isolated subprocess, or change files, scores or logs written by the verifier;
- pass the `PhysicsIntegrityGuard` checks with physically invalid motion.

Use [private vulnerability reporting](https://github.com/reacher-z/OlympicBench/security/advisories/new) with the event, the policy file and the verifier output. Fixes ship in a new benchmark version with an updated `benchmark_manifest.json`.
