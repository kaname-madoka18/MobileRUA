# Contributing to MobileRUA

Thank you for contributing to MobileRUA!

## Architecture Rules

1. **First-party embodiment code**: All R1 Pro and AgiBot G1 kinematics, geometry, and control tools live directly under `mobilerua/robots/`. Do not add git submodules, `vendor/` directories, or third-party source checkouts to the repository.
2. **Light top-level imports**: `import mobilerua` must not eagerly import `PyYAML`, `pydantic`, `numpy`, `scipy`, `torch`, or simulator packages so lightweight worker environments can load `mobilerua` cleanly.
3. **External large binary assets**: Meshes, affordance tables, textures, and simulator weights are tracked only by digest in `mobilerua/robots/r1_pro/asset_manifest.json` and managed outside git via `mobilerua.robots.r1_pro.asset_cache`.
4. **Site configuration isolation**: Never commit internal IP addresses, private mount points, API keys, or user-specific paths. Keep host overrides in gitignored `*.local.yaml` files.

## Running Tests

Run the CPU unit and contract suite from a clean checkout:

```bash
pytest -q tests
```

Run open-source hygiene and wheel build checks before opening a pull request:

```bash
python -m compileall -q mobilerua scripts
python -m pip wheel --no-deps --no-build-isolation -w dist .
```
