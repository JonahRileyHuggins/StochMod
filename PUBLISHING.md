# Publishing stochmod to PyPI

This repo is set up for binary wheels via `.github/workflows/wheels.yml`.

## One-time PyPI setup

1. Create accounts (enable 2FA):
   - https://pypi.org/account/register/
   - https://test.pypi.org/account/register/ (optional dry run)

2. On PyPI, create a project or wait for the first Trusted Publishing upload.

3. Configure **Trusted Publishing** (recommended, no API token in GitHub secrets):
   - PyPI → Account settings → Publishing → Add a new pending publisher
   - Owner: `JonahRileyHuggins`
   - Repository: `StochMod`
   - Workflow: `wheels.yml`
   - Environment: `pypi`

4. In GitHub → Settings → Environments, create an environment named `pypi`
   (optional protection rules / required reviewers).

## Local dry-run

```bash
python -m pip install -U build twine
python -m build
twine check dist/*
```

Install the local wheel in a clean venv and import:

```bash
python -m venv .venv-smoke
# Windows:
.venv-smoke\Scripts\activate
pip install dist\stochmod-0.1.0-*.whl
python -c "from stochmod import StochasticModule; print(StochasticModule)"
```

## Release checklist

1. Bump `version` in `pyproject.toml` (never reuse a published version).
2. Commit and push to `main`/`master`.
3. Confirm the **Build wheels** workflow is green.
4. Create a GitHub Release with tag `v0.1.0` (matching the version).
5. The `publish` job runs on `release: published` and uploads to PyPI via OIDC.

## Manual upload (fallback)

If Trusted Publishing is not configured yet:

```bash
twine upload --repository testpypi dist/*
twine upload dist/*
```

Use a PyPI API token with scope limited to `stochmod`.

## Notes

- Wheels ship `_stochmod_core`. Users still need a C compiler for **per-model**
  `libmodel` codegen on first `StochasticModule(...)` for a given SBML file.
- `tests/data/GS-*.xml` is excluded from the sdist (too large for PyPI).
- Vendored `third_party/pybind11` is excluded from the sdist; build uses the
  `pybind11` package from `[build-system].requires`. Eigen headers remain vendored.
