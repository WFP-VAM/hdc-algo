# Conda packaging for hdc-algo

`recipe.yaml` builds the noarch package `hdc-algo` with [rattler-build](https://rattler-build.prefix.dev/),
including the `stats` dependencies (scipy, bottleneck).

Publishing a GitHub release uploads it to the channel `https://geospatial.wfp.org/conda/`.

## Install

With pixi:

```toml
[workspace]
channels = ["conda-forge", "https://geospatial.wfp.org/conda"]

[dependencies]
hdc-algo = "*"
```

With conda or mamba:

```bash
mamba install -c conda-forge -c https://geospatial.wfp.org/conda hdc-algo
```

## Build locally

```bash
VERSION=0.6.0 pixi exec rattler-build build -r conda/recipe.yaml --output-dir build
```
