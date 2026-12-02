# Benchmarks

Download-speed benchmarks are in `benchmarks/`.

## Download benchmark runner

Run locally:

```bash
python benchmarks/download_benchmark.py --help
```

A typical run benchmarks a small, deterministic subset (fixed configs, one shard each) and writes JSON output.

## CI integration

GitHub Actions runs a lightweight benchmark in warn-only mode to catch large regressions without failing CI on network variability.

See:

- `benchmarks/README.md`
- `.github/workflows/tests.yml`


