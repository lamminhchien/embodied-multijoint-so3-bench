# embodied-multijoint-so3-bench

An isolated, GPU-accelerated **26-DOF Embodied Multi-Joint SO(3) Physics Benchmark** on seamless procedural rubble terrain (`321 x 321` heightfield, `seam_err = 0.0`) with Coulomb friction, `dt = 1/60 s` integration, and limb-severance fault-tolerance testing.

## Architecture

```
[321x321 Terrain Gen] ---> [StaticMapSO3Env (26-DOF, SO(3), Coulomb)] ---> [28D Body + 26x24D SE(3) Tokens]
                                      ^                                               |
                                      +------- [26-DOF PD Targets @ 60 Hz] <----------+
```

## Quick Start

```bash
pip install -r requirements.txt
pytest -q
python benchmarks/run_benchmark.py --seed 42 --steps 600
```

## Baseline Results (`seed=42`, `steps=600`, `num_envs=32`, `cuda`)

| Controller | NaN | Fling Air % | Active Legs | Min Duty % | Mean Dist | Step (ms) | Transcendentals |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ZeroPriorPD` | 0 | 0.0% | 4.718 | 49.557% | 29.029 | 26.75 | 0 |
| `PadeRationalMLP` | 0 | 0.0% | 4.611 | 45.339% | 35.285 | 29.64 | 0 |

- **Mirror Parity Error**: `1.19e-07` (`<= 1e-6`)
- **Limb-Severance Recovery**: `100.0%` (`severed_max_torque = 0.0`)

> **Note**: All distance and power metrics are reported in **simulation units** (`gravity = 196.2` sim-units/s², not SI meters/Watts). `PadeRationalMLP` is an **untrained sanity baseline** verifying 60 Hz throughput, zero NaNs, zero transcendental operations, and sagittal mirror parity (`1.19e-07`).

## Documentation
- [Benchmark Protocol](docs/BENCHMARK_PROTOCOL.md)
- [Failure Ledger](FAILURE_LEDGER.md)

## Author & Attribution
- **Author**: Lam Minh Chien — Independent Researcher (B.Eng. Alumnus, University of Technology and Education - The University of Danang, UTE-UDN)
- **ORCID**: `https://orcid.org/0009-0009-7275-7911`
- **License**: Apache-2.0
