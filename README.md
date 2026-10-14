# Sensor Fusion Lab

An interactive web lab for learning **multi-sensor tracking and data fusion** through
reproducible experiments on synthetic data with known ground truth. Built with Streamlit,
Plotly, NumPy and pandas; runs locally in a Podman container or a Python virtualenv.

> Learning prototype. It does **not** claim to meet the NATO C-UAS Data Challenge
> requirements; that can only be judged on the official dataset and evaluation methodology.

**Status:** Phases 1-6 (Ground Truth, Sensor Simulation, Tracking, Data Association, Sensor
Fusion, Evaluation) are implemented. Phases 7-8 appear in the navigation as *not implemented*.

## Quick start (Podman)

Prerequisites: Podman with a running machine (`podman machine start`) and a compose provider.
Check:

```bash
podman compose version
```

On this machine `podman compose` delegates to `podman-compose` 1.5.0. If `podman compose`
reports no provider, install one (`pip install podman-compose`) or call `podman-compose`
directly with the same arguments.

Start (production-like image, code baked in):

```bash
podman compose up -d --build
```

Open <http://127.0.0.1:8501>. The port is published on `127.0.0.1` only.

| Task | Command |
|---|---|
| Build / rebuild image | `podman compose build` |
| Start | `podman compose up -d` |
| Stop and remove container | `podman compose down` |
| Follow logs | `podman compose logs -f app` |
| Container status / health | `podman compose ps` |
| Shell inside | `podman compose exec app bash` |

### Development mode (live reload, tests)

`compose.dev.yaml` bind-mounts the source code into the container, so edits on Windows
appear after a browser refresh without rebuilding. Rebuild only when `requirements*.lock`
or the `Containerfile` change.

```bash
podman compose -f compose.yaml -f compose.dev.yaml up -d --build
```

After changing `requirements*.lock` or the `Containerfile`, recreate the container:
`podman-compose up --build` rebuilds the image but keeps the running container.

```bash
podman compose -f compose.yaml -f compose.dev.yaml down
```

```bash
podman compose -f compose.yaml -f compose.dev.yaml up -d --build
```

Run the tests in the container:

```bash
podman compose -f compose.yaml -f compose.dev.yaml run --rm app pytest
```

Stop:

```bash
podman compose -f compose.yaml -f compose.dev.yaml down
```

### Where data is stored

Every experiment is written to `./artifacts/experiments/<experiment_id>/` on the host
(bind-mounted to `/app/artifacts`). It survives container rebuilds and `down`.

```
artifacts/experiments/20261014-153012-ground_truth-a1b2c3/
  experiment.json         id, seed, resolved config, config hash, algorithm version,
                          status, runtime, metrics, artifact paths
  config.yaml             the exact scenario, loadable again as input
  truth/ground_truth.csv  ground truth (answer key)

artifacts/experiments/20261014-160501-sensors-d4e5f6/      (parent_id = a ground-truth experiment)
  experiment.json
  config.yaml                       ground-truth ID + hash, seed, sensor list
  observations/observations.csv     what algorithms may read
  truth/observation_links.csv       answer key: observation -> object / false alarm, errors
  truth/detections.csv              answer key: every (scan, object) opportunity, incl. misses

artifacts/experiments/20261014-170000-association-1a2b3c/  (parent_id = a sensor experiment)
  experiment.json, config.yaml      shared tracker parameters, variants, per-variant metrics
  variants/<name>/...               states, events, decisions, candidates, predictions, evaluation/

artifacts/experiments/20261014-190000-evaluation-7a8b9c/   (parent_id = a sensor experiment)
  results.csv                       one row per (sweep value, seed, configuration) with all metrics
  summary.csv, paired.csv           means / 95 % CIs, and fused-vs-best-single verdicts

artifacts/experiments/20261014-180000-fusion-4d5e6f/       (parent_id = a sensor experiment)
  configurations/<fused | only-<sensor>>/...  states, events, decisions, candidates, stream, dropped,
                                              evaluation/ (grid matches, per object, per track, verdicts)

artifacts/experiments/20261014-161200-tracking-0a1b2c/     (parent_id = a sensor experiment)
  experiment.json                   tracker parameters, sensor ID, evaluation metrics
  config.yaml
  tracks/track_states.csv           tracker output: state + full covariance per track per scan
  tracks/track_events.csv           lifecycle: created / confirmed / deleted
  tracks/decisions.csv              what the tracker did with each observation
  evaluation/matches.csv            track <-> true object matches with errors (uses truth)
  evaluation/per_object.csv, evaluation/per_track.csv
```

## Production deployment (sfl.dovbeta.com)

Runs on the shared dovbeta.com host next to other projects: one host-level Caddy terminates HTTPS and
reverse-proxies `sfl.dovbeta.com` to the container on `127.0.0.1:8501`, behind HTTP basic auth.

| File | Purpose |
|---|---|
| `infra/sfl.caddy` | Caddy site (HTTPS, security headers, basic auth via a server-only include) |
| `infra/compose.prod.yaml` | override: `restart: always`, so `podman-restart.service` restores it after reboot |
| `infra/setup-server.sh` | one-time: artifacts dir ownership, generates the basic-auth password |
| `infra/deploy.sh` | pull, build (host network), restart, health check, sync Caddy site |

Deploy an update (on the server, as root):

```bash
cd /opt/sensor-fusion-lab && infra/deploy.sh
```

Credentials are stored only on the server in `/root/sfl-credentials.txt` (plain) and
`/etc/caddy/sfl-auth.conf` (bcrypt hash). Experiment data lives in `/opt/sensor-fusion-lab/artifacts`.

## Without containers (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.lock
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The same commands work in WSL / Linux with `python3` and `.venv/bin/python`.

## Architecture

```
app.py                     Streamlit entry point: navigation only
app_pages/                 one Streamlit page per section (thin: collect input, show output).
                           Not named pages/: Streamlit would auto-register that folder and
                           bypass app.py navigation on direct URLs.
ui/                        Streamlit helpers: phase catalogue/status, table <-> config conversion
src/sensor_fusion_lab/     scientific code - never imports Streamlit
  rng.py                   one seed -> independent, named random streams
  simulation/
    config.py              ScenarioConfig, motion models, validation, YAML/dict mapping
    random_scenario.py     seeded random scenario generation from parameter ranges
    motion.py              closed-form piecewise constant-acceleration motion
    ground_truth.py        sampling trajectories on the time grid -> GroundTruth table
    summary.py             scenario statistics (speeds, path lengths, closest approach)
  experiments/
    record.py              ExperimentRecord, status, config hash, experiment IDs
    store.py               file-based experiment store (JSON + YAML + CSV)
    ground_truth_runs.py   Phase 1 runner, reload, reproducibility check
  observations.py          the observation model: the only data algorithms may consume
  sensors/
    config.py              SensorConfig / SensorSuiteConfig, validation, YAML/dict mapping
    simulate.py            measurement model, detection, latency, false alarms, field of view
    statistics.py          per-sensor diagnostics (empirical Pd, RMSE, NEES, latency)
  tracking/
    kalman.py              constant-velocity Kalman filter: predict, update (Joseph form), NIS
    tracker.py             single-sensor tracker: baseline association, track lifecycle
    explain.py             replays one predict/update step with every intermediate matrix
  association/
    gating.py              Euclidean and Mahalanobis (chi-square) gates
    assignment.py          greedy and optimal (Hungarian, max pairs then min cost) assignment
    associate.py           one association step + the named variants compared in Phase 4
  fusion/
    adapters.py            sensor-specific processing outside the engine (enable, covariance scale)
    timing.py              offline / reorder buffer (drop late) / naive time handling
    engine.py              centralized observation-level fusion: adapters -> timing -> one tracker
  evaluation/resample.py   every configuration's estimates on a common time grid (fair comparison)
  evaluation/mot.py        GOSPA, CLEAR MOT (MOTA/MOTP), IDF1, MT/PT/ML, fragmentations, duplicates
  evaluation/statistics.py means, 95 % confidence intervals, paired fused-vs-best-single verdicts
  evaluation/tracking.py   tracks vs ground truth: optimal matching, RMSE, NEES, coverage, switches
  evaluation/association.py  verdict for every association decision (answer key)
  experiments/sensor_runs.py  Phase 2 runner, loaders, reproducibility check
  experiments/tracking_runs.py  Phase 3 runner: tracker gets observations only, then evaluation
  experiments/association_runs.py  Phase 4 runner: several association variants on identical input
  experiments/fusion_runs.py  Phase 5 runner: fused vs each sensor alone, fixed parameter policy
  experiments/evaluation_runs.py  Phase 6: Monte Carlo study over seeds x sweep x configurations
  visualization/           Plotly figure builders (pure functions)
configs/scenarios/         preset scenarios (YAML)
configs/sensors/           preset sensor suites (YAML)
tests/                     numerical tests; tests/ui/ = UI tests (Streamlit AppTest)
```

Data flow in Phase 1:

```
UI form / YAML preset ──► ScenarioConfig (validated) ──► simulate_ground_truth()
     (random mode: seed + ranges ──► generate_random_scenario() ──► ScenarioConfig)
                                                        │
                                   GroundTruth table ◄──┘
                                          │
                     ExperimentStore: experiment.json + config.yaml + truth/ground_truth.csv
                                          │
                                   Plotly figures and tables in the UI
```

### Ground truth stays away from the algorithms

Ground truth is the answer key. Later only the sensor simulator (to create observations) and
the evaluator (to score results) may read it; tracking, association and fusion get sensor
observations only. This is enforced by:

1. **Module boundary.** Ground truth lives in `sensor_fusion_lab.simulation`.
   `tests/test_truth_boundary.py` fails if any module under `tracking/`, `association/` or
   `fusion/` imports it. The check is active before those packages exist.
2. **Storage boundary.** Ground truth is written to `truth/`; observations and algorithm
   outputs will get their own directories.
3. **Data model.** Future observation types carry no object ID; the simulator keeps the
   observation-to-object answer key separately for the evaluator.

## World conventions

- One flat 2D Cartesian frame: `x` east, `y` north, metres. Velocity m/s, acceleration m/s².
- Time is seconds since scenario start. Samples at `t_k = k * dt`, `k = 0 .. duration/dt`
  (both ends included); `duration` must be a whole number of steps.
- Headings in the random generator: degrees counter-clockwise from east.

### Motion models

- `constant_velocity` - straight line, constant speed: `p(t) = p0 + v0 t`. No maneuvers.
- `maneuvering` - piecewise constant acceleration with maneuvers at given times:
  `set_velocity` (instant jump to a new velocity, stop accelerating) and
  `set_acceleration` (constant acceleration from the current velocity; `[0, 0]` stops it).
  Evaluated in closed form, `p = p0 + v0 τ + ½ a τ²`, so there is no integration error.

Limitation: velocity jumps are instantaneous, which no physical object can do. Coordinated
turns and other models will come only once the baseline is in use.

## Sensor model (Phase 2)

At each scan (`time_offset_s + k / rate_hz`), for each object inside the sensor's field of view:

- detected with probability `detection_probability` (otherwise: a missed detection, no report);
- reported position `z = p_true(t) + v`, `v ~ N(0, diag(noise_std²))`, with `p_true` evaluated
  exactly at the scan time;
- reported covariance `R = diag(reported_std²)` (defaults to the real noise; set it differently
  to model an over-confident or conservative sensor);
- delivered at `measured_at + latency_s + U(0, latency_jitter_s)`.

Plus `Poisson(false_alarms_per_scan)` false alarms per scan, uniform in the field of view.
Reports within a scan are shuffled so list order does not reveal false alarms.

**Simulation assumption:** every synthetic sensor measures Cartesian `(x, y)` in the shared world
frame. Real sensors do not (radar: range/bearing in its own frame; camera: pixels); converting
them, with their uncertainty, is an adapter's job before fusion.

Randomness: each sensor has its own stream (`sensor/<id>`), false alarms and report order have
separate streams. Detection, noise and latency draws are made for every (scan, object), so with
the same seed changing `noise_std` rescales the same noise and changing `detection_probability`
only adds or removes detections ("common random numbers").

## Tracking (Phase 3)

One Kalman filter per track, state `[px, py, vx, vy]`, constant-velocity motion with
white-noise-acceleration process noise `q`. Measurement covariance `R` is taken from each
observation (the sensor's *reported* uncertainty). New tracks start *tentative* from one
measurement (velocity 0 ± `initial_velocity_std`), are *confirmed* after `confirm_hits`
updates and deleted after a timeout without updates.

Association in Phase 3 is a deliberately simple **placeholder**: greedy nearest neighbour with a
Euclidean gate in metres. Phase 4 replaces it with statistical (Mahalanobis) gating and optimal
assignment. Data is processed in `measured_at` order (offline); arrival-order processing and late
data are Phase 5 topics.

The run-time boundary: `run_tracking_experiment` gives the tracker the output of
`load_observations()` (no answer key) and loads ground truth only afterwards, for evaluation.
A test spies on the tracker's input to verify it.

The Phase 3 metrics are intentionally basic (RMSE, NEES, coverage, false tracks, fragmentation,
ID switches from a per-time optimal matching); Phase 6 adds established multi-target metrics.

## Data association (Phase 4)

Phase 4 runs the same tracker several times on the same observations, changing only the association:

| Variant | Gate | Assignment | Cost | Confirmed first |
|---|---|---|---|---|
| `nearest_neighbour` (Phase 3 baseline) | Euclidean, metres | greedy | distance | no |
| `gnn_euclidean` | Euclidean, metres | optimal (Hungarian) | distance | yes |
| `gnn_mahalanobis` | chi-square, probability P_G | optimal | d² | yes |
| `gnn_likelihood` | chi-square, probability P_G | optimal | d² + ln\|S\| | yes |

Optimal assignment first maximises the number of in-gate pairs, then minimises total cost (each track
has a private "no observation" option that is dearer than any in-gate pair). With "confirmed first",
confirmed tracks are assigned before tentative ones, so new tracks with huge gates cannot steal
observations.

Every decision is stored (`candidates.csv`: each nearby track-observation pair with its outcome:
assigned / in gate but not chosen / outside gate) and judged with the answer key (correct, wrong
object, false alarm used, duplicate track started, ...).

Measured, not assumed: on the bundled scenarios the optimal assignment with confirmed-first priority
reduced ID switches on closely spaced objects, while the chi-square gate at P_G = 0.99 *increased*
duplicate tracks on maneuvering objects, because the constant-velocity model underestimates the real
innovation during turns. The gate-calibration plot shows this.

## Sensor fusion (Phase 5)

Centralized observation-level fusion: adapters (per sensor) -> time handling -> one shared tracker.
Every Phase 5 experiment runs the fused configuration and, by default, each sensor alone, with:

- the same association variant, motion model, lifecycle rules and time handling;
- gate and timeouts derived from *published* sensor metadata by one fixed policy (gate = k x largest
  reported σ, timeouts = multiples of the longest sensor period);
- scoring on a **common time grid**: each track's latest estimate is predicted to every grid time, so a
  slow sensor is also judged between its updates.

Time handling: `offline` (reference), `buffer` (real-time reorder buffer; late data dropped; `0` =
process on arrival), `naive` (arrival time used as measurement time - shows the error). A
*correlated copy* option feeds one sensor twice to show the effect of non-independent errors.

Measured on the bundled presets (seed 42, `two_crossing`): fused position RMSE 2.71 m vs 4.29 / 4.27 m
for each sensor alone, but fused velocity RMSE 2.18 m/s vs 1.59 m/s for the precise sensor alone.
With the `overconfident` preset, fusion is worse than the better sensor until the over-confident
sensor's covariance is scaled in its adapter (then 2.90 m, best of all).

Not implemented: track-level fusion (explained on the page), out-of-sequence measurement
processing (late data is dropped or buffered instead).

## Evaluation (Phase 6)

A *study* repeats the Phase 5 comparison (each sensor alone vs fused) over N seeds and, optionally, a
sweep of one sensor parameter (noise scale or detection probability, for all or one sensor). The
ground truth stays fixed; seeds are shared across sweep values (common random numbers).

Metrics, all on the common time grid and with their blind spots explained on the page: GOSPA
(p = 2, alpha = 2, cut-off c; split into localisation / missed / false), CLEAR MOT (MOTA, MOTP,
ID switches with persistent matching), IDF1, mostly tracked / lost, fragmentations, duplicate
tracks, plus RMSE, NEES, coverage and association accuracy from earlier phases.

Claims are paired and conservative: per seed, fused minus the best single sensor (chosen per metric
and setting); "fusion better / worse" only when the Student-t 95 % interval of the mean difference
excludes zero. Many comparisons are made at once, so about 1 in 20 can look significant by chance.

Measured (two_crossing + two_contrasting, 10 seeds): fused GOSPA 4.20 m vs 5.91 m for the best single
sensor (significant); velocity RMSE not significantly different; with sensor A's noise x2, fused
velocity RMSE is significantly *worse* than sensor B alone (2.52 vs 1.81 m/s), while position is
still better.

## Reproducibility

- A run is determined by its resolved config. Manual scenarios are fully deterministic; the
  seed is stored and will drive sensor noise from Phase 2.
- Random scenarios: `seed` + ranges -> NumPy `SeedSequence` streams per named component
  (`rng.py`). Changing maneuver settings never changes start states; adding objects never
  changes earlier ones.
- `config_hash` = SHA-256 of the canonical resolved config. Equal hashes = identical inputs.
- CSV floats are written with round-trip precision; reloading gives bit-identical values.
  *Experiments History → Check reproducibility* re-simulates and compares.
- Same results are expected across machines for Phase 1 (only IEEE-754 `+ * /` on the same
  inputs). Later phases using linear algebra may differ in the last bits across CPUs/BLAS
  builds; tests there will compare with tolerances.

## Dependencies

Phase 1 needs only `streamlit`, `plotly`, `numpy`, `pandas`, `pyyaml` (+ `pytest`). SciPy,
OpenCV and Ultralytics will be added in the phases that need them.

`requirements.lock` / `requirements-dev.lock` pin every package (including transitive ones),
resolved in `python:3.12-slim-bookworm`. To update:

```bash
podman run --rm docker.io/library/python:3.12-slim-bookworm sh -c "pip install -q streamlit plotly numpy pandas pyyaml >/dev/null && pip freeze"
```

Paste the output into `requirements.lock`, run the tests, rebuild.
