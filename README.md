# my_AFL++ (AFL-MLPACO)

AFL++ with online MLP seed evaluation, MC Dropout, 2D-ACO mutation scheduling,
and cooperative Actors sharing one central Learner and Redis pheromone state.

See [README.revision.md](README.revision.md) for the implementation, configuration,
validation history, and the experiment manager. Original AFL++ documentation is
preserved in [README.upstream.md](README.upstream.md).

## Build (Linux / WSL)

Prerequisites: GCC/make, zlib and hiredis development libraries, and an ONNX Runtime
C/C++ SDK. This implementation was tested with ONNX Runtime 1.16.3. Supply the SDK
path explicitly; it is not bundled in this repository:

```bash
make -j2 afl-fuzz NO_NYX=1 NO_PYTHON=1 ONNXRUNTIME=/absolute/path/to/onnxruntime
```

The Learner requires Python3 with torch, onnx and redis. Redis server must be
installed for the manager's default private Redis mode. Instrument the target
using AFL++ or an AFL-compatible compiler before fuzzing it.

## Run

```bash
# Defaults: 1 Actor, 6h, 1024MB target memory, 1000ms target timeout.
python3 run_experiment.py -i /absolute/seeds -- /absolute/target @@

# 4 Actors, each up to 12h, automatically bound to distinct available CPUs.
python3 run_experiment.py -N 4 -V 43200 -i /absolute/seeds -- /absolute/target @@

# Approximate execution-count budget per Actor; disable the default time budget.
python3 run_experiment.py -N 2 -V 0 -E 1000000 -m 2048 -t 500 \
  -i /absolute/seeds -- /absolute/target @@
```

Omit `@@` for a target reading standard input. The manager creates a separate
campaign directory, private Redis and central Learner, rejects excessive Actor
counts, and cleans up its own processes on completion or interruption. See
`python3 run_experiment.py --help` for CPU subsets and existing Redis options.

## Provenance and license

Based on AFL++ (upstream notices and Apache-2.0 license retained). Local MLP/ACO
changes and the experiment manager are provided in source form. Generated
binaries, caches, experiment outputs, credentials, and third-party ONNX Runtime
binaries are not included. Git symbolic links are retained for Linux checkouts.
