# Benchmark Lab

Benchmarks must be reproducible and label the execution target. GitHub-hosted CI measures the runner, not the Redmi Note 8T. Host results must never be presented as phone results.

Required measurements when a real model is available: cold start, steady-state throughput, peak resident RAM, context/state memory, CPU utilization, temperature, battery/power where available, and sustained-session stability. Record raw samples and measurement method.

No model weights are downloaded by this repository's CI. The current CI runs only lightweight validators and unit tests. Phone profiling remains blocked until a real device report is supplied.
