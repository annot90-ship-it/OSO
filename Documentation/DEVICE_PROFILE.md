# Device Profile Procedure

For Redmi Note 8T, capture measurements on the actual phone after Android startup and a defined idle period. Record Android build, RAM total, available RAM after OS/background services, free storage, CPU topology/frequency policy, GPU/DSP runtime availability, temperature, battery, and active processes.

Reserve 500 MB for other applications after measuring available RAM. The usable model budget is not simply 4 GB minus 500 MB: account for Android, app/runtime, model weights, working buffers, state/KV cache, audio buffers, and safety margin.

A GitHub runner profile is not a substitute. If a measurement is missing, leave it unknown rather than estimating it.
