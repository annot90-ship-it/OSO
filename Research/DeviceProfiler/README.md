# Device Profiler

Purpose: collect actual target-device constraints. Required profile includes Android version, total and available RAM after OS startup, a separate 500 MB reserve for other apps, free storage, CPU/GPU/DSP runtime availability, thermal state, battery state, and background load.

The supplied schema and validator do not collect phone data themselves. Populate a profile from an actual Android/ADB measurement and mark the source. Host CI data is host-only and cannot satisfy the Redmi Note 8T profile.
