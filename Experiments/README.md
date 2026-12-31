# Experiment Registry

Every experiment must have a unique ID, project version, exact Git commit, baseline, configuration, metrics, artifact references, outcome, and rollback point. Use one JSON file per run under `Experiments/Registry/`.

- Copy `Experiments/templates/experiment.template.json`.
- Set status to `planned` before running anything.
- Record measured values with units, method, device, and timestamp.
- Never enter invented or estimated values as measurements.
- Mark unavailable fields explicitly in notes; keep status `blocked` if a required measurement cannot be made.
- Keep model weights and large datasets outside Git; record source, revision, license, and SHA-256 only.

Validate: `python Tools/oso_lab.py validate-experiment path/to/record.json`.
Render a factual summary: `python Tools/oso_lab.py report path/to/record.json`.
