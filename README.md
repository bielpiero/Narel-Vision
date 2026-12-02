# NAREL-Vision

RGB-D perception and semantic map refinement for the SARA assistive wheelchair. The pipeline refines an initial semantic map (A) using perceived objects (B), then supports human review (C).

## Layout

- `narel_vision/perception/`: RGB-D geometry, object tracking and ROS 2 node.
- `narel_vision/refinement/`: alignment, correction, navigability and human review.
- `narel_vision/evaluation/`: map, perception and topology metrics.
- `config/`: configuration; `examples/`: original synthetic example translated to English.
- `tests/`: offline regression tests; `results/`: generated maps, logs, tables and images.

## Offline reproduction

Run from the repository root with Python 3.10+:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m narel_vision.refinement.refine --map examples/map_A.json --perception examples/perception.json --pose 1 2 0 --output results/maps
python -m narel_vision.evaluation.evaluate --gt examples/ground_truth_map.json --map A=examples/map_A.json B=results/maps/map_B_compatible.json --output results/tables/metrics.csv
python -m narel_vision.evaluation.evaluate_perception --gt examples/ground_truth_map.json --perception examples/perception.json --pose 1 2 0 --output results/tables
python -m narel_vision.evaluation.topology A=examples/map_A.json B=results/maps/map_B_compatible.json
```

The pose is the one specified in the original synthetic example documentation. The full map document contains review metadata; use the `_compatible.json` exports for map-only consumers. These are synthetic data, not physical experiments.

## Human review

Install `requirements.txt` for the optional UI and detector. From the repository root:

```bash
PYTHONPATH=. streamlit run narel_vision/refinement/review_panel.py -- --map results/maps/map_B.json
```

The optional floor-plan visualizer imports `models.semantic_models` and `services.map_visualizer` from the external Mapper project, using `MAPPER_PATH`. The current Mapper API and schema must be verified before integration. The review panel can operate without the visualizer if the imports are absent.

## ROS 2

Install ROS 2 dependencies for the chosen distribution and the detector dependencies. Build this ament_python package in a colcon workspace, source its install setup, then run `ros2 launch narel_vision perception.launch.py`. Verify camera topics, TF frames, camera extrinsics and detector weights in `config/config.yaml` before using hardware. The detector weights are not bundled. The ROS 2 camera pipeline and interactive review UI have not been executed in this environment.

## Migration

Python package, modules, CLI flags, configuration keys, perception topics and example room labels now use English. Existing ROS publishers/subscribers and stored JSON/YAML files may require migration. Spanish class aliases are intentionally retained in `synonyms` to support input maps authored in Spanish. License and maintainer metadata need confirmation from the authors. See `docs/audit.md`.
