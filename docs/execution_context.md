# Execution context

The original scripts expect a shared project root containing sibling bevformer, bevfusion and road_mapping modules. This layout is preserved in the repository. GPU scripts require the corresponding pinned upstream runtime, compiled operators, compatible packages, official weights and prepared nuScenes indices. Empty data/runtime directories are not sufficient.

## Important dependencies

- Fusion scripts reuse `infer_mini.py` setup through a source-prefix adapter. Keep the paired scripts at the same revision. This is historical experiment plumbing rather than a public stable API.
- `render_frequency4.py` imports the sibling `bevformer/scripts/render_dynamic.py`; both are included. The core `PastOnlyTracks` operates on detection dictionaries with global positions, velocities and timestamps.
- Road/object integration imports both rendering modules. It needs exported road events, camera calibration/poses and object predictions.
- Several evaluation/export scripts reference earlier run reports or Ground Truth files. Their prerequisites must exist before invocation.
- V2 runtime preparation imports the pinned upstream MapTR tree, isolates pooling wrappers and uses the established detector dependency stack. Those large runtime trees are not vendored here.
- Historical GPU scripts include fixed `/workspace` paths and 40/50 GB quota assumptions. Check these guards before executing on a different workspace; do not treat them as current account storage readings.
- Several experiments have fixed output directories. Preserve old runs and choose a new destination before rerunning.

## HTML integration

`integrate_road_replay.py` records a historical base hash and refuses changed HTML. This guard must remain: inspect/rebase against a new template rather than disabling it or overwriting the current viewer. The final user-edited viewer includes changes beyond the earlier generator template. Embedded real-camera data and library bundles are not included in this source selection.

## Verification scope

Local preparation checked Python syntax, the selected dependency links, obvious credential patterns, authoring-agent boilerplate and result-table integrity. Core inference/prefetch, temporal-update and integration logic was inspected; this does not establish a line-by-line manual audit of every third-party implementation or a fresh-environment reproduction. No training/inference or cloud compute was started for publication preparation.

Experimental results remain unchanged. Failed fine-tuning is not presented as an accuracy gain. Third-party model and dataset license requirements remain applicable.
