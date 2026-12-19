# Multi-Sensor 3D Perception for Autonomous Driving

Continuous perception experiments with camera-only and camera-LiDAR detection, camera-only vector road mapping, CPU input prefetch, past-only motion updates and interactive visualization.

[Project page and demonstration](https://gcliu2299.com/perception.html)

![Perception pipeline](docs/figures/pipeline.png)

## Scope

This repository contains selected project-authored experiment scripts and compact measured results. It builds on BEVFormer, BEVFusion and MapTR/MapTRv2. It is not a new model architecture or an end-to-end driving controller.

The current presentation combines official BEVFusion detections and official MapTRv2 road vectors. BEVFormer fine-tuning and road-model adaptation are separate experiments. Timestamp-causal motion updates and measured inference throughput support continuous perception processing; the browser visualizes saved outputs rather than hosting GPU inference.

## Main implementation

| Directory | Contents |
|---|---|
| bevfusion/scripts | Camera-LiDAR inference, CPU prefetch profiling, 4 Hz input preparation, past-only motion updates and rendering |
| bevformer/scripts | Camera-only fine-tuning, data-index preparation, comparison and shared camera/BEV rendering |
| road_mapping/scripts | MapTRv2 inference/fine-tuning, label preparation, evaluation and road/object integration |
| results | Small measured comparison tables |
| docs | Method notes, figure assets and upstream references |

## Representative results

Detection on the same 81 nuScenes Mini validation keyframes:

| Model | Detection mAP | NDS |
|---|---:|---:|
| BEVFormer-Small official initialization | 0.3542 | 0.3989 |
| BEVFormer-Small selected fine-tune | 0.3826 | 0.4184 |
| BEVFusion official pretrained inference | 0.5820 | 0.5824 |

Two CPU prefetch workers increased warm-cache offline throughput from 2.645 to 6.641 sensor groups/s (2.51x). Four workers did not improve throughput further. Output interval and per-group latency are measured separately.

For road mapping on those 81 frames, pretrained MapTRv2 achieved mapping mAP 0.8029 versus MapTR V1's 0.7106. Expanded fine-tuning on 30 training scenes did not improve the separate five-scene validation split, so official weights remained selected. Original display-scene improvements were small and inconsistent.

These are small validation-subset results with official pretraining/development overlap. Detection mAP and mapping mAP use different definitions. The BEVFormer/BEVFusion comparison is not a controlled modality ablation.

## Reading the code

- `bevfusion/scripts/profile_prefetch.py`: serial/two-worker/four-worker benchmark, stage timing, input hashes and metric checks.
- `bevfusion/scripts/infer_frequency4.py`: ordered 4 Hz inference using two prefetch workers.
- `bevfusion/scripts/render_frequency4.py`: `PastOnlyTracks`, class-gated association and global-velocity propagation.
- `bevformer/scripts/train_mini.py`: explicit fine-tuning loop and checkpoint selection.
- `road_mapping/scripts/finetune_v2_expanded.py`: expanded-map fine-tuning with pretrained fallback.
- `road_mapping/scripts/evaluate_expanded_on_mini.py`: matched evaluation on the original display scenes.
- `road_mapping/scripts/render_road_vehicle_overlay.py`: road/object coordinate and timestamp alignment.

These are experiment scripts from an existing prepared Linux workspace, not a turnkey fresh-install package. Read [execution context](docs/execution_context.md) before running them. No new GPU end-to-end rerun was performed while preparing this repository.

## Data and weights

Raw nuScenes data, map expansion labels, checkpoints, generated videos and embedded-data HTML are excluded. Obtain data and official weights from their upstream sources and follow their terms. The project page hosts the visual demonstration; this repository focuses on implementation and compact evidence.

## Sources

See [upstream references and notices](THIRD_PARTY_NOTICES.md). Original model implementations and licenses are retained upstream; only local adapters and experiment code are selected here.

Copyright 2026 Guanchen Liu.
