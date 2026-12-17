# TRACE-VLA

**Trajectory-Indexed Grounding and Evidential Reasoning for Vision-Language-Action Planning** · AAAI 2027

Zhiguo Zhao, Kun Chen, Xiaoxi Hu, Cairong Zhao, Cong Zhao, Yuxiong Ji

TRACE-VLA grounds each candidate waypoint in scene, agent, and map tokens.
It uses grounding ambiguity and action uncertainty to decide when to expand
the search, then ranks feasible trajectories using likelihood, risk, and
constraint penalties.

This repository contains the PyTorch implementation of the method core.
You can run the example and tests on CPU without model weights or a dataset.
Full training and evaluation require a separate
[OpenDriveVLA](https://github.com/DriveVLA/OpenDriveVLA) setup, a multimodal
decoder adapter, and prepared data.

## Quick start

The CPU example and tests were verified with Python 3.10, NumPy 1.26.4,
and PyTorch 2.5.1. On Linux or macOS, run

```bash
git clone https://github.com/ZhiguoZhao/TRACE-VLA.git
cd TRACE-VLA
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python examples/minimal_pipeline.py
python -m unittest discover -s tests -v
```

The [example](examples/minimal_pipeline.py) uses synthetic projected tokens,
decoder states, risk scores, filter flags, and calibration samples. Its JSON
output shows the search budget, selected candidate, calibrated unsafe
probability, and conformal radius. These values illustrate the API and
carry no benchmark or safety guarantees.

## Implementation

| Component | Source |
| --- | --- |
| Trajectory-Indexed Grounding (TIG) | [Sparse assignment and grounded slots](tracevla/grounding.py) |
| Grounded Evidential Risk Reasoning (GERR) | [Chain-of-Risk records](tracevla/risk.py) and [evidential heads](tracevla/evidential.py) |
| Training losses and candidate ranking | [Objectives](tracevla/objectives.py) |
| Uncertainty-Guided Trajectory Planning (UGTP) | [Adaptive decoding](tracevla/adaptive_planning.py) and [constraints](tracevla/planning_constraints.py) |
| Calibration | [Monotone Platt scaling](tracevla/calibration.py) and [conformal prediction](tracevla/conformal.py) |
| Validation settings | [Selection checks](tracevla/validation_selection.py) and [reference configuration](configs/trace_vla_aaai.json) |

## Connecting a decoder

1. Project scene, agent, and map tokens to a common hidden dimension. Pass
   the tensors in that order to `TrajectoryIndexedGrounding`. Use the UniAD
   `LIDAR_TOP` frame (right, forward) for planar coordinates in meters.
2. Supply a decoding callback to `UncertaintyAdaptiveDecoder.run_two_pass`.
   Start with one candidate, four support tokens per waypoint, and a 2 m
   corridor. If either mean uncertainty exceeds 0.5, the callback recomputes
   six candidates with up to eight support tokens and a 4 m corridor.
3. For each candidate, condition the trajectory decoder on grounded slots
   and the risk decoder on slots plus encoded assignments. Parse the risk
   record with `GroundedRiskRecord.parse_grounded` against the positive
   support at the reported timestep. Mark failed parses in `risk_valid`.
   Pool the replayed coordinate-token states for each of the six waypoints
   at 0.5 s intervals and pass them to `GroundingAwareEvidentialHead`.
4. Return a `PlanningPassResult` with a `payload["branches"]` entry per
   candidate. Supply `collision_free` and either `map_boundary_valid` or both
   `route_valid` and `drivable_region_valid`. Handle a selected index of
   `None` as abstention.
5. Fix the selection policy before fitting the calibrators on held-out
   samples. Use only predicted scene information at inference.

## Citation

```bibtex
@inproceedings{zhao2027tracevla,
  title     = {{TRACE-VLA}: Trajectory-Indexed Grounding and Evidential Reasoning for Vision-Language-Action Planning},
  author    = {Zhao, Zhiguo and Chen, Kun and Hu, Xiaoxi and Zhao, Cairong and Zhao, Cong and Ji, Yuxiong},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

Released under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for
OpenDriveVLA attribution.
