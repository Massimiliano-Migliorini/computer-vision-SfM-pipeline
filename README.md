# Classical Structure from Motion Pipeline

A modular Python implementation of a classical Structure from Motion pipeline that recovers sparse 3D scene structure and calibrated camera poses from multi-view image sequences. The system combines SIFT feature matching, robust essential-matrix estimation, camera-pose recovery, multi-view tracking, and DLT triangulation.

![Dataset 4 sparse reconstruction with recovered camera poses](assets/results/dataset-4-final-reconstruction.png)

## 🚀 Project Overview

The project reconstructs a static scene from calibrated images captured at different viewpoints. Its main output is a sparse 3D point cloud together with the position and orientation of each recovered camera.

The repository includes nine real-image sequences. Datasets 3-7 are examined in depth in the technical report, including successful reconstructions, parameter-tuning experiments, and failure cases caused by weak initialization or near-planar geometry.

This was developed as an individual Computer Vision final project. The datasets and foundational course helpers are included with permission, while the pipeline integration, robust-estimation workflow, multi-view tracking, tuning, and experimental analysis form the main project work.

## 🧭 SfM Pipeline

The main reconstruction flow is:

1. **Dataset configuration** - Load the selected image sequence and construct the intrinsic matrix from stored image dimensions and 35 mm equivalent focal length values.
2. **Feature extraction and matching** - Detect SIFT keypoints, compute descriptors, match them with FLANN, and apply Lowe's ratio test with a threshold of `0.75`.
3. **Relative motion estimation** - Estimate an essential matrix for consecutive views and the initialization pair using an 8-point RANSAC procedure in normalized camera coordinates.
4. **Pose recovery** - Decompose the essential matrix, select the physically valid pose through cheirality, chain relative rotations, and rebase the world frame on the initialization view.
5. **Initial triangulation** - Triangulate inlier correspondences from the selected initialization pair and retain descriptors for later 2D-3D association.
6. **Camera translation estimation** - Match image descriptors against initialized 3D descriptors, estimate translation with a 2-point known-rotation RANSAC model, and refine it with least squares over the inliers.
7. **Multi-view densification** - Merge pairwise inlier correspondences into conflict-aware tracks and triangulate one validated 3D point per track.
8. **Visualization** - Display the recovered point cloud and camera poses with outlier-resistant axis limits and optional subsampling.

The following example shows a representative subset of SIFT correspondences used for the Dataset 4 initialization pair.

![SIFT correspondences for Dataset 4](assets/results/dataset-4-sift-matches.png)

## 📊 Results and Parameter Tuning

The figures and point counts below are experimental results documented in the report. They describe the recorded runs and should not be interpreted as fixed runtime guarantees.

| Dataset | Scene | Documented configuration | Reported 3D points | Interpretation |
|---|---|---:|---:|---|
| 3 | Cathedral gate | `init_pair=(4,7)`, `px=1.0`, `w=0.65` | 40,671 | Coherent camera trajectory and stable depth |
| 4 | Fountain | `init_pair=(4,9)`, `px=1.0`, `w=0.70` | 33,562 | Reliable reference case with strong viewpoint overlap |
| 5 | Golden statue | Tuned to `init_pair=(4,7)`, `px=2.0`, `w=0.50` | 27,512 | Large improvement over the 5,390-point baseline |
| 6 | Landhaus detail | Tuned to `px=1.5`, `w=0.50` | 15,715 | Better coverage, with residual near-planar limitations |
| 7 | Heidelberg building | Tuned to `init_pair=(2,4)`, `px=1.5`, `w=0.50` | 22,516 | Recognizable geometry despite weak depth separation |

### Stable reconstruction

Dataset 3 provides a second positive case in which the recovered point cloud preserves the gate structure and a coherent camera trajectory.

![Dataset 3 final reconstruction](assets/results/dataset-3-final-reconstruction-front.png)

### Initialization and tuning on Dataset 5

The default initialization pair produced only a small 3D seed and unstable translations. Selecting a pair with stronger geometric consistency, lowering the expected RANSAC inlier ratio, and relaxing the pixel threshold produced a substantially denser and more coherent reconstruction.

| Baseline configuration | Tuned configuration |
|---|---|
| ![Dataset 5 baseline reconstruction](assets/results/dataset-5-baseline-final-reconstruction.png) | ![Dataset 5 tuned reconstruction](assets/results/dataset-5-tuned-final-reconstruction-front.png) |

### Near-planar scenes

Datasets 6 and 7 show the practical limits of essential-matrix-only reconstruction. Parameter tuning improves inlier support and visual coherence, but it cannot remove the underlying ambiguity caused by limited parallax and dominant planes.

| Dataset 6 | Dataset 7 |
|---|---|
| ![Dataset 6 tuned reconstruction](assets/results/dataset-6-tuned-final-reconstruction.png) | ![Dataset 7 tuned reconstruction](assets/results/dataset-7-tuned-final-reconstruction.png) |

## 📁 Repository Structure

```text
.
├── sfm/                 # Main reconstruction package
├── experiments/         # Five-point solver not used by the main pipeline
├── data/                # Nine input image sequences
├── assets/results/      # Report figures and README visuals
├── docs/                # Complete technical report
├── requirements.txt     # Runtime Python dependencies
└── README.md
```

The main public entry point is [`sfm.run_sfm`](sfm/run_sfm.py). Dataset metadata and tuned robust-estimation parameters are centralized in [`dataset_config.py`](sfm/dataset_config.py).

## ▶️ Running the Pipeline

Create a Python environment, install the listed dependencies, and run the selected dataset from the repository root:

```bash
python -m pip install -r requirements.txt
python -m sfm.run_sfm 4
```

`DATASET_ID` must be an integer from `1` to `9`. The default execution prints stage diagnostics and opens Matplotlib visualizations. The pipeline can also be called programmatically:

```python
from sfm import run_sfm

result = run_sfm(dataset_id=4, seed=0, verbose=True, do_plot=True)
```

The returned dictionary contains the calibration matrix, selected image paths, inlier correspondences, relative and absolute rotations, camera matrices, tracks, and final 3D points.

## 🛠️ Technologies

- **Python** for pipeline orchestration and numerical implementation
- **NumPy** and **SciPy** for linear algebra, SVD, least-squares estimation, and projective geometry
- **OpenCV** for SIFT extraction, FLANN matching, image loading, and diagnostic overlays
- **Matplotlib** for sparse point-cloud, camera-pose, and correspondence visualization
- **Core methods:** calibrated epipolar geometry, 8-point estimation, RANSAC, cheirality, DLT triangulation, 2D-3D resectioning, and multi-view feature tracks

## ⚠️ Limitations and Experimental Work

- The reconstruction is defined up to a global scale because translations recovered from essential matrices have unknown magnitude.
- Initialization quality depends strongly on baseline, parallax, feature distribution, and the selected inlier threshold.
- Planar and near-planar scenes remain ill-conditioned when only essential-matrix geometry is used.
- The main pipeline does not perform global bundle adjustment or camera-pose Levenberg-Marquardt refinement.
- [`experiments/five_point_solver.py`](experiments/five_point_solver.py) contains an experimental five-point solver, but it is intentionally not imported by the production path.
- `geometry_utils.py` retains point-refinement and noise helpers for experimentation; these are not part of the default reconstruction flow.

## 📄 Technical Report

The [complete project report](docs/project-report.pdf) contains the methodology, equations, diagnostic logs, tuning rationale, additional figures, failure analysis, and proposed future improvements.
