"""Estimate robust relative camera motions from pairwise correspondences."""

import numpy as np
from . import dataset_config
from .geometry_utils import estimate_E_robust, extract_P_from_E, select_correct_P2



def _filter_pair_matches_by_inliers(pair_dict, inliers):
    """Return a pairwise match record restricted to RANSAC inliers."""
    out = {}

    # Points (homogeneous 3xN)
    out["x1"] = pair_dict["x1"][:, inliers]
    out["x2"] = pair_dict["x2"][:, inliers]

    # Keypoint indices (N,)
    out["idx1"] = pair_dict["idx1"][inliers]
    out["idx2"] = pair_dict["idx2"][inliers]

    # Descriptors 
    if pair_dict.get("desc1", None) is not None:
        out["desc1"] = pair_dict["desc1"][inliers, :]
    else:
        out["desc1"] = None

    if pair_dict.get("desc2", None) is not None:
        out["desc2"] = pair_dict["desc2"][inliers, :]
    else:
        out["desc2"] = None

    return out


def estimate_relative_motions(dataset_id, K, matches_2d,
                             normalized_threshold, seed, verbose):
    """Estimate relative poses and retain geometrically verified matches.

    Image points are normalized with ``K`` before eight-point RANSAC. Each
    essential matrix is decomposed into four pose candidates and the pose with
    the strongest cheirality support is selected using inliers only.

    Output
    ------
    rel_motions : dict
        rel_motions[(i,j)] contains:
          - E : 3x3 essential matrix
          - inliers : boolean mask of size N (w.r.t. matches_2d[(i,j)])
          - R : 3x3
          - T : 3x1
          - P1 : 3x4 (always [I|0])
          - P2 : 3x4 (chosen [R|T])
          - iters : number of RANSAC iterations
          - inlier_ratio : float

    matches_inliers_2d : dict 
        matches_inliers_2d[(i,j)] has keys: x1,x2,idx1,idx2,desc1,desc2
        filtered to inliers.
    """

    if verbose:
        print("[relative_motion] Estimating relative motions with 8-point RANSAC...")

    K_inv = np.linalg.inv(K)
    P1 = np.hstack([np.eye(3), np.zeros((3, 1))])  # normalized frame: [I|0]

    rel_motions = {}
    matches_inliers_2d = {}

    # The matcher provides consecutive pairs plus the initialization pair.
    min_matches = 8
    min_inliers_for_pose = 8

    for key in matches_2d.keys():
        i, j = key

        x1 = matches_2d[(i, j)]["x1"]  # 3xN pixel homogeneous
        x2 = matches_2d[(i, j)]["x2"]  # 3xN

        if verbose:
            print("\n[relative_motion] Pair", (i, j))
            print("  #matches after lowe ratio test:", x1.shape[1])

        # If too few matches, skip
        if x1.shape[1] < min_matches:
            if verbose:
                print("  Not enough matches for E estimation -> skipping.")
            continue

        # 1) Normalize points: x~ = K^{-1} x
        x1n = K_inv @ x1
        x2n = K_inv @ x2

        # 2) Epipolar inlier threshold in normalized units
        eps = normalized_threshold

        # 3) Robust E estimation with RANSAC
        w_value = dataset_config.get_w_for_dataset(dataset_id)

        E, inliers, errs, iters = estimate_E_robust(x1n, x2n, eps, w=w_value, seed=seed)

        if E is None or inliers is None:
            if verbose:
                print("  E estimation failed -> skipping.")
            continue

        num_matches = x1.shape[1]
        num_inliers = int(np.sum(inliers))
        inlier_ratio = float(num_inliers) / float(num_matches)

        if verbose:
            print("  Inliers:", num_inliers, "/", num_matches,
                  " -> ratio {:.2f}%".format(100.0 * inlier_ratio))
            print("  RANSAC iters:", iters)

        # If too few inliers, skip
        if num_inliers < min_inliers_for_pose:
            if verbose:
                print("  Too few inliers -> skipping pose extraction.")
            continue

        # 4) Extract 4 candidate P2 from E
        P2_candidates = extract_P_from_E(E)

        # Use only inliers for cheirality selection.
        inlier_idx = np.where(inliers)[0]
        x1_in = x1n[:, inlier_idx]
        x2_in = x2n[:, inlier_idx]

        best_P2, best_count, all_counts = select_correct_P2(P2_candidates, x1_in, x2_in, P1)

        if verbose:
            print("  Cheirality counts:", all_counts)
            best_idx = int(np.argmax(all_counts))
            print("  Best P2 candidate:", best_idx + 1, "with", best_count,
                  "points in front of both cameras")

        # 6) Extract R and T
        R = best_P2[:, 0:3]
        T = best_P2[:, 3:4]

        rel_motions[(i, j)] = {}
        rel_motions[(i, j)]["E"] = E
        rel_motions[(i, j)]["inliers"] = inliers
        rel_motions[(i, j)]["R"] = R
        rel_motions[(i, j)]["T"] = T
        rel_motions[(i, j)]["P1"] = P1
        rel_motions[(i, j)]["P2"] = best_P2
        rel_motions[(i, j)]["iters"] = iters
        rel_motions[(i, j)]["inlier_ratio"] = inlier_ratio

        # Store inlier-filtered matches for this pair
        matches_inliers_2d[(i, j)] = _filter_pair_matches_by_inliers(matches_2d[(i, j)], inliers)

    if verbose:
        print("\n[relative_motion] Estimated relative (R|T) for pairs:")
        for key in rel_motions.keys():
            i, j = key
            R = rel_motions[key]["R"]
            T = rel_motions[key]["T"]

            print("\nPair ({}, {})".format(i, j))
            print("R =")
            print(R)
            print("T =")
            print(T.reshape(-1))

        print("\n[relative_motion] Done.")

    return rel_motions, matches_inliers_2d

