# relative_motion.py
import numpy as np
import params
from my_functions import estimate_E_robust, extract_P_from_E, select_correct_P2


def estimate_relative_motions(dataset_id, K, image_paths, matches_2d, normalized_threshold, seed, verbose):
    """
    Estimate relative motion (R|T) between consecutive images (i, i+1) using:
      - normalized points x~ = K^{-1} x
      - robust E estimation with RANSAC (estimate_E_robust)
      - extract 4 camera candidates from E (extract_P_from_E)
      - cheirality selection (select_correct_P2) using inliers only

    Output
    ------
    rel_motions : dict
        rel_motions[(i,j)] contains:
          - E : 3x3 essential matrix
          - inliers : boolean mask of size N
          - R : 3x3
          - T : 3x1
          - P1 : 3x4 (always [I|0])
          - P2 : 3x4 (chosen [R|T])
          - iters : number of RANSAC iterations
          - inlier_ratio : float
    """

    if verbose:
        print("[relative_motion] Estimating relative motions with E (Task 2)...")

    K_inv = np.linalg.inv(K)
    P1 = np.hstack([np.eye(3), np.zeros((3, 1))])  # normalized frame: [I|0]

    rel_motions = {}

    # We estimate motion only for consecutive pairs that exist in matches_2d
    # (matching.py computed (i,i+1) pairs + init_pair)
    for key in matches_2d.keys():
        i, j = key
        # We compute E and relative pose for ALL pairs available in matches_2d
        # (consecutive pairs + init_pair)


        x1 = matches_2d[(i, j)]["x1"]  # 3xN, pixel homogeneous
        x2 = matches_2d[(i, j)]["x2"]  # 3xN

        if verbose:
            print("\n[relative_motion] Pair", (i, j))
            print("  #matches after lowe ratio test:", x1.shape[1])

        # If too few matches, skip
        if x1.shape[1] < 8:
            if verbose:
                print("  Not enough matches for 8-point E estimation -> skipping.")
            continue

        # 1) Normalize points: x~ = K^{-1} x
        x1n = K_inv @ x1
        x2n = K_inv @ x2

        # 2) Epipolar inlier threshold in normalized units
        eps = normalized_threshold  # = pixel_threshold / focal_length

        # 3) Robust E estimation with RANSAC
        # w is the expected inlier ratio
        w_value = params.get_w_for_dataset(dataset_id)

        E, inliers, errs, iters = estimate_E_robust(x1n, x2n, eps, w=w_value, seed=seed)

        num_matches = x1.shape[1]
        num_inliers = int(np.sum(inliers))
        inlier_ratio = float(num_inliers) / float(num_matches)

        if verbose:
            print("  Inliers:", num_inliers, "/", num_matches, " -> ratio {:.2f}%".format(100.0 * inlier_ratio))
            print("  RANSAC iters:", iters)

        # If too few inliers, skip
        if num_inliers < 8:
            if verbose:
                print("  Too few inliers -> skipping pose extraction.")
            continue

        # 4) Extract 4 candidate P2 from E
        P2_candidates = extract_P_from_E(E)  # (4, 3, 4)

        # 5) Use ONLY inliers for cheirality selection (avoid bad triangulations)
        inlier_idx = np.where(inliers)[0]
        x1_in = x1n[:, inlier_idx]
        x2_in = x2n[:, inlier_idx]

        best_P2, best_count, all_counts = select_correct_P2(P2_candidates, x1_in, x2_in, P1)

        if verbose:
            print("  Cheirality counts:", all_counts)
            best_idx = int(np.argmax(all_counts))
            print("  Best P2 candidate:", best_idx + 1, "with", best_count, "points in front of both cameras")

        # 6) Extract R and T from best_P2
        R = best_P2[:, 0:3]
        T = best_P2[:, 3:4]  # keep as (3,1)

        rel_motions[(i, j)] = {}
        rel_motions[(i, j)]["E"] = E
        rel_motions[(i, j)]["inliers"] = inliers
        rel_motions[(i, j)]["R"] = R
        rel_motions[(i, j)]["T"] = T
        rel_motions[(i, j)]["P1"] = P1
        rel_motions[(i, j)]["P2"] = best_P2
        rel_motions[(i, j)]["iters"] = iters
        rel_motions[(i, j)]["inlier_ratio"] = inlier_ratio



    # ------------------------------------------------------------
    # Verbose print of R and T for each estimated pair
    # ------------------------------------------------------------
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
            print(T.reshape(-1))  # print as 1D vector for readability

        print("\n[relative_motion] Done.")


    return rel_motions
