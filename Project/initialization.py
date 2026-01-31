# initialization.py
import numpy as np
import matplotlib.pyplot as plt

from my_functions import triangulate_3D_point_DLT, pflat, plot_points_3D, plot_camera


def initialize_points_from_pair(K, init_pair, abs_rotations, matches_2d, rel_motions,
                                normalized_threshold, verbose):
    """
    Step 3: Reconstruct initial 3D points from init_pair (i1,i2).

    Requirements:
      - triangulate ONLY init_pair
      - use normalized image points x~ = K^{-1} x
      - triangulate ONLY inliers
      - rotate points to world coordinates via R_{i1}^T
      - translation to world is not known at this stage -> do NOT translate points
      - save SIFT descriptors (from i1 or i2) for the reconstructed 3D points
      - filter excessively far 3D points (practical suggestion)
    """

    i1, i2 = int(init_pair[0]), int(init_pair[1])

    if verbose:
        print("\n[initialization] Initializing 3D points from init_pair =", (i1, i2))

    # Safety checks
    if (i1, i2) not in matches_2d:
        raise ValueError("init_pair matches not found in matches_2d for key (%d,%d)" % (i1, i2))
    if (i1, i2) not in rel_motions:
        raise ValueError("init_pair relative motion not found in rel_motions for key (%d,%d)" % (i1, i2))
    if i1 not in abs_rotations:
        raise ValueError("Absolute rotation R_%d not found in abs_rotations." % i1)

    # Get matches for init_pair
    x1 = matches_2d[(i1, i2)]["x1"]  # 3xN pixel homogeneous
    x2 = matches_2d[(i1, i2)]["x2"]

    # Matched descriptors (one per match)
    desc1 = matches_2d[(i1, i2)].get("desc1", None)  # (N,128) or None
    desc2 = matches_2d[(i1, i2)].get("desc2", None) #NOT USEFUL, WE USE ONLY DESC1

    # Normalize points
    K_inv = np.linalg.inv(K)
    x1n = K_inv @ x1
    x2n = K_inv @ x2

    # Get relative pose and inliers for init_pair
    R_12 = rel_motions[(i1, i2)]["R"]
    T_12 = rel_motions[(i1, i2)]["T"]  # 3x1
    inliers = rel_motions[(i1, i2)]["inliers"]

    inlier_idx = np.where(inliers)[0]

    if verbose:
        print("[initialization] #matches:", x1.shape[1])
        print("[initialization] #inliers (init_pair):", len(inlier_idx))

    if len(inlier_idx) < 8:
        if verbose:
            print("[initialization] Too few inliers -> returning empty initialization.")
        points_3d = np.zeros((0, 3), dtype=float)
        tracks = {}
        tracks["pair"] = (i1, i2)
        tracks["desc"] = None
        tracks["match_indices"] = None
        return points_3d, tracks

    # Build camera matrices in normalized coordinates
    P1 = np.hstack([np.eye(3), np.zeros((3, 1))])      # [I|0]
    P2 = np.hstack([R_12, T_12.reshape(3, 1)])         # [R|T]

    # Triangulate ONLY inliers
    X_list = []
    for k in inlier_idx:
        # Use Cartesian coordinates (2D) from normalized points
        p1 = x1n[:2, k]
        p2 = x2n[:2, k]

        X_h = triangulate_3D_point_DLT(p1, p2, P1, P2)  # shape (4,)
        X_list.append(X_h)

    X_h_all = np.column_stack(X_list)  # 4xN_in
    X_cart_local = pflat(X_h_all)[:3, :]  # 3xN_in (in the local frame of camera i1)

    # Rotate points to world coordinates via R_{i1}^T
    # Translation to world is unknown at this stage -> DO NOT translate
    R_i1 = abs_rotations[i1]
    X_world = R_i1.T @ X_cart_local  # 3xN_in

    # Filter excessively far 3D points (practical suggestion)
    # ||Xj - mean(X)|| <= 5 * 90% quantile of distances
    X_mean = np.mean(X_world, axis=1, keepdims=True)
    dists = np.linalg.norm(X_world - X_mean, axis=0)  # (N_in,)
    q90 = np.quantile(dists, 0.90)
    keep = dists <= (5.0 * q90)

    X_world_f = X_world[:, keep]  # 3xN_kept

    if verbose:
        print("[initialization] Filter far points: kept", int(np.sum(keep)), "out of", X_world.shape[1])

    # ------------------------------------------------------------
    # Debug visualization (only if verbose=True)
    # Plot triangulated points and the two cameras used for triangulation
    # ------------------------------------------------------------
    if verbose:
        try:
            fig = plt.figure(figsize=(8, 6))
            ax = fig.add_subplot(111, projection='3d')

            # Plot points (use filtered points)
            X_plot_h = np.vstack([X_world_f, np.ones((1, X_world_f.shape[1]))])  # 4xN
            plot_points_3D(X_plot_h, ax=ax, size=5, color='blue', label='Triangulated points (filtered)')

            # Build cameras in WORLD frame (consistent with rotated points)
            # P1_world = [R_i1^T | 0]
            P1_world = np.hstack([R_i1.T, np.zeros((3, 1))])

            # P2_world = [R_i1^T * R_12 | R_i1^T * T_12]
            P2_world = np.hstack([R_i1.T @ R_12, R_i1.T @ T_12.reshape(3, 1)])

            plot_camera(P1_world, scale=1.0, ax=ax)
            plot_camera(P2_world, scale=1.0, ax=ax)

            ax.set_title("Init triangulation (init_pair {}) - points + P1,P2 (world frame)".format((i1, i2)))
            ax.legend()
            plt.show()

        except Exception as e:
            print("[initialization] Visualization failed:", e)


    # Save descriptors for the kept 3D points
    # Requirement: "coming from i1 or i2"
    # We store descriptor from i1 (desc1) aligned with inlier matches.
    desc_f = None
    match_idx_f = None

    if desc1 is not None:
        # desc1 is per match (after ratio test). We used inlier_idx of those matches.
        desc_in = desc1[inlier_idx, :]          # (N_in,128)
        desc_f = desc_in[keep, :]               # (N_kept,128)
        match_idx_f = inlier_idx[keep]          # indices in the original match list

    # Build outputs
    points_3d = X_world_f.T  # Nx3 (more convenient later)

    # Tracks: minimal structure for later 2D-3D association
    tracks = {} # this is a dictionary that will contain info about the 3D points we just created, like which image pair they came from, their descriptors, etc.
    tracks["pair"] = (i1, i2)
    tracks["desc"] = desc_f                 # (N_points,128) descriptors for 3D points
    tracks["match_indices"] = match_idx_f   # which match each 3D point came from
    tracks["origin_image"] = i1             # descriptors taken from i1

    return points_3d, tracks
