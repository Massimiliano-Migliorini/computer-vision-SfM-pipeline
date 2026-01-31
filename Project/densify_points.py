# densify_points.py
import numpy as np
from my_functions import triangulate_3D_point_DLT, pflat


# HELPER FUNCTIONS

def _reprojection_error_normalized(xn, X, P):
    """
    xn : (3,) normalized measured point
    X  : (3,) 3D point in world coords
    P  : (3,4) camera matrix in normalized coordinates

    Returns Euclidean reprojection error in normalized coords.
    """
    Xh = np.array([X[0], X[1], X[2], 1.0], dtype=float)  # (4,)
    xproj = P @ Xh
    xproj = xproj / xproj[2]

    xn = xn / xn[2]

    dx = xproj[0] - xn[0]
    dy = xproj[1] - xn[1]
    return np.sqrt(dx * dx + dy * dy)


def _cheirality_ok(X, P):
    """
    Depth positivity check: z component of (P * Xh) > 0
    """
    Xh = np.array([X[0], X[1], X[2], 1.0], dtype=float)
    xcam = P @ Xh
    return xcam[2] > 0


# MAIN FUNCTION

def triangulate_points_from_all_pairs(K, matches_2d, cameras,
                                      normalized_threshold, verbose):
    """
    Step 6 (simplified + rebuild from scratch):
    - Use the FINAL camera matrices P_i (from Step 4)
    - For each pair (i,j) in matches_2d with cameras available:
        * normalize matches
        * triangulate all matches
        * keep points with cheirality + reprojection error check
    - Return ONLY the points triangulated here (rebuild from scratch).
    """
    if verbose:
        print("[step6] Rebuilding 3D point cloud from scratch using final cameras...")

    if cameras is None or len(cameras.keys()) == 0:
        if verbose:
            print("[step6] No cameras available -> cannot triangulate.")
        return np.zeros((0, 3), dtype=float)

    K_inv = np.linalg.inv(K)

    # Threshold in normalized units (project suggestion)
    reproj_thr = 3.0 * normalized_threshold

    X_final = []

    total_tested = 0
    total_kept = 0

    for (i, j) in matches_2d.keys():
        if i not in cameras or j not in cameras:
            continue

        P_i = cameras[i]["P"]
        P_j = cameras[j]["P"]

        x1 = matches_2d[(i, j)]["x1"]  # 3xN pixel
        x2 = matches_2d[(i, j)]["x2"]

        if x1.shape[1] == 0:
            continue

        # Normalize
        x1n = pflat(K_inv @ x1)
        x2n = pflat(K_inv @ x2)

        if verbose:
            print("\n[step6] Pair", (i, j))
            print("  candidate matches:", x1.shape[1])

        kept_pair = 0

        for k in range(x1.shape[1]):
            total_tested += 1

            p1 = x1n[:2, k]
            p2 = x2n[:2, k]

            # Triangulate
            Xh = triangulate_3D_point_DLT(p1, p2, P_i, P_j).reshape(4, 1)
            X = pflat(Xh)[:3, 0]

            # Cheirality
            if (not _cheirality_ok(X, P_i)) or (not _cheirality_ok(X, P_j)):
                continue

            # Reprojection error on both images
            err_i = _reprojection_error_normalized(x1n[:, k], X, P_i)
            err_j = _reprojection_error_normalized(x2n[:, k], X, P_j)

            if err_i > reproj_thr or err_j > reproj_thr:
                continue

            X_final.append(X.reshape(1, 3))
            total_kept += 1
            kept_pair += 1

        if verbose:
            print("  kept after cheirality + reproj:", kept_pair)

    if len(X_final) > 0:
        points_3d_final = np.vstack(X_final)
    else:
        points_3d_final = np.zeros((0, 3), dtype=float)

    if verbose:
        print("\n[step6] Summary:")
        print("  tested:", total_tested)
        print("  kept :", total_kept)
        print("  total 3D points:", points_3d_final.shape[0])

    return points_3d_final