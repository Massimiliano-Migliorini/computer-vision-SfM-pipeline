"""Triangulate sparse points from pairwise matches or multi-view tracks."""

import numpy as np

from .geometry_utils import pflat, triangulate_3D_point_DLT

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
    Return whether a point has positive depth in a camera.
    """
    Xh = np.array([X[0], X[1], X[2], 1.0], dtype=float)
    xcam = P @ Xh
    return xcam[2] > 0


def _normalize_pixel_xy(K_inv, xy):
    """
    xy : (x,y) in pixels (float)
    Returns xn : (3,) normalized homogeneous point (pflat(K_inv * [x,y,1])).
    """
    xh = np.array([xy[0], xy[1], 1.0], dtype=float).reshape(3, 1)
    xn = pflat(K_inv @ xh)[:, 0]
    return xn


def triangulate_points_from_all_pairs(K, matches_inliers_2d, cameras,
                                      normalized_threshold, verbose):
    """
    Step 6 (pairwise densification):
    - Use the FINAL camera matrices P_i
    - For each pair (i,j) in matches_inliers_2d with cameras available:
        * normalize matches
        * triangulate all INLIER matches
        * keep points with cheirality + reprojection error check
    - Return ONLY the points triangulated.
    """
    if verbose:
        print("[step6] Rebuilding 3D point cloud from scratch using final cameras (PAIRWISE INLIERS)...")

    if cameras is None or len(cameras.keys()) == 0:
        if verbose:
            print("[step6] No cameras available -> cannot triangulate.")
        return np.zeros((0, 3), dtype=float)

    K_inv = np.linalg.inv(K)

    # Threshold in normalized units
    reproj_thr = 3.0 * normalized_threshold

    X_final = []

    total_tested = 0
    total_kept = 0

    for (i, j) in matches_inliers_2d.keys():
        if i not in cameras or j not in cameras:
            continue

        P_i = cameras[i]["P"]
        P_j = cameras[j]["P"]

        x1 = matches_inliers_2d[(i, j)]["x1"]  # 3xN pixel
        x2 = matches_inliers_2d[(i, j)]["x2"]  # 3xN

        if x1.shape[1] == 0:
            continue

        # Normalize
        x1n = pflat(K_inv @ x1)
        x2n = pflat(K_inv @ x2)

        if verbose:
            print("\n[step6] Pair", (i, j))
            print("  candidate INLIER matches:", x1.shape[1])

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
        print("\n[step6] Summary (PAIRWISE INLIERS):")
        print("  tested:", total_tested)
        print("  kept :", total_kept)
        print("  total 3D points:", points_3d_final.shape[0])

    return points_3d_final


def triangulate_points_from_tracks(K, tracks_mv, cameras,
                                   normalized_threshold, verbose):
    """
    Step 6 (tracks-based densification):
    - Use multi-view tracks built from inlier matches.
    - For each track:
        * choose two observations with known cameras
        * triangulate ONE 3D point
        * validate it with cheirality + reprojection error on ALL available observations
    - Return the set of triangulated 3D points.

    tracks_mv format (from tracks_builder.py):
        tracks_mv[track_id]["obs"][view_id] = {"kp_idx": int, "xy": (x,y)}
    """
    if verbose:
        print("[step6] Rebuilding 3D point cloud from scratch using final cameras (TRACKS, no duplicates)...")

    if cameras is None or len(cameras.keys()) == 0:
        if verbose:
            print("[step6] No cameras available -> cannot triangulate.")
        return np.zeros((0, 3), dtype=float)

    if tracks_mv is None or len(tracks_mv.keys()) == 0:
        if verbose:
            print("[step6] No tracks available -> cannot triangulate.")
        return np.zeros((0, 3), dtype=float)

    K_inv = np.linalg.inv(K)
    reproj_thr = 3.0 * normalized_threshold

    X_final = []
    total_tracks = 0
    total_triangulated = 0
    total_kept = 0

   
    for track_id in sorted(tracks_mv.keys()):
        total_tracks += 1
        obs = tracks_mv[track_id]["obs"]  # dict: view_id -> {kp_idx, xy}

        # Collect views that have cameras
        views = [v for v in sorted(obs.keys()) if v in cameras]

        # At least two calibrated observations are required.
        if len(views) < 2:
            continue

        # Simple policy: use first two valid views for triangulation
        i = views[0]
        j = views[1]

        P_i = cameras[i]["P"]
        P_j = cameras[j]["P"]

        # Normalize the two points used for triangulation
        xni = _normalize_pixel_xy(K_inv, obs[i]["xy"])
        xnj = _normalize_pixel_xy(K_inv, obs[j]["xy"])

        p1 = xni[:2]
        p2 = xnj[:2]

        # Triangulate
        Xh = triangulate_3D_point_DLT(p1, p2, P_i, P_j).reshape(4, 1)
        X = pflat(Xh)[:3, 0]
        total_triangulated += 1

        # Require positive depth in both triangulation views.
        if (not _cheirality_ok(X, P_i)) or (not _cheirality_ok(X, P_j)):
            continue

        # Validate reprojection error on ALL views available for this track (with cameras)
        ok = True
        for v in views:
            P_v = cameras[v]["P"]
            xnv = _normalize_pixel_xy(K_inv, obs[v]["xy"])

            # Cheirality on each view
            if not _cheirality_ok(X, P_v):
                ok = False
                break

            err_v = _reprojection_error_normalized(xnv, X, P_v)
            if err_v > reproj_thr:
                ok = False
                break

        if not ok:
            continue

        X_final.append(X.reshape(1, 3))
        total_kept += 1

    if len(X_final) > 0:
        points_3d_final = np.vstack(X_final)
    else:
        points_3d_final = np.zeros((0, 3), dtype=float)

    if verbose:
        print("\n[step6] Summary (TRACKS):")
        print("  tracks total:", total_tracks)
        print("  triangulated (attempts):", total_triangulated)
        print("  kept:", total_kept)
        print("  total 3D points:", points_3d_final.shape[0])

    return points_3d_final
