"""Build conflict-aware multi-view tracks from pairwise inlier matches."""

def _xy_from_homogeneous(x_h):
    """
    Convert a 3x1 homogeneous pixel point to (x, y).
    """
    return float(x_h[0]), float(x_h[1])


def _add_observation_to_track(tracks, kp_to_track, track_id, view_id, kp_idx, xy):
    """
    Try to add an observation to an existing track.
    Enforces the constraint: each track can contain at most one observation per view.

    Returns
    -------
    ok : bool
        True if the observation was added, False if it was rejected due to conflict.
    """
    obs = tracks[track_id]["obs"]

    # Conflict: this track already has an observation in this view
    if view_id in obs:
        # Reusing the same keypoint is consistent.
        if obs[view_id]["kp_idx"] == int(kp_idx):
            return True
        return False

    # Add new observation
    obs[view_id] = {"kp_idx": int(kp_idx), "xy": (float(xy[0]), float(xy[1]))}
    kp_to_track[(int(view_id), int(kp_idx))] = int(track_id)
    return True


def _merge_tracks(tracks, kp_to_track, t_keep, t_kill):
    """
    Merge track t_kill into track t_keep (in place), if possible.

    Merge policy:
    - If both tracks have an observation in the same view with different kp_idx -> conflict, do NOT merge.

    Returns
    -------
    merged : bool
        True if merge succeeded, False otherwise.
    """
    obs_keep = tracks[t_keep]["obs"]
    obs_kill = tracks[t_kill]["obs"]

    # Reject merges that assign two different keypoints from the same view.
    for view_id in obs_kill.keys():
        if view_id in obs_keep:
            if obs_keep[view_id]["kp_idx"] != obs_kill[view_id]["kp_idx"]:
                return False

    # Merge non-conflicting observations.
    for view_id, data in obs_kill.items():
        if view_id not in obs_keep:
            obs_keep[view_id] = data
            kp_idx = data["kp_idx"]
            kp_to_track[(int(view_id), int(kp_idx))] = int(t_keep)

    tracks.pop(t_kill, None)

    return True




def build_tracks_from_inlier_matches(matches_inliers_2d, verbose=False):
    """
    Build multi-view tracks from pairwise inlier matches.

    Input
    -----
    matches_inliers_2d : dict
        Dictionary keyed by (i,j).
        Each entry matches_inliers_2d[(i,j)] must contain:
          - x1 : 3xN homogeneous pixel points in view i
          - x2 : 3xN homogeneous pixel points in view j
          - idx1 : (N,) keypoint indices in view i
          - idx2 : (N,) keypoint indices in view j

    Output
    ------
    tracks_mv : dict
        tracks_mv[track_id] is a dict with:
          - "obs" : dict mapping view_id -> {"kp_idx": int, "xy": (x,y)}

    kp_to_track : dict
        Mapping (view_id, kp_idx) -> track_id
    """
    tracks_mv = {}
    kp_to_track = {}

    next_track_id = 0
    num_processed = 0
    num_created = 0
    num_added = 0
    num_merged = 0
    num_conflicts = 0

    for (i, j) in matches_inliers_2d.keys():

        pair = matches_inliers_2d[(i, j)]
        x1 = pair["x1"]      # 3xN
        x2 = pair["x2"]      # 3xN
        idx1 = pair["idx1"]  # (N,)
        idx2 = pair["idx2"]  # (N,)

        N = x1.shape[1]

        for n in range(N):
            num_processed += 1

            kp_i = int(idx1[n])
            kp_j = int(idx2[n])

            key_i = (int(i), kp_i)
            key_j = (int(j), kp_j)

            # Extract pixel coordinates (x,y)
            xi = _xy_from_homogeneous(x1[:, n]) #shape (2,)
            xj = _xy_from_homogeneous(x2[:, n])

            has_i = key_i in kp_to_track
            has_j = key_j in kp_to_track

            # Create a track when neither observation is assigned.
            if (not has_i) and (not has_j):
                t = next_track_id
                next_track_id += 1

                tracks_mv[t] = {"obs": {}}
                tracks_mv[t]["obs"][int(i)] = {"kp_idx": kp_i, "xy": (xi[0], xi[1])}
                tracks_mv[t]["obs"][int(j)] = {"kp_idx": kp_j, "xy": (xj[0], xj[1])}

                kp_to_track[key_i] = t
                kp_to_track[key_j] = t

                num_created += 1
                continue

            # Extend the existing track when only the first observation is assigned.
            if has_i and (not has_j):
                t = kp_to_track[key_i]
                ok = _add_observation_to_track(tracks_mv, kp_to_track, t, int(j), kp_j, xj)
                if ok:
                    num_added += 1
                else:
                    num_conflicts += 1
                continue

            # Extend the existing track when only the second observation is assigned.
            if (not has_i) and has_j:
                t = kp_to_track[key_j]
                ok = _add_observation_to_track(tracks_mv, kp_to_track, t, int(i), kp_i, xi)
                if ok:
                    num_added += 1
                else:
                    num_conflicts += 1
                continue

            # Merge tracks when both observations are already assigned.
            t_i = kp_to_track[key_i] 
            t_j = kp_to_track[key_j]

            # No action is needed if both observations already share a track.
            if t_i == t_j:
                continue

            # Try to merge 
            t_keep = int(min(t_i, t_j)) # track to keep
            t_kill = int(max(t_i, t_j)) # track to remove

            merged = _merge_tracks(tracks_mv, kp_to_track, t_keep, t_kill)
            if merged:
                num_merged += 1
            else:
                num_conflicts += 1

    if verbose:
        print("\n[tracks_builder] Built multi-view tracks from inlier matches.")
        print("  processed inlier correspondences:", num_processed)
        print("  tracks created:", num_created)
        print("  observations added:", num_added)
        print("  track merges:", num_merged)
        print("  conflicts rejected:", num_conflicts)
        print("  final #tracks:", len(tracks_mv))
        print("  final #kp_to_track entries:", len(kp_to_track))

    return tracks_mv, kp_to_track
