# sfm_pipeline.py
# High-level orchestration of the SfM pipeline (steps 1..6).

import numpy as np

from matching import load_or_compute_matches
from relative_motion import estimate_relative_motions
from rotations_chain import chain_rotations
from initialization import initialize_points_from_pair
from translation_estimation import estimate_camera_translations
from visualization import visualize_scene
from densify_points import triangulate_points_from_all_pairs

#from my_functions import plot_points_3D, plot_camera, estimate_E_robust


def run_sfm_pipeline(dataset_id, K, image_paths, init_pair, pixel_threshold, normalized_threshold, seed=0, verbose=True, do_plot=True):
    """
    SfM pipeline.

    Task 0: structure only (placeholders).
    Later tasks will fill:
      - matches extraction/loading
      - RANSAC for E/H
      - chaining rotations
      - triangulation init
      - translation estimation
      - adding new points
      - visualization
    """

    if verbose:
        print("[sfm_pipeline] Starting pipeline...")
        print("[sfm_pipeline] normalized_threshold =", normalized_threshold)

    # ------------------------------------------------------------
    # STEP 0) Load / compute correspondences (2D-2D matches)
    # ------------------------------------------------------------
    matches_2d = load_or_compute_matches(dataset_id, K, image_paths, init_pair,
                                         pixel_threshold, normalized_threshold,
                                         seed, verbose=True)



    # ------------------------------------------------------------
    # STEP 1) Estimate relative motions between consecutive images (R|T)
    #         using RANSAC (E-only for datasets 1-5, E+H for 6-9)
    # ------------------------------------------------------------
    rel_motions = estimate_relative_motions(dataset_id, K, image_paths, matches_2d,
                                       normalized_threshold, seed, verbose=True)

    verbose=True
    # ------------------------------------------------------------
    # STEP 2) Chain relative rotations -> absolute rotations
    # ------------------------------------------------------------
    abs_rotations = chain_rotations(rel_motions, verbose)

    # ------------------------------------------------------------
    # STEP 3) Initialize 3D points from init_pair (triangulation)
    # ------------------------------------------------------------
    points_3d, tracks = initialize_points_from_pair(K, init_pair,
                                                abs_rotations, matches_2d, rel_motions,
                                                normalized_threshold, verbose)

    # ------------------------------------------------------------
    # STEP 4) Estimate translations for each image using 2D-3D matches (robust)
    # ------------------------------------------------------------
    cameras = estimate_camera_translations(dataset_id, K, image_paths,
                                            abs_rotations, points_3d, tracks,
                                            normalized_threshold, seed, verbose)

    # ------------------------------------------------------------
    # STEP 5) Optional: LM refinement (ignored until you ask optional parts)
    # ------------------------------------------------------------

    # ------------------------------------------------------------
    # STEP 6) Triangulate additional points + visualize (final)
    # ------------------------------------------------------------
    points_3d = triangulate_points_from_all_pairs(K, matches_2d, cameras, normalized_threshold, verbose)

    if do_plot:
        visualize_scene(points_3d, cameras, verbose)



    # ------------------------------------------------------------

    if verbose:
        print("[sfm_pipeline] Done (Task 0 skeleton).")

    # Return a simple dict (we will extend it later)
    result = {}
    result["K"] = K
    result["image_paths"] = image_paths
    result["init_pair"] = init_pair
    result["pixel_threshold"] = pixel_threshold
    result["normalized_threshold"] = normalized_threshold
    result["matches_2d"] = matches_2d
    result["rel_motions"] = rel_motions
    result["abs_rotations"] = abs_rotations
    result["points_3d"] = points_3d
    result["tracks"] = tracks
    result["cameras"] = cameras

    return result


# ============================================================
# Placeholders (Task 0)
# ============================================================




#------------------------------------------------------------

