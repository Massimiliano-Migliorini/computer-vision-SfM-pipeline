"""High-level orchestration for the Structure from Motion pipeline."""

from . import densify_points
from . import initialization
from . import matching
from . import relative_motion
from . import rotations_chain
from . import tracks_builder
from . import translation_estimation
from . import visualization


def run_sfm_pipeline(
    dataset_id,
    K,
    image_paths,
    init_pair,
    pixel_threshold,
    normalized_threshold,
    seed=0,
    verbose=True,
    do_plot=True,
):
    """Execute feature matching, pose recovery, and sparse reconstruction."""
    if verbose:
        print("[sfm_pipeline] Starting pipeline...")
        print("[sfm_pipeline] normalized_threshold =", normalized_threshold)

    matches_2d = matching.load_or_compute_matches(
        dataset_id,
        K,
        image_paths,
        init_pair,
        normalized_threshold,
        seed,
        verbose,
        do_plot,
    )

    rel_motions, matches_inliers_2d = relative_motion.estimate_relative_motions(
        dataset_id,
        K,
        matches_2d,
        normalized_threshold,
        seed,
        verbose,
    )
    tracks_mv, _ = tracks_builder.build_tracks_from_inlier_matches(
        matches_inliers_2d, verbose=verbose
    )

    abs_rotations = rotations_chain.chain_rotations(rel_motions, verbose)
    origin_view = int(init_pair[0])
    abs_rotations = rotations_chain.rebase_rotations(
        abs_rotations, origin_view=origin_view, verbose=verbose
    )

    points_3d, tracks = initialization.initialize_points_from_pair(
        K,
        init_pair,
        abs_rotations,
        matches_2d,
        rel_motions,
        verbose,
        do_plot,
    )

    cameras = translation_estimation.estimate_camera_translations(
        dataset_id,
        K,
        image_paths,
        abs_rotations,
        points_3d,
        tracks,
        normalized_threshold,
        seed,
        verbose,
        do_plot,
    )

    points_3d = densify_points.triangulate_points_from_tracks(
        K, tracks_mv, cameras, normalized_threshold, verbose
    )

    if do_plot:
        visualization.visualize_scene(points_3d, cameras, verbose)

    if verbose:
        print("[sfm_pipeline] Done.")

    return {
        "K": K,
        "image_paths": image_paths,
        "init_pair": init_pair,
        "pixel_threshold": pixel_threshold,
        "normalized_threshold": normalized_threshold,
        "matches_2d": matches_inliers_2d,
        "rel_motions": rel_motions,
        "abs_rotations": abs_rotations,
        "points_3d": points_3d,
        "tracks": tracks,
        "cameras": cameras,
    }
