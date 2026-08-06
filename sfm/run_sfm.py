"""Public entry point and command-line interface for the SfM pipeline."""

import argparse

from .dataset_config import get_dataset_info
from .sfm_pipeline import run_sfm_pipeline


def run_sfm(dataset_id, seed=0, verbose=True, do_plot=True):
    """Run the complete SfM pipeline for one of the nine included datasets."""
    K, image_paths, init_pair, pixel_threshold = get_dataset_info(dataset_id)

    if verbose:
        print("====================================")
        print("[run_sfm] Starting SfM")
        print("[run_sfm] dataset_id =", dataset_id)
        print("[run_sfm] #images    =", len(image_paths))
        print("[run_sfm] init_pair  =", init_pair)
        print("[run_sfm] px_thr     =", pixel_threshold)
        print("====================================")

    # The calibration model assumes equal horizontal and vertical focal lengths.
    normalized_threshold = float(pixel_threshold) / float(K[0, 0])

    return run_sfm_pipeline(
        dataset_id,
        K,
        image_paths,
        init_pair,
        pixel_threshold,
        normalized_threshold,
        seed,
        verbose,
        do_plot,
    )


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Reconstruct a sparse 3D scene from an included image sequence."
    )
    parser.add_argument(
        "dataset_id",
        type=int,
        choices=range(1, 10),
        metavar="DATASET_ID",
        help="dataset identifier from 1 to 9",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_sfm(args.dataset_id)
