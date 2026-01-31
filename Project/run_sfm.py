# run_sfm.py
# Main entry point required by the project: run_sfm(dataset_id)

import numpy as np

from project_helpers import get_dataset_info
from sfm_pipeline import run_sfm_pipeline


def run_sfm(dataset_id, seed=0, verbose=True, do_plot=True):
    """
    Entry point of the SfM project.

    Parameters
    ----------
    dataset_id : int
        Dataset number (1..9).
    seed : int
        Random seed (useful later for RANSAC).
    verbose : bool
        Print progress messages.
    do_plot : bool
        Enable visualization (later).

    Returns
    -------
    result : dict
        Dictionary with outputs and debug data (will be filled during tasks).
    """

    # Load dataset info (helper)
    K, image_paths, init_pair, pixel_threshold = get_dataset_info(dataset_id)

    if verbose:
        print("====================================")
        print("[run_sfm] Starting SfM")
        print("[run_sfm] dataset_id =", dataset_id)
        print("[run_sfm] #images    =", len(image_paths))
        print("[run_sfm] init_pair  =", init_pair)
        print("[run_sfm] px_thr     =", pixel_threshold)
        print("====================================")

    # Convert pixel threshold -> normalized threshold (project requires normalized points)
    # Assume fx ~ fy and use fx
    fx = float(K[0, 0])
    normalized_threshold = float(pixel_threshold) / fx

    # Run pipeline (skeleton for now) 
    result = run_sfm_pipeline(dataset_id,
                          K,
                          image_paths,
                          init_pair,
                          pixel_threshold,
                          normalized_threshold,
                          seed,
                          verbose,
                          do_plot)


    return result


#ACT ONLY ON THIS BEFORE RUNNING THE CODE!!
# Optional: allow running this file directly for quick testing
if __name__ == "__main__":
    run_sfm(dataset_id=3, seed=1, verbose=True, do_plot=True)
