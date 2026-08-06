"""Dataset metadata and robust-estimation parameters for the SfM pipeline."""

from pathlib import Path

import numpy as np


DATA_ROOT = Path(__file__).resolve().parents[1] / "data"


DATASET_SPECS = {
    1: {
        "resolution": (1936, 1296),
        "focal_length_35mm": 45.0,
        "init_pair": (0, 1),
        "pixel_threshold": 1.0,
        "essential_inlier_prior": 0.70,
        "translation_inlier_prior": 0.40,
    },
    2: {
        "resolution": (1936, 1296),
        "focal_length_35mm": 43.0,
        "init_pair": (1, 2),
        "pixel_threshold": 1.0,
        "essential_inlier_prior": 0.70,
        "translation_inlier_prior": 0.40,
    },
    3: {
        "resolution": (1936, 1296),
        "focal_length_35mm": 43.0,
        "init_pair": (4, 7),
        "pixel_threshold": 1.0,
        "essential_inlier_prior": 0.65,
        "translation_inlier_prior": 0.50,
    },
    4: {
        "resolution": (1936, 1296),
        "focal_length_35mm": 43.0,
        "init_pair": (4, 9),
        "pixel_threshold": 1.0,
        "essential_inlier_prior": 0.70,
        "translation_inlier_prior": 0.50,
    },
    5: {
        "resolution": (1936, 1296),
        "focal_length_35mm": 45.0,
        "init_pair": (4, 7),
        "pixel_threshold": 2.0,
        "essential_inlier_prior": 0.50,
        "translation_inlier_prior": 0.40,
    },
    6: {
        "resolution": (2272, 1704),
        "focal_length_35mm": 38.0,
        "init_pair": (1, 3),
        "pixel_threshold": 1.5,
        "essential_inlier_prior": 0.50,
        "translation_inlier_prior": 0.40,
    },
    7: {
        "resolution": (2272, 1704),
        "focal_length_35mm": 38.0,
        "init_pair": (2, 4),
        "pixel_threshold": 1.5,
        "essential_inlier_prior": 0.50,
        "translation_inlier_prior": 0.30,
    },
    8: {
        "resolution": (2272, 1704),
        "focal_length_35mm": 38.0,
        "init_pair": (3, 6),
        "pixel_threshold": 1.0,
        "essential_inlier_prior": 0.70,
        "translation_inlier_prior": 0.50,
    },
    9: {
        "resolution": (2272, 1704),
        "focal_length_35mm": 38.0,
        "init_pair": (3, 5),
        "pixel_threshold": 1.0,
        "essential_inlier_prior": 0.70,
        "translation_inlier_prior": 0.50,
    },
}


def _get_spec(dataset_id):
    """Return a validated dataset specification."""
    try:
        return DATASET_SPECS[int(dataset_id)]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("dataset_id must be an integer from 1 to 9") from exc


def get_dataset_info(dataset_id):
    """Return intrinsics, image paths, initialization pair, and pixel threshold."""
    dataset_id = int(dataset_id)
    spec = _get_spec(dataset_id)
    dataset_dir = DATA_ROOT / str(dataset_id)
    image_paths = sorted(dataset_dir.glob("*.JPG"))

    if not image_paths:
        raise FileNotFoundError(f"No JPG images found in {dataset_dir}")

    width, height = spec["resolution"]
    focal_length = max(width, height) * spec["focal_length_35mm"] / 35.0
    K = np.array(
        [
            [focal_length, 0.0, width / 2.0],
            [0.0, focal_length, height / 2.0],
            [0.0, 0.0, 1.0],
        ]
    )

    return (
        K,
        [str(path) for path in image_paths],
        list(spec["init_pair"]),
        float(spec["pixel_threshold"]),
    )


def get_w_for_dataset(dataset_id):
    """Return the expected inlier ratio used by essential-matrix RANSAC."""
    return float(_get_spec(dataset_id)["essential_inlier_prior"])


def get_w_for_translation(dataset_id):
    """Return the expected inlier ratio used by translation RANSAC."""
    return float(_get_spec(dataset_id)["translation_inlier_prior"])
