"""SIFT feature extraction, pairwise matching, and match diagnostics."""

import cv2
import matplotlib.pyplot as plt
import numpy as np

from . import dataset_config
from .geometry_utils import estimate_E_robust


def load_or_compute_matches(
    dataset_id,
    K,
    image_paths,
    init_pair,
    normalized_threshold,
    seed,
    verbose,
    do_plot=True,
):
    """Compute SIFT matches for consecutive views and the initialization pair."""
    if verbose:
        print("[matching] Computing SIFT correspondences...")

    pairs = [(i, i + 1) for i in range(len(image_paths) - 1)]
    init_key = (int(init_pair[0]), int(init_pair[1]))
    if init_key not in pairs and init_key[::-1] not in pairs:
        pairs.append(init_key)

    matches_2d = {}
    check_pair = init_key if init_key in pairs else pairs[0]
    check_features = None

    for i, j in pairs:
        if verbose:
            print("  - Matching images", i, "and", j)

        result = compute_sift_matches_two_images(image_paths[i], image_paths[j])
        x1, x2, kp1, kp2, des1, des2, all_matches, matches = result

        idx1 = np.array([match[0].queryIdx for match in matches], dtype=int)
        idx2 = np.array([match[0].trainIdx for match in matches], dtype=int)
        pair_data = {
            "x1": x1,
            "x2": x2,
            "idx1": idx1,
            "idx2": idx2,
            "desc1": des1[idx1, :] if des1 is not None and len(matches) else None,
            "desc2": des2[idx2, :] if des2 is not None and len(matches) else None,
        }
        matches_2d[(i, j)] = pair_data

        if (i, j) == check_pair:
            check_features = (kp1, kp2, all_matches, matches)

        if verbose:
            print("    kept matches after ratio test:", x1.shape[1])

    if check_features is not None:
        kp1, kp2, all_matches, matches = check_features
        x1 = matches_2d[check_pair]["x1"]
        x2 = matches_2d[check_pair]["x2"]

        if verbose:
            print("\n[matching] Initialization pair", check_pair)
            print("Number of SIFT keypoints in image 1:", len(kp1))
            print("Number of SIFT keypoints in image 2:", len(kp2))
            print("Number of k-NN candidate pairs:", len(all_matches))
            print("Number of matches after ratio test:", len(matches))

        if do_plot:
            _plot_sift_diagnostics(
                image_paths[check_pair[0]],
                image_paths[check_pair[1]],
                kp1,
                kp2,
                matches,
                check_pair,
            )

        if verbose:
            if x1.shape[1] < 8:
                print("[matching] Fewer than eight matches; skipping E diagnostics.")
            else:
                K_inv = np.linalg.inv(K)
                w = dataset_config.get_w_for_dataset(dataset_id)
                _, inliers, _, iterations = estimate_E_robust(
                    K_inv @ x1,
                    K_inv @ x2,
                    normalized_threshold,
                    w=w,
                    seed=seed,
                )
                num_inliers = int(np.sum(inliers)) if inliers is not None else 0
                print("[matching] Essential-matrix RANSAC prior:", w)
                print("Number of inliers:", num_inliers)
                print(
                    "Inlier ratio: {:.2f}%".format(
                        100.0 * num_inliers / x1.shape[1]
                    )
                )
                print("RANSAC iterations:", iterations)

    if verbose:
        print("[matching] Done.")

    return matches_2d


def _plot_sift_diagnostics(img1_path, img2_path, kp1, kp2, matches, pair):
    """Visualize keypoints and a deterministic subset of pairwise matches."""
    img1 = cv2.imread(img1_path, cv2.IMREAD_GRAYSCALE)
    img2 = cv2.imread(img2_path, cv2.IMREAD_GRAYSCALE)
    if img1 is None or img2 is None:
        return

    img1_kp = cv2.drawKeypoints(
        img1, kp1, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )
    img2_kp = cv2.drawKeypoints(
        img2, kp2, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )

    _, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].imshow(img1_kp, cmap="gray")
    axes[0].set_title(f"SIFT keypoints - image {pair[0]}")
    axes[0].axis("off")
    axes[1].imshow(img2_kp, cmap="gray")
    axes[1].set_title(f"SIFT keypoints - image {pair[1]}")
    axes[1].axis("off")
    plt.tight_layout()
    plt.show()

    if matches:
        num_samples = min(20, len(matches))
        rng = np.random.default_rng(0)
        selected_indices = rng.choice(len(matches), size=num_samples, replace=False)
        selected_matches = [matches[index] for index in selected_indices]
        image_matches = cv2.drawMatchesKnn(
            img1,
            kp1,
            img2,
            kp2,
            selected_matches,
            None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        )
        plt.figure(figsize=(11, 5.5))
        plt.imshow(image_matches, cmap="gray")
        plt.title(f"Random {num_samples} SIFT matches - pair {pair}")
        plt.axis("off")
        plt.tight_layout()
        plt.show()


def compute_sift_matches_two_images(img1_path, img2_path):
    """Return SIFT keypoints, descriptors, and Lowe-filtered correspondences."""
    img1 = cv2.imread(img1_path, cv2.IMREAD_COLOR)
    img2 = cv2.imread(img2_path, cv2.IMREAD_COLOR)
    if img1 is None or img2 is None:
        raise ValueError(f"Could not read one of the images:\n  {img1_path}\n  {img2_path}")

    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(contrastThreshold=0.02, edgeThreshold=10, nOctaveLayers=3)
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)

    if des1 is None or des2 is None or not kp1 or not kp2:
        empty = np.zeros((3, 0), dtype=float)
        return empty, empty.copy(), kp1, kp2, des1, des2, [], []

    all_matches = cv2.FlannBasedMatcher().knnMatch(des1, des2, k=2)
    matches = [
        [neighbors[0]]
        for neighbors in all_matches
        if len(neighbors) == 2
        and neighbors[0].distance < 0.75 * neighbors[1].distance
    ]
    if not matches:
        empty = np.zeros((3, 0), dtype=float)
        return empty, empty.copy(), kp1, kp2, des1, des2, all_matches, []

    pts1 = np.array([kp1[item[0].queryIdx].pt for item in matches])
    pts2 = np.array([kp2[item[0].trainIdx].pt for item in matches])
    x1 = np.vstack((pts1.T, np.ones(pts1.shape[0])))
    x2 = np.vstack((pts2.T, np.ones(pts2.shape[0])))
    return x1, x2, kp1, kp2, des1, des2, all_matches, matches
