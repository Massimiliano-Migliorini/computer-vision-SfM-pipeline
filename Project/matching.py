# matching.py
import numpy as np
from my_functions import estimate_E_robust
import params

def load_or_compute_matches(dataset_id, K, image_paths, init_pair,
                            pixel_threshold, normalized_threshold,
                            seed, verbose):
    """
    Compute SIFT matches for consecutive pairs and also init_pair.

    Returns
    -------
    matches_2d : dict, of the shape {(i,j): {...}}
        matches_2d[(i,j)] contains:
          - x1, x2 : 3xN homogeneous matched points
    """
    if verbose:
        print("[sfm_pipeline] Computing SIFT matches (Task 1)...")

    pairs = []
    n = len(image_paths)

    # Consecutive pairs
    for i in range(n - 1):
        pairs.append((i, i + 1))

    # Ensure init_pair is included
    i0, j0 = int(init_pair[0]), int(init_pair[1])
    if (i0, j0) not in pairs and (j0, i0) not in pairs:
        pairs.append((i0, j0))

    matches_2d = {}

    # Choose ONE pair for the mini-check (prefer init_pair)
    check_pair = (i0, j0) if (i0, j0) in pairs else pairs[0]

    for (i, j) in pairs:
        if verbose:
            print("  - Matching images", i, "and", j)

        img1_path = image_paths[i]
        img2_path = image_paths[j]

        x1, x2, kp1, kp2, des1, des2, all_matches, matches = compute_sift_matches_two_images(img1_path, img2_path)


        matches_2d[(i, j)] = {} # create the dictionary entry
        matches_2d[(i, j)]["x1"] = x1
        matches_2d[(i, j)]["x2"] = x2

        # Save keypoint indices for each good match (after ratio test)
        idx1 = np.array([mm[0].queryIdx for mm in matches], dtype=int)
        idx2 = np.array([mm[0].trainIdx for mm in matches], dtype=int)

        matches_2d[(i, j)]["idx1"] = idx1
        matches_2d[(i, j)]["idx2"] = idx2
        # Save matched descriptors (one per match)
        # (these will be used to attach a descriptor to each triangulated 3D point)
        if des1 is not None and des2 is not None and len(matches) > 0:
            matches_2d[(i, j)]["desc1"] = des1[idx1, :]  # shape (N,128)
            matches_2d[(i, j)]["desc2"] = des2[idx2, :]  # shape (N,128)
        else:
            matches_2d[(i, j)]["desc1"] = None
            matches_2d[(i, j)]["desc2"] = None

        if verbose:
            print("    kept matches after ratio test:", x1.shape[1])

        # ------------------------------------------------------------
        # TASK 1.5 MINI-CHECK (ONLY prints, no plots, no E_robust here)
        # ------------------------------------------------------------
        if verbose and (i, j) == check_pair:
            num_kp1 = len(kp1)
            num_kp2 = len(kp2)

            print("\n[mini-check] Pair", (i, j))
            print(f"Number of SIFT keypoints in image 1: {num_kp1}")
            print(f"Number of SIFT keypoints in image 2: {num_kp2}")

            num_total_matches = len(all_matches)  # kNN pairs before ratio test
            print(f"Number of total matches (k-NN pairs before ratio test): {num_total_matches}")

            num_good_matches = len(matches)       # after ratio test
            print(f"Number of good matches after ratio test: {num_good_matches}\n")

    # ------------------------------------------------------------
    # compute E_robust
    # ------------------------------------------------------------
    if verbose:
        w = params.get_w_for_dataset(dataset_id)

        # Use the same check_pair (init_pair preferred)
        i, j = check_pair #here check_pair is a tuple (i,j)
        x1 = matches_2d[(i, j)]["x1"]
        x2 = matches_2d[(i, j)]["x2"]

        if x1.shape[1] == 0:
            print("[E_robust check] No matches for pair", check_pair, "-> skipping.")
        else:
            print("[E_robust check] Using w =", w, "for dataset", dataset_id, "done on the image pair", check_pair)

            # Normalize matched points using K (calibrated coordinates)
            K_inv = np.linalg.inv(K)

            x1_norm = K_inv @ x1   # shape (3,N) normalized (calibrated) points in image 1
            x2_norm = K_inv @ x2   # shape (3,N) normalized (calibrated) points in image 2

            # 2) import inlier threshold in pixels and normalize it
            eps = normalized_threshold

            # Compute the essential matrix based on the keypoint matches we just computed between the two images (with RANSAC)
            E_robust, inliers, errs, iters = estimate_E_robust(x1_norm, x2_norm, eps, w=w, seed=seed)

            # Print the number of inliers
            num_matches = x1.shape[1]
            num_inliers = int(np.sum(inliers))

            print("Total number of SIFT matches (after ratio test):", num_matches)
            print("Number of inliers found by RANSAC:", num_inliers)
            print("Inlier ratio: {:.2f}%".format(100.0 * num_inliers / num_matches))
            print("RANSAC iterations used:", iters)
            print("")

    if verbose:
        print("[sfm_pipeline] Done computing SIFT matches.")

    return matches_2d



#------------------------------------------------------------




def compute_sift_matches_two_images(img1_path, img2_path):
    """
    Returns:
      x1, x2 : 3xN homogeneous matched points (pixels)
      kp1, kp2
      des1, des2 : full descriptor arrays (Nkp x 128)
      all_matches : before ratio test
      matches : after ratio test (list of [DMatch])
    """
    import cv2
    import numpy as np

    img1 = cv2.imread(img1_path, cv2.IMREAD_COLOR)
    img2 = cv2.imread(img2_path, cv2.IMREAD_COLOR)

    if img1 is None or img2 is None:
        raise ValueError("Could not read one of the images:\n  %s\n  %s" % (img1_path, img2_path))

    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create(contrastThreshold=0.02, edgeThreshold=10, nOctaveLayers=3)

    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)

    if des1 is None or des2 is None or len(kp1) == 0 or len(kp2) == 0:
        x1 = np.zeros((3, 0), dtype=float)
        x2 = np.zeros((3, 0), dtype=float)
        all_matches = []
        matches = []
        return x1, x2, kp1, kp2, des1, des2, all_matches, matches

    flann = cv2.FlannBasedMatcher()
    all_matches = flann.knnMatch(des1, des2, k=2)

    matches = []
    for m, n in all_matches:
        if m.distance < 0.75 * n.distance:
            matches.append([m])

    if len(matches) == 0:
        x1 = np.zeros((3, 0), dtype=float)
        x2 = np.zeros((3, 0), dtype=float)
        return x1, x2, kp1, kp2, des1, des2, all_matches, matches

    pts1 = np.array([[kp1[mm[0].queryIdx].pt[0], kp1[mm[0].queryIdx].pt[1]] for mm in matches])
    pts2 = np.array([[kp2[mm[0].trainIdx].pt[0], kp2[mm[0].trainIdx].pt[1]] for mm in matches])

    x1 = np.vstack((pts1.T, np.ones(pts1.shape[0])))
    x2 = np.vstack((pts2.T, np.ones(pts2.shape[0])))

    return x1, x2, kp1, kp2, des1, des2, all_matches, matches





