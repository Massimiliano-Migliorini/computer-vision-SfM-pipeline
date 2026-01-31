# translation_estimation.py
import numpy as np
import cv2

from my_functions import pflat
import params


# ------------------------------------------------------------
# Helper: compute SIFT keypoints + descriptors for one image
# ------------------------------------------------------------
def compute_sift_for_image(img_path):
    """
    Compute SIFT keypoints and descriptors for one image.

    Returns
    -------
    kp : list of cv2.KeyPoint
    des : ndarray of shape (N,128) or None
    """
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not read image: %s" % img_path)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create(contrastThreshold=0.02, edgeThreshold=10, nOctaveLayers=3)
    kp, des = sift.detectAndCompute(gray, None)

    return kp, des


# ------------------------------------------------------------
# Helper: match image descriptors vs 3D-point descriptors
# ------------------------------------------------------------
def match_2d3d_descriptors(desc_3d, kp_img, des_img, ratio=0.75):
    """
    Match descriptors of 3D points (saved in step 3) with descriptors from the image using FLANN + Lowe ratio test.

    Inputs
    ------
    desc_3d : (N3,128)
    kp_img : list of keypoints for the image
    des_img : (Ni,128)

    Returns
    -------
    x_img : (3,M) homogeneous pixel coords in image i (from kp_img)
    X_ids : (M,) indices of matched 3D points (row index in desc_3d / points_3d), then used to get 3D points from points_3d array
    """
    if desc_3d is None or des_img is None:
        return np.zeros((3, 0), dtype=float), np.array([], dtype=int)

    if desc_3d.shape[0] < 2 or des_img.shape[0] < 2:
        return np.zeros((3, 0), dtype=float), np.array([], dtype=int)

    flann = cv2.FlannBasedMatcher()
    all_matches = flann.knnMatch(desc_3d, des_img, k=2)

    good = []
    for m, n in all_matches:
        if m.distance < ratio * n.distance:
            good.append(m)

    if len(good) == 0:
        return np.zeros((3, 0), dtype=float), np.array([], dtype=int)

    # queryIdx -> index in desc_3d (and in points_3d)
    # trainIdx -> index in des_img (and in kp_img)
    X_ids = np.array([m.queryIdx for m in good], dtype=int)
    kp_ids = np.array([m.trainIdx for m in good], dtype=int)

    pts = np.array([[kp_img[idx].pt[0], kp_img[idx].pt[1]] for idx in kp_ids], dtype=float)  # (M,2)

    x_img = np.vstack([pts.T, np.ones((1, pts.shape[0]))])  # (3,M)

    return x_img, X_ids


# ------------------------------------------------------------
# Helper: DLT for translation with known R (minimal 2 points)
# ------------------------------------------------------------
def estimate_T_knownR_DLT_2pts(xn_2pts, X_2pts, R):
    """
    Estimate translation T from 2 correspondences, assuming known rotation R.

    We use normalized points: xn ~ [R|T] X

    For each correspondence k:
      [1, 0, -u_k] T = u_k * Yz - Yx
      [0, 1, -v_k] T = v_k * Yz - Yy
    where Y = R X (known), (u_k, v_k) from normalized point.

    Inputs
    ------
    xn_2pts : (3,2) normalized homogeneous image points (last row ~1)
    X_2pts  : (3,2) 3D points in world coords
    R       : (3,3)

    Returns
    -------
    T : (3,1)
    """
    # Ensure last row ~1
    xn = pflat(xn_2pts)
    u = xn[0, :]
    v = xn[1, :]

    # Rotate points
    Y = R @ X_2pts  # (3,2)
    Yx = Y[0, :]
    Yy = Y[1, :]
    Yz = Y[2, :]

    # Build A (4x3) and b (4,)
    A = np.zeros((4, 3), dtype=float)
    b = np.zeros((4,), dtype=float)

    # Point 1
    A[0, :] = [1.0, 0.0, -u[0]]
    b[0] = u[0] * Yz[0] - Yx[0]

    A[1, :] = [0.0, 1.0, -v[0]]
    b[1] = v[0] * Yz[0] - Yy[0]

    # Point 2
    A[2, :] = [1.0, 0.0, -u[1]]
    b[2] = u[1] * Yz[1] - Yx[1]

    A[3, :] = [0.0, 1.0, -v[1]]
    b[3] = v[1] * Yz[1] - Yy[1]

    # Least squares solve
    T_vec, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    T = T_vec.reshape(3, 1)
    return T


# ------------------------------------------------------------
# Helper: reprojection error (normalized units)
# ------------------------------------------------------------
def reprojection_errors_knownRT(xn, X, R, T):
    """
    Compute reprojection error in normalized image plane.

    Inputs
    ------
    xn : (3,N) normalized measured points
    X  : (3,N) world 3D points
    R  : (3,3)
    T  : (3,1)

    Returns
    -------
    err : (N,) Euclidean error in normalized coordinates
    """
    N = X.shape[1]
    Xh = np.vstack([X, np.ones((1, N))])  # 4xN
    P = np.hstack([R, T.reshape(3, 1)])   # 3x4

    xproj = P @ Xh
    xproj = pflat(xproj)

    xn = pflat(xn)

    dx = xproj[0, :] - xn[0, :]
    dy = xproj[1, :] - xn[1, :]
    err = np.sqrt(dx * dx + dy * dy)

    return err


# ------------------------------------------------------------
# RANSAC loop (minimal sample s=2)
# ------------------------------------------------------------
def estimate_T_robust_knownR(xn, X, R, threshold, w=0.5, p=0.99, seed=0):
    """
    Robustly estimate translation T given known R using RANSAC with minimal sample 2 points.

    Inputs
    ------
    xn : (3,N) normalized points
    X  : (3,N) 3D points
    R  : (3,3)
    threshold : inlier threshold in normalized units
    w : expected inlier ratio
    p : desired probability of success
    seed : random seed

    Returns
    -------
    T_best : (3,1)
    inliers_best : (N,) boolean mask
    errs_best : (N,) errors for best model
    iters_used : int
    """
    rng = np.random.default_rng(seed)

    N = X.shape[1] # number of correspondences
    if N < 2:
        return None, np.zeros((N,), dtype=bool), np.zeros((N,), dtype=float), 0

    # RANSAC iterations formula: N = log(1-p) / log(1-w^s), with s=2
    s = 2
    w = np.clip(w, 1e-6, 1.0 - 1e-6)
    max_iters = int(np.ceil(np.log(1.0 - p) / np.log(1.0 - w**s)))

    max_iters = min(max_iters, 5000) # cap to avoid excessive iters


    best_inliers = np.zeros((N,), dtype=bool)
    best_count = 0
    T_best = None
    errs_best = None

    for it in range(max_iters):
        idx = rng.choice(N, size=2, replace=False)

        xn_s = xn[:, idx]      # (3,2)
        X_s = X[:, idx]        # (3,2)

        T = estimate_T_knownR_DLT_2pts(xn_s, X_s, R)

        errs = reprojection_errors_knownRT(xn, X, R, T)
        inliers = errs < threshold
        count = int(np.sum(inliers))

        if count > best_count:
            best_count = count
            best_inliers = inliers
            T_best = T
            errs_best = errs

    iters_used = max_iters #for clarity

    return T_best, best_inliers, errs_best, iters_used


# ------------------------------------------------------------
# MAIN STEP 4 function to be called from sfm_pipeline
# ------------------------------------------------------------
def estimate_camera_translations(dataset_id, K, image_paths,
                                 abs_rotations, points_3d, tracks,
                                 normalized_threshold, seed, verbose):
    """
    Step 4: Estimate translation T_i (or camera center C_i) for each image i.
    Rotation R_i is assumed known from Step 2.

    We establish 2D-3D correspondences using SIFT descriptors saved for the 3D points (tracks["desc"]).
    Then we robustly estimate T_i using RANSAC with minimal sample 2 correspondences.

    Output
    ------
    cameras : dict
      cameras[i]["R"], cameras[i]["T"], cameras[i]["P"], cameras[i]["C"]
    """

    if verbose:
        print("[translation] Estimating translations T_i with known R_i (Step 4)...")

    # 3D points are Nx3
    if points_3d.shape[0] == 0:
        if verbose:
            print("[translation] No 3D points available -> cannot estimate translations.")
        return None

    X_world = points_3d.T  # (3,N)

    # Descriptors for 3D points
    desc_3d = tracks.get("desc", None)
    if desc_3d is None:
        if verbose:
            print("[translation] tracks['desc'] is None -> cannot build 2D-3D correspondences.")
        return None

    # Threshold in normalized units (project rule)
    translation_threshold = 3.0 * normalized_threshold


    cameras = {}

    for i in range(len(image_paths)):
        R = abs_rotations.get(i, None)
        if R is None:
            if verbose:
                print("\n[translation] Missing R_%d -> skipping image %d" % (i, i))
            continue

        if verbose:
            print("\n[translation] Image", i)

        # Fix gauge: set T for origin image to zero
        if i == 0:
            T = np.zeros((3, 1), dtype=float)
            P = np.hstack([R, T])
            C = -R.T @ T

            cameras[i] = {"R": R, "T": T, "P": P, "C": C, "inliers": None}
            if verbose:
                print("  origin_image -> set T = 0 by gauge choice")
            continue # we skip estimation for origin image, we set T=0 directly and pass to next image

        # 1) Compute SIFT for image i
        kp_i, des_i = compute_sift_for_image(image_paths[i])

        if verbose:
            print("  #SIFT keypoints:", len(kp_i))
            print("  descriptors:", None if des_i is None else des_i.shape)

        # 2) Match image descriptors to 3D descriptors -> build 2D-3D correspondences
        x_pix, X_ids = match_2d3d_descriptors(desc_3d, kp_i, des_i, ratio=0.75)

        if verbose:
            print("  #2D-3D matches after ratio test:", x_pix.shape[1])

        if x_pix.shape[1] < 2:
            if verbose:
                print("  Too few 2D-3D correspondences -> skipping translation estimation.")
            continue

        # Normalize 2D points
        K_inv = np.linalg.inv(K)
        xn = K_inv @ x_pix  # (3,M) normalized

        # Gather the corresponding 3D points (same ordering)
        Xcorr = X_world[:, X_ids]  # (3,M)

        # 3) Robust estimation of T using RANSAC + 2-point DLT
        # w can be tuned; for now use dataset-based guess (same idea as in params)
        
        w_guess = params.get_w_for_translation(dataset_id)


        T_best, inliers, errs, iters = estimate_T_robust_knownR(
            xn, Xcorr, R, threshold=translation_threshold, w=w_guess, p=0.99, seed=seed
        )

        if T_best is None:
            if verbose:
                print("  RANSAC failed -> skipping.")
            continue

        num_inl = int(np.sum(inliers))
        num_tot = xn.shape[1]

        if verbose:
            print("  Inliers:", num_inl, "/", num_tot, "-> ratio {:.2f}%".format(100.0 * num_inl / num_tot))
            print("  RANSAC iters:", iters)
            print("  translation_threshold:", translation_threshold)

        # Build camera
        P = np.hstack([R, T_best.reshape(3, 1)])
        C = -R.T @ T_best.reshape(3, 1)

        cameras[i] = {"R": R, "T": T_best.reshape(3, 1), "P": P, "C": C, "inliers": inliers}

    if verbose:
        print("\n[translation] Done.")
    

    # ------------------------------------------------------------
    # Verbose print of estimated cameras (NO PLOTS here)
    # ------------------------------------------------------------
    if verbose and cameras is not None:
        print("\n[translation] Estimated cameras:")

        for i in sorted(cameras.keys()):
            R = cameras[i]["R"]
            T = cameras[i]["T"]
            C = cameras[i]["C"]
            P = cameras[i]["P"]

            print("\nCamera", i)
            print("R =")
            print(R)
            print("T =")
            print(T.reshape(-1))
            print("C =")
            print(C.reshape(-1))
            print("P =")
            print(P)


    return cameras
