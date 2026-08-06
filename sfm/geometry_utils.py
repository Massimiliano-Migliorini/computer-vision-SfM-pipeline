"""Projective-geometry, optimization, and plotting utilities."""

import matplotlib.pyplot as plt
import numpy as np
import scipy as sp

def pflat(x):
    """Normalize homogeneous points so the last coordinate equals one."""
    y = x / x[-1, :]
    return y

def point_line_distance_2D(p, l):
    """Return the Euclidean distance from a Cartesian point to a 2D line."""
    a, b, c = l
    x, y = p
    
    d = (abs(a*x + b*y + c)) / (np.sqrt(a**2 + b**2))
    
    return d

def camera_center_and_axis(P):
    """Return a camera center and normalized principal axis."""
    camera_center = pflat(sp.linalg.null_space(P))[:3]

    principal_axis = P[-1, :3]
    principal_axis = principal_axis / np.linalg.norm(principal_axis)

    return camera_center, principal_axis



def plot_camera(camera_matrix, scale, ax=None):
    if ax is None:
        ax = plt.axes(projection='3d')
    (camera_center, principal_direction) = camera_center_and_axis(camera_matrix)

    ax.scatter3D(camera_center[0], camera_center[1], camera_center[2], c='g')
    dir = principal_direction * scale
    ax.quiver(camera_center[0], camera_center[1], camera_center[2], dir[0], dir[1], dir[2], color='r')


def plot_points_2D(points, color='blue', label=None, ax=None, set_labels=True, size=20):
    """Plot Cartesian or normalized homogeneous 2D points."""
    if points.shape[0] == 2:
        pass
    elif points.shape[0] == 3:
        points = points[:-1, :]
    else:
        raise ValueError("Input points must be of shape (2,n) or (3,n)")
    
    if ax is None:
        ax = plt.gca()

    ax.scatter(points[0, :], points[1, :], c=color, s=size, label=label)

    if set_labels:
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_title('2D points')
        ax.axis('equal')
        ax.grid(True)

    return ax

def plot_points_3D(points, ax=None, size=5, color='blue', label=None):
    """Plot Cartesian or normalized homogeneous 3D points."""
    if points.shape[0] == 3:
        pass
    elif points.shape[0] == 4:
        points = points[:-1, :]
    else:
        raise ValueError("Input points must be of shape (3,n) or (4,n)")
    
    if ax is None:
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        
    ax.scatter(points[0, :], points[1, :], points[2, :], s=size, c=color, label=label)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('3D points')

    ax.view_init(40, 35)   
    ax.set_aspect('equal')
    plt.grid(True)
    return ax

def project_and_plot(P, Xs, xs, image):
    """Compare measured image points with projections of corresponding 3D points."""
    if xs.shape[0] == 2:
        xs_h = np.vstack([xs, np.ones((1, xs.shape[1]))])
    elif xs.shape[0] == 3:
        xs_h = xs
    else:
        raise ValueError("xs must have shape (2,N) or (3,N)")

    valid_indexes = ~np.isnan(xs_h[0, :])
    x_cam_valid = xs_h[:, valid_indexes]
    X_valid = Xs[:, valid_indexes]
    x_cam_valid_xy_hom = pflat(x_cam_valid)

    v = P @ X_valid
    v_xy_hom = pflat(v)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(image, cmap='gray')
    ax.set_title("Camera measured vs projected points")
    ax.axis('off')

    h, w = image.shape[:2]
    ax.set_xlim([0, w])
    ax.set_ylim([h, 0])

    plot_points_2D(x_cam_valid_xy_hom, color='green', label='Measured points', size=17, set_labels=False, ax=ax)
    plot_points_2D(v_xy_hom, color='red', label='Projected points', size=5, set_labels=False, ax=ax)

    ax.legend()
    plt.tight_layout()
    plt.show()




def estimate_camera_DLT(x, Xmodel):
    """Estimate a camera matrix from 2D-3D correspondences using DLT.

    We solve: lambda_i x_i = P X_i,    i = 1,...,n_points

    with P = [p1^T; p2^T; p3^T], and for each point:

    which gives, in matrix form for point i:

        [ X_i^T   0      0     -x_i ]
        [ 0       X_i^T  0     -y_i ]   * [p1; p2; p3; lambda_i] = 0
        [ 0       0      X_i^T -1   ]

    The resulting matrix M has shape [3n x (12 + n)] and the unknown vector is
    v = [p1; p2; p3; lambda_1; ...; lambda_n].
    """

    # 1) Ensure image points x are in homogeneous coordinates (3 x N)
    if x.shape[0] == 2:
        x_h = np.vstack([x, np.ones((1, x.shape[1]))])
    elif x.shape[0] == 3:
        x_h = x
    else:
        raise ValueError("x must have shape (2,N) or (3,N)")

    # Normalize to clean Cartesian coordinates (last row = 1)
    x_flat = pflat(x_h)  # (3, N) array
    xy_coord = x_flat[:2, :]   # (2, N) array

    # Ensure 3D points are homogeneous.
    if Xmodel.shape[0] == 3:
        X_h = np.vstack([Xmodel, np.ones((1, Xmodel.shape[1]))])
    elif Xmodel.shape[0] == 4:
        X_h = Xmodel
    else:
        raise ValueError("Xmodel must have shape (3,N) or (4,N)")
    # now X_h is (4,N)
    n = X_h.shape[1]   # number of points

    # 3) Build the matrix M of size (3n) x (12 + n)
    
    M = np.zeros((3 * n, 12 + n))

    for i in range(n):
        X_i = X_h[:, i]      # (4,)
        x_i = xy_coord[0, i]
        y_i = xy_coord[1, i]

        # Row indices for this point i
        r = 3 * i

        # Index of the column corresponding to lamda_i
        lambda_col = 12 + i

        # first row
        M[r, 0:4] = X_i
        M[r, lambda_col] = -x_i 

        # second row
        M[r + 1, 4:8] = X_i
        M[r + 1, lambda_col] = -y_i

        # third row
        M[r + 2, 8:12] = X_i
        M[r + 2, lambda_col] = -1.0
    
    # Solve min ||M v|| subject to ||v|| = 1.
    _, S, Vt = np.linalg.svd(M)
    v_star = Vt[-1, :]
    v_star = v_star / np.linalg.norm(v_star)

    p_vec = v_star[:12]
    P_est = p_vec.reshape(3, 4)

    # 6) Compute ||M*v|| and smallest singular value to answer the questions
    Mv = M @ v_star 
    norm_Mv = np.linalg.norm(Mv)

    s_min = S[-1]

    return P_est, s_min, norm_Mv

def e_rms(x_measured, x_projected):
    """Return the root-mean-square error between corresponding image points."""
    if x_measured.shape[0] == 3:
        x_measured = x_measured[:2, :]
    
    if x_projected.shape[0] == 3:
        x_projected = x_projected[:2, :]

    dx = x_measured - x_projected
    n = x_measured.shape[1]
    fro2 = np.linalg.norm(dx, 'fro')**2
    rms = np.sqrt(fro2 / n)
    return rms



def triangulate_3D_point_DLT(x1, x2, P1, P2):
    """
    Triangulate a single 3D point from two views using DLT.

    Parameters
    ----------
    x1, x2 : ndarray, shape (2,), (3,), (2,1), or (3,1)
        2D points in the first/second image in Cartesian coordinates (x, y).

    P1, P2 : ndarray, shape (3, 4)
        Camera matrices of the first/second image.

    Returns
    -------
    X : ndarray, shape (4,)
        Estimated 3D point in homogeneous coordinates.
        Normalized so that X[3] = 1 when possible.
    """

    x1 = np.asarray(x1).reshape(-1)
    x2 = np.asarray(x2).reshape(-1)

    if x1.shape[0] == 2:
        x1_cart = x1
    elif x1.shape[0] == 3:
        # Homogeneous -> Cartesian
        if np.abs(x1[2]) > 1e-12:
            x1_cart = x1[:2] / x1[2]
        else:
            raise ValueError("Invalid homogeneous x1: last component is zero.")
    else:
        raise ValueError("x1 must have length 2 or 3.")

    if x2.shape[0] == 2:
        x2_cart = x2
    elif x2.shape[0] == 3:
        # Homogeneous -> Cartesian
        if np.abs(x2[2]) > 1e-12:
            x2_cart = x2[:2] / x2[2]
        else:
            raise ValueError("Invalid homogeneous x2: last component is zero.")
    else:
        raise ValueError("x2 must have length 2 or 3.")
    # Build homogeneous image points.
    x1_h = np.array([x1_cart[0], x1_cart[1], 1.0], dtype=float)
    x2_h = np.array([x2_cart[0], x2_cart[1], 1.0], dtype=float)

    # Build the two-view DLT system:
    #    M = [ P1  -x1_h   0   ]
    #        [ P2   0    -x2_h ]
    row1 = np.hstack([P1, -x1_h.reshape(3, 1), np.zeros((3, 1))])
    row2 = np.hstack([P2, np.zeros((3, 1)), -x2_h.reshape(3, 1)])
    M = np.vstack([row1, row2])  # final shape for 2 cameras is (6, 6)

    # Solve M v = 0, where v = [X; lambda_1; lambda_2].
    _, _, Vt = np.linalg.svd(M)
    v = Vt[-1, :]

    # 4) Extract the 3D point X from v (first 4 components)
    X = v[0:4] 
    if np.abs(X[3]) > 1e-12: #avoid division by zero
        X = X / X[3] # normalize so that last coordinate = 1

    return X


#---------------------------------------------------------------------------------

def estimate_F_DLT(x1s, x2s):
    '''
    Estimate the (normalized) fundamental matrix F using the 8-point algorithm (DLT).
    Solve the probllem x2^T * F * x1 = 0 using the SVD

    Inputs
    ----------
    x1s and x2s contain matching points
    x1s - 2D image points in the first image in homogenous coordinates (3xN)
    x2s - 2D image points in the second image in homogenous coordinates (3xN)

    Returns
    -------
    F_tilde : shape (3, 3) - Estimated fundamental matrix in the normalized coordinate system.

    sigma_min : float, smalest singular value of the matrix M.
    
    residual_norm : float, norm ||M*v|| for the solution vector v.
    '''

    # 0) Ensure image points x are in homogeneous coordinates (3 x N) and with pflat
    if x1s.shape[0] == 2:
        x1s = np.vstack([x1s, np.ones((1, x1s.shape[1]))])
    elif x1s.shape[0] == 3:
        x1s = x1s
    else:
        raise ValueError("x1s must have shape (2,N) or (3,N)")
    if x2s.shape[0] == 2:
        x2s = np.vstack([x2s, np.ones((1, x2s.shape[1]))])
    elif x2s.shape[0] == 3:
        x2s = x2s
    else:
        raise ValueError("x2s must have shape (2,N) or (3,N)")
    x1s = pflat(x1s)   # The absolute scale of the points does not affect the epipolar constraint
    x2s = pflat(x2s)  

    N = x1s.shape[1]   # number of correspondences

    # 1) Extract coordinates
    x1 = x1s[0, :]
    y1 = x1s[1, :]
    z1 = x1s[2, :] # all ones

    x2 = x2s[0, :]
    y2 = x2s[1, :]
    z2 = x2s[2, :] # all ones

    # Build one constraint row per correspondence.
    M = np.zeros((N, 9), dtype=float)

    M[:, 0] = x2 * x1          # \bar x_i x_i
    M[:, 1] = x2 * y1          # \bar x_i y_i
    M[:, 2] = x2 * z1          # \bar x_i z_i
    M[:, 3] = y2 * x1          # \bar y_i x_i
    M[:, 4] = y2 * y1          # \bar y_i y_i
    M[:, 5] = y2 * z1          # \bar y_i z_i
    M[:, 6] = z2 * x1          # \bar z_i x_i
    M[:, 7] = z2 * y1          # \bar z_i y_i
    M[:, 8] = z2 * z1          # \bar z_i z_i

    # Solve the homogeneous least-squares problem using SVD.
    _, _, VT = np.linalg.svd(M, full_matrices=True)

    # The solution v is the last column of V -> last row of VT
    v = VT[-1, :]              # shape (9,), it contains v = [F11, F12, F13, F21,...]^T

    # Construct F from the final right-singular vector.
    F_tilde = v.reshape(3, 3)

    return F_tilde
    



def enforce_fundamental(F_approx):
    '''
    Enforce the rank-2 (det=0) constraint on an approximate fundamental matrix F_tilde.

    Inputs
    ----------
    F_approx : shape (3, 3), aproximate fundamental matrix (the output of the 8-point DLT).

    Returns
    -------
    F_rank2 : shape (3, 3), fundamental matrix with rank 2 (det(F_rank2) = 0).
    '''

    # SVD decomposition of F_approx = U * diag(s1, s2, s3) * V^T
    U, S, VT = np.linalg.svd(F_approx)

    # Force the smallest singular value (s3) to zero
    S_enforced = np.diag([S[0], S[1], 0.0])

    # Reconstruct F with rank 2
    F_rank2 = U @ S_enforced @ VT

    return F_rank2


def compute_epipolar_errors(F, x1s, x2s):
    '''
    Compute epipolar distances for matched points (x1s, x2s) using the fundamental matrix F (unnormalized).

    Inputs
    ----------
    x1s - 2D image points in the first image in homogenous coordinates (3xN)
    x2s - 2D image points in the second image in homogenous coordinates (3xN)
    F - Fundamental matrix (3x3)

    Returns
    -------
    distances : shape (N,) distance from each point in image 2 to its corresponding epipolar line in image 2 (l2 = F * x1).
    '''

    N = x1s.shape[1]
    distances = []

    for i in range(N):
        # Extract single correspondence
        x1_i = x1s[:, i].reshape(3, 1)   # (3,1)
        x2_i = x2s[:, i].reshape(3, 1)   

        # Epipolar line in image 2 corresponding to x1_i: l2 = F * x1_i
        l2_i = (F @ x1_i).flatten()

        # Cartesian coordinaes of the point in image 2
        x2_i_cart = pflat(x2_i)          # (3,1), last coord = 1
        p = (x2_i_cart[0, 0], x2_i_cart[1, 0])  # (x, y)

        # Distance point-line
        d = point_line_distance_2D(p, l2_i)
        distances.append(d)

    distances = np.array(distances)
    return distances

    


def enforce_essential(E_approx):
    '''
    Enforce the singular value stucture of an essential matrix.

    Inputs
    ----------
    E_approx - Approximate Essential matrix (3x3)

    Returns
    -------
    E_enforced : (3x3) essential matrix with singular values (1, 1, 0)
    '''

    # SVD decomposition of the approximate essential matrix: E_approx = U * diag(s1, s2, s3) * V^T
    U, S, VT = np.linalg.svd(E_approx)

    # enforce (1, 1, 0) as singular values.
    S_enforced = np.diag([1.0, 1.0, 0.0])

    # essential matrix with the desired singular values
    E_enforced = U @ S_enforced @ VT

    return E_enforced



def convert_E_to_F(E,K1,K2):
    """Convert an essential matrix to a fundamental matrix."""
    K1_inv  = np.linalg.inv(K1)
    K2_invT = np.linalg.inv(K2).T

    F = K2_invT @ E @ K1_inv
    return F



def extract_P_from_E(E):
    '''Return the four relative camera matrices compatible with an essential matrix.

    Inputs
    ----------
    E - Essential matrix (3x3)

    Returns
    -------
    P - Array containing all four P2 solutions (4x3x4).
    The first camera is assumed to be P1 = [I | 0].
    '''

    # 1) SVD of the essential matrix
    U, S, VT = np.linalg.svd(E)

    # 2) Enforce det(U * V^T) > 0 (proper rotaton)
    # If det(U * V^T) < 0, we flip the sign of the last column of U
    if np.linalg.det(U @ VT) < 0:
        U[:, -1] *= -1

    u3 = U[:, 2]   # shape (3,)

    # Fixed matrix used in the essential-matrix decomposition.
    W = np.array([[0, -1, 0],
                  [1,  0, 0],
                  [0,  0, 1]], dtype=float)

    # 3) Compute the two possible rotation matrices
    R1 = U @ W  @ VT
    R2 = U @ W.T @ VT

    # 4) Build the four possible P2 matrices [R | t]
    P = np.zeros((4, 3, 4))

    t_plus  = u3.reshape(3, 1)   # dimension (3, 1)
    t_minus = -u3.reshape(3, 1)  

    # i) [U W V^T | +u3]
    P[0, :, :] = np.hstack((R1, t_plus))

    # ii) [U W V^T | -u3]
    P[1, :, :] = np.hstack((R1, t_minus))

    # iii) [U W^T V^T | +u3]
    P[2, :, :] = np.hstack((R2, t_plus))

    # iv) [U W^T V^T | -u3]
    P[3, :, :] = np.hstack((R2, t_minus))

    return P


def select_correct_P2(P_candidates, x1, x2, P1):
    """Select the relative camera matrix with the strongest cheirality support.

    Inputs
    ----------
    P_candidates : shape (4, 3, 4) four posible P2 camera matrices.

    x1, x2 : shape (2, N) corrensponding 2D points (Cartesian coordinates) in image 1 and 2.

    P1 : shape (3, 4), 1st camera matrix (usually [I | 0]).

    Returns
    -------
    best_P2 : shape (3, 4) The P2 matrix chosen

    best_count : int, Number of 3D points that were in front of both cameras.

    all_counts : shape (4,), positive-depth count for each candidate.
    """

    if x1.shape[0] == 3:
        x1 = x1[:2, :] / x1[2, :]
    elif x1.shape[0] != 2:
        raise ValueError("x1 must have shape (2,N) or (3,N)")

    if x2.shape[0] == 3:
        x2 = x2[:2, :] / x2[2, :]
    elif x2.shape[0] != 2:
        raise ValueError("x2 must have shape (2,N) or (3,N)")
    N = x1.shape[1]
    all_counts = []

    for i in range(4):
        P2 = P_candidates[i, :, :]

        count_in_front = 0

        for k in range(N): # loop over all N points
            p1 = x1[:, k] # shape (2,)
            p2 = x2[:, k]

            # Triangulate the 3D point using DLT
            X = triangulate_3D_point_DLT(p1, p2, P1, P2)  # shape (4,)

            # Compute depth in camera 1
            X1_cam = P1 @ X # shape (3,)
            depth1 = X1_cam[2] # z-coordinate in X1_cam = (x, y, z)

            # Compute depth in camera 2
            X2_cam = P2 @ X
            depth2 = X2_cam[2]

            # The point must be in front of BOTH cameras
            if depth1 > 0 and depth2 > 0:
                count_in_front += 1

        all_counts.append(count_in_front)

    # Identify the best camera: the one with the highest number of positive-depth points
    best_idx = np.argmax(all_counts)
    best_P2 = P_candidates[best_idx, :, :]
    best_count = all_counts[best_idx]

    return best_P2, best_count, all_counts


#---------------------------------------------------------

def estimate_E_robust(x1, x2, eps, w=0.75, seed=None):
    """Estimate an essential matrix with normalized eight-point RANSAC.

    ``eps`` is expressed in normalized image coordinates and ``w`` is the
    prior probability that a correspondence is an inlier.
    """
    if seed is not None:
        np.random.seed(seed)

    x1 = np.asarray(x1)
    x2 = np.asarray(x2)

    # Convert inputs to homogeneous coordinates.
    if x1.shape[0] == 2:
        x1_h = np.vstack([x1, np.ones((1, x1.shape[1]))])
    elif x1.shape[0] == 3:
        x1_h = x1
    else:
        raise ValueError("x1 must have shape (2,N) or (3,N)")

    if x2.shape[0] == 2:
        x2_h = np.vstack([x2, np.ones((1, x2.shape[1]))])
    elif x2.shape[0] == 3:
        x2_h = x2
    else:
        raise ValueError("x2 must have shape (2,N) or (3,N)")

    N = x1_h.shape[1]
    sample_size = 8
    
    p = 0.99

    # Standard RANSAC iteration bound: log(1 - p) / log(1 - w^s).
    max_iters = int(np.ceil(np.log(1.0 - p) / np.log(1.0 - w**sample_size)))

    best_inlier_count = 0
    best_E = None
    best_inliers = None
    best_errs = None

    # RANSAC loop to estimate E from the subsets and build consensus set
    for _ in range(max_iters):
        # 1) Randomly sample minimal subset of correspondences
        randind = np.random.choice(N, size=sample_size, replace=False)

        x1_sub = x1_h[:, randind]
        x2_sub = x2_h[:, randind]

        # 2) Estimate candidate E from this subset
        E_approx = estimate_F_DLT(x1_sub, x2_sub) # this function works also for E, in nomalized coords
        E_candidate = enforce_essential(E_approx)

        # Compute the symmetric epipolar error for every correspondence.
        e1 = compute_epipolar_errors(E_candidate,   x1_h, x2_h)**2
        e2 = compute_epipolar_errors(E_candidate.T, x2_h, x1_h)**2

        errs = 0.5 * (e1 + e2)  # total epipolar error

        # 4) Determine inliers with threshold eps^2
        inliers = errs < (eps**2) # result: boolean array of shape (N,)
        inlier_count = np.sum(inliers) # counts the number of inliers, summing the True values in the boolean array

        # 5) Keep the model with the largest consensus set
        if inlier_count > best_inlier_count:
            best_inlier_count = inlier_count
            best_E = E_candidate
            best_inliers = inliers
            best_errs = errs


    # Return the best model found
    E = best_E
    inliers = best_inliers
    errs = best_errs
    iters = max_iters
    
    return E, inliers, errs, iters



def compute_reprojection_error(P_1, P_2, X_j, x_1j, x_2j):
    """
    Compute the reprojection error for a single 3D point.

    Parameters
    ----------
    P_1, P_2 : ndarray (3, 4)
        Projection matrices.

    X_j : ndarray (4,)
        3D homogeneous point.

    x_1j, x_2j : ndarray (2,)
        Observed image positions.

    Returns
    -------
    err : float 
        Reprojection error: err = ||r_1(X_j)||^2 + ||r_2(X_j)||^2.

    r : Residual vector. For example, an ndarray of shape (2, 2)
        the chosen representation is: r = [r1_x, r1_y, r2_x, r2_y]^T
    """
    # check dimensions
    X_j  = np.asarray(X_j).reshape(4,)
    x_1j = np.asarray(x_1j).reshape(2,)
    x_2j = np.asarray(x_2j).reshape(2,)

    # Project 3D point into camera 1
    u1 = P_1 @ X_j        # shape (3,)
    u1_x = u1[0] / u1[2]  # predicted image x-coordinate
    u1_y = u1[1] / u1[2]  # predicted image y-coordinate

    # Residuals in image 1: (observed - predicted)
    r1_x = x_1j[0] - u1_x
    r1_y = x_1j[1] - u1_y

    # Project 3D point into camera 2
    u2 = P_2 @ X_j        # shape (3,)
    u2_x = u2[0] / u2[2]
    u2_y = u2[1] / u2[2]

    # Residuals in image 2: (observed - predicted)
    r2_x = x_2j[0] - u2_x
    r2_y = x_2j[1] - u2_y

    # Build a single residual vector r(X_j).
    r = np.array([r1_x, r1_y, r2_x, r2_y])

    # Reprojection error is the sum of squared residuals.
    err = np.sum(r**2)

    return err, r




def linearize_reproj_err(P_1, P_2, X_j, x_1j, x_2j):
    """Linearize the two-view reprojection error for one 3D point.

    Parameters
    ----------
    P_1, P_2 : ndarray (3, 4)
        Camera matrices.

    X_j : ndarray (4,)
        Homogeneous 3D point.

    x_1j, x_2j : ndarray (2,)
        Observed image coordinates for this point in cameras 1 and 2.

    Returns
    -------
    r : ndarray of shape (4,)
        Concatenated residual vector [r1_x, r1_y, r2_x, r2_y]^T.

    J : ndarray of shape (4, 4)
        Vertically concatenated projection Jacobians for both cameras.

    Notes
    -----
    This creates the linear system used in Levenberg-Marquardt.
    """
    # check dimensions
    X_j  = np.asarray(X_j).reshape(4,)
    x_1j = np.asarray(x_1j).reshape(2,)
    x_2j = np.asarray(x_2j).reshape(2,)

    # Compute residual vector r(X_j) from previous function
    _, r = compute_reprojection_error(P_1, P_2, X_j, x_1j, x_2j)  # r has shape (4,)

    # Rows of P_1
    P1_1 = P_1[0, :]  # first row
    P1_2 = P_1[1, :]  # second row
    P1_3 = P_1[2, :]  # third row

    # Scalar products P_i^k X_j
    a1_1 = P1_1 @ X_j
    a2_1 = P1_2 @ X_j
    a3_1 = P1_3 @ X_j

    # First row of J_1
    J1_row1 = (a1_1 / (a3_1**2)) * P1_3 - (1.0 / a3_1) * P1_1
    # Second row of J_1
    J1_row2 = (a2_1 / (a3_1**2)) * P1_3 - (1.0 / a3_1) * P1_2

    J1 = np.vstack([J1_row1, J1_row2])

    
    # Build the camera 2 Jacobian.
    P2_1 = P_2[0, :]
    P2_2 = P_2[1, :]
    P2_3 = P_2[2, :]

    a1_2 = P2_1 @ X_j
    a2_2 = P2_2 @ X_j
    a3_2 = P2_3 @ X_j

    J2_row1 = (a1_2 / (a3_2**2)) * P2_3 - (1.0 / a3_2) * P2_1
    J2_row2 = (a2_2 / (a3_2**2)) * P2_3 - (1.0 / a3_2) * P2_2

    J2 = np.vstack([J2_row1, J2_row2])

    
    J = np.vstack([J1, J2])

    return r, J



def compute_update(r, J, mu):
    """
    Compute the LM update step for a single 3D point.

    Parameters
    ----------
    r : ndarray of shape (4,)
        Residual vector.

    J : ndarray of shape (4, 4)
        Jacobian of the residuals w.r.t. the 3D point.

    mu : float
        Levenberg-Marquardt damping parameter.

    Returns
    -------
    delta : ndarray of shape (4,)
        Update applied to the 3D point.

    Notes
    -----
    Solves:
        (J.T J + mu I) delta = -J.T r
    """
    # check dimensions
    r = np.asarray(r).reshape(-1)
    J = np.asarray(J)

    # Build (J^T J + mu I)
    C = J.T @ J + mu * np.eye(J.shape[1])

    # Right-hand side vector
    c = J.T @ r

    # Solve for delta:
    delta = -np.linalg.solve(C, c)

    return delta



def run_lm_refinement(P_1, P_2, X_init, x1_all, x2_all, mu_init=1e-1, num_lm_iters=10):
    """
    Run decoupled LM refinement for all 3D points.

    Parameters
    ----------
    P_1, P_2 : ndarray (3,4)
        Camera matrices.
    X_init : ndarray (4,N)
        Initial homogeneous 3D points.
    x1_all, x2_all : ndarray (3,N)
        Homogeneous image points in cameras 1 and 2 (pixels).
    mu_init : float
        Initial damping factor for LM.
    num_lm_iters : int
        Number of LM iterations per point.

    Returns
    -------
    X_refined : ndarray (4,N)
        Refined homogeneous 3D points.
    errs_before : ndarray (N,)
        Per-point reprojection error before LM.
    errs_after : ndarray (N,)
        Per-point reprojection error after LM.
    """
    N_points = X_init.shape[1]

    X_refined = X_init.copy()
    errs_before = np.zeros(N_points)
    errs_after  = np.zeros(N_points)

    # Reasonable bounds for the damping factor
    mu_min = 1e-4
    mu_max = 1e+4

    for j in range(N_points):
        # Original 3D point
        X_j_original = X_init[:, j]

        # Observations (homogeneous) in the two images
        x1_h = x1_all[:, j]
        x2_h = x2_all[:, j]

        # Convert to Cartesian 2D (x, y)
        x1j = x1_h[:2] / x1_h[2]
        x2j = x2_h[:2] / x2_h[2]

        # Error BEFORE LM for this point
        err_before_j, _ = compute_reprojection_error(P_1, P_2, X_j_original, x1j, x2j)
        errs_before[j] = err_before_j

        # Initialize refined point and damping factor
        X_j_ref = X_j_original.copy()
        mu = mu_init

        # Initial residual and cost
        r, J = linearize_reproj_err(P_1, P_2, X_j_ref, x1j, x2j)
        F_old = np.dot(r, r)

        # LM iterations for this single 3D point
        for _ in range(num_lm_iters):
            # Propose LM step with current mu
            delta_X = compute_update(r, J, mu)
            X_candidate = X_j_ref + delta_X

            # Optionally renormalize homogeneous coordinates
            if np.abs(X_candidate[3]) > 1e-12:
                X_candidate = X_candidate / X_candidate[3]

            # Compute new residual and cost
            r_new, J_new = linearize_reproj_err(P_1, P_2, X_candidate, x1j, x2j)
            F_new = np.dot(r_new, r_new)

            if F_new < F_old:
                # Accept step, decrease mu
                X_j_ref = X_candidate
                r = r_new
                J = J_new
                F_old = F_new

                mu = mu / 10.0
                # Clamp mu to a reasonable range
                mu = max(mu_min, min(mu, mu_max))

            else:
                # Reject step, increase mu
                mu = mu * 10.0
                # Clamp mu to a reasonable range
                mu = max(mu_min, min(mu, mu_max))

        # Store refined point
        X_refined[:, j] = X_j_ref

        # Error AFTER LM for this point
        err_after_j, _ = compute_reprojection_error(P_1, P_2, X_j_ref, x1j, x2j)
        errs_after[j] = err_after_j

    return X_refined, errs_before, errs_after

# Optional perturbation helpers.

def add_noise_3D(X, sigma_X, seed=None):
    """
    Add i.i.d. Gaussian noise N(0, sigma_X^2) to the 3D coordinates of X.

    Parameters
    ----------
    X : ndarray of shape (4, N)
    sigma_X : float
        Standard deviation of the 3D noise.

    Returns
    -------
    X_noisy : ndarray of shape (4, N)
        Noisy homogeneous 3D points.
    """
    X = np.asarray(X)
    X_noisy = X.copy()

    if sigma_X <= 0.0:
        return X_noisy

    rng = np.random.default_rng(seed)

    # Perturb Euclidean coordinates only.
    noise = rng.normal(loc=0.0, scale=sigma_X, size=(3, X.shape[1]))
    X_noisy[:3, :] += noise
    # Keep homogeneous coordinate equal to 1
    X_noisy[3, :] = 1.0

    return X_noisy


def add_noise_2D(x_h, sigma_x, seed=None):
    """
    Add i.i.d. Gaussian noise N(0, sigma_x^2) to 2D image measurements.

    Parameters
    ----------
    x_h : ndarray of shape (3, N)
        Homogeneous image points in pixel coordinates.
    sigma_x: float
        Standard deviation of the 2D noise.

    Returns
    -------
    x_noisy : ndarray of shape (3, N)
        Noisy homogeneous image points.
    """
    x_h = np.asarray(x_h)
    x_noisy = x_h.copy()

    if sigma_x <= 0.0:
        return x_noisy

    rng = np.random.default_rng(seed)

    # Add Gaussian noise to the first two coordinates (image plane)
    noise = rng.normal(loc=0.0, scale=sigma_x, size=(2, x_h.shape[1]))
    x_noisy[:2, :] += noise 

    return x_noisy


# Additional projective-geometry helpers retained for experimentation.

def psphere(x):
    """ Normalization of projective points. Do a normalization on the projective
        points in x. Each column is considered to be a point in homogeneous coordinates.
         INPUT:
              x     - matrix in which each column is a point.
         OUTPUT:
              y     - result after normalization.
              alpha - depth
    """
    alpha = np.sqrt(np.sum(x**2, axis=0))       
    y = x / alpha                             
    return y, alpha

def rital(lines, st='r-'):
    """ 
    Takes a nx3 matrix "lines" as input where each row represents the homogeneous coordinates of a 
    2D line. The function then plots the lines in the last opened figure.
    
    Args:
        lines (np.ndarray): A NumPy array of shape (n, 3) where each row represents the homogeneous 
            coordinates of a 2D line.
        st (str): Optional argument that controls the line style of the plot.
    """
    
    ax = plt.gca()
    x_limits = ax.get_xlim()
    y_limits = ax.get_ylim()
    
    nn = lines.shape[0]
    for i in range(nn):
        line = lines[i]
        rikt,_ = psphere(np.array([[line[1]], [-line[0]], [0]]))
        punkter = np.cross(rikt.T, line).reshape(-1, 1)
        punkter = punkter / punkter[-1,:]
    
        x_coords = [punkter[0, 0] - 2000 * rikt[0, 0], punkter[0, 0] + 2000 * rikt[0, 0]]
        y_coords = [punkter[1, 0] - 2000 * rikt[1, 0], punkter[1, 0] + 2000 * rikt[1, 0]]
        ax.plot(x_coords, y_coords, st)
        
    ax.set_xlim(x_limits)
    ax.set_ylim(y_limits)
