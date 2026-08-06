"""Experimental five-point essential-matrix solver.

This module is retained for technical reference and is not imported by the
main Structure from Motion pipeline.
"""

import numpy as np

from sfm.geometry_utils import compute_epipolar_errors, enforce_essential


# ------------------------------------------------------------
# Monomial ordering for the elimination template after fixing alpha1 = 1.
# Unknowns: a2 = alpha2, a3 = alpha3, a4 = alpha4
#
# Columns correspond to:
#  0: a4^3
#  1: a3 a4^2
#  2: a3^2 a4
#  3: a3^3
#  4: a2 a4^2
#  5: a2 a3 a4
#  6: a2 a3^2
#  7: a2^2 a4
#  8: a2^2 a3
#  9: a2^3
# 10: a4^2
# 11: a3 a4
# 12: a3^2
# 13: a2 a4
# 14: a2 a3
# 15: a2^2
# 16: a4
# 17: a3
# 18: a2
# 19: 1
# ------------------------------------------------------------

def _build_monomial_index_dict():
    """
    Build a mapping from exponent tuples (e2, e3, e4) to template columns.
    """
    monoms = [
        (0, 0, 3),  # a4^3
        (0, 1, 2),  # a3 a4^2
        (0, 2, 1),  # a3^2 a4
        (0, 3, 0),  # a3^3
        (1, 0, 2),  # a2 a4^2
        (1, 1, 1),  # a2 a3 a4
        (1, 2, 0),  # a2 a3^2
        (2, 0, 1),  # a2^2 a4
        (2, 1, 0),  # a2^2 a3
        (3, 0, 0),  # a2^3
        (0, 0, 2),  # a4^2
        (0, 1, 1),  # a3 a4
        (0, 2, 0),  # a3^2
        (1, 0, 1),  # a2 a4
        (1, 1, 0),  # a2 a3
        (2, 0, 0),  # a2^2
        (0, 0, 1),  # a4
        (0, 1, 0),  # a3
        (1, 0, 0),  # a2
        (0, 0, 0),  # 1
    ]
    d = {monoms[i]: i for i in range(len(monoms))}
    return d


_MONOMIAL_INDEX = _build_monomial_index_dict()


def _triple_to_exponents(i, j, k):
    """
    Convert (i,j,k) in {1,2,3,4} to exponent tuple (e2,e3,e4) for (a2,a3,a4),
    assuming alpha1 is fixed to 1.
    """
    # Count occurrences of indices 2,3,4
    e2 = int(i == 2) + int(j == 2) + int(k == 2)
    e3 = int(i == 3) + int(j == 3) + int(k == 3)
    e4 = int(i == 4) + int(j == 4) + int(k == 4)
    return (e2, e3, e4)


def _build_M_five_points(x1n, x2n):
    """
    Build the 5x9 epipolar constraint matrix from normalized correspondences.
    x1n, x2n: 3x5 homogeneous normalized points with last row ~1.
    """
    x1n = x1n / x1n[2, :]
    x2n = x2n / x2n[2, :]

    x1 = x1n[0, :]
    y1 = x1n[1, :]
    z1 = x1n[2, :]  # ones

    x2 = x2n[0, :]
    y2 = x2n[1, :]
    z2 = x2n[2, :]  # ones

    M = np.zeros((5, 9), dtype=float)
    M[:, 0] = x2 * x1
    M[:, 1] = x2 * y1
    M[:, 2] = x2 * z1
    M[:, 3] = y2 * x1
    M[:, 4] = y2 * y1
    M[:, 5] = y2 * z1
    M[:, 6] = z2 * x1
    M[:, 7] = z2 * y1
    M[:, 8] = z2 * z1
    return M


def _nullspace_E_basis(M):
    """
    Compute four basis matrices spanning the null space of M.
    """
    # SVD: M = U S V^T. Nullspace vectors are last columns of V (last rows of V^T).
    _, _, Vt = np.linalg.svd(M)
    # Vt shape: 9x9. Last 4 rows correspond to basis of nullspace.
    E_basis = []
    for r in range(4):
        v = Vt[-1 - r, :]  # length 9
        E = v.reshape(3, 3)
        E_basis.append(E)
    # Preserve the [E1, E2, E3, E4] basis order used below.
    # (Any basis is valid; we keep consistent ordering.)
    return E_basis[::-1]  # reverse so we have E1..E4


def _det_contribution(Ei, Ej, Ek):
    """
    Correct coefficient for alpha_i * alpha_j * alpha_k in det(E),
    using multilinearity of the determinant in the COLUMNS.

    If E = sum_r alpha_r E_r, and we denote by c1^r the 1st column of E_r, etc.,
    then the coefficient of alpha_i alpha_j alpha_k is:

        det( [ c1^i, c2^j, c3^k ] )

    This produces the determinant constraint used by the elimination template.
    """
    M = np.column_stack([Ei[:, 0], Ej[:, 1], Ek[:, 2]])  # 3x3
    return float(np.linalg.det(M))



def _build_coeff_matrix_10x20(E_basis):
    """
    Build the 10x20 coefficient matrix for the polynomial constraints.

    Rows 0..8: the 9 scalar equations from (32), i.e. entries of:
        2 E E^T E - trace(E E^T) E = 0
    Row 9: det(E)=0

    Columns: monomials in eq. (38) (see ordering at top of file).
    """
    # Precompute all M_ijk matrices for constraint (32), eq. (36):
    # 2 Ei Ej^T Ek - trace(Ei Ej^T) Ek
    Mijk = {}
    for i in range(4):
        Ei = E_basis[i]
        for j in range(4):
            Ej = E_basis[j]
            EjT = Ej.T
            EiEjT = Ei @ EjT
            tr = np.trace(EiEjT)
            for k in range(4):
                Ek = E_basis[k]
                val = 2.0 * (EiEjT @ Ek) - tr * Ek
                Mijk[(i + 1, j + 1, k + 1)] = val  # use 1..4 indexing

    # Coefficient matrix C (10 x 20)
    C = np.zeros((10, 20), dtype=float)

    # Row mapping for the 9 equations: flatten (a,b) in row-major order
    # row = 3*a + b  with a,b in {0,1,2}
    for i in range(1, 5):
        for j in range(1, 5):
            for k in range(1, 5):
                exps = _triple_to_exponents(i, j, k)  # (e2,e3,e4) in terms of (a2,a3,a4)
                col = _MONOMIAL_INDEX[exps]

                # Add contributions for the 9 matrix entries (constraint 32)
                A = Mijk[(i, j, k)]  # 3x3
                for a in range(3):
                    for b in range(3):
                        row = 3 * a + b
                        C[row, col] += A[a, b]

                # Add contributions for det constraint (row 9), eq. (37)
                det_coeff = _det_contribution(E_basis[i - 1], E_basis[j - 1], E_basis[k - 1])
                C[9, col] += det_coeff

    return C


def _compute_reduction_red(C):
    """
    Compute the reduction matrix red such that:
        m3 = red * m2
    from the linear system:
        C3*m3 + C2*m2 = 0  ->  m3 = -inv(C3)*C2*m2

    This is the Gaussian elimination stage of the solver,
    but done via a direct linear solve (more stable and simpler).
    """
    C3 = C[:, 0:10]   # cubic monomials block
    C2 = C[:, 10:20]  # basis monomials block

    # If C3 is close to singular (degenerate sample), the solver should fail gracefully.
    if np.linalg.matrix_rank(C3) < 10:
        return None

    # Solve C3 * X = -C2  ->  X = -inv(C3)*C2
    red = np.linalg.solve(C3, -C2)
    return red




def _build_action_matrix_Ta4(red):
    """
    Construct the 10x10 action matrix for T_{a4} using the reductions from RREF.

    After elimination we interpret the system as:
        m3 + B m2 = 0  ->  m3 = -B m2

    where
        m3 = [a4^3, a3 a4^2, a3^2 a4, a3^3, a2 a4^2, a2 a3 a4,
              a2 a3^2, a2^2 a4, a2^2 a3, a2^3]^T   (10 monomials)
        m2 = [a4^2, a3 a4, a3^2, a2 a4, a2 a3, a2^2, a4, a3, a2, 1]^T (basis, 10 monomials)

    Construct A such that:
        A * m2 = a4 * m2   reduced back into basis.
    """

    # Basis monomials order (columns 10..19 in eq. 38):
    # 0:a4^2, 1:a3 a4, 2:a3^2, 3:a2 a4, 4:a2 a3, 5:a2^2, 6:a4, 7:a3, 8:a2, 9:1
    #
    # Multiply each by a4 and express in basis:
    #
    # a4*(a4^2) = a4^3          -> cubic #0
    # a4*(a3 a4)= a3 a4^2       -> cubic #1
    # a4*(a3^2) = a3^2 a4       -> cubic #2
    # a4*(a2 a4)= a2 a4^2       -> cubic #4
    # a4*(a2 a3)= a2 a3 a4      -> cubic #5
    # a4*(a2^2) = a2^2 a4       -> cubic #7
    # a4*(a4)   = a4^2          -> basis #0
    # a4*(a3)   = a3 a4         -> basis #1
    # a4*(a2)   = a2 a4         -> basis #3
    # a4*(1)    = a4            -> basis #6

    A = np.zeros((10, 10), dtype=float)

    # Columns correspond to input basis monomial, rows to output basis monomial.
    # For cubic results, we insert the reduction coefficients (linear combination of basis).
    # For direct basis results, we insert a 1 at the corresponding row.

    # col 0: a4^2 -> a4^3 -> cubic index 0
    A[:, 0] = red[0, :]

    # col 1: a3 a4 -> a3 a4^2 -> cubic index 1
    A[:, 1] = red[1, :]

    # col 2: a3^2 -> a3^2 a4 -> cubic index 2
    A[:, 2] = red[2, :]

    # col 3: a2 a4 -> a2 a4^2 -> cubic index 4
    A[:, 3] = red[4, :]

    # col 4: a2 a3 -> a2 a3 a4 -> cubic index 5
    A[:, 4] = red[5, :]

    # col 5: a2^2 -> a2^2 a4 -> cubic index 7
    A[:, 5] = red[7, :]

    # col 6: a4 -> a4^2 -> basis index 0
    A[0, 6] = 1.0

    # col 7: a3 -> a3 a4 -> basis index 1
    A[1, 7] = 1.0

    # col 8: a2 -> a2 a4 -> basis index 3
    A[3, 8] = 1.0

    # col 9: 1 -> a4 -> basis index 6
    A[6, 9] = 1.0

    return A


def five_point_solver(x1n_5, x2n_5, enforce=True):
    """
    Minimal five-point solver for the essential matrix.

    Inputs
    ------
    x1n_5, x2n_5 : 3x5 arrays of normalized homogeneous points (x~ = K^{-1} x).
    enforce : bool
        If True, we apply enforce_essential() to each recovered E for numerical stability.

    Returns
    -------
    E_list : list of 3x3 essential matrices (real solutions only; complex roots discarded).
    """
    # 1) Build M (5x9) from 5 correspondences
    M = _build_M_five_points(x1n_5, x2n_5)

    # 2) Nullspace basis -> E1..E4
    E_basis = _nullspace_E_basis(M)  # list of 4 matrices

    # Build the 10x20 polynomial coefficient matrix.
    C = _build_coeff_matrix_10x20(E_basis)

    # Reduce the polynomial system.
    red = _compute_reduction_red(C)
    if red is None:
        return []  # degenerate sample -> no solutions


    # Construct the multiplication action matrix for alpha4.
    A = _build_action_matrix_Ta4(red)

    # 6) Eigen-decomposition: eigenvectors correspond to monomial basis evaluated at roots
    eigvals, eigvecs = np.linalg.eig(A)

    # Basis ordering (m2):
    # [a4^2, a3 a4, a3^2, a2 a4, a2 a3, a2^2, a4, a3, a2, 1]
    E_list = []

    for idx in range(eigvals.shape[0]):
        v = eigvecs[:, idx]

        # Reject near-zero scale (last basis entry corresponds to 1)
        if abs(v[9]) < 1e-10:
            continue

        # Recover alpha2, alpha3, and alpha4 from monomial ratios.
        a2 = v[8] / v[9]
        a3 = v[7] / v[9]
        a4 = v[6] / v[9]

        # Discard complex roots with significant imaginary part
        if (abs(a2.imag) > 1e-6) or (abs(a3.imag) > 1e-6) or (abs(a4.imag) > 1e-6):
            continue

        a2 = float(a2.real)
        a3 = float(a3.real)
        a4 = float(a4.real)

        # Reconstruct E = E1 + a2 E2 + a3 E3 + a4 E4  (alpha1 fixed to 1)
        E = E_basis[0] + a2 * E_basis[1] + a3 * E_basis[2] + a4 * E_basis[3]

        # Optional stabilization: enforce singular values (1,1,0)
        if enforce:
            E = enforce_essential(E)

        E_list.append(E)

    return E_list

def estimate_E_robust_5pt(x1, x2, eps, w=0.75, seed=None, diagnostics=False):
    """
    Estimate E with RANSAC using the experimental five-point minimal solver.

    This mirrors the signature of estimate_E_robust (8-point) to keep relative_motion.py unchanged.

    Inputs
    ------
    x1, x2 : 2xN or 3xN normalized points (x~ = K^{-1} x)
    eps : normalized inlier threshold
    w : expected inlier ratio (used to set RANSAC iterations)
    seed : random seed

    Returns
    -------
    E_best : 3x3
    inliers_best : (N,) boolean
    errs_best : (N,) array (symmetric epipolar error)
    iters : int (RANSAC iterations)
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
    sample_size = 5
    p = 0.99

    # Standard RANSAC iteration formula
    max_iters = int(np.ceil(np.log(1.0 - p) / np.log(1.0 - w**sample_size)))

    # Optional numerical diagnostics.
    if diagnostics:
        print(f"[5pt] RANSAC start: N={N}, eps={eps:.3e}, w={w:.2f}, iters={max_iters}")

    zero_candidate_iters = 0
    total_candidates = 0
    best_updates = 0
    #----------------------


    best_inlier_count = 0
    best_E = None
    best_inliers = None
    best_errs = None

    for _ in range(max_iters):
        # 1) Sample 5 correspondences
        randind = np.random.choice(N, size=sample_size, replace=False)
        x1_sub = x1_h[:, randind]
        x2_sub = x2_h[:, randind]

        # 2) Minimal solver -> multiple E candidates
        E_candidates = five_point_solver(x1_sub, x2_sub, enforce=False)

        if len(E_candidates) == 0:
            zero_candidate_iters += 1
            continue

        total_candidates += len(E_candidates)


        # 3) Score each candidate on all correspondences
        for E in E_candidates:

            # Enforce essential-matrix structure before scoring.
            E_test = enforce_essential(E)

            e1 = compute_epipolar_errors(E_test,   x1_h, x2_h) ** 2
            e2 = compute_epipolar_errors(E_test.T, x2_h, x1_h) ** 2
            errs = 0.5 * (e1 + e2)

            inliers = errs < (eps ** 2)
            inlier_count = int(np.sum(inliers))

            if inlier_count > best_inlier_count:
                best_updates += 1

                best_inlier_count = inlier_count
                best_E = E_test            # <-- store the enforced one
                best_inliers = inliers
                best_errs = errs    

    # Optional numerical diagnostics.
    if diagnostics:
        nonzero_iters = max_iters - zero_candidate_iters
        avg_cand = total_candidates / max(1, nonzero_iters)
        print(f"[5pt] RANSAC summary: zero_candidate_iters={zero_candidate_iters}/{max_iters}")
        print(f"[5pt] RANSAC summary: avg_candidates_per_nonzero_iter={avg_cand:.2f}")
        print(f"[5pt] RANSAC summary: best_updates={best_updates}")

        if best_E is None:
            print("[5pt] RANSAC summary: FAILED (best_E is None)")
        else:
            s = np.linalg.svd(best_E, compute_uv=False)
            print(f"[5pt] Best E singular values: {np.array2string(s, precision=4)}")
            print(f"[5pt] Best inliers: {best_inlier_count}/{N} ({100.0*best_inlier_count/N:.2f}%)")

    # ------------------------------------------------------------
    # LO step / Refit on all inliers (cruciale in pratica)
    # ------------------------------------------------------------
    if best_E is not None and best_inliers is not None and np.sum(best_inliers) >= 8:
        # 1) Refit E using ALL inliers with a linear method (DLT / 8-point) in normalized coords
        #    NB: devi importare estimate_F_DLT (o la tua funzione DLT equivalente) qui.
        from my_functions import estimate_F_DLT  # <-- assicurati che esista davvero

        x1_in = x1_h[:, best_inliers]
        x2_in = x2_h[:, best_inliers]

        E_refit = estimate_F_DLT(x1_in, x2_in)      # DLT in coords normalizzate
        E_refit = enforce_essential(E_refit)        # proiezione su spazio Essential

        # 2) Re-score con la E refittata
        e1 = compute_epipolar_errors(E_refit,   x1_h, x2_h)**2
        e2 = compute_epipolar_errors(E_refit.T, x2_h, x1_h)**2
        errs_refit = 0.5 * (e1 + e2)
        inliers_refit = errs_refit < (eps**2)

        # 3) Accetta il refit se migliora
        if np.sum(inliers_refit) >= np.sum(best_inliers):
            best_E = E_refit
            best_errs = errs_refit
            best_inliers = inliers_refit
            best_inlier_count = int(np.sum(best_inliers))
        if diagnostics:
            print(f"[5pt] LO-refit accepted: inliers = {best_inlier_count}/{N} "
                  f"({100.0*best_inlier_count/N:.2f}%)")
        else:
            if diagnostics:
                print(f"[5pt] LO-refit rejected: inliers would be {int(np.sum(inliers_refit))}/{N}")

    return best_E, best_inliers, best_errs, max_iters
