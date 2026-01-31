# visualization.py
import numpy as np
import matplotlib.pyplot as plt

from my_functions import plot_points_3D, plot_camera


def visualize_scene(points_3d, cameras, verbose,
                    do_filter=True, do_subsample=True, max_plot_points=30000):
    """
    Final visualization: plot 3D points + cameras.
    For large point clouds, we:
      - filter far outliers (project practical suggestion)
      - subsample points for faster rendering
    """

    if cameras is None or len(cameras.keys()) == 0:
        if verbose:
            print("[visualization] No cameras to plot.")
        return

    if points_3d is None or points_3d.shape[0] == 0:
        if verbose:
            print("[visualization] No points to plot.")
        return

    X = points_3d.copy()  # Nx3

    if verbose:
        print("[visualization] Total 3D points before viz filtering:", X.shape[0])

    # ------------------------------------------------------------
    # 1) Filter excessively far points (same rule as in project suggestion)
    # ------------------------------------------------------------
    if do_filter and X.shape[0] > 10:
        X_mean = np.mean(X, axis=0, keepdims=True)  # 1x3
        dists = np.linalg.norm(X - X_mean, axis=1)  # (N,)

        q90 = np.quantile(dists, 0.90)
        thr = 5.0 * q90
        keep = dists <= thr

        X = X[keep, :]

        if verbose:
            removed = int(np.sum(~keep))
            print("[visualization] Far-point filter:")
            print("  q90(dist)  =", float(q90))
            print("  thr        =", float(thr), "(= 5*q90)")
            print("  max(dist)  =", float(np.max(dists)))
            print("  kept/total =", X.shape[0], "/", points_3d.shape[0], "| removed =", removed)

    # ------------------------------------------------------------
    # 2) Subsample for plotting (speed + clearer plot)
    # ------------------------------------------------------------
    if do_subsample and X.shape[0] > max_plot_points:
        rng = np.random.default_rng(0)
        idx = rng.choice(X.shape[0], size=max_plot_points, replace=False)
        X_plot = X[idx, :]
    else:
        X_plot = X

    if verbose:
        print("[visualization] 3D points plotted:", X_plot.shape[0])

    # ------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")

    # Convert to homogeneous 4xN for plot_points_3D
    Xh = np.vstack([X_plot.T, np.ones((1, X_plot.shape[0]))])
    plot_points_3D(Xh, ax=ax, size=2, color="blue", label="3D points")

    for i in sorted(cameras.keys()):
        plot_camera(cameras[i]["P"], scale=1.0, ax=ax)

    # ------------------------------------------------------------
    # 3) Robust axis limits based on percentiles (avoid outlier scaling)
    # ------------------------------------------------------------
    if X_plot.shape[0] > 10:
        xmin, ymin, zmin = np.quantile(X_plot, 0.01, axis=0)
        xmax, ymax, zmax = np.quantile(X_plot, 0.99, axis=0)
        ax.set_xlim([xmin, xmax])
        ax.set_ylim([ymin, ymax])
        ax.set_zlim([zmin, zmax])

    ax.set_title("Final reconstruction: 3D points + cameras")
    ax.legend()
    plt.show()
