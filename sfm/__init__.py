"""Classical Structure from Motion pipeline."""


def run_sfm(dataset_id, seed=0, verbose=True, do_plot=True):
    """Load and execute the public pipeline entry point lazily."""
    from .run_sfm import run_sfm as _run_sfm

    return _run_sfm(dataset_id, seed=seed, verbose=verbose, do_plot=do_plot)


__all__ = ["run_sfm"]
