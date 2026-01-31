# rotations_chain.py
import numpy as np


def chain_rotations(rel_motions, verbose):
    """
    Chain relative rotations R_{i,i+1} to obtain absolute rotations R_i.

    Input
    -----
    rel_motions : dict
        Output of estimate_relative_motions().
        rel_motions[(i,i+1)] must contain:
          - "R" : 3x3 relative rotation from i to i+1

    Output
    ------
    abs_rotations : dict
        abs_rotations[i] = 3x3 absolute rotation of camera i in the global frame.
        We fix abs_rotations[0] = I.
    """

    if verbose:
        print("[rotations_chain] Chaining rotations to get absolute R_i (Step 2)...")

    abs_rotations = {}

    # Always define camera 0 as reference
    abs_rotations[0] = np.eye(3)

    # Find the maximum image index present in rel_motions keys
    # rel_motions keys are pairs (i,j)
    max_idx = 0
    for (i, j) in rel_motions.keys():
        if j > max_idx:
            max_idx = j

    # Chain along consecutive pairs (0,1), (1,2), ...
    for i in range(0, max_idx):
        key = (i, i + 1)

        if key not in rel_motions:
            if verbose:
                print("[rotations_chain] Missing relative motion for pair", key, "-> stop chaining here.")
            break

        R_rel = rel_motions[key]["R"]      # R_{i,i+1}
        R_abs_i = abs_rotations[i]         # R_i

        # Chaining rule
        R_abs_next = R_rel @ R_abs_i       # R_{i+1} = R_{i,i+1} * R_i
        abs_rotations[i + 1] = R_abs_next


    if verbose:
        print("[rotations_chain] Done.")

        print("\n[rotations_chain] Absolute rotations R_i:")
        for i in sorted(abs_rotations.keys()):
            print("\nR_{} =".format(i))
            print(abs_rotations[i])

    return abs_rotations

