"""Shared functions of the clustering steps.

unit       : scale fingerprints to unit length.
c1         : distance (deg) between fingerprints, the angle between their squared amplitudes,
             minimised over the mirror (sites 3<->4 and 6<->7). Equation eq:distance of the paper.
group_mean : mean fingerprint of a group, members mirror-aligned to the first one, averaged, renormalised.
"""
import numpy as np

FP = [f'fp{i}' for i in range(1, 10)]
MIR = [0, 1, 3, 2, 4, 6, 5, 7, 8]
SEED = 23


def unit(X):
    return X / np.linalg.norm(X, axis=-1, keepdims=True)


def c1(A, B=None):
    """Distance (deg) between the rows of A and B (A with itself if B is None)."""
    same = B is None
    B = A if same else B
    U, V = unit(A**2), unit(B**2)
    D = np.degrees(np.arccos(np.clip(np.maximum(U @ V.T, U @ V[:, MIR].T), -1, 1)))
    if same:
        np.fill_diagonal(D, 0)
    return D


def group_mean(X):
    ref = unit(X[0]**2)
    flip = unit(X[:, MIR]**2) @ ref > unit(X**2) @ ref
    return unit(np.where(flip[:, None], X[:, MIR], X).mean(0))
