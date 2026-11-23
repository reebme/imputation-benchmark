"""Polynomial coefficient calculations from roots."""

from itertools import combinations

import numpy as np
from numpy.polynomial import Polynomial as P


def compute_poly_coeffs_old(roots):
    return np.poly(roots)[1:]


def compute_poly_coeffs_new(roots):
    p = P.fromroots(roots)
    poly_coeffs = p.coef

    return np.flip(poly_coeffs[:-1])


def vieta_brute_force(roots):
    """
    Demonstrates Vieta's formulas by computing the coefficients
    of the monic polynomial with the given roots.
    
    For a polynomial with p roots each coefficient (for k = 1, …, p)
    is the sum of the products of all k-element combinations of the roots:

    a_k = sum (z_{i1} * z_{i2} * ... * z_{ik}) 
    over all k-element subsets {i1, i2, …, ik} of {1, 2, …, p}.

    By Vieta’s formulas, the coefficient of x^(p-k) is (-1)^k * a_k.

    NOTE: This implementation explicitly generates all k-element combinations,
    leading to EXPONENTIAL COMPLEXITY.
    It is for educational purposes only and should not be used for large inputs.
    """
    p = len(roots)
    coefficients = []  # will hold the coefficients for x^(p-1), x^(p-2), ..., x^0

    # Loop over k = 1, 2, ..., p (number of roots to multiply)
    for k in range(1, p+1):
        a_k = 0
        # Iterate over all combinations of roots taken k at a time.
        for combo in combinations(roots, k):
            product = 1
            for z in combo:
                product *= z
            a_k += product
        # According to Vieta's formulas, the coefficient for x^(p-k) is (-1)^k * phi_k.
        coefficient = (-1)**(k) * a_k
        coefficients.append(coefficient)
    return coefficients


def calculate_vietas_coeffs(roots):
    """
    Computes the coefficients of a monic polynomial given its roots
    using Vieta's formulas. For a polynomial with p roots:

    (x - r1) * (x - r2) * ... * (x - rp) 
    = x^p - phi_1*x^(p-1) + phi_2*x^(p-2) - ... + (-1)^p * phi_p,

    each phi_k (for k = 1, …, p) is the sum of the products
    of all k-element combinations of the roots:

    phi_k = sum (r_{i1} * r_{i2} * ... * r_{ik}) 
    over all k-element subsets {i1, i2, …, ik} of {1, 2, …, p}.

    By Vieta’s formulas, the coefficient of x^(p-k) is (-1)^k * phi_k.

    This function computes the phi_k values using dynamic programming,
    avoiding the exponential complexity of a brute-force approach.
    
    Note: Due to floating point precision, computed coefficient
        may exhibit negligible imaginary parts
        (typically on the order of 1e-15 or smaller),
        which can be safely treated as zero.
    """
    p = len(roots)
    # Initialize the list: phi[0] = 1, phi[1...n] = 0
    phi = [1] + [0] * p

    # Update phi for each root
    for r in roots:
        for j in range(p, 0, -1):
            phi[j] -= r * phi[j-1]

    # phi[k] is (-1)**k * (sum of products of k roots)
    # Print the values for k = 1 to n (matching the original code's output)
    return phi[1:]
