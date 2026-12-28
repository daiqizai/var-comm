"""Theorem 23. Dimension-dependent limit and rigorous finite error bounds."""
from fractions import Fraction as F


def profile(m, z):
    """Return G_m(m*z)/m at scaled delivery z = q*u."""
    if m < 2 or z < 0:
        raise ValueError("Expected m >= 2 and z >= 0")
    k, spare = divmod(m, 2)
    t = m*F(z)
    if t <= 2*k:
        return t/(8*m)
    if t <= 3*k:
        return F(k, 2*m)*(1-k/t)
    return F(m+k, 6*m)*(t-k)/(t+spare)


def band(m, q, u):
    """Return a lower bound, center and upper bound, all in probability units."""
    u = F(u)
    if q < 16 or not 0 <= u <= F(1, 4):
        raise ValueError("Expected q >= 16 and 0 <= u <= 1/4")
    center = profile(m, q*u)
    error = F(2, q) if m*q*u < 2*(m//2) else u+F(1, q)
    return max(F(0), center-error), center, min(F(1, 4), center+u)
