import math

import numpy as np
from scipy.special import gammainc


def gaussian_moment(p, a):
    r"""Moment $J_p(a) = \int_{-1}^{1} \mu^p e^{-a\mu^2} d\mu$, for even $p$ and $a \geq 0$.

    Used by the generated M functions of models with a Gaussian damping in
    $\mu$ (adamsblake20, ravouxcarreres). Evaluated as
    $\Gamma(s) P(s, a) / a^s$ with $s = (p+1)/2$ and $P$ the regularised lower
    incomplete gamma function, which keeps full relative precision at small
    $a$. The equivalent erf/exp closed form cancels like $a^{-p/2}$.

    Args:
        p (int): Even power of $\mu$.
        a (array_like): Damping coefficient, $a \geq 0$.

    Returns:
        ndarray: $J_p(a)$.
    """
    s = (p + 1) / 2
    a = np.asarray(a, dtype=float)
    a_safe = np.where(a > 0, a, 1.0)
    return np.where(
        a > 0,
        math.gamma(s) * gammainc(s, a_safe) / a_safe**s,
        2.0 / (p + 1),
    )
