import numpy as np

from flip.data_vector import snia_vectors
from flip.data import load_data_test


def _observation_covariance(data):
    """Per-SN (mb, x1, c) covariance laid out as [mb block, x1 block, c block]."""
    n = len(data["mb"])
    blocks = {
        (0, 0): np.asarray(data["e_mb"]) ** 2,
        (1, 1): np.asarray(data["e_x1"]) ** 2,
        (2, 2): np.asarray(data["e_c"]) ** 2,
        (0, 1): np.asarray(data["cov_mb_x1"]),
        (0, 2): np.asarray(data["cov_mb_c"]),
        (1, 2): np.asarray(data["cov_x1_c"]),
    }
    cov = np.zeros((3 * n, 3 * n))
    for (i, j), values in blocks.items():
        cov[i * n : (i + 1) * n, j * n : (j + 1) * n] = np.diag(values)
        cov[j * n : (j + 1) * n, i * n : (i + 1) * n] = np.diag(values)
    return cov


def test_broken_alpha():
    _, data = load_data_test.load_velocity_data(subsample=20)
    cov = _observation_covariance(data)
    linear = {"alpha": 0.15, "beta": 3.1, "M_0": -19.1, "sigma_M": 0.12}
    x1_0 = -0.48
    broken = {
        "alpha_low": 0.15,
        "alpha_high": 0.15,
        "x1_0": x1_0,
        "beta": 3.1,
        "M_0": -19.1 - 0.15 * x1_0,
        "sigma_M": 0.12,
    }

    for covariance_observation in (None, cov):
        vec_lin = snia_vectors.VelTrippRelation(
            data, h=0.7, covariance_observation=covariance_observation
        )
        vec_brk = snia_vectors.VelTrippRelationBrokenAlpha(
            data, h=0.7, covariance_observation=covariance_observation
        )
        assert "alpha" not in vec_brk.free_par
        assert {"alpha_low", "alpha_high", "x1_0"} <= set(vec_brk.free_par)

        # Equal slopes: broken relation = linear one with M_0 shifted by alpha x1_0.
        v_lin, var_lin = vec_lin.give_data_and_variance(linear)
        v_brk, var_brk = vec_brk.give_data_and_variance(broken)
        np.testing.assert_allclose(v_brk, v_lin, rtol=1e-10)
        np.testing.assert_allclose(var_brk, var_lin, rtol=1e-10)

    # Different slopes: each SN's variance uses its own slope, on both paths.
    broken.update(alpha_low=0.271, alpha_high=0.083)
    vec_err = snia_vectors.VelTrippRelationBrokenAlpha(data, h=0.7)
    vec_cov = snia_vectors.VelTrippRelationBrokenAlpha(
        data, h=0.7, covariance_observation=cov
    )
    var_err = vec_err.compute_observed_distance_modulus_variance(broken)
    var_cov = vec_cov.compute_observed_distance_modulus_variance(broken)
    slope = np.where(np.asarray(data["x1"]) < x1_0, 0.271, 0.083)
    expected = snia_vectors.VelTrippRelation(
        data, h=0.7
    ).compute_observed_distance_modulus_variance(dict(linear, alpha=slope))
    np.testing.assert_allclose(var_err, expected, rtol=1e-10)
    np.testing.assert_allclose(np.diag(var_cov), expected, rtol=1e-10)
