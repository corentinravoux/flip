import numpy as np

from flip.covariance import covariance, likelihood
from flip.data import load_data_test
from flip.data_vector import snia_vectors, vector_utils


def test_total_chi2_matches_joint_fit():
    """flip's total chi2 = the joint (v, x1, c) chi2 minimised over the true
    (x1, c) of each SN, plus log|C_joint| - log|C_xx|."""
    n = 20
    coordinates, data = load_data_test.load_velocity_data(subsample=n)
    covariance_object = covariance.CovMatrix.init_from_flip(
        "adamsblake17plane",
        "velocity",
        load_data_test.load_power_spectrum_dict(),
        coordinates_velocity=coordinates,
        size_batch=50_000,
        number_worker=1,
    )
    params = {
        "fs8": 0.45,
        "sigv": 150.0,
        "alpha": 0.15,
        "beta": 3.1,
        "M_0": -19.1,
        "sigma_M": 0.12,
    }
    d = {k: np.asarray(v) for k, v in data.items()}
    zero, one = np.zeros(n), np.ones(n)
    diag = np.diag
    cov_obs = np.block(
        [
            [diag(d["e_mb"] ** 2), diag(d["cov_mb_x1"]), diag(d["cov_mb_c"])],
            [diag(d["cov_mb_x1"]), diag(d["e_x1"] ** 2), diag(d["cov_x1_c"])],
            [diag(d["cov_mb_c"]), diag(d["cov_x1_c"]), diag(d["e_c"] ** 2)],
        ]
    )

    for covariance_observation in (None, cov_obs):
        vector = snia_vectors.VelTrippRelation(
            data, h=0.7, covariance_observation=covariance_observation
        )
        like = likelihood.MultivariateGaussianLikelihoodTotalChi2(
            covariance=covariance_object,
            data=vector,
            parameter_names=list(params),
        )
        minus_log_like = like(list(params.values()))

        # Brute force in the joint space: d(t) = d0 - B t, t = true (x1, c).
        velocities, _ = vector.give_data_and_variance(params)
        jac = np.asarray(
            vector_utils.redshift_dependence_velocity(vector.data, "full", **params)
        )
        a, b = params["alpha"], params["beta"]
        d0 = np.concatenate(
            [np.asarray(velocities) - jac * (a * d["x1"] - b * d["c"]), d["x1"], d["c"]]
        )
        design = np.block(
            [[diag(-a * jac), diag(b * jac)], [np.eye(2 * n)]]
        )
        signal = np.asarray(covariance_object.compute_covariance_sum(params, zero))
        scale = np.concatenate([jac, one, one])
        c_joint = cov_obs * np.outer(scale, scale)
        c_joint[:n, :n] += signal + diag(jac**2 * params["sigma_M"] ** 2)
        inv = np.linalg.inv(c_joint)
        t = np.linalg.solve(design.T @ inv @ design, design.T @ inv @ d0)
        residual = d0 - design @ t
        expected = 0.5 * (
            n * np.log(2 * np.pi)
            + residual @ inv @ residual
            + np.linalg.slogdet(c_joint)[1]
            - np.linalg.slogdet(cov_obs[n:, n:])[1]
        )
        np.testing.assert_allclose(minus_log_like, expected, rtol=1e-8)
