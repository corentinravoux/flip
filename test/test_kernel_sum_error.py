import numpy as np

from flip.data_vector import mesh


def _kernels(n_kernels=200, n_samples=20, seed=0):
    # sky kernels (ra, dec, rcom): small blobs with a 10 % log-normal distance spread
    rng = np.random.default_rng(seed)
    ra = rng.uniform(0, 2 * np.pi, n_kernels)
    dec = np.arcsin(rng.uniform(-1, 1, n_kernels))
    rcom = 50 + 100 * rng.random(n_kernels)
    return [
        np.array(
            [
                np.mod(ra[i] + 0.05 * rng.standard_normal(n_samples), 2 * np.pi),
                np.clip(dec[i] + 0.05 * rng.standard_normal(n_samples), -1.5, 1.5),
                rcom[i] * np.exp(0.1 * rng.standard_normal(n_samples)),
            ]
        )
        for i in range(n_kernels)
    ]


def test_kernel_sum_error_uses_grid_window():
    kernels = _kernels()
    kwargs = dict(
        rcom_max=200.0, grid_size=20.0, grid_type="rect", Nrandom=5,
        random_method="choice_kernel", seed=1, overhead=20.0, d_rcom=20.0,
    )
    # NGP: Poisson on the NGP expected count, as before
    ngp = mesh.grid_data_density_kernel_sum(kernels, kind="ngp", **kwargs)
    ok = np.asarray(ngp["count_random"]) > 0
    np.testing.assert_allclose(
        np.asarray(ngp["density_error"])[ok], np.sqrt(1 / np.asarray(ngp["count_random_scaled"])[ok]), rtol=1e-10
    )
    # CIC: Poisson on the CIC expected count, data / (1 + delta)
    cic = mesh.grid_data_density_kernel_sum(kernels, kind="cic", **kwargs)
    data, delta = np.asarray(cic["value_data"]), np.asarray(cic["density"])
    ok = (data > 0) & np.isfinite(np.asarray(cic["density_error"]))
    np.testing.assert_allclose(np.asarray(cic["density_error"])[ok], np.sqrt((1 + delta[ok]) / data[ok]), rtol=1e-10)
