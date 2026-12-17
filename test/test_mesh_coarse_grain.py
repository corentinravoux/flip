import numpy as np

from flip.data_vector.basic import DensMesh


def _brute_force(xyz_fine, data, lam, coarse_axis, resampler):
    """Window sums by explicit loops over fine and coarse nodes."""
    h = coarse_axis[1] - coarse_axis[0]
    cx, cy, cz = (c.ravel() for c in np.meshgrid(*[coarse_axis] * 3, indexing="ij"))
    sums = np.zeros((3, cx.size))
    for p, d, l in zip(xyz_fine, data, lam):
        g = np.abs(np.c_[cx, cy, cz] - p) / h
        if resampler == "ngp":
            w = np.all(g < 0.5, axis=1).astype(float)
        else:
            w = np.prod(np.clip(1 - g, 0, None), axis=1)
        sums += np.array([w * d, w * l, w**2 * l])
    return sums


def test_coarse_grain_counts_end_to_end():
    rng = np.random.default_rng(0)
    fine_axis = np.arange(-17.5, 18, 5.0)  # 8 fine nodes per axis
    coarse_axis = np.arange(-15.0, 16, 10.0)  # 4 coarse nodes per axis
    fx, fy, fz = (c.ravel() for c in np.meshgrid(*[fine_axis] * 3, indexing="ij"))
    lam = rng.gamma(2.0, 0.01, fx.size)  # sparse expected counts
    data = rng.poisson(lam * 50) / 50.0
    fine_data = {
        "x": fx,
        "y": fy,
        "z": fz,
        "density": np.where(lam > 0, data / lam - 1, np.nan),
        "density_error": 1 / np.sqrt(lam),
        "value_data": data,
        "count_random": lam / 0.5,
        "count_random_scaled": lam,
    }
    cx, cy, cz = (c.ravel() for c in np.meshgrid(*[coarse_axis] * 3, indexing="ij"))
    coarse = DensMesh(
        {"x": cx, "y": cy, "z": cz, "density": 0 * cx, "density_error": 0 * cx + 1}
    )
    cube = DensMesh(fine_data)
    cube.check_full_cube()
    order = rng.permutation(fx.size)  # scattered nodes: generic path
    points = DensMesh({k: v[order] for k, v in fine_data.items()})

    for resampler in ("ngp", "cic"):
        s_d, s_l, s_w2l = _brute_force(np.c_[fx, fy, fz], data, lam, coarse_axis, resampler)
        expected_density = s_d / s_l - 1
        expected_error = np.sqrt(s_w2l) / s_l
        for fine in (cube, points):
            out = fine.coarse_grain_density(coarse, resampler, counts=True)
            np.testing.assert_allclose(out.data["density"], expected_density, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(out.data["density_error"], expected_error, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(out.data["count_random"], s_l / 0.5, rtol=1e-5, atol=1e-5)
        if resampler == "ngp":  # 8 fine nodes per coarse cell
            np.testing.assert_allclose(expected_error, 1 / np.sqrt(s_l), rtol=1e-12)
