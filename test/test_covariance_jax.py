import numpy as np
import pytest
from flip.data import load_data_test

from flip import covariance

pytest.importorskip("jax")


def test_jax_backend_matches_numpy():
    coordinates_density, _ = load_data_test.load_density_data(subsample=50)
    coordinates_velocity, _ = load_data_test.load_velocity_data(subsample=50)
    power_spectrum_dict = load_data_test.load_power_spectrum_dict()

    covariance_dict = {}
    for backend in ("numpy", "jax"):
        covariance_dict[backend] = covariance.CovMatrix.init_from_flip(
            "ravouxcarreres",
            "full",
            power_spectrum_dict,
            coordinates_density=coordinates_density,
            coordinates_velocity=coordinates_velocity,
            additional_parameters_values=(3.0,),
            variant="nobeta",
            number_worker=1,
            backend=backend,
        ).covariance_dict

    for block in ("gg", "gv", "vv"):
        reference = np.asarray(covariance_dict["numpy"][block])
        np.testing.assert_allclose(
            np.asarray(covariance_dict["jax"][block]),
            reference,
            rtol=0,
            atol=1e-8 * np.max(np.abs(reference)),
        )
