from flip._config import __use_jax__
from flip.utils import create_log

from . import vector_utils
from .basic import DataVector

if __use_jax__:
    try:
        import jax.numpy as jnp
        from jax import jit
        from jax.experimental.sparse import BCOO

        jax_installed = True

    except ImportError:
        import numpy as jnp

        jax_installed = False
else:

    import numpy as jnp

    jax_installed = False

log = create_log()


def _variance_from_errors(
    e_mb,
    e_x1,
    e_c,
    cov_mb_x1,
    cov_mb_c,
    cov_x1_c,
    alpha,
    beta,
    sigma_M,
):
    variance = e_mb**2 + alpha**2 * e_x1**2 + beta**2 * e_c**2
    variance += (
        2 * alpha * cov_mb_x1 - 2 * beta * cov_mb_c - 2 * alpha * beta * cov_x1_c
    )
    return variance + sigma_M**2


def _variance_from_covariance(
    covariance_observation,
    alpha,
    beta,
    sigma_M,
):
    # Jacobian [I, diag(alpha), -beta I] on the (mb, x1, c) blocks; alpha is a
    # scalar or a per-object slope. The size comes from the static shape so
    # that the function can be jitted.
    identity = jnp.eye(covariance_observation.shape[0] // 3)
    jacobian = jnp.hstack([identity, identity * alpha, -beta * identity])
    variance_distance_modulus = (
        jacobian @ covariance_observation @ jacobian.T + identity * sigma_M**2
    )

    return variance_distance_modulus


def _conditional_variance_from_errors(
    e_mb,
    e_x1,
    e_c,
    cov_mb_x1,
    cov_mb_c,
    cov_x1_c,
    sigma_M,
):
    # Var(mb | x1, c) per SN: e_mb^2 - c_yx C_xx^-1 c_xy with C_xx the 2x2
    # (x1, c) block. No alpha or beta: total chi2 determinant.
    det_xx = e_x1**2 * e_c**2 - cov_x1_c**2
    explained = (
        cov_mb_x1**2 * e_c**2
        - 2 * cov_mb_x1 * cov_mb_c * cov_x1_c
        + cov_mb_c**2 * e_x1**2
    ) / det_xx
    return e_mb**2 - explained + sigma_M**2


def _conditional_variance_from_covariance(covariance_observation, sigma_M):
    # Schur complement of the (x1, c) blocks in the [mb, x1, c] covariance.
    n = covariance_observation.shape[0] // 3
    cov_yy = covariance_observation[:n, :n]
    cov_yx = covariance_observation[:n, n:]
    cov_xx = covariance_observation[n:, n:]
    conditional = cov_yy - cov_yx @ jnp.linalg.solve(cov_xx, cov_yx.T)
    return conditional + jnp.eye(n) * sigma_M**2


if jax_installed:
    _variance_from_errors = jit(_variance_from_errors)
    _variance_from_covariance = jit(_variance_from_covariance)
    _conditional_variance_from_errors = jit(_conditional_variance_from_errors)
    _conditional_variance_from_covariance = jit(_conditional_variance_from_covariance)


class VelTrippRelation(DataVector):
    _kind = "velocity"
    _needed_keys = ["zobs", "mb", "x1", "c", "rcom_zobs"]
    _free_par = ["alpha", "beta", "M_0", "sigma_M"]
    _number_dimension_observation_covariance = 3
    _parameters_observation_covariance = ["mb", "x1", "c"]

    @property
    def conditional_needed_keys(self):
        """Conditionally required SALT2 error and covariance fields.

        Returns:
            list[str]: Includes errors and covariances when covariance is absent.
        """
        cond_keys = []
        if self._covariance_observation is None:
            cond_keys += ["e_mb", "e_x1", "e_c", "cov_mb_x1", "cov_mb_c", "cov_x1_c"]
        return cond_keys

    @property
    def conditional_free_par(self):
        """Conditionally required parameters based on the environmental step.

        Returns:
            list[str]: Includes `gamma` when `host_logmass` or `p` is present.
        """
        _cond_fpar = []
        if "host_logmass" in self.data or "p" in self.data:
            _cond_fpar += ["gamma"]
        return _cond_fpar

    def __init__(
        self,
        data,
        h,
        covariance_observation=None,
        optional_covariance_observed_distance_modulus=None,
        velocity_estimator="full",
        mass_step=10,
    ):
        """Initialize SN Ia velocity vector from SALT2 fits.

        Args:
            data (dict): Includes SALT2 parameters and cosmology fields.
            h (float): Little-h scaling for distances.
            covariance_observation (ndarray|None): Optional observation covariance.
            velocity_estimator (str): Estimator name.
            mass_step (float): Threshold for host mass step correction.

        Raises:
            ValueError: If covariance shape is not adapted, or if the data
                contain both `p` and `host_logmass` (both steps would share
                the single parameter `gamma`).
        """
        if "p" in data and "host_logmass" in data:
            raise ValueError(
                "The data contain both `p` and `host_logmass`: both steps would "
                "use the same `gamma`. Keep only one of the two fields."
            )
        super().__init__(data, covariance_observation=covariance_observation)
        self.optional_covariance_observed_distance_modulus = (
            optional_covariance_observed_distance_modulus
        )
        if self.optional_covariance_observed_distance_modulus is not None:
            optional_covariance = jnp.array(
                optional_covariance_observed_distance_modulus
            )
            if optional_covariance.shape != (
                self._number_datapoints,
                self._number_datapoints,
            ):
                raise ValueError(
                    f"Optional covariance must be of shape {(self._number_datapoints, self._number_datapoints)}, "
                    f"but got {optional_covariance.shape}."
                )
        self.velocity_estimator = velocity_estimator
        self.h = h
        self._host_matrix = None
        self._mass_step = mass_step

        if "host_group_id" in data:
            self._host_matrix, self._data_to_group_mapping = (
                vector_utils.compute_host_matrix(self._data["host_group_id"])
            )
            self._data = vector_utils.format_data_multiple_host(
                self._data, self._host_matrix
            )
            if jax_installed:
                self._host_matrix = BCOO.from_scipy_sparse(self._host_matrix)

        if jax_installed:
            self.give_data_and_variance_total_chi2_jit = jit(
                self.give_data_and_variance_total_chi2
            )

    def stretch_slope(self, parameter_values_dict):
        """Derivative of the stretch term with respect to `x1`.

        Args:
            parameter_values_dict (dict): Includes `alpha`.

        Returns:
            float: `alpha`.
        """
        return parameter_values_dict["alpha"]

    def stretch_correction(self, parameter_values_dict):
        """Stretch term of the distance modulus.

        Args:
            parameter_values_dict (dict): Includes `alpha`.

        Returns:
            ndarray: `alpha * x1` per object.
        """
        return parameter_values_dict["alpha"] * self._data["x1"]

    def compute_observed_distance_modulus(self, parameter_values_dict):
        """Compute observed distance modulus from SALT2 fit parameters.

        Args:
            parameter_values_dict (dict): Includes the stretch parameters (see
                `stretch_correction`), `beta`, `M_0`, optionally `gamma`.

        Returns:
            ndarray: Distance modulus per object.
        """
        observed_distance_modulus = (
            self._data["mb"]
            + self.stretch_correction(parameter_values_dict)
            - parameter_values_dict["beta"] * self._data["c"]
            - parameter_values_dict["M_0"]
        )
        if "p" in self._data:
            # p = P(tracer < cut); -gamma p as in Ginolin et al. 2025, Sect. 4.1,
            # same sign convention as the host_logmass step below.
            observed_distance_modulus -= (
                parameter_values_dict["gamma"] * self._data["p"]
            )

        if "host_logmass" in self.data:
            observed_distance_modulus += jnp.where(
                self._data["host_logmass"] > self._mass_step,
                parameter_values_dict["gamma"] / 2,
                -parameter_values_dict["gamma"] / 2,
            )

        return observed_distance_modulus

    def compute_distance_modulus_difference(self, parameter_values_dict):
        """Compute residual distance modulus relative to cosmological expectation.

        Args:
            parameter_values_dict (dict): SALT2 relation parameters.

        Returns:
            ndarray: Residual distance modulus.
        """
        distance_modulus_difference = self.compute_observed_distance_modulus(
            parameter_values_dict
        )

        if self._host_matrix is not None:
            zobs = self.data["zobs_full"]
            rcom_zobs = self.data["rcom_zobs_full"]
        else:
            zobs = self.data["zobs"]
            rcom_zobs = self.data["rcom_zobs"]

        distance_modulus_difference -= (
            5 * jnp.log10((1 + zobs) * rcom_zobs / self.h) + 25
        )
        return distance_modulus_difference

    def compute_observed_distance_modulus_variance(self, parameter_values_dict):
        """Compute variance/covariance of observed SALT2 distance modulus.

        Args:
            parameter_values_dict (dict): Includes the stretch parameters (see
                `stretch_slope`), `beta`, and `sigma_M`.

        Returns:
            float|ndarray: Variance or covariance depending on inputs.
        """
        stretch_slope = self.stretch_slope(parameter_values_dict)
        if self._covariance_observation is None:

            variance_distance_modulus = _variance_from_errors(
                self._data["e_mb"],
                self._data["e_x1"],
                self._data["e_c"],
                self._data["cov_mb_x1"],
                self._data["cov_mb_c"],
                self._data["cov_x1_c"],
                stretch_slope,
                parameter_values_dict["beta"],
                parameter_values_dict["sigma_M"],
            )

            if self.optional_covariance_observed_distance_modulus is not None:
                variance_distance_modulus = (
                    jnp.diag(variance_distance_modulus)
                    + self.optional_covariance_observed_distance_modulus
                )
        else:
            variance_distance_modulus = _variance_from_covariance(
                self._covariance_observation,
                stretch_slope,
                parameter_values_dict["beta"],
                parameter_values_dict["sigma_M"],
            )
            if self.optional_covariance_observed_distance_modulus is not None:
                variance_distance_modulus += (
                    self.optional_covariance_observed_distance_modulus
                )

        return variance_distance_modulus

    def give_data_and_variance(self, parameter_values_dict):
        """Compute velocities and their variance from SALT2 relation.

        Args:
            parameter_values_dict (dict): Relation parameters and `sigma_M`.

        Returns:
            tuple: `(velocities, velocity_variance_or_cov)`.
        """
        observed_distance_modulus_variance = (
            self.compute_observed_distance_modulus_variance(parameter_values_dict)
        )
        distance_modulus_difference_to_velocity = (
            vector_utils.redshift_dependence_velocity(
                self._data, self.velocity_estimator, **parameter_values_dict
            )
        )
        if self._covariance_observation is None:
            if self.optional_covariance_observed_distance_modulus is not None:
                velocity_variance = (
                    distance_modulus_difference_to_velocity[:, None]
                    * observed_distance_modulus_variance
                    * distance_modulus_difference_to_velocity[None, :]
                )
            else:
                velocity_variance = (
                    observed_distance_modulus_variance
                    * distance_modulus_difference_to_velocity**2
                )

        else:
            velocity_variance = (
                distance_modulus_difference_to_velocity[:, None]
                * observed_distance_modulus_variance
                * distance_modulus_difference_to_velocity[None, :]
            )

        velocities = (
            distance_modulus_difference_to_velocity
            * self.compute_distance_modulus_difference(parameter_values_dict)
        )

        if self._host_matrix is not None:
            velocities, velocity_variance = vector_utils.get_grouped_data_variance(
                self._host_matrix, velocities, velocity_variance
            )

        velocities = vector_utils.subtract_zero_point_velocity(
            velocities, parameter_values_dict
        )

        return velocities, velocity_variance

    def give_data_and_variance_total_chi2(self, parameter_values_dict):
        """Velocities with the two variances of the total chi2 (Ginolin et al. 2025b).

        The total chi2 fits the true (x1, c) of each SN as free parameters.
        For a relation linear in (x1, c), minimising over them gives the usual
        chi2 (variance of `give_data_and_variance`), while the determinant is
        the one of the joint (mb, x1, c) covariance: up to a constant, the
        variance of mb given (x1, c), which depends on neither alpha nor beta.

        Args:
            parameter_values_dict (dict): Relation parameters and `sigma_M`.

        Returns:
            tuple: `(velocities, velocity_variance, velocity_variance_determinant)`.

        Raises:
            NotImplementedError: With `host_group_id` (the grouping weights
                depend on the variance).
        """
        if self._host_matrix is not None:
            raise NotImplementedError("total chi2 is not implemented with host groups")

        velocities, velocity_variance = self.give_data_and_variance(
            parameter_values_dict
        )
        distance_modulus_difference_to_velocity = (
            vector_utils.redshift_dependence_velocity(
                self._data, self.velocity_estimator, **parameter_values_dict
            )
        )
        if self._covariance_observation is None:
            variance_determinant = _conditional_variance_from_errors(
                self._data["e_mb"],
                self._data["e_x1"],
                self._data["e_c"],
                self._data["cov_mb_x1"],
                self._data["cov_mb_c"],
                self._data["cov_x1_c"],
                parameter_values_dict["sigma_M"],
            )
            if self.optional_covariance_observed_distance_modulus is not None:
                variance_determinant = (
                    jnp.diag(variance_determinant)
                    + self.optional_covariance_observed_distance_modulus
                )
        else:
            variance_determinant = _conditional_variance_from_covariance(
                self._covariance_observation, parameter_values_dict["sigma_M"]
            )
            if self.optional_covariance_observed_distance_modulus is not None:
                variance_determinant += (
                    self.optional_covariance_observed_distance_modulus
                )

        if variance_determinant.ndim == 1:
            velocity_variance_determinant = (
                variance_determinant * distance_modulus_difference_to_velocity**2
            )
        else:
            velocity_variance_determinant = (
                distance_modulus_difference_to_velocity[:, None]
                * variance_determinant
                * distance_modulus_difference_to_velocity[None, :]
            )

        return velocities, velocity_variance, velocity_variance_determinant


class VelTrippRelationBrokenAlpha(VelTrippRelation):
    """Tripp relation with a broken stretch slope (Ginolin et al. 2025).

    The stretch term `alpha * x1` becomes `A(x1) * (x1 - x1_0)`, with
    `A = alpha_low` for `x1 < x1_0` and `alpha_high` otherwise. Both stretch
    modes share the same magnitude at the break (arXiv:2405.20965, Sect. 4.5);
    the constant `A * x1_0` is absorbed by `M_0`. The per-object slope also
    enters the variance.
    """

    _free_par = ["alpha_low", "alpha_high", "x1_0", "beta", "M_0", "sigma_M"]

    def stretch_slope(self, parameter_values_dict):
        """Per-object stretch slope.

        Args:
            parameter_values_dict (dict): Includes `alpha_low`, `alpha_high`, `x1_0`.

        Returns:
            ndarray: `alpha_low` where `x1 < x1_0`, `alpha_high` elsewhere.
        """
        return jnp.where(
            self._data["x1"] < parameter_values_dict["x1_0"],
            parameter_values_dict["alpha_low"],
            parameter_values_dict["alpha_high"],
        )

    def stretch_correction(self, parameter_values_dict):
        """Broken-line stretch term, continuous at `x1_0`.

        Args:
            parameter_values_dict (dict): Includes `alpha_low`, `alpha_high`, `x1_0`.

        Returns:
            ndarray: `A(x1) * (x1 - x1_0)` per object.
        """
        return self.stretch_slope(parameter_values_dict) * (
            self._data["x1"] - parameter_values_dict["x1_0"]
        )


class VelCandleStandardized(DataVector):
    _kind = "velocity"
    _needed_keys = ["zobs", "mb"]
    _free_par = ["M_0", "sigma_M"]
    _number_dimension_observation_covariance = 1
    _parameters_observation_covariance = ["mb"]

    @property
    def conditional_needed_keys(self):
        """Conditionally required SALT2 error and covariance fields.

        Returns:
            list[str]: Includes errors and covariances when covariance is absent.
        """
        cond_keys = []
        if self._covariance_observation is None:
            cond_keys += ["e_mb"]
        return cond_keys

    def __init__(
        self,
        data,
        h,
        covariance_observation=None,
        optional_covariance_observed_distance_modulus=None,
        velocity_estimator="full",
    ):
        """Initialize SN Ia velocity vector from SALT2 fits.

        Args:
            data (dict): Includes SALT2 parameters and cosmology fields.
            h (float): Little-h scaling for distances.
            covariance_observation (ndarray|None): Optional observation covariance.
            velocity_estimator (str): Estimator name.
            mass_step (float): Threshold for host mass step correction.

        Raises:
            ValueError: If covariance shape is not adapted
        """
        super().__init__(data, covariance_observation=covariance_observation)
        self.optional_covariance_observed_distance_modulus = (
            optional_covariance_observed_distance_modulus
        )
        if self.optional_covariance_observed_distance_modulus is not None:
            optional_covariance = jnp.array(
                optional_covariance_observed_distance_modulus
            )
            if optional_covariance.shape != (
                self._number_datapoints,
                self._number_datapoints,
            ):
                raise ValueError(
                    f"Optional covariance must be of shape {(self._number_datapoints, self._number_datapoints)}, "
                    f"but got {optional_covariance.shape}."
                )
        self.velocity_estimator = velocity_estimator
        self.h = h
        self._host_matrix = None

    def compute_observed_distance_modulus(self, parameter_values_dict):
        """Compute observed distance modulus from SALT2 fit parameters.

        Args:
            parameter_values_dict (dict): Includes `alpha`, `beta`, `M_0`, optionally `gamma`.

        Returns:
            ndarray: Distance modulus per object.
        """

        observed_distance_modulus = self._data["mb"] - parameter_values_dict["M_0"]
        return observed_distance_modulus

    def compute_distance_modulus_difference(self, parameter_values_dict):
        """Compute residual distance modulus relative to cosmological expectation.

        Args:
            parameter_values_dict (dict): SALT2 relation parameters.

        Returns:
            ndarray: Residual distance modulus.
        """
        distance_modulus_difference = self.compute_observed_distance_modulus(
            parameter_values_dict
        )
        zobs = self.data["zobs"]
        rcom_zobs = self.data["rcom_zobs"]

        distance_modulus_difference -= (
            5 * jnp.log10((1 + zobs) * rcom_zobs / self.h) + 25
        )
        return distance_modulus_difference

    def compute_observed_distance_modulus_variance(self, parameter_values_dict):
        """Compute variance/covariance of observed SALT2 distance modulus.

        Args:
            parameter_values_dict (dict): Includes `alpha`, `beta`, and `sigma_M`.

        Returns:
            float|ndarray: Variance or covariance depending on inputs.
        """
        if self._covariance_observation is None:

            variance_distance_modulus = (
                self._data["e_mb"] ** 2 + parameter_values_dict["sigma_M"] ** 2
            )
            if self.optional_covariance_observed_distance_modulus is not None:
                variance_distance_modulus = (
                    jnp.diag(variance_distance_modulus)
                    + self.optional_covariance_observed_distance_modulus
                )
        else:
            variance_distance_modulus = (
                self._covariance_observation
                + jnp.eye(self._number_datapoints)
                * parameter_values_dict["sigma_M"] ** 2
            )
            if self.optional_covariance_observed_distance_modulus is not None:
                variance_distance_modulus += (
                    self.optional_covariance_observed_distance_modulus
                )

        return variance_distance_modulus

    def give_data_and_variance(self, parameter_values_dict):
        """Compute velocities and their variance from SALT2 relation.

        Args:
            parameter_values_dict (dict): Relation parameters and `sigma_M`.

        Returns:
            tuple: `(velocities, velocity_variance_or_cov)`.
        """
        observed_distance_modulus_variance = (
            self.compute_observed_distance_modulus_variance(parameter_values_dict)
        )
        distance_modulus_difference_to_velocity = (
            vector_utils.redshift_dependence_velocity(
                self._data, self.velocity_estimator, **parameter_values_dict
            )
        )
        if self._covariance_observation is None:
            if self.optional_covariance_observed_distance_modulus is not None:
                velocity_variance = (
                    distance_modulus_difference_to_velocity[:, None]
                    * observed_distance_modulus_variance
                    * distance_modulus_difference_to_velocity[None, :]
                )
            else:
                velocity_variance = (
                    observed_distance_modulus_variance
                    * distance_modulus_difference_to_velocity**2
                )

        else:
            velocity_variance = (
                distance_modulus_difference_to_velocity[:, None]
                * observed_distance_modulus_variance
                * distance_modulus_difference_to_velocity[None, :]
            )

        velocities = (
            distance_modulus_difference_to_velocity
            * self.compute_distance_modulus_difference(parameter_values_dict)
        )

        if self._host_matrix is not None:
            velocities, velocity_variance = vector_utils.get_grouped_data_variance(
                self._host_matrix, velocities, velocity_variance
            )

        velocities = vector_utils.subtract_zero_point_velocity(
            velocities, parameter_values_dict
        )

        return velocities, velocity_variance


# Placeholder for backward compatibility, to be removed in future versions
VelFromSALTfit = VelTrippRelation
