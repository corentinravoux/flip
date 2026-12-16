import abc
import copy
import importlib

import numpy as np

try:
    from flip.covariance import CovMatrix
except ImportError:
    CovMatrix = None
    pass


from flip._config import __use_jax__
from flip.data_vector import mesh, mesh_utils
from flip import utils
from flip.utils import check_coordinates_units, create_log

from . import vector_utils

if __use_jax__:
    try:
        import jax.numpy as jnp
        from jax import jit, random
        from jax.experimental.sparse import BCOO
        from jax.scipy.interpolate import RegularGridInterpolator

        jax_installed = True

    except ImportError:
        import numpy as jnp
        from numpy import random
        from scipy.interpolate import RegularGridInterpolator

        jax_installed = False
else:

    import numpy as jnp
    from numpy import random

    jax_installed = False

log = create_log()


class DataVector(abc.ABC):
    """Abstract base for data vectors used in fits.

    Provides common storage, key validation, optional JAX acceleration,
    covariance-aware masking, and covariance construction helpers.

    Attributes:
        _free_par (list[str]): Model parameters this vector depends on.
        _kind (str): One of "velocity", "density" or "cross".
    """

    _kind = ""  # 'velocity', 'density' or 'cross'
    _needed_keys = []
    _free_par = []
    _number_dimension_observation_covariance = 0
    _parameters_observation_covariance = []

    @property
    def conditional_free_par(self):
        """Conditional extra parameters required by this vector.

        Returns:
            list[str]: Parameter names required depending on data content.
        """
        return []

    @property
    def free_par(self):
        """All free parameters for this vector.

        Returns:
            list[str]: Base plus conditional parameters.
        """
        return self._free_par + self.conditional_free_par

    @property
    def kind(self):
        """Return the data vector type.

        Returns:
            str: "velocity", "density" or "cross".
        """
        return self._kind

    @property
    def conditional_needed_keys(self):
        """Keys conditionally required in input `data`.

        Returns:
            list[str]: Extra keys required depending on configuration.
        """
        return []

    @property
    def needed_keys(self):
        """All required keys for this data vector.

        Returns:
            list[str]: Static plus conditional keys.
        """
        return self._needed_keys + self.conditional_needed_keys

    @property
    def data(self):
        """Access the underlying data dictionary.

        Returns:
            dict: Data fields as arrays.
        """
        return self._data

    @abc.abstractmethod
    def give_data_and_variance(self, **kwargs):
        """Return data vector and its variance/covariance.

        Returns:
            tuple: (data_array, variance_or_cov).
        """
        pass

    def __init__(self, data, covariance_observation=None, **kwargs):
        """Initialize data vector with data and optional observation covariance.

        Args:
            data (dict): Mapping of required fields to arrays.
            covariance_observation (ndarray|None): Observation covariance matrix or None.
            **kwargs: Extra configuration for subclasses.
        """
        self._covariance_observation = covariance_observation
        self._check_keys(data)
        self._number_datapoints = len(data[self.needed_keys[0]])
        self.check_covariance_observation()
        self._data = copy.copy(data)
        self._kwargs = kwargs

        check_coordinates_units(
            **{
                name: data[key] if key in data else None
                for name, key in [
                    ("ra", "ra"),
                    ("dec", "dec"),
                    ("rcom", "rcom_zobs"),
                    ("zobs", "zobs"),
                ]
            },
            name=f"{type(self).__name__} data",
        )

        for k in self._data:
            self._data[k] = jnp.array(self._data[k])

        if jax_installed:
            self.give_data_and_variance_jit = jit(self.give_data_and_variance)

    def check_covariance_observation(self):
        if self._covariance_observation is not None:
            if self._covariance_observation.shape != (
                self._number_dimension_observation_covariance * self._number_datapoints,
                self._number_dimension_observation_covariance * self._number_datapoints,
            ):
                raise ValueError(
                    f"Observation covariance matrix should be {self._number_dimension_observation_covariance}N "
                    f"x {self._number_dimension_observation_covariance}N"
                )
            log.add(
                f"Loading observation covariance matrix, "
                f"expecting {self._parameters_observation_covariance} parameters."
            )

    def _check_keys(self, data):
        """Validate that `data` contains all required keys.

        Raises:
            ValueError: When a required key is missing.
        """
        for k in self.needed_keys:
            if k not in data:
                raise ValueError(f"{k} field is needed in data")

    def get_masked_data_and_cov(self, bool_mask):
        """Return masked data and corresponding masked observation covariance.

        Args:
            bool_mask (array-like): Boolean mask aligned with first data key length.

        Returns:
            tuple: (new_data_dict, new_cov) with covariance masked or None.

        Raises:
            ValueError: If mask length mismatches data length.
        """
        if len(bool_mask) != len(self.data[self.needed_keys[0]]):
            raise ValueError("Boolean mask does not align with data")
        new_data = {k: v[bool_mask] for k, v in self._data.items()}

        new_cov = None
        if self._covariance_observation is not None:
            new_cov = self._covariance_observation[np.ix_(bool_mask, bool_mask)]
        return new_data, new_cov

    def compute_covariance(self, model, power_spectrum_dict, **kwargs):
        """Build a `CovMatrix` for this vector and model.

        Args:
            model (str): Covariance model module under `flip.covariance`.
            power_spectrum_dict (dict): Power spectra inputs for model.
            **kwargs: Model-specific options.

        Returns:
            CovMatrix: Initialized covariance matrix object.
        """

        if CovMatrix is None:
            raise ImportError(
                "flip.covariance module is not loaded."
                " Cannot compute covariance without it."
                " Try 'import flip' to see the module needed for covariance."
            )
        coordinate_keys = importlib.import_module(
            f"flip.covariance.analytical.{model}"
        )._coordinate_keys

        coords = np.vstack([self.data[k] for k in coordinate_keys])

        return CovMatrix.init_from_flip(
            model,
            self._kind,
            power_spectrum_dict,
            **{f"coordinates_{self._kind}": coords},
            **kwargs,
        )

    def compute_effective_redshift(self,method, z_key="zobs",parameter_values_dict=None,):
        if z_key not in self.data:
            raise ValueError(f"{z_key} not found in data")

        if method == "mean":
            return np.mean(self.data[z_key])
        elif method == "median":
            return np.median(self.data[z_key])
        elif method == "weighted_mean":
            if parameter_values_dict is None:
                out = self.give_data_and_variance()
            else:
                out = self.give_data_and_variance(parameter_values_dict)
            if out is None:
                raise ValueError("give_data_and_variance returned None")
            else:
                _, variance = out
                if variance.ndim == 1:
                    weights = 1 / variance
                else:
                    weights = 1 / np.diag(variance)
                return np.average(self.data[z_key], weights=weights)


class Dens(DataVector):
    _kind = "density"
    _needed_keys = ["density", "density_error"]
    _free_par = []
    _number_dimension_observation_covariance = 1
    _parameters_observation_covariance = ["density"]

    def give_data_and_variance(self, *args):
        """Return density data and diagonal variance from `density_error`.

        Returns:
            tuple: (density, density_error^2).
        """

        if self._covariance_observation is not None:
            return self._data["density"], self._covariance_observation
        return self._data["density"], self._data["density_error"] ** 2

    def __init__(self, data, covariance_observation=None):
        super().__init__(data, covariance_observation=covariance_observation)


class DirectVel(DataVector):
    _kind = "velocity"
    _needed_keys = ["velocity"]
    _free_par = []
    _number_dimension_observation_covariance = 1
    _parameters_observation_covariance = ["velocity"]

    @property
    def conditional_needed_keys(self):
        cond_keys = []
        if self._covariance_observation is None:
            cond_keys += ["velocity_error"]
        return cond_keys

    def give_data_and_variance(self, *args):
        velocity = vector_utils.subtract_zero_point_velocity(
            self._data["velocity"], *args[:1]
        )
        if self._covariance_observation is not None:
            return velocity, self._covariance_observation
        return velocity, self._data["velocity_error"] ** 2

    def __init__(self, data, covariance_observation=None):
        super().__init__(data, covariance_observation=covariance_observation)

        if "host_group_id" in self._data:
            # Copy full length velocities and velocity errors
            self._data["velocity_full"] = copy.copy(self._data["velocity"])

            # Init host matrix
            self._host_matrix, self._data_to_group_mapping = (
                vector_utils.compute_host_matrix(self._data["host_group_id"])
            )
            self._data = vector_utils.format_data_multiple_host(
                self._data, self._host_matrix
            )

            if jax_installed:
                self._host_matrix = BCOO.from_scipy_sparse(self._host_matrix)

            if self._covariance_observation is None:
                self._data["velocity_error_full"] = copy.copy(
                    self._data["velocity_error"]
                )
                velocity_variance = self._data["velocity_error"] ** 2
            else:
                velocity_variance = self._covariance_observation

            self._data["velocity"], velocity_variance = (
                vector_utils.get_grouped_data_variance(
                    self._host_matrix, self._data["velocity"], velocity_variance
                )
            )

            if self._covariance_observation is None:
                self._data["velocity_error"] = jnp.sqrt(velocity_variance)
            else:
                self._covariance_observation = velocity_variance


class DensMesh(Dens):
    _kind = "density"
    _needed_keys = ["density", "density_error"]
    _free_par = []
    _number_dimension_observation_covariance = 1
    _parameters_observation_covariance = ["density"]

    def give_data_and_variance(self, *args):
        """Return density data and diagonal variance from `density_error`.

        Returns:
            tuple: (density, density_error^2).
        """

        if self._covariance_observation is not None:
            return self._data["density"], self._covariance_observation
        return self._data["density"], self._data["density_error"] ** 2

    def __init__(self, data, covariance_observation=None):
        self.grid3d = False
        self.interpolator = None
        self.full_cube = False
        self.cube_axis = None
        super().__init__(data, covariance_observation=covariance_observation)

    @classmethod
    def init_from_catalog(
        cls,
        data_position_sky,
        rcom_max,
        grid_size,
        grid_type,
        kind,
        **kwargs,
    ):
        grid = mesh.grid_data_density(
            data_position_sky,
            rcom_max,
            grid_size,
            grid_type,
            kind,
            **kwargs,
        )

        return cls(grid)

    def regrid_in_3d(self):
        first_key = next(iter(self.data.keys()))
        n = round(self.data[first_key].size ** (1 / 3))
        try:
            for key in self.data:
                self._data[key] = self.data[key].reshape(n, n, n)
            self.grid3d = True
            self.full_cube, self.cube_axis = False, None  # coordinates reshaped
        except ValueError:
            print(
                "Cannot reshape data into a 3D grid."
                "Ensure the number of data points is a perfect cube."
                "Not reshaping data."
            )

    def return_interpolator(self, method="linear", bounds_error=False, fill_value=None):
        if not self.grid3d:
            raise ValueError(
                "Data is not in 3D grid format. Call regrid_in_3d() first."
            )

        axes = (
            self.data["x"][:, 0, 0],
            self.data["y"][0, :, 0],
            self.data["z"][0, 0, :],
        )  # physical node positions

        self.interpolator = RegularGridInterpolator(
            axes,
            self.data["density"],
            method=method,
            bounds_error=bounds_error,
            fill_value=fill_value,
        )
        if jax_installed:
            self.interpolator = jit(self.interpolator)

    def interpolate_density(self, grid):
        if self.interpolator is None:
            raise ValueError(
                "Interpolator not initialized. Call return_interpolator() first."
            )
        points = jnp.stack(
            [
                grid.data["x"],
                grid.data["y"],
                grid.data["z"],
            ],
            axis=-1,
        )
        return self.interpolator(points)

    def check_full_cube(self):
        """Check once whether this grid is a full cube in tensor order.

        Sets ``full_cube`` and ``cube_axis``, used by :meth:`coarse_grain_density`
        to take the fast separable path. Run it again if the coordinates change.
        """
        self.cube_axis = mesh_utils.full_cube_axis(
            self.data["x"], self.data["y"], self.data["z"]
        )
        self.full_cube = self.cube_axis is not None

    def coarse_grain_density(self, grid, resampler="ngp", counts=False):
        """Average every field of this mesh over the cells of a coarser ``grid``.

        Use it to go from a fine to a coarser grid (``interpolate_density`` goes
        the other way). Both grids in 1D layout. This grid can be anything; the
        fast separable path is used if :meth:`check_full_cube` was run and found
        a full cube. ``grid`` can be cut or reordered but its nodes must lie on
        one regular lattice.

        Every key of ``self.data`` is averaged with the same window, except the
        node coordinates: ``x``, ``y``, ``z`` are taken from ``grid`` so that the
        result lies on its lattice, and ``ra``, ``dec``, ``rcom_zobs`` (if
        present) are recomputed from them, since averaging angles is wrong
        (``ra`` wraps at 2π). Fine NaN values are ignored per key.
        The observation covariance is not carried over.

        With ``counts=True`` (number-count meshes with ``value_data`` D and
        ``count_random_scaled`` lambda), counts are summed with the window
        instead: D, lambda and ``count_random`` become window sums,
        ``density = sum w D / sum w lambda - 1`` and ``density_error =
        sqrt(sum w^2 lambda) / sum w lambda`` (``1/sqrt(sum lambda)`` for ``ngp``).

        Args:
            grid (DensMesh): Target grid, with cells larger than this one.
            resampler (str): ``ngp`` (mean over each cell), ``cic``, ``tsc`` or ``pcs``.
            counts (bool): Sum counts instead of averaging density.

        Returns:
            DensMesh: New mesh of the same class on the nodes of ``grid``, each
            field NaN where no fine node contributes.
        """
        x0, h, n, index = mesh_utils.lattice_index(
            grid.data["x"], grid.data["y"], grid.data["z"]
        )
        x, y, z = (self.data[key] for key in ("x", "y", "z"))
        coordinates = ("x", "y", "z", "ra", "dec", "rcom_zobs")
        coarse = {key: grid.data[key] for key in ("x", "y", "z")}
        ra, dec, rcom = utils.cartesian_to_spherical(
            coarse["x"], coarse["y"], coarse["z"]
        )
        for key, value in zip(coordinates[3:], (ra, dec, rcom)):
            if key in self.data:
                coarse[key] = value
        summed = ()
        if counts:
            summed = ("density", "density_error", "value_data", "count_random")
            summed += ("count_random_scaled",)
            lam = self.data["count_random_scaled"]
            sums = mesh_utils.coarse_grain_counts(
                self.data["value_data"], lam, x, y, z, x0, h, n,
                resampler, self.cube_axis,
            )
            sum_d, sum_lam, sum_w2_lam = (s[index] for s in sums)
            filled = sum_lam > 0
            safe = jnp.where(filled, sum_lam, 1.0)
            coarse["density"] = jnp.where(filled, sum_d / safe - 1, jnp.nan)
            error = jnp.sqrt(sum_w2_lam) / safe
            coarse["density_error"] = jnp.where(filled, error, jnp.nan)
            coarse["value_data"], coarse["count_random_scaled"] = sum_d, sum_lam
            if "count_random" in self.data:  # proportional to count_random_scaled
                ratio = jnp.nansum(self.data["count_random"]) / jnp.nansum(lam)
                coarse["count_random"] = sum_lam * ratio
        for key, value in self.data.items():
            if key in coordinates or key in summed:
                continue
            if not self.full_cube:
                cube = mesh_utils.coarse_grain_points(
                    x, y, z, value, x0, h, n, resampler
                )
            else:
                cube = mesh_utils.coarse_grain(
                    value, self.cube_axis, x0, h, n, resampler
                )
            coarse[key] = cube[index]
        return type(self)(coarse)


class DirectVelMesh(DirectVel, DensMesh):
    _kind = "velocity"
    _needed_keys = ["velocity", "velocity_error"]
    _free_par = []
    _number_dimension_observation_covariance = 1
    _parameters_observation_covariance = ["velocity"]

    def give_data_and_variance(self, *args):
        """Return velocity data and diagonal variance from `velocity_error`.

        Returns:
            tuple: (velocity, velocity_error^2).
        """

        velocity = vector_utils.subtract_zero_point_velocity(
            self._data["velocity"], *args[:1]
        )
        if self._covariance_observation is not None:
            return velocity, self._covariance_observation
        return velocity, self._data["velocity_error"] ** 2

    def __init__(self, data, covariance_observation=None):
        super().__init__(data, covariance_observation=covariance_observation)

    @classmethod
    def init_from_catalog(
        cls,
        data_position_sky,
        data,
        rcom_max,
        grid_size,
        grid_type,
        kind,
        **kwargs,
    ):
        grid_velocity = mesh.grid_data_velocity(
            data_position_sky,
            rcom_max,
            grid_size,
            grid_type,
            kind,
            data["velocity_error"] ** 2,
            velocity=data["velocity"],
            **kwargs,
        )

        return cls(grid_velocity)


class VelFromHDres(DataVector):
    _kind = "velocity"
    _needed_keys = ["dmu", "zobs"]
    _free_par = ["M_0"]
    _number_dimension_observation_covariance = 1
    _parameters_observation_covariance = ["dmu"]

    @property
    def conditional_needed_keys(self):
        cond_keys = []
        if self._covariance_observation is None:
            cond_keys += ["dmu_error"]
        return self._needed_keys + cond_keys

    def give_data_and_variance(self, parameter_values_dict):
        distance_modulus_difference_to_velocity = (
            vector_utils.redshift_dependence_velocity(
                self._data, self.velocity_estimator, **parameter_values_dict
            )
        )
        velocity = (
            distance_modulus_difference_to_velocity * self._data["dmu"]
            - distance_modulus_difference_to_velocity * parameter_values_dict["M_0"]
        )
        velocity = vector_utils.subtract_zero_point_velocity(
            velocity, parameter_values_dict
        )

        if self._covariance_observation is None:
            velocity_variance = (
                distance_modulus_difference_to_velocity * self._data["dmu_error"]
            ) ** 2
        else:
            velocity_variance = (
                distance_modulus_difference_to_velocity[:, None]
                * self._covariance_observation
                * distance_modulus_difference_to_velocity[None, :]
            )

        return velocity, velocity_variance

    def __init__(
        self, data, covariance_observation=None, velocity_estimator="full", **kwargs
    ):

        self.velocity_estimator = velocity_estimator

        super().__init__(data, covariance_observation=covariance_observation)


class VelFromIntrinsicScatter(DataVector):
    _kind = "velocity"
    _needed_keys = ["zobs"]
    _free_par = ["sigma_M"]
    _number_dimension_observation_covariance = 0
    _parameters_observation_covariance = []

    def give_data_and_variance(self, parameter_values_dict):
        distance_modulus_difference_to_velocity = (
            vector_utils.redshift_dependence_velocity(
                self._data, self.velocity_estimator, **parameter_values_dict
            )
        )
        if jax_installed:
            key = random.PRNGKey(0)
            distance_modulus = parameter_values_dict["sigma_M"] * random.normal(
                key, (len(self._data["zobs"]),)
            )
        else:
            distance_modulus = random.normal(
                loc=0.0,
                scale=parameter_values_dict["sigma_M"],
                size=len(self._data["zobs"]),
            )

        variance = parameter_values_dict["sigma_M"] ** 2

        return (
            distance_modulus_difference_to_velocity * distance_modulus,
            distance_modulus_difference_to_velocity**2 * variance,
        )

    def __init__(self, data, velocity_estimator="full"):
        super().__init__(data)
        self.velocity_estimator = velocity_estimator


class DensVel(DataVector):
    _kind = "cross"

    @property
    def needed_keys(self):
        return self.densities.needed_keys + self.velocities.needed_keys

    @property
    def free_par(self):
        return self.densities.free_par + self.velocities.free_par

    def give_data_and_variance(self, *args):
        data_density, density_variance = self.densities.give_data_and_variance(*args)
        data_velocity, velocity_variance = self.velocities.give_data_and_variance(*args)
        data = jnp.hstack((data_density, data_velocity))
        variance = jnp.hstack((density_variance, velocity_variance))
        return data, variance

    def __init__(self, density_vector, velocity_vector):
        self.densities = density_vector
        self.velocities = velocity_vector

        if self.velocities._covariance_observation is not None:
            raise NotImplementedError(
                "Velocity with observed covariance + density not implemented yet"
            )

        if jax_installed:
            self.give_data_and_variance_jit = jit(self.give_data_and_variance)

    def compute_covariance(self, model, power_spectrum_dict, **kwargs):

        if CovMatrix is None:
            raise ImportError(
                "flip.covariance module is not loaded."
                " Cannot compute covariance without it."
                " Try 'import flip' to see the module needed for covariance."
            )

        coords_dens = np.vstack(
            (
                self.densities.data["ra"],
                self.densities.data["dec"],
                self.densities.data["rcom_zobs"],
            )
        )

        coords_vel = np.vstack(
            (
                self.velocities.data["ra"],
                self.velocities.data["dec"],
                self.velocities.data["rcom_zobs"],
            )
        )
        return CovMatrix.init_from_flip(
            model,
            "full",
            power_spectrum_dict,
            coordinates_density=coords_dens,
            coordinates_velocity=coords_vel,
            **kwargs,
        )
