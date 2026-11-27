"""Training data of the covariance emulators.

Each emulator type learns a different target:

- ``matrix``: the flat covariance blocks of a list of precomputed covariances,
  as functions of the parameters.
- ``scalar``: single covariance elements, as functions of the parameters and of
  the pair geometry ``(r, theta, phi)``. The elements are computed here with the
  flip model.
- ``power_spectrum``: the coefficients of the input power spectra on a reduced
  basis, as functions of the parameters. The flip covariance of each basis
  spectrum is computed here, once.

The backends (``gpmatrix``, ``skgpscalar``, ...) only see arrays: everything
that needs a covariance object, the flip model or the catalogue is done here.
"""

import importlib

import numpy as np
from scipy.stats import qmc

from flip.covariance import cov_utils
from flip.covariance import generator as flip_generator


def is_square_covariance(covariance_type):
    """Return True for the auto-covariance blocks ``gg`` and ``vv``."""
    return covariance_type[0] == covariance_type[1]


# Parameters


def as_parameter_array(parameter_values):
    """Return the parameter values as an array ``(n_samples, n_params)``.

    A 1D input is read as ``n_samples`` values of a single parameter.
    """
    parameter_values = np.asarray(parameter_values, dtype=float)
    return parameter_values.reshape(len(parameter_values), -1)


def compute_parameter_bounds(parameter_values):
    """Training bounds of each parameter, array ``(n_params, 2)``."""
    parameter_bounds = np.column_stack(
        [parameter_values.min(axis=0), parameter_values.max(axis=0)]
    )
    if np.any(parameter_bounds[:, 0] == parameter_bounds[:, 1]):
        raise ValueError("Each emulated parameter must take at least two values.")
    return parameter_bounds


def scale_parameters(parameter_values, parameter_bounds):
    """Map parameters from their training bounds to ``[-1, 1]``.

    Args:
        parameter_values: Array ``(n_params,)`` or ``(n, n_params)``.
        parameter_bounds: Array ``(n_params, 2)`` of lower and upper bounds.

    Returns:
        Scaled array ``(n, n_params)``.
    """
    low, high = parameter_bounds[:, 0], parameter_bounds[:, 1]
    return 2 * (np.atleast_2d(parameter_values) - low) / (high - low) - 1


# Matrix emulators


def flat_covariance_terms(covariance, covariance_type):
    """Return the flat terms of one covariance block, without modifying it.

    Args:
        covariance: Covariance object.
        covariance_type: Block type ``("gg"|"vv"|"gv")``.

    Returns:
        List of flat arrays, one per covariance term. For ``gg`` and ``vv``,
        the first element is the variance.
    """
    terms = [np.asarray(term) for term in covariance.covariance_dict[covariance_type]]
    if not covariance.matrix_form:
        return terms
    if is_square_covariance(covariance_type):
        return [cov_utils.return_flat_covariance(term) for term in terms]
    return [cov_utils.return_flat_cross_cov(term) for term in terms]


def matrix_covariance_terms(covariance, covariance_type):
    """Return the matrix terms of one covariance block, without modifying it.

    Args:
        covariance: Covariance object.
        covariance_type: Block type ``("gg"|"vv"|"gv")``.

    Returns:
        List of 2D arrays, one per covariance term.
    """
    terms = [np.asarray(term) for term in covariance.covariance_dict[covariance_type]]
    if covariance.matrix_form:
        return terms
    if is_square_covariance(covariance_type):
        return [cov_utils.return_matrix_covariance(term) for term in terms]
    return [
        cov_utils.return_matrix_covariance_cross(
            term, covariance.number_densities, covariance.number_velocities
        )
        for term in terms
    ]


def prepare_matrix(covariance_list, covariance_type):
    """Training targets of the matrix emulators.

    The covariances of ``covariance_list`` are not modified.

    Args:
        covariance_list: List of covariance objects, one per parameter sample.
        covariance_type: Block type ``("gg"|"vv"|"gv")``.

    Returns:
        Tuple ``(output_variance, output_non_diagonal)``. ``output_variance``
        has shape ``(n_terms, n_samples)`` and is None for ``gv``.
        ``output_non_diagonal`` has shape ``(n_terms, n_samples, n_flat)``.
    """
    # Shape (n_samples, n_terms, n_flat), then terms first.
    flat_terms = np.array(
        [
            flat_covariance_terms(covariance, covariance_type)
            for covariance in covariance_list
        ]
    ).swapaxes(0, 1)

    if is_square_covariance(covariance_type):
        return flat_terms[:, :, 0], flat_terms[:, :, 1:]
    return None, flat_terms


# Scalar emulators


def compute_pair_geometry(
    covariance_type,
    coordinates_density=None,
    coordinates_velocity=None,
    los_definition="bisector",
    size_batch=10_000,
):
    """Separation and angles of every pair of the catalogue.

    The pairs are in the order of flip's flat covariances.

    Args:
        covariance_type: Block type ``("gg"|"vv"|"gv")``.
        coordinates_density: Density coordinates ``(ra, dec, r_comoving)``.
        coordinates_velocity: Velocity coordinates ``(ra, dec, r_comoving)``.
        los_definition: Line-of-sight convention.
        size_batch: Batch size of the pair computation.

    Returns:
        Array ``(3, n_pairs)`` with ``r, theta, phi``.
    """
    return np.concatenate(
        flip_generator.compute_coordinates(
            covariance_type,
            coordinates_density=coordinates_density,
            coordinates_velocity=coordinates_velocity,
            size_batch=size_batch,
            los_definition=los_definition,
        ),
        axis=1,
    )


def scalar_features(parameter_values, r, theta, phi, parameter_bounds, r_max):
    """Inputs of the scalar emulators for a set of pairs.

    The features are the scaled parameters, ``r / r_max``, and the cosine and
    sine of ``theta``, ``phi`` and ``2 phi``. The angular functions make the
    inputs periodic in the angles, as the covariance is.

    Args:
        parameter_values: Array ``(n_params,)`` shared by all pairs, or
            ``(n_pairs, n_params)``.
        r: Pair separations ``(n_pairs,)``.
        theta: Angles between the two lines of sight ``(n_pairs,)``.
        phi: Angles between the separation and the line of sight ``(n_pairs,)``.
        parameter_bounds: Array ``(n_params, 2)`` of training bounds.
        r_max: Largest separation of the training set.

    Returns:
        Array ``(n_pairs, n_params + 7)``.
    """
    scaled_parameters = np.broadcast_to(
        scale_parameters(parameter_values, parameter_bounds),
        (len(r), parameter_bounds.shape[0]),
    )
    return np.column_stack(
        [
            scaled_parameters,
            r / r_max,
            np.cos(theta),
            np.sin(theta),
            np.cos(phi),
            np.sin(phi),
            np.cos(2 * phi),
            np.sin(2 * phi),
        ]
    )


def prepare_scalar(
    power_spectrum_list,
    parameter_values,
    parameter_bounds,
    model_name,
    covariance_type,
    r_max,
    additional_parameters_values=None,
    number_training_points=1500,
    geometry_seed=0,
    hankel=True,
    kmin=None,
    **kwargs,
):
    """Training data of the scalar emulators, computed with the flip model.

    Each parameter sample gets its own pair geometries, drawn from a Latin
    hypercube over ``r in [0, r_max]``, ``theta in [0, pi]``, ``phi in [0, pi]``.
    The geometries do not repeat from one sample to the next, so the training
    points fill the whole ``(parameters, geometry)`` space.

    Args:
        power_spectrum_list: List of flip power spectrum dictionaries, one per
            parameter sample.
        parameter_values: Array ``(n_samples, n_params)``.
        parameter_bounds: Array ``(n_params, 2)`` of training bounds.
        model_name: flip analytical model name.
        covariance_type: Block type ``("gg"|"vv"|"gv")``.
        r_max: Largest separation of the training geometries.
        additional_parameters_values: Fixed extra parameters of the model kernels.
        number_training_points: Total number of training points per term
            (rounded up to a multiple of ``n_samples``).
        geometry_seed: Seed of the Latin hypercube.
        hankel: Use the Hankel transform (flip default).
        kmin: Low-k regularisation of flip.
        **kwargs: Unused.

    Returns:
        Tuple ``(input_variance, output_variance, input_non_diagonal,
        output_non_diagonal)``:

        - ``input_variance``: scaled parameters ``(n_samples, n_params)``;
        - ``output_variance``: variances ``(n_terms, n_samples)``;
        - ``input_non_diagonal``: features ``(n_points, n_params + 7)``;
        - ``output_non_diagonal``: covariance elements ``(n_terms, n_points)``.

        The variance arrays are None for ``gv``.
    """
    number_samples = len(parameter_values)
    number_geometries = int(np.ceil(number_training_points / number_samples))
    square_covariance = is_square_covariance(covariance_type)

    unit_sample = qmc.LatinHypercube(d=3, rng=geometry_seed).random(
        number_samples * number_geometries
    )
    geometry = (unit_sample * [r_max, np.pi, np.pi]).T

    output_variance, output_non_diagonal = [], []
    for i in range(number_samples):
        geometry_i = geometry[:, i * number_geometries : (i + 1) * number_geometries]
        # Shape (n_terms, 1 + n_geometries) for gg/vv: the variance comes first.
        elements = flip_generator.compute_coeficient(
            [geometry_i],
            model_name,
            covariance_type,
            power_spectrum_list[i][covariance_type],
            additional_parameters_values=additional_parameters_values,
            number_worker=1,
            hankel=hankel,
            kmin=kmin,
        )
        if square_covariance:
            output_variance.append(elements[:, 0])
            elements = elements[:, 1:]
        output_non_diagonal.append(elements)

    input_non_diagonal = scalar_features(
        np.repeat(parameter_values, number_geometries, axis=0),
        geometry[0],
        geometry[1],
        geometry[2],
        parameter_bounds,
        r_max,
    )
    output_non_diagonal = np.concatenate(output_non_diagonal, axis=1)

    if not square_covariance:
        return None, None, input_non_diagonal, output_non_diagonal
    return (
        scale_parameters(parameter_values, parameter_bounds),
        np.array(output_variance).T,
        input_non_diagonal,
        output_non_diagonal,
    )


# Power spectrum emulators


def term_spectrum_indices(model_name, covariance_type):
    """Index of the input power spectrum used by each covariance term.

    Same convention as :func:`flip.covariance.generator.compute_coeficient`.

    Args:
        model_name: flip analytical model name.
        covariance_type: Block type ``("gg"|"vv"|"gv")``.

    Returns:
        List of integers, one per covariance term.
    """
    flip_terms = importlib.import_module(
        f"flip.covariance.analytical.{model_name}.flip_terms"
    )
    term_index_list = flip_terms.dictionary_terms[covariance_type]
    if flip_terms.multi_index_model:
        return [int(index[0]) for index in term_index_list]
    return list(range(len(term_index_list)))


def prepare_power_spectrum(
    power_spectrum_list,
    model_name,
    covariance_type,
    coordinates_density=None,
    coordinates_velocity=None,
    additional_parameters_values=None,
    basis_tolerance=1e-6,
    number_basis=None,
    los_definition="bisector",
    size_batch=10_000,
    number_worker=8,
    hankel=True,
    kmin=None,
    **kwargs,
):
    """Reduced power spectrum basis, its flip covariances and the coefficients.

    flip covariances are linear in the input power spectra. Each input
    spectrum ``s`` of the training samples is decomposed on a reduced basis
    by a singular value decomposition:
    ``P_s(k; theta) = sum_n a_sn(theta) b_sn(k)``. The covariance of a term
    ``t`` using the spectrum ``s`` is then
    ``C_t(theta) = sum_n a_sn(theta) C_t[b_sn]``.

    The ``C_t[b_sn]`` are computed here with flip, once. The emulator only
    learns the coefficients ``a_sn(theta)``. The exactness of the
    decomposition is set by ``basis_tolerance``; the accuracy of the emulator
    is then set by the interpolation of the coefficients.

    The basis covariances take ``n_basis`` times the memory of one covariance.

    Args:
        power_spectrum_list: List of flip power spectrum dictionaries, one per
            parameter sample.
        model_name: flip analytical model name.
        covariance_type: Block type ``("gg"|"vv"|"gv")``.
        coordinates_density: Density coordinates.
        coordinates_velocity: Velocity coordinates.
        additional_parameters_values: Fixed extra parameters of the model kernels.
        basis_tolerance: Keep the basis components with a singular value above
            ``basis_tolerance`` times the largest one.
        number_basis: Number of basis components; overrides ``basis_tolerance``.
        los_definition: Line-of-sight convention.
        size_batch: Batch size of the flip covariance computation.
        number_worker: Number of workers of the flip covariance computation.
        hankel: Use the Hankel transform (flip default).
        kmin: Low-k regularisation of flip.
        **kwargs: Unused.

    Returns:
        Tuple ``(coefficients, basis_covariances, spectrum_indices)``:

        - ``coefficients``: array ``(n_spectra, n_samples, n_basis)``;
        - ``basis_covariances``: array ``(n_terms, n_basis, n_flat)`` of flat
          covariances ``C_t[b_sn]``;
        - ``spectrum_indices``: index of the spectrum used by each term.
    """
    # spectra[i][s] = [k, P] of the spectrum s of the sample i.
    spectra = [
        power_spectrum_dict[covariance_type]
        for power_spectrum_dict in power_spectrum_list
    ]
    wavenumber = np.asarray(spectra[0][0][0])
    number_spectra = len(spectra[0])
    for spectra_sample in spectra:
        for k, _ in spectra_sample:
            if not np.allclose(k, wavenumber):
                raise ValueError(
                    "All the power spectra of a block must share the same k grid."
                )

    # One SVD per spectrum: spectra of very different amplitudes keep their
    # own relative accuracy. The rows of basis_s are the basis functions.
    bases, singular_values = [], []
    for s in range(number_spectra):
        stacked = np.array(
            [np.asarray(spectra_sample[s][1]) for spectra_sample in spectra]
        )
        _, singular_values_s, basis_s = np.linalg.svd(stacked, full_matrices=False)
        bases.append(basis_s)
        singular_values.append(singular_values_s)

    if number_basis is None:
        number_basis = max(
            int(np.sum(singular_values_s > basis_tolerance * singular_values_s[0]))
            for singular_values_s in singular_values
        )
    number_basis = min(number_basis, len(bases[0]))
    bases = np.array([basis_s[:number_basis] for basis_s in bases])

    # The basis is orthonormal: coefficients are projections.
    coefficients = np.array(
        [
            [
                np.asarray(spectra_sample[s][1]) @ bases[s].T
                for spectra_sample in spectra
            ]
            for s in range(number_spectra)
        ]
    )

    # One flip call per component n, with every spectrum s replaced by its
    # n-th basis function, gives C_t[b_sn] for all the terms t at once.
    basis_covariances = np.array(
        [
            flip_generator.compute_cov(
                model_name,
                covariance_type,
                [[wavenumber, bases[s][n]] for s in range(number_spectra)],
                coordinates_density=coordinates_density,
                coordinates_velocity=coordinates_velocity,
                additional_parameters_values=additional_parameters_values,
                size_batch=size_batch,
                number_worker=number_worker,
                hankel=hankel,
                los_definition=los_definition,
                kmin=kmin,
            )
            for n in range(number_basis)
        ]
    ).swapaxes(0, 1)

    return (
        coefficients,
        basis_covariances,
        term_spectrum_indices(model_name, covariance_type),
    )
