import importlib

import numpy as np

from flip.covariance import cov_utils
from flip.covariance.emulators import prepare
from flip.utils import create_log

log = create_log()

# Each backend module declares its type in ``_emulator_type``.
_avail_emulator_models = [
    "gpmatrix",
    "nnmatrix",
    "skgpmatrix",
    "skgpscalar",
    "skgppowerspectrum",
]


def load_emulator_module(emulator_model_name):
    """Import an emulator backend module.

    Args:
        emulator_model_name: Backend name, one of ``_avail_emulator_models``.

    Returns:
        The backend module.

    Raises:
        ValueError: If the backend name is not available.
    """
    if emulator_model_name not in _avail_emulator_models:
        raise ValueError(
            f"Model {emulator_model_name} not available. "
            f"Please choose between: {_avail_emulator_models}"
        )
    return importlib.import_module(f"flip.covariance.emulators.{emulator_model_name}")


def compute_cov(
    emulator_model_name,
    covariance_list,
    parameter_values,
    emulator_parameter_names,
    covariance_type,
    test_emulator=False,
    power_spectrum_list=None,
    model_name=None,
    coordinates_density=None,
    coordinates_velocity=None,
    additional_parameters_values=None,
    los_definition="bisector",
    **kwargs,
):
    """Train an emulator for one covariance block and return its evaluators.

    The training data depend on the emulator type of the backend:

    - ``matrix``: the precomputed covariances of ``covariance_list``;
    - ``scalar``: covariance elements computed with the flip model
      ``model_name`` for each power spectrum of ``power_spectrum_list``;
    - ``power_spectrum``: a reduced basis of ``power_spectrum_list`` and the
      flip covariances of the basis spectra.

    Args:
        emulator_model_name: Backend name, one of ``_avail_emulator_models``.
        covariance_list: Covariance objects, one per parameter sample (matrix
            emulators). Unused by the other types.
        parameter_values: Array ``(n_samples, n_params)`` training inputs. A
            1D array is read as ``n_samples`` values of a single parameter.
        emulator_parameter_names: Names of parameters to pass at evaluation time.
        covariance_type: One of ``"gg"``, ``"vv"``, ``"gv"`` indicating block type.
        test_emulator: If True, compares the emulator to the training
            covariances and logs the errors (matrix emulators only).
        power_spectrum_list: flip power spectrum dictionaries, one per
            parameter sample (scalar and power spectrum emulators).
        model_name: flip analytical model (scalar and power spectrum emulators).
        coordinates_density: Density coordinates (flip-model emulators).
        coordinates_velocity: Velocity coordinates (flip-model emulators).
        additional_parameters_values: Fixed extra parameters of the model
            kernels, not emulated (flip-model emulators).
        los_definition: Line-of-sight convention (flip-model emulators).
        **kwargs: Options of the preparation, of the backend ``train`` and of
            the evaluation functions.

    Returns:
        List of callables, one per covariance term, taking a parameter dict and returning a matrix.

    Raises:
        ValueError: If inputs are missing, lengths mismatch or the model name is invalid.
    """
    emulator_module = load_emulator_module(emulator_model_name)
    emulator_type = emulator_module._emulator_type
    parameter_values = prepare.as_parameter_array(parameter_values)

    if emulator_type == "matrix":
        if covariance_list is None or len(covariance_list) != len(parameter_values):
            raise ValueError(
                "Matrix emulators need a covariance_list with one covariance "
                "per parameter sample."
            )
        return compute_cov_matrix(
            emulator_module,
            covariance_list,
            parameter_values,
            emulator_parameter_names,
            covariance_type,
            test_emulator=test_emulator,
            **kwargs,
        )

    if power_spectrum_list is None or model_name is None:
        raise ValueError(
            f"{emulator_type} emulators need power_spectrum_list and model_name."
        )
    if len(power_spectrum_list) != len(parameter_values):
        raise ValueError(
            "power_spectrum_list and parameter_values must have the same length."
        )
    if test_emulator:
        log.add("test_emulator is only available for matrix emulators.")

    if emulator_type == "scalar":
        return compute_cov_scalar(
            emulator_module,
            power_spectrum_list,
            parameter_values,
            emulator_parameter_names,
            covariance_type,
            model_name,
            coordinates_density=coordinates_density,
            coordinates_velocity=coordinates_velocity,
            additional_parameters_values=additional_parameters_values,
            los_definition=los_definition,
            **kwargs,
        )

    if emulator_type == "power_spectrum":
        return compute_cov_power_spectrum(
            emulator_module,
            power_spectrum_list,
            parameter_values,
            emulator_parameter_names,
            covariance_type,
            model_name,
            coordinates_density=coordinates_density,
            coordinates_velocity=coordinates_velocity,
            additional_parameters_values=additional_parameters_values,
            los_definition=los_definition,
            **kwargs,
        )

    raise ValueError(f"Unknown emulator type {emulator_type}.")


def compute_cov_matrix(
    emulator_module,
    covariance_list,
    parameter_values,
    emulator_parameter_names,
    covariance_type,
    test_emulator=False,
    **kwargs,
):
    """Train a matrix emulator on precomputed covariances.

    Args:
        emulator_module: Matrix backend module.
        covariance_list: Covariance objects, one per parameter sample.
        parameter_values: Array ``(n_samples, n_params)`` training inputs.
        emulator_parameter_names: Names of parameters to pass at evaluation time.
        covariance_type: Block type ``("gg"|"vv"|"gv")``.
        test_emulator: If True, logs the errors on the training covariances.
        **kwargs: Options of the backend ``train``.

    Returns:
        List of evaluation callables, one per covariance term.
    """
    output_variance, output_non_diagonal = prepare.prepare_matrix(
        covariance_list, covariance_type
    )

    models = emulator_module.train(
        prepare.is_square_covariance(covariance_type),
        output_variance,
        output_non_diagonal,
        parameter_values,
        **kwargs,
    )

    evaluation_functions = return_evaluation_functions(
        models,
        emulator_module,
        emulator_parameter_names,
        covariance_type,
    )

    if test_emulator:
        parameter_values_dict = [
            dict(zip(emulator_parameter_names, parameter_values_sample))
            for parameter_values_sample in parameter_values
        ]
        test_training(
            evaluation_functions,
            covariance_list,
            parameter_values_dict,
            covariance_type,
        )

    return evaluation_functions


def compute_cov_scalar(
    emulator_module,
    power_spectrum_list,
    parameter_values,
    emulator_parameter_names,
    covariance_type,
    model_name,
    coordinates_density=None,
    coordinates_velocity=None,
    additional_parameters_values=None,
    los_definition="bisector",
    r_max=None,
    positive_semidefinite=False,
    **kwargs,
):
    """Train a scalar emulator on covariance elements of the flip model.

    Args:
        emulator_module: Scalar backend module.
        power_spectrum_list: flip power spectrum dictionaries, one per parameter sample.
        parameter_values: Array ``(n_samples, n_params)`` training inputs.
        emulator_parameter_names: Names of parameters to pass at evaluation time.
        covariance_type: Block type ``("gg"|"vv"|"gv")``.
        model_name: flip analytical model.
        coordinates_density: Density coordinates.
        coordinates_velocity: Velocity coordinates.
        additional_parameters_values: Fixed extra parameters of the model kernels.
        los_definition: Line-of-sight convention.
        r_max: Largest training separation; defaults to 1.05 times the largest
            separation of the catalogue.
        positive_semidefinite: Clip the negative eigenvalues of each emulated
            square term to zero. The element errors of the emulator leave
            negative eigenvalues, which can make the Cholesky decomposition
            fail at small noise. Use it only when every term is positive
            semidefinite (true for single-term velocity models; not for every
            term of a multi-term model).
        **kwargs: Options of :func:`prepare.prepare_scalar` and of the backend ``train``.

    Returns:
        List of evaluation callables, one per covariance term.
    """
    pair_geometry = prepare.compute_pair_geometry(
        covariance_type,
        coordinates_density=coordinates_density,
        coordinates_velocity=coordinates_velocity,
        los_definition=los_definition,
    )
    largest_separation = np.max(pair_geometry[0])
    if r_max is None:
        r_max = 1.05 * largest_separation
    elif largest_separation > r_max:
        log.add(
            f"Pair separations up to {largest_separation:.1f} exceed "
            f"r_max = {r_max:.1f}: the scalar emulator extrapolates."
        )

    parameter_bounds = prepare.compute_parameter_bounds(parameter_values)
    input_variance, output_variance, input_non_diagonal, output_non_diagonal = (
        prepare.prepare_scalar(
            power_spectrum_list,
            parameter_values,
            parameter_bounds,
            model_name,
            covariance_type,
            r_max,
            additional_parameters_values=additional_parameters_values,
            **kwargs,
        )
    )

    models = emulator_module.train(
        input_variance,
        output_variance,
        input_non_diagonal,
        output_non_diagonal,
        **kwargs,
    )

    return return_evaluation_functions_scalar(
        models,
        emulator_module,
        emulator_parameter_names,
        covariance_type,
        parameter_bounds,
        r_max,
        pair_geometry,
        positive_semidefinite=positive_semidefinite,
    )


def compute_cov_power_spectrum(
    emulator_module,
    power_spectrum_list,
    parameter_values,
    emulator_parameter_names,
    covariance_type,
    model_name,
    coordinates_density=None,
    coordinates_velocity=None,
    additional_parameters_values=None,
    los_definition="bisector",
    **kwargs,
):
    """Train a power spectrum emulator: reduced basis plus coefficient emulator.

    Args:
        emulator_module: Power spectrum backend module.
        power_spectrum_list: flip power spectrum dictionaries, one per parameter sample.
        parameter_values: Array ``(n_samples, n_params)`` training inputs.
        emulator_parameter_names: Names of parameters to pass at evaluation time.
        covariance_type: Block type ``("gg"|"vv"|"gv")``.
        model_name: flip analytical model.
        coordinates_density: Density coordinates.
        coordinates_velocity: Velocity coordinates.
        additional_parameters_values: Fixed extra parameters of the model kernels.
        los_definition: Line-of-sight convention.
        **kwargs: Options of :func:`prepare.prepare_power_spectrum` and of the backend ``train``.

    Returns:
        List of evaluation callables, one per covariance term.
    """
    coefficients, basis_covariances, spectrum_indices = prepare.prepare_power_spectrum(
        power_spectrum_list,
        model_name,
        covariance_type,
        coordinates_density=coordinates_density,
        coordinates_velocity=coordinates_velocity,
        additional_parameters_values=additional_parameters_values,
        los_definition=los_definition,
        **kwargs,
    )
    log.add(
        f"Power spectrum emulator for {covariance_type}: "
        f"{coefficients.shape[2]} basis components per spectrum."
    )

    parameter_bounds = prepare.compute_parameter_bounds(parameter_values)
    models = emulator_module.train(
        prepare.scale_parameters(parameter_values, parameter_bounds),
        coefficients,
        **kwargs,
    )

    return return_evaluation_functions_power_spectrum(
        models,
        emulator_module,
        emulator_parameter_names,
        covariance_type,
        parameter_bounds,
        basis_covariances,
        spectrum_indices,
    )


def parameter_vector(parameter_values_dict, emulator_parameter_names):
    """Values of the emulated parameters, in the training order."""
    return np.array(
        [parameter_values_dict[name] for name in emulator_parameter_names],
        dtype=float,
    )


def make_bounds_check(parameter_bounds):
    """Return a function warning once if parameters leave the training bounds.

    Gaussian processes extrapolate silently outside their training set.
    """
    warned = False

    def check(parameter_values):
        nonlocal warned
        outside = (parameter_values < parameter_bounds[:, 0]) | (
            parameter_values > parameter_bounds[:, 1]
        )
        if not warned and np.any(outside):
            log.add(
                f"Emulator evaluated at {parameter_values}, outside its training "
                f"bounds {parameter_bounds.tolist()}: it extrapolates. "
                "This warning is given once per covariance term."
            )
            warned = True

    return check


def clip_negative_eigenvalues(matrix):
    """Closest positive semidefinite matrix (negative eigenvalues set to zero)."""
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    return (eigenvectors * np.clip(eigenvalues, 0, None)) @ eigenvectors.T


def return_evaluation_functions(
    models,
    emulator_module,
    emulator_parameter_names,
    covariance_type,
    **kwargs,
):
    """Wrap backend models into per-term evaluation functions.

    Each returned function accepts a parameter dict mapping names to values and
    returns a matrix. The functions are built by a factory: each one keeps the
    models of its own term.

    Args:
        models: Tuple ``(models_variance, models_non_diagonal,
            evaluation_dictionary_variance, evaluation_dictionary_non_diagonal)``
            returned by the backend ``train``.
        emulator_module: Module providing ``evaluate(model, x, dict)`` function.
        emulator_parameter_names: Names used to extract parameter order from dict.
        covariance_type: Block type ``("gg"|"vv"|"gv")``.
        **kwargs: Extra keyword arguments (unused).

    Returns:
        List of evaluation callables for each covariance term.
    """
    (
        models_variance,
        models_non_diagonal,
        evaluation_dictionary_variance,
        evaluation_dictionary_non_diagonal,
    ) = models

    def evaluate(model, evaluation_dictionary, parameter_values_dict):
        """Return the flat emulator output and its uncertainty (or None)."""
        evaluation_value = parameter_vector(
            parameter_values_dict, emulator_parameter_names
        )[np.newaxis, :]
        output, uncertainty = emulator_module.evaluate(
            model, evaluation_value, evaluation_dictionary
        )
        if uncertainty is not None:
            uncertainty = np.ravel(uncertainty)
        return np.ravel(output), uncertainty

    def make_square_function(j):
        def evaluation_function(
            parameter_values_dict,
            return_emulator_variance=False,
        ):
            variance, variance_uncertainty = evaluate(
                models_variance[j],
                evaluation_dictionary_variance[j],
                parameter_values_dict,
            )
            non_diagonal, non_diagonal_uncertainty = evaluate(
                models_non_diagonal[j],
                evaluation_dictionary_non_diagonal[j],
                parameter_values_dict,
            )
            output_covariance = cov_utils.return_matrix_covariance(
                np.concatenate([variance[:1], non_diagonal])
            )
            if return_emulator_variance:
                return output_covariance, [
                    variance_uncertainty,
                    non_diagonal_uncertainty,
                ]
            return output_covariance

        return evaluation_function

    def make_cross_function(j):
        def evaluation_function(
            parameter_values_dict,
            number_densities,
            number_velocities,
            return_emulator_variance=False,
        ):
            non_diagonal, non_diagonal_uncertainty = evaluate(
                models_non_diagonal[j],
                evaluation_dictionary_non_diagonal[j],
                parameter_values_dict,
            )
            output_covariance = cov_utils.return_matrix_covariance_cross(
                non_diagonal, number_densities, number_velocities
            )
            if return_emulator_variance:
                return output_covariance, non_diagonal_uncertainty
            return output_covariance

        return evaluation_function

    if prepare.is_square_covariance(covariance_type):
        make_function = make_square_function
    else:
        make_function = make_cross_function
    return [make_function(j) for j in range(len(models_non_diagonal))]


def return_evaluation_functions_scalar(
    models,
    emulator_module,
    emulator_parameter_names,
    covariance_type,
    parameter_bounds,
    r_max,
    pair_geometry,
    positive_semidefinite=False,
    size_chunk=10_000,
):
    """Wrap scalar backend models into per-term evaluation functions.

    The scalar models predict one covariance element per pair of the
    catalogue; the elements are then assembled into a matrix.

    Args:
        models: Tuple ``(models_variance, models_non_diagonal,
            evaluation_dictionary_variance, evaluation_dictionary_non_diagonal)``
            returned by the backend ``train``.
        emulator_module: Module providing ``evaluate(model, x, dict)``.
        emulator_parameter_names: Names used to extract parameter order from dict.
        covariance_type: Block type ``("gg"|"vv"|"gv")``.
        parameter_bounds: Array ``(n_params, 2)`` of training bounds.
        r_max: Largest separation of the training set.
        pair_geometry: Array ``(3, n_pairs)`` with ``r, theta, phi`` of the catalogue.
        positive_semidefinite: Clip the negative eigenvalues of the square terms.
        size_chunk: Number of pairs predicted at once.

    Returns:
        List of evaluation callables, one per covariance term.
    """
    (
        models_variance,
        models_non_diagonal,
        evaluation_dictionary_variance,
        evaluation_dictionary_non_diagonal,
    ) = models
    r, theta, phi = pair_geometry

    def predict_variance(j, parameter_values):
        features = prepare.scale_parameters(parameter_values, parameter_bounds)
        output, _ = emulator_module.evaluate(
            models_variance[j], features, evaluation_dictionary_variance[j]
        )
        return np.ravel(output)[:1]

    def predict_non_diagonal(j, parameter_values):
        output = []
        for start in range(0, len(r), size_chunk):
            chunk = slice(start, start + size_chunk)
            features = prepare.scalar_features(
                parameter_values,
                r[chunk],
                theta[chunk],
                phi[chunk],
                parameter_bounds,
                r_max,
            )
            output_chunk, _ = emulator_module.evaluate(
                models_non_diagonal[j], features, evaluation_dictionary_non_diagonal[j]
            )
            output.append(np.ravel(output_chunk))
        return np.concatenate(output)

    def make_square_function(j):
        check_bounds = make_bounds_check(parameter_bounds)

        def evaluation_function(parameter_values_dict):
            parameter_values = parameter_vector(
                parameter_values_dict, emulator_parameter_names
            )
            check_bounds(parameter_values)
            output_covariance = cov_utils.return_matrix_covariance(
                np.concatenate(
                    [
                        predict_variance(j, parameter_values),
                        predict_non_diagonal(j, parameter_values),
                    ]
                )
            )
            if positive_semidefinite:
                output_covariance = clip_negative_eigenvalues(output_covariance)
            return output_covariance

        return evaluation_function

    def make_cross_function(j):
        check_bounds = make_bounds_check(parameter_bounds)

        def evaluation_function(
            parameter_values_dict,
            number_densities,
            number_velocities,
        ):
            parameter_values = parameter_vector(
                parameter_values_dict, emulator_parameter_names
            )
            check_bounds(parameter_values)
            return cov_utils.return_matrix_covariance_cross(
                predict_non_diagonal(j, parameter_values),
                number_densities,
                number_velocities,
            )

        return evaluation_function

    if prepare.is_square_covariance(covariance_type):
        make_function = make_square_function
    else:
        make_function = make_cross_function
    return [make_function(j) for j in range(len(models_non_diagonal))]


def return_evaluation_functions_power_spectrum(
    models,
    emulator_module,
    emulator_parameter_names,
    covariance_type,
    parameter_bounds,
    basis_covariances,
    spectrum_indices,
):
    """Wrap power spectrum backend models into per-term evaluation functions.

    The flat covariance of the term ``t`` is ``sum_n a_sn(theta) C_t[b_sn]``,
    with ``s`` the spectrum of the term and ``a_sn`` the emulated coefficients.

    Args:
        models: Tuple ``(models, evaluation_dictionaries)`` returned by the
            backend ``train``, indexed by spectrum then basis component.
        emulator_module: Module providing ``evaluate(model, x, dict)``.
        emulator_parameter_names: Names used to extract parameter order from dict.
        covariance_type: Block type ``("gg"|"vv"|"gv")``.
        parameter_bounds: Array ``(n_params, 2)`` of training bounds.
        basis_covariances: Array ``(n_terms, n_basis, n_flat)`` of flat covariances.
        spectrum_indices: Index of the spectrum used by each term.

    Returns:
        List of evaluation callables, one per covariance term.
    """
    coefficient_models, evaluation_dictionaries = models

    def predict_coefficients(s, parameter_values):
        scaled_parameters = prepare.scale_parameters(parameter_values, parameter_bounds)
        return np.array(
            [
                np.ravel(
                    emulator_module.evaluate(model, scaled_parameters, dictionary)[0]
                )[0]
                for model, dictionary in zip(
                    coefficient_models[s], evaluation_dictionaries[s]
                )
            ]
        )

    def flat_covariance(t, parameter_values_dict, check_bounds):
        parameter_values = parameter_vector(
            parameter_values_dict, emulator_parameter_names
        )
        check_bounds(parameter_values)
        coefficients = predict_coefficients(spectrum_indices[t], parameter_values)
        return coefficients @ basis_covariances[t]

    def make_square_function(t):
        check_bounds = make_bounds_check(parameter_bounds)

        def evaluation_function(parameter_values_dict):
            return cov_utils.return_matrix_covariance(
                flat_covariance(t, parameter_values_dict, check_bounds)
            )

        return evaluation_function

    def make_cross_function(t):
        check_bounds = make_bounds_check(parameter_bounds)

        def evaluation_function(
            parameter_values_dict,
            number_densities,
            number_velocities,
        ):
            return cov_utils.return_matrix_covariance_cross(
                flat_covariance(t, parameter_values_dict, check_bounds),
                number_densities,
                number_velocities,
            )

        return evaluation_function

    if prepare.is_square_covariance(covariance_type):
        make_function = make_square_function
    else:
        make_function = make_cross_function
    return [make_function(t) for t in range(len(basis_covariances))]


def test_training(
    evaluation_functions,
    covariance_list,
    parameter_values_dict,
    covariance_type,
    verbose=True,
    **kwargs,
):
    """Compute emulator errors against training covariances for sanity checks.

    Args:
        evaluation_functions: List of term evaluators returned by ``return_evaluation_functions``.
        covariance_list: List of covariance objects (ground truth), not modified.
        parameter_values_dict: List of parameter dicts matching training inputs.
        covariance_type: Block type ``("gg"|"vv"|"gv")``.
        verbose: If True, logs per-term maximal relative errors.
        **kwargs: Extra keyword arguments (unused).

    Returns:
        Nested list of errors per sample and term: ``[ [err_diag, rel_err_diag, err_all, rel_err_all], ... ]``.
    """
    square_covariance = prepare.is_square_covariance(covariance_type)
    errors = []
    for i, covariance_object in enumerate(covariance_list):
        errors.append([])
        exact_terms = prepare.matrix_covariance_terms(
            covariance_object, covariance_type
        )
        for j, covariance in enumerate(exact_terms):
            if square_covariance:
                evaluation = evaluation_functions[j](parameter_values_dict[i])
                error_diagonal = np.abs(evaluation[0][0] - covariance[0][0])
                relative_error_diagonal = error_diagonal / np.abs(covariance[0][0])
            else:
                evaluation = evaluation_functions[j](
                    parameter_values_dict[i],
                    covariance_object.number_densities,
                    covariance_object.number_velocities,
                )
                error_diagonal = None
                relative_error_diagonal = None
            error_all = np.max(np.abs(evaluation - covariance))
            relative_error_all = error_all / np.max(np.abs(covariance))
            if verbose:
                log.add(
                    (
                        f"For parameter {i} and covariance type {covariance_type}\n"
                        f"Covariance term {j} gives: \n"
                        f"Maximal relative error all {relative_error_all}\n"
                    ),
                    level="info",
                )
                if square_covariance:
                    log.add(
                        f"Maximal relative error diagonal {relative_error_diagonal}, \n",
                        level="info",
                    )

            errors[i].append(
                [
                    error_diagonal,
                    relative_error_diagonal,
                    error_all,
                    relative_error_all,
                ]
            )

    return errors


def generate_covariance(
    emulator_model_name,
    model_kind,
    covariance_list,
    parameter_values,
    emulator_parameter_names,
    **kwargs,
):
    """Generate emulator evaluators for requested covariance blocks.

    Args:
        emulator_model_name: Backend name.
        model_kind: One of ``"density"``, ``"velocity"``, ``"full"``, ``"density_velocity"``.
        covariance_list: Covariance objects for training (matrix emulators),
            None for the other types.
        parameter_values: Array ``(n_samples, n_params)`` training inputs.
        emulator_parameter_names: Parameter names used at evaluation.
        **kwargs: Forwarded to :func:`compute_cov`.

    Returns:
        Dict with keys among ``{"gg","vv","gv"}`` mapping to lists of evaluator functions.
    """
    covariance_types = {
        "density": ["gg"],
        "velocity": ["vv"],
        "density_velocity": ["gg", "vv"],
        "full": ["gg", "vv", "gv"],
    }[model_kind]

    return {
        covariance_type: compute_cov(
            emulator_model_name,
            covariance_list,
            parameter_values,
            emulator_parameter_names,
            covariance_type,
            **kwargs,
        )
        for covariance_type in covariance_types
    }
