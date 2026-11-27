import importlib

import numpy as np

from flip.covariance import cov_utils
from flip.utils import create_log

log = create_log()

_avail_emulator_models = [
    "gpmatrix",
    "nnmatrix",
    "skgpmatrix",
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


def is_square_covariance(covariance_type):
    """Return True for the auto-covariance blocks ``gg`` and ``vv``."""
    return covariance_type[0] == covariance_type[1]


def compute_cov(
    emulator_model_name,
    covariance_list,
    parameter_values,
    emulator_parameter_names,
    covariance_type,
    test_emulator=False,
    **kwargs,
):
    """Train an emulator for a given covariance type and return evaluators.

    Args:
        emulator_model_name: Backend name, one of ``gpmatrix``, ``nnmatrix``, ``skgpmatrix``.
        covariance_list: List of covariance objects with precomputed matrices.
        parameter_values: Array ``(n_samples, n_params)`` training inputs. A
            1D array is read as ``n_samples`` values of a single parameter.
        emulator_parameter_names: Names of parameters to pass at evaluation time.
        covariance_type: One of ``"gg"``, ``"vv"``, ``"gv"`` indicating block type.
        test_emulator: If True, runs a quick evaluation vs. training data and logs errors.
        **kwargs: Extra keyword arguments forwarded to backend ``train``.

    Returns:
        List of callables, one per covariance term, taking a parameter dict and returning a matrix.

    Raises:
        ValueError: If list lengths mismatch or model name is invalid.
    """
    emulator_module = load_emulator_module(emulator_model_name)

    parameter_values = np.asarray(parameter_values, dtype=float)
    parameter_values = parameter_values.reshape(len(parameter_values), -1)
    if len(covariance_list) != len(parameter_values):
        raise ValueError(
            "covariance_list and parameter_values must have the same length."
        )

    square_covariance, emulator_output_variance, emulator_output_non_diagonal = (
        prepare_covariance_matrices(
            covariance_list,
            covariance_type,
        )
    )

    models = emulator_module.train(
        square_covariance,
        emulator_output_variance,
        emulator_output_non_diagonal,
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


def prepare_covariance_matrices(
    covariance_list,
    covariance_type,
):
    """Extract and stack covariance training targets for emulator backends.

    The covariances of ``covariance_list`` are not modified.

    Args:
        covariance_list: List of covariance objects.
        covariance_type: Block type ``("gg"|"vv"|"gv")``.

    Returns:
        Tuple ``(square_covariance, output_variance, output_non_diagonal)``.
        ``output_variance`` has shape ``(n_terms, n_samples)`` and is None for
        ``gv``. ``output_non_diagonal`` has shape ``(n_terms, n_samples, n_flat)``.
    """
    square_covariance = is_square_covariance(covariance_type)

    # Shape (n_samples, n_terms, n_flat), then terms first.
    flat_terms = np.array(
        [
            flat_covariance_terms(covariance, covariance_type)
            for covariance in covariance_list
        ]
    ).swapaxes(0, 1)

    if square_covariance:
        return True, flat_terms[:, :, 0], flat_terms[:, :, 1:]
    return False, None, flat_terms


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
        evaluation_value = np.array(
            [[parameter_values_dict[name] for name in emulator_parameter_names]],
            dtype=float,
        )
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

    if is_square_covariance(covariance_type):
        make_function = make_square_function
    else:
        make_function = make_cross_function
    return [make_function(j) for j in range(len(models_non_diagonal))]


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
    square_covariance = is_square_covariance(covariance_type)
    errors = []
    for i, covariance_object in enumerate(covariance_list):
        errors.append([])
        exact_terms = matrix_covariance_terms(covariance_object, covariance_type)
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
        covariance_list: List of covariance objects for training.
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
