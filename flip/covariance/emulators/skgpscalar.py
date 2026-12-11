import numpy as np

try:
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

    sklearngp_installed = True

except ImportError:
    sklearngp_installed = False


_emulator_type = "scalar"


def default_kernel_variance(number_parameters):
    """Kernel of the variance GPs, inputs are the scaled parameters.

    One length scale per parameter. The small white noise keeps the GP matrix
    positive definite.
    """
    return ConstantKernel(1.0) * RBF(
        np.ones(number_parameters), (1e-2, 1e3)
    ) + WhiteKernel(1e-10, (1e-14, 1e-4))


def default_kernel_non_diagonal(number_features):
    """Kernel of the non-diagonal GPs, one length scale per feature.

    The features are the scaled parameters, ``r / r_max`` and six angular
    functions (see :func:`flip.covariance.emulators.prepare.scalar_features`).
    The length scale of ``r / r_max`` starts at 0.1, the others at 1. A feature
    that does not matter ends with a large length scale. The white noise
    absorbs the residual numerical noise of the training elements.
    """
    number_parameters = number_features - 7
    length_scale = np.concatenate([np.ones(number_parameters), [0.1], np.ones(6)])
    return ConstantKernel(1.0) * RBF(length_scale, (1e-3, 1e4)) + WhiteKernel(
        1e-6, (1e-12, 1e-2)
    )


def train(
    input_variance,
    output_variance,
    input_non_diagonal,
    output_non_diagonal,
    kernel_variance=None,
    kernel_non_diagonal=None,
    num_restarts_variance=0,
    num_restarts_non_diagonal=2,
    random_state=0,
    **kwargs,
):
    """Train scikit-learn GP emulators of single covariance elements.

    Per covariance term, one GP predicts a non-diagonal element from the
    parameters and the pair geometry. For square covariances (gg/vv), a second
    GP predicts the variance from the parameters.

    Training scales as ``O(n_points^3)`` and evaluation as
    ``O(n_points x n_pairs)``: keep ``n_points`` to a few thousand.

    Args:
        input_variance: Array ``(n_samples, n_params)`` of scaled parameters;
            None for ``gv``.
        output_variance: Array ``(n_terms, n_samples)`` of variances; None for ``gv``.
        input_non_diagonal: Array ``(n_points, n_features)`` of features.
        output_non_diagonal: Array ``(n_terms, n_points)`` of covariance elements.
        kernel_variance: Kernel of the variance GPs; defaults to
            ``Constant * RBF + White``.
        kernel_non_diagonal: Kernel of the non-diagonal GPs; defaults to
            ``Constant * RBF + White``, one length scale per feature.
        num_restarts_variance: Optimizer restarts of the variance GPs.
        num_restarts_non_diagonal: Optimizer restarts of the non-diagonal GPs.
        random_state: Seed of the optimizer restarts.
        **kwargs: Extra keyword arguments (unused).

    Returns:
        Tuple ``(models_variance, models_non_diagonal,
        evaluation_dictionary_variance, evaluation_dictionary_non_diagonal)``,
        one entry per term. The variance entries are None for ``gv``.
    """
    if not sklearngp_installed:
        raise ImportError("Install scikit-learn to use the skgpscalar emulator")

    def fit(kernel, number_restarts, inputs, outputs):
        model = GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=True,
            n_restarts_optimizer=number_restarts,
            random_state=random_state,
        )
        return model.fit(inputs, outputs)

    if kernel_non_diagonal is None:
        kernel_non_diagonal = default_kernel_non_diagonal(input_non_diagonal.shape[1])
    models_non_diagonal = [
        fit(kernel_non_diagonal, num_restarts_non_diagonal, input_non_diagonal, output)
        for output in output_non_diagonal
    ]
    evaluation_dictionary_non_diagonal = [None for _ in models_non_diagonal]

    if output_variance is None:
        return None, models_non_diagonal, None, evaluation_dictionary_non_diagonal

    if kernel_variance is None:
        kernel_variance = default_kernel_variance(input_variance.shape[1])
    models_variance = [
        fit(kernel_variance, num_restarts_variance, input_variance, output)
        for output in output_variance
    ]
    evaluation_dictionary_variance = [None for _ in models_variance]
    return (
        models_variance,
        models_non_diagonal,
        evaluation_dictionary_variance,
        evaluation_dictionary_non_diagonal,
    )


def evaluate(
    model,
    evaluation_value,
    evaluation_dictionary,
):
    """Evaluate a scikit-learn GP of covariance elements.

    The predictive uncertainty is not computed: for the non-diagonal GPs it
    costs ``O(n_points^2)`` per pair.

    Args:
        model: Trained ``GaussianProcessRegressor``.
        evaluation_value: Array ``(n, n_features)`` of inputs.
        evaluation_dictionary: Placeholder for API consistency (unused).

    Returns:
        Tuple ``(mean, None)``.
    """
    return model.predict(evaluation_value), None
