import numpy as np

try:
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

    sklearngp_installed = True

except ImportError:
    sklearngp_installed = False


_emulator_type = "power_spectrum"


def default_kernel(number_parameters):
    """Kernel of the coefficient GPs, inputs are the scaled parameters.

    One length scale per parameter. The small white noise keeps the GP matrix
    positive definite.
    """
    return ConstantKernel(1.0) * RBF(
        np.ones(number_parameters), (1e-2, 1e3)
    ) + WhiteKernel(1e-10, (1e-14, 1e-4))


def train(
    input_parameters,
    coefficients,
    kernel=None,
    num_restarts=2,
    random_state=0,
    **kwargs,
):
    """Train scikit-learn GP emulators of the power spectrum coefficients.

    One GP per input spectrum and per basis component. A single multi-output
    GP shares one length scale between coefficients of very different shapes;
    its optimization fails, hence one GP per coefficient.

    Args:
        input_parameters: Array ``(n_samples, n_params)`` of scaled parameters.
        coefficients: Array ``(n_spectra, n_samples, n_basis)`` of basis coefficients.
        kernel: Kernel of the coefficient GPs; defaults to ``Constant * RBF + White``.
        num_restarts: Optimizer restarts per GP.
        random_state: Seed of the optimizer restarts.
        **kwargs: Extra keyword arguments (unused).

    Returns:
        Tuple ``(models, evaluation_dictionaries)``, both nested lists indexed
        by spectrum then basis component.
    """
    if not sklearngp_installed:
        raise ImportError("Install scikit-learn to use the skgppowerspectrum emulator")

    if kernel is None:
        kernel = default_kernel(input_parameters.shape[1])

    def fit(output):
        model = GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=True,
            n_restarts_optimizer=num_restarts,
            random_state=random_state,
        )
        return model.fit(input_parameters, output)

    models = [
        [fit(coefficients_s[:, n]) for n in range(coefficients_s.shape[1])]
        for coefficients_s in coefficients
    ]
    evaluation_dictionaries = [[None for _ in models_s] for models_s in models]
    return models, evaluation_dictionaries


def evaluate(
    model,
    evaluation_value,
    evaluation_dictionary,
):
    """Evaluate a scikit-learn GP of one basis coefficient.

    Args:
        model: Trained ``GaussianProcessRegressor``.
        evaluation_value: Array ``(1, n_params)`` of scaled parameters.
        evaluation_dictionary: Placeholder for API consistency (unused).

    Returns:
        Tuple ``(mean, std)`` from ``GaussianProcessRegressor.predict``.
    """
    return model.predict(evaluation_value, return_std=True)
