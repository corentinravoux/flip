"""JAX covariance generator, without multiprocessing.

Computes the same flat covariance arrays as `generator.compute_cov` (Hankel route),
with one jitted kernel applied to fixed-size chunks of pairs. Each chunk goes from
pair indices to (r, theta, phi), N(theta, phi) and xi(r), and is copied back to the
host, so the device only holds one chunk at a time.

M(k) and the FFTLog tables come from `generator.precompute_M_terms`. Below the
direct-integration switch (`hankel_overhead_coefficient` times the smallest FFTLog
radius), xi(r) is tabulated once per term with `generator.correlation_integration`
and interpolated, instead of being integrated pair by pair as in the numpy path.
"""

import importlib

import jax
import jax.numpy as jnp
import numpy as np

from flip.covariance import generator


def angle_separation(ra_0, ra_1, dec_0, dec_1, r_0, r_1, los_definition="bisector"):
    """JAX version of `cov_utils.angle_separation`.

    Args:
        ra_0, ra_1, dec_0, dec_1 (Array): Angular positions in radians.
        r_0, r_1 (Array): Comoving distances.
        los_definition (str): `"bisector"`, `"mean"` or `"endpoint"`.

    Returns:
        tuple: `(r, theta, phi)` arrays.
    """
    cos_theta = jnp.clip(
        jnp.cos(ra_1 - ra_0) * jnp.cos(dec_0) * jnp.cos(dec_1)
        + jnp.sin(dec_0) * jnp.sin(dec_1),
        -1,
        1,
    )
    theta = jnp.arccos(cos_theta)
    r = jnp.sqrt(r_0**2 + r_1**2 - 2 * r_0 * r_1 * cos_theta)

    x_0 = r_0 * jnp.cos(ra_0) * jnp.cos(dec_0)
    y_0 = r_0 * jnp.sin(ra_0) * jnp.cos(dec_0)
    z_0 = r_0 * jnp.sin(dec_0)
    x_1 = r_1 * jnp.cos(ra_1) * jnp.cos(dec_1)
    y_1 = r_1 * jnp.sin(ra_1) * jnp.cos(dec_1)
    z_1 = r_1 * jnp.sin(dec_1)
    r_x, r_y, r_z = x_0 - x_1, y_0 - y_1, z_0 - z_1
    r_cartesian = jnp.sqrt(r_x**2 + r_y**2 + r_z**2)
    if los_definition == "mean":
        d_x, d_y, d_z = x_0 + x_1, y_0 + y_1, z_0 + z_1
    elif los_definition == "bisector":
        d_x = x_0 / r_0 + x_1 / r_1
        d_y = y_0 / r_0 + y_1 / r_1
        d_z = z_0 / r_0 + z_1 / r_1
    elif los_definition == "endpoint":
        d_x, d_y, d_z = x_0, y_0, z_0
    else:
        raise ValueError(
            "Please choose a correlation_method between bisector, mean or endpoint"
            "Bisector method advised, endpoint not recommended"
        )
    d = jnp.sqrt(d_x**2 + d_y**2 + d_z**2)
    nonzero = d * r_cartesian != 0.0
    cos_phi = jnp.where(
        nonzero,
        (d_x * r_x + d_y * r_y + d_z * r_z) / jnp.where(nonzero, d * r_cartesian, 1.0),
        0.0,
    )
    phi = jnp.arccos(jnp.clip(cos_phi, -1, 1))
    return r, theta, phi


def tabulate_correlation(
    precomputed_M_terms,
    wavenumber,
    power_spectrum,
    hankel_overhead_coefficient=2,
    number_points_direct=1024,
):
    """Tabulate xi_ell(r) for each (ell, j) as in `generator.correlation_hankel`.

    Args:
        precomputed_M_terms (dict): Output of `generator.precompute_M_terms`
            with `hankel=True`.
        wavenumber (ndarray): k grid.
        power_spectrum (ndarray): P(k) of the term.
        hankel_overhead_coefficient (float): Direct integration below this
            factor times the smallest FFTLog radius.
        number_points_direct (int): Grid points for the direct integration.

    Returns:
        list: `(ell, j, r_switch, r_direct, xi_direct, r_hankel, xi_hankel)`,
        xi already multiplied by the parity sign.
    """
    tables = []
    for (ell, j), (M_evaluated, hankel_table) in precomputed_M_terms.items():
        r_hankel, xi_hankel = hankel_table
        r_switch = np.min(r_hankel) * hankel_overhead_coefficient
        r_direct = np.linspace(0.0, r_switch, number_points_direct)
        xi_direct = generator.correlation_integration(
            ell, r_direct, wavenumber, M_evaluated * power_spectrum
        )
        tables.append(
            (
                ell,
                j,
                r_switch,
                r_direct,
                xi_direct,
                r_hankel,
                (-1) ** (ell % 2) * xi_hankel,
            )
        )
    return tables


def compute_cov_jax(
    model_name,
    covariance_type,
    power_spectrum_list,
    coordinates_density=None,
    coordinates_velocity=None,
    additional_parameters_values=None,
    los_definition="bisector",
    chunk_size=2**21,
    number_points_direct=1024,
):
    """JAX equivalent of `generator.compute_cov` with `hankel=True`, `kmin=None`.

    Args:
        model_name (str): Analytical model.
        covariance_type (str): `"gg"`, `"gv"` or `"vv"`.
        power_spectrum_list (list): `[k, P(k)]` per term.
        coordinates_density (array-like): `(ra, dec, r)` of the density tracers.
        coordinates_velocity (array-like): `(ra, dec, r)` of the velocity tracers.
        additional_parameters_values (tuple): Extra model parameters (e.g. sig_g).
        los_definition (str): Line-of-sight convention.
        chunk_size (int): Pairs per jitted call.
        number_points_direct (int): Grid points of the small-r direct integration.

    Returns:
        ndarray: Covariance arrays per term index, variance first for gg and vv.
    """
    if additional_parameters_values is None:
        additional_parameters_values = ()
    flip_terms = importlib.import_module(
        f"flip.covariance.analytical.{model_name}.flip_terms"
    )
    term_index_list = flip_terms.dictionary_terms[covariance_type]
    lmax_list = flip_terms.dictionary_lmax[covariance_type]

    terms = []
    for i, index in enumerate(term_index_list):
        index_power_spectrum = int(index[0]) if flip_terms.multi_index_model else i
        wavenumber, power_spectrum = power_spectrum_list[index_power_spectrum]
        precomputed_M_terms = generator.precompute_M_terms(
            model_name,
            covariance_type,
            index,
            lmax_list[i],
            wavenumber,
            power_spectrum,
            additional_parameters_values=additional_parameters_values,
            hankel=True,
        )
        terms.append(
            (
                index,
                tabulate_correlation(
                    precomputed_M_terms,
                    wavenumber,
                    power_spectrum,
                    number_points_direct=number_points_direct,
                ),
            )
        )
    r_max_tabulated = min(np.max(table[5]) for _, tables in terms for table in tables)

    if covariance_type == "gg":
        coordinates_i = coordinates_j = coordinates_density
    elif covariance_type == "vv":
        coordinates_i = coordinates_j = coordinates_velocity
    else:
        coordinates_i, coordinates_j = coordinates_density, coordinates_velocity
    cross = covariance_type == "gv"
    number_i, number_j = len(coordinates_i[0]), len(coordinates_j[0])
    n_task = number_i * number_j if cross else number_i * (number_i - 1) // 2
    chunk_size = int(min(chunk_size, n_task))

    def kernel(start, ra_i, dec_i, r_i, ra_j, dec_j, r_j):
        sequence = jnp.minimum(start + jnp.arange(chunk_size), n_task - 1)
        if cross:
            i = sequence // number_j
            j = sequence - i * number_j
        else:
            # cov_utils.compute_i_j
            N = number_i
            i = (
                N
                - 2
                - jnp.floor(
                    jnp.sqrt(-8.0 * sequence + 4.0 * N * (N - 1) - 7) / 2.0 - 0.5
                )
            ).astype(sequence.dtype)
            j = sequence + i + 1 - N * (N - 1) // 2 + (N - i) * ((N - i) - 1) // 2
        r, theta, phi = angle_separation(
            ra_i[i], ra_j[j], dec_i[i], dec_j[j], r_i[i], r_j[j], los_definition
        )
        output = []
        for index, tables in terms:
            covariance = jnp.zeros_like(r)
            for ell, j_term, r_switch, r_d, xi_d, r_h, xi_h in tables:
                xi = jnp.where(
                    r < r_switch, jnp.interp(r, r_d, xi_d), jnp.interp(r, r_h, xi_h)
                )
                N_function = getattr(
                    flip_terms, f"N_{covariance_type}_{index}_{ell}_{j_term}"
                )
                covariance = covariance + N_function(theta, phi, xp=jnp) * xi
            output.append(covariance)
        return jnp.stack(output), jnp.max(r)

    kernel = jax.jit(kernel)
    arrays = [jnp.asarray(c) for c in (*coordinates_i[:3], *coordinates_j[:3])]
    covariance = np.empty((len(terms), n_task))
    r_max = 0.0
    for start in range(0, n_task, chunk_size):
        block, block_r_max = kernel(start, *arrays)
        stop = min(start + chunk_size, n_task)
        covariance[:, start:stop] = np.asarray(block)[:, : stop - start]
        r_max = max(r_max, float(block_r_max))
    if r_max > r_max_tabulated:
        raise ValueError(
            "Min pw spectrum k is too high, please take a lower one. Use kmin parameter to lower bound integration."
        )

    if not cross:
        # Variance (r = 0, theta = 0, phi = 0), first element as in compute_coeficient.
        variance = [
            sum(
                getattr(flip_terms, f"N_{covariance_type}_{index}_{ell}_{j_term}")(
                    0.0, 0.0
                )
                * xi_d[0]
                for ell, j_term, _, _, xi_d, _, _ in tables
            )
            for index, tables in terms
        ]
        covariance = np.concatenate(
            [np.asarray(variance, dtype=float)[:, None], covariance], axis=1
        )
    return covariance
