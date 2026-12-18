import numpy
import scipy

from flip.covariance.analytical.moments import gaussian_moment


def set_backend(module):
    global np, erf
    if module == "numpy":
        np = numpy
        erf = scipy.special.erf


set_backend("numpy")


def M_gg_0_0_0(sig_g):
    def func(k):
        return (1 / 2) * gaussian_moment(0, k**2 * sig_g**2)

    return func


def N_gg_0_0_0(theta, phi):
    return 1


def M_gg_0_2_0(sig_g):
    def func(k):
        return -1 / 4 * gaussian_moment(0, k**2 * sig_g**2) + (
            3 / 4
        ) * gaussian_moment(2, k**2 * sig_g**2)

    return func


def N_gg_0_2_0(theta, phi):
    return (15 / 4) * np.cos(2 * phi) + 5 / 4


def M_gg_0_4_0(sig_g):
    def func(k):
        return (
            (3 / 16) * gaussian_moment(0, k**2 * sig_g**2)
            - 15 / 8 * gaussian_moment(2, k**2 * sig_g**2)
            + (35 / 16) * gaussian_moment(4, k**2 * sig_g**2)
        )

    return func


def N_gg_0_4_0(theta, phi):
    return (45 / 16) * np.cos(2 * phi) + (315 / 64) * np.cos(4 * phi) + 81 / 64


def M_gg_1_0_0(sig_g):
    def func(k):
        return gaussian_moment(2, k**2 * sig_g**2)

    return func


def N_gg_1_0_0(theta, phi):
    return 1


def M_gg_1_2_0(sig_g):
    def func(k):
        return -1 / 2 * gaussian_moment(2, k**2 * sig_g**2) + (
            3 / 2
        ) * gaussian_moment(4, k**2 * sig_g**2)

    return func


def N_gg_1_2_0(theta, phi):
    return (15 / 4) * np.cos(2 * phi) + 5 / 4


def M_gg_1_4_0(sig_g):
    def func(k):
        return (
            (3 / 8) * gaussian_moment(2, k**2 * sig_g**2)
            - 15 / 4 * gaussian_moment(4, k**2 * sig_g**2)
            + (35 / 8) * gaussian_moment(6, k**2 * sig_g**2)
        )

    return func


def N_gg_1_4_0(theta, phi):
    return (45 / 16) * np.cos(2 * phi) + (315 / 64) * np.cos(4 * phi) + 81 / 64


def M_gg_2_0_0(sig_g):
    def func(k):
        return (1 / 2) * gaussian_moment(4, k**2 * sig_g**2)

    return func


def N_gg_2_0_0(theta, phi):
    return 1


def M_gg_2_2_0(sig_g):
    def func(k):
        return -1 / 4 * gaussian_moment(4, k**2 * sig_g**2) + (
            3 / 4
        ) * gaussian_moment(6, k**2 * sig_g**2)

    return func


def N_gg_2_2_0(theta, phi):
    return (15 / 4) * np.cos(2 * phi) + 5 / 4


def M_gg_2_4_0(sig_g):
    def func(k):
        return (
            (3 / 16) * gaussian_moment(4, k**2 * sig_g**2)
            - 15 / 8 * gaussian_moment(6, k**2 * sig_g**2)
            + (35 / 16) * gaussian_moment(8, k**2 * sig_g**2)
        )

    return func


def N_gg_2_4_0(theta, phi):
    return (45 / 16) * np.cos(2 * phi) + (315 / 64) * np.cos(4 * phi) + 81 / 64


def M_gv_0_1_0(sig_g):
    def func(k):
        return 50 * gaussian_moment(2, (1 / 2) * k**2 * sig_g**2) / k

    return func


def N_gv_0_1_0(theta, phi):
    return -3 * np.cos(phi)


def M_gv_0_3_0(sig_g):
    def func(k):
        return (
            50
            * (
                -3 / 2 * gaussian_moment(2, (1 / 2) * k**2 * sig_g**2)
                + (5 / 2) * gaussian_moment(4, (1 / 2) * k**2 * sig_g**2)
            )
            / k
        )

    return func


def N_gv_0_3_0(theta, phi):
    return -21 / 8 * np.cos(phi) - 35 / 8 * np.cos(3 * phi)


def M_gv_1_1_0(sig_g):
    def func(k):
        return 50 * gaussian_moment(4, (1 / 2) * k**2 * sig_g**2) / k

    return func


def N_gv_1_1_0(theta, phi):
    return -3 * np.cos(phi)


def M_gv_1_3_0(sig_g):
    def func(k):
        return (
            50
            * (
                -3 / 2 * gaussian_moment(4, (1 / 2) * k**2 * sig_g**2)
                + (5 / 2) * gaussian_moment(6, (1 / 2) * k**2 * sig_g**2)
            )
            / k
        )

    return func


def N_gv_1_3_0(theta, phi):
    return -21 / 8 * np.cos(phi) - 35 / 8 * np.cos(3 * phi)


def M_vv_0_0_0(sig_g):
    def func(k):
        return (10000 / 3) / k**2

    return func


def N_vv_0_0_0(theta, phi):
    return 1


def M_vv_0_2_0(sig_g):
    def func(k):
        return (4000 / 3) / k**2

    return func


def N_vv_0_2_0(theta, phi):
    return (15 / 4) * np.cos(2 * phi) + 5 / 4


dictionary_terms = {"gg": ["0", "1", "2"], "gv": ["0", "1"], "vv": ["0"]}
dictionary_lmax = {"gg": [4, 4, 4], "gv": [3, 3], "vv": [2]}
dictionary_subterms = {
    "gg_0_0": 1,
    "gg_0_1": 0,
    "gg_0_2": 1,
    "gg_0_3": 0,
    "gg_0_4": 1,
    "gg_1_0": 1,
    "gg_1_1": 0,
    "gg_1_2": 1,
    "gg_1_3": 0,
    "gg_1_4": 1,
    "gg_2_0": 1,
    "gg_2_1": 0,
    "gg_2_2": 1,
    "gg_2_3": 0,
    "gg_2_4": 1,
    "gv_0_0": 0,
    "gv_0_1": 1,
    "gv_0_2": 0,
    "gv_0_3": 1,
    "gv_1_0": 0,
    "gv_1_1": 1,
    "gv_1_2": 0,
    "gv_1_3": 1,
    "vv_0_0": 1,
    "vv_0_1": 0,
    "vv_0_2": 1,
}
multi_index_model = False
regularize_M_terms = None
