import numpy as np
from scipy.special import erf

from flip.covariance.analytical.moments import gaussian_moment


def M_gg_0_0_0(sig_g):
    def func(k):
        return (1 / 4) * gaussian_moment(0, (1 / 2) * k**2 * sig_g**2) ** 2

    return func


def N_gg_0_0_0(theta, phi, xp=np):
    return 1


def M_gg_0_0_1(sig_g):
    def func(k):
        return (1 / 4) * (
            -1 / 2 * gaussian_moment(0, (1 / 2) * k**2 * sig_g**2)
            + (3 / 2) * gaussian_moment(2, (1 / 2) * k**2 * sig_g**2)
        ) ** 2

    return func


def N_gg_0_0_1(theta, phi, xp=np):
    return (15 / 4) * xp.cos(2 * theta) + 5 / 4


def M_gg_0_2_0(sig_g):
    def func(k):
        return (
            (1 / 4)
            * (
                -1 / 2 * gaussian_moment(0, (1 / 2) * k**2 * sig_g**2)
                + (3 / 2) * gaussian_moment(2, (1 / 2) * k**2 * sig_g**2)
            )
            * gaussian_moment(0, (1 / 2) * k**2 * sig_g**2)
        )

    return func


def N_gg_0_2_0(theta, phi, xp=np):
    return (15 / 4) * xp.cos(2 * phi + theta) + 5 / 4


def M_gg_0_2_1(sig_g):
    def func(k):
        return (
            (1 / 4)
            * (
                -1 / 2 * gaussian_moment(0, (1 / 2) * k**2 * sig_g**2)
                + (3 / 2) * gaussian_moment(2, (1 / 2) * k**2 * sig_g**2)
            )
            * gaussian_moment(0, (1 / 2) * k**2 * sig_g**2)
        )

    return func


def N_gg_0_2_1(theta, phi, xp=np):
    return (15 / 4) * xp.cos(2 * phi - theta) + 5 / 4


def M_gg_0_2_2(sig_g):
    def func(k):
        return (1 / 4) * (
            -1 / 2 * gaussian_moment(0, (1 / 2) * k**2 * sig_g**2)
            + (3 / 2) * gaussian_moment(2, (1 / 2) * k**2 * sig_g**2)
        ) ** 2

    return func


def N_gg_0_2_2(theta, phi, xp=np):
    return (
        (75 / 28) * xp.cos(2 * theta)
        + (75 / 28) * xp.cos(2 * phi - theta)
        + (75 / 28) * xp.cos(2 * phi + theta)
        - 25 / 28
    )


def M_gg_0_4_0(sig_g):
    def func(k):
        return (1 / 4) * (
            -1 / 2 * gaussian_moment(0, (1 / 2) * k**2 * sig_g**2)
            + (3 / 2) * gaussian_moment(2, (1 / 2) * k**2 * sig_g**2)
        ) ** 2

    return func


def N_gg_0_4_0(theta, phi, xp=np):
    return (
        (225 / 32) * xp.cos(4 * phi)
        + (135 / 224) * xp.cos(2 * theta)
        + (225 / 112) * xp.cos(2 * phi - theta)
        + (225 / 112) * xp.cos(2 * phi + theta)
        + 135 / 112
    )


def M_gg_1_0_0(sig_g):
    def func(k):
        return (
            (1 / 2)
            * gaussian_moment(0, (1 / 2) * k**2 * sig_g**2)
            * gaussian_moment(2, (1 / 2) * k**2 * sig_g**2)
        )

    return func


def N_gg_1_0_0(theta, phi, xp=np):
    return 1


def M_gg_1_0_1(sig_g):
    def func(k):
        return (
            (1 / 2)
            * (
                -1 / 2 * gaussian_moment(0, (1 / 2) * k**2 * sig_g**2)
                + (3 / 2) * gaussian_moment(2, (1 / 2) * k**2 * sig_g**2)
            )
            * (
                -1 / 2 * gaussian_moment(2, (1 / 2) * k**2 * sig_g**2)
                + (3 / 2) * gaussian_moment(4, (1 / 2) * k**2 * sig_g**2)
            )
        )

    return func


def N_gg_1_0_1(theta, phi, xp=np):
    return (15 / 4) * xp.cos(2 * theta) + 5 / 4


def M_gg_1_2_0(sig_g):
    def func(k):
        return (1 / 4) * (
            -1 / 2 * gaussian_moment(0, (1 / 2) * k**2 * sig_g**2)
            + (3 / 2) * gaussian_moment(2, (1 / 2) * k**2 * sig_g**2)
        ) * gaussian_moment(2, (1 / 2) * k**2 * sig_g**2) + (1 / 4) * (
            -1 / 2 * gaussian_moment(2, (1 / 2) * k**2 * sig_g**2)
            + (3 / 2) * gaussian_moment(4, (1 / 2) * k**2 * sig_g**2)
        ) * gaussian_moment(
            0, (1 / 2) * k**2 * sig_g**2
        )

    return func


def N_gg_1_2_0(theta, phi, xp=np):
    return (15 / 4) * xp.cos(2 * phi + theta) + 5 / 4


def M_gg_1_2_1(sig_g):
    def func(k):
        return (1 / 4) * (
            -1 / 2 * gaussian_moment(0, (1 / 2) * k**2 * sig_g**2)
            + (3 / 2) * gaussian_moment(2, (1 / 2) * k**2 * sig_g**2)
        ) * gaussian_moment(2, (1 / 2) * k**2 * sig_g**2) + (1 / 4) * (
            -1 / 2 * gaussian_moment(2, (1 / 2) * k**2 * sig_g**2)
            + (3 / 2) * gaussian_moment(4, (1 / 2) * k**2 * sig_g**2)
        ) * gaussian_moment(
            0, (1 / 2) * k**2 * sig_g**2
        )

    return func


def N_gg_1_2_1(theta, phi, xp=np):
    return (15 / 4) * xp.cos(2 * phi - theta) + 5 / 4


def M_gg_1_2_2(sig_g):
    def func(k):
        return (
            (1 / 2)
            * (
                -1 / 2 * gaussian_moment(0, (1 / 2) * k**2 * sig_g**2)
                + (3 / 2) * gaussian_moment(2, (1 / 2) * k**2 * sig_g**2)
            )
            * (
                -1 / 2 * gaussian_moment(2, (1 / 2) * k**2 * sig_g**2)
                + (3 / 2) * gaussian_moment(4, (1 / 2) * k**2 * sig_g**2)
            )
        )

    return func


def N_gg_1_2_2(theta, phi, xp=np):
    return (
        (75 / 28) * xp.cos(2 * theta)
        + (75 / 28) * xp.cos(2 * phi - theta)
        + (75 / 28) * xp.cos(2 * phi + theta)
        - 25 / 28
    )


def M_gg_1_4_0(sig_g):
    def func(k):
        return (
            (1 / 2)
            * (
                -1 / 2 * gaussian_moment(0, (1 / 2) * k**2 * sig_g**2)
                + (3 / 2) * gaussian_moment(2, (1 / 2) * k**2 * sig_g**2)
            )
            * (
                -1 / 2 * gaussian_moment(2, (1 / 2) * k**2 * sig_g**2)
                + (3 / 2) * gaussian_moment(4, (1 / 2) * k**2 * sig_g**2)
            )
        )

    return func


def N_gg_1_4_0(theta, phi, xp=np):
    return (
        (225 / 32) * xp.cos(4 * phi)
        + (135 / 224) * xp.cos(2 * theta)
        + (225 / 112) * xp.cos(2 * phi - theta)
        + (225 / 112) * xp.cos(2 * phi + theta)
        + 135 / 112
    )


def M_gg_2_0_0(sig_g):
    def func(k):
        return (1 / 4) * gaussian_moment(2, (1 / 2) * k**2 * sig_g**2) ** 2

    return func


def N_gg_2_0_0(theta, phi, xp=np):
    return 1


def M_gg_2_0_1(sig_g):
    def func(k):
        return (1 / 4) * (
            -1 / 2 * gaussian_moment(2, (1 / 2) * k**2 * sig_g**2)
            + (3 / 2) * gaussian_moment(4, (1 / 2) * k**2 * sig_g**2)
        ) ** 2

    return func


def N_gg_2_0_1(theta, phi, xp=np):
    return (15 / 4) * xp.cos(2 * theta) + 5 / 4


def M_gg_2_2_0(sig_g):
    def func(k):
        return (
            (1 / 4)
            * (
                -1 / 2 * gaussian_moment(2, (1 / 2) * k**2 * sig_g**2)
                + (3 / 2) * gaussian_moment(4, (1 / 2) * k**2 * sig_g**2)
            )
            * gaussian_moment(2, (1 / 2) * k**2 * sig_g**2)
        )

    return func


def N_gg_2_2_0(theta, phi, xp=np):
    return (15 / 4) * xp.cos(2 * phi + theta) + 5 / 4


def M_gg_2_2_1(sig_g):
    def func(k):
        return (
            (1 / 4)
            * (
                -1 / 2 * gaussian_moment(2, (1 / 2) * k**2 * sig_g**2)
                + (3 / 2) * gaussian_moment(4, (1 / 2) * k**2 * sig_g**2)
            )
            * gaussian_moment(2, (1 / 2) * k**2 * sig_g**2)
        )

    return func


def N_gg_2_2_1(theta, phi, xp=np):
    return (15 / 4) * xp.cos(2 * phi - theta) + 5 / 4


def M_gg_2_2_2(sig_g):
    def func(k):
        return (1 / 4) * (
            -1 / 2 * gaussian_moment(2, (1 / 2) * k**2 * sig_g**2)
            + (3 / 2) * gaussian_moment(4, (1 / 2) * k**2 * sig_g**2)
        ) ** 2

    return func


def N_gg_2_2_2(theta, phi, xp=np):
    return (
        (75 / 28) * xp.cos(2 * theta)
        + (75 / 28) * xp.cos(2 * phi - theta)
        + (75 / 28) * xp.cos(2 * phi + theta)
        - 25 / 28
    )


def M_gg_2_4_0(sig_g):
    def func(k):
        return (1 / 4) * (
            -1 / 2 * gaussian_moment(2, (1 / 2) * k**2 * sig_g**2)
            + (3 / 2) * gaussian_moment(4, (1 / 2) * k**2 * sig_g**2)
        ) ** 2

    return func


def N_gg_2_4_0(theta, phi, xp=np):
    return (
        (225 / 32) * xp.cos(4 * phi)
        + (135 / 224) * xp.cos(2 * theta)
        + (225 / 112) * xp.cos(2 * phi - theta)
        + (225 / 112) * xp.cos(2 * phi + theta)
        + 135 / 112
    )


def M_gv_0_1_0(sig_g):
    def func(k):
        return (50 / 3) * gaussian_moment(0, (1 / 2) * k**2 * sig_g**2) / k

    return func


def N_gv_0_1_0(theta, phi, xp=np):
    return -3 * xp.cos(phi + (1 / 2) * theta)


def M_gv_0_1_1(sig_g):
    def func(k):
        return (
            (50 / 3)
            * (
                -1 / 2 * gaussian_moment(0, (1 / 2) * k**2 * sig_g**2)
                + (3 / 2) * gaussian_moment(2, (1 / 2) * k**2 * sig_g**2)
            )
            / k
        )

    return func


def N_gv_0_1_1(theta, phi, xp=np):
    return -9 / 2 * xp.cos(phi - 3 / 2 * theta) - 3 / 2 * xp.cos(phi + (1 / 2) * theta)


def M_gv_0_3_0(sig_g):
    def func(k):
        return (
            (50 / 3)
            * (
                -1 / 2 * gaussian_moment(0, (1 / 2) * k**2 * sig_g**2)
                + (3 / 2) * gaussian_moment(2, (1 / 2) * k**2 * sig_g**2)
            )
            / k
        )

    return func


def N_gv_0_3_0(theta, phi, xp=np):
    return (
        -9 / 8 * xp.cos(phi - 3 / 2 * theta)
        - 9 / 4 * xp.cos(phi + (1 / 2) * theta)
        - 45 / 8 * xp.cos(3 * phi - 1 / 2 * theta)
    )


def M_gv_1_1_0(sig_g):
    def func(k):
        return (50 / 3) * gaussian_moment(2, (1 / 2) * k**2 * sig_g**2) / k

    return func


def N_gv_1_1_0(theta, phi, xp=np):
    return -3 * xp.cos(phi + (1 / 2) * theta)


def M_gv_1_1_1(sig_g):
    def func(k):
        return (
            (50 / 3)
            * (
                -1 / 2 * gaussian_moment(2, (1 / 2) * k**2 * sig_g**2)
                + (3 / 2) * gaussian_moment(4, (1 / 2) * k**2 * sig_g**2)
            )
            / k
        )

    return func


def N_gv_1_1_1(theta, phi, xp=np):
    return -9 / 2 * xp.cos(phi - 3 / 2 * theta) - 3 / 2 * xp.cos(phi + (1 / 2) * theta)


def M_gv_1_3_0(sig_g):
    def func(k):
        return (
            (50 / 3)
            * (
                -1 / 2 * gaussian_moment(2, (1 / 2) * k**2 * sig_g**2)
                + (3 / 2) * gaussian_moment(4, (1 / 2) * k**2 * sig_g**2)
            )
            / k
        )

    return func


def N_gv_1_3_0(theta, phi, xp=np):
    return (
        -9 / 8 * xp.cos(phi - 3 / 2 * theta)
        - 9 / 4 * xp.cos(phi + (1 / 2) * theta)
        - 45 / 8 * xp.cos(3 * phi - 1 / 2 * theta)
    )


def M_vv_0_0_0(sig_g):
    def func(k):
        return (10000 / 9) / k**2

    return func


def N_vv_0_0_0(theta, phi, xp=np):
    return 3 * xp.cos(theta)


def M_vv_0_2_0(sig_g):
    def func(k):
        return (10000 / 9) / k**2

    return func


def N_vv_0_2_0(theta, phi, xp=np):
    return (9 / 2) * xp.cos(2 * phi) + (3 / 2) * xp.cos(theta)


dictionary_terms = {"gg": ["0", "1", "2"], "gv": ["0", "1"], "vv": ["0"]}
dictionary_lmax = {"gg": [4, 4, 4], "gv": [3, 3], "vv": [2]}
dictionary_subterms = {
    "gg_0_0": 2,
    "gg_0_1": 0,
    "gg_0_2": 3,
    "gg_0_3": 0,
    "gg_0_4": 1,
    "gg_1_0": 2,
    "gg_1_1": 0,
    "gg_1_2": 3,
    "gg_1_3": 0,
    "gg_1_4": 1,
    "gg_2_0": 2,
    "gg_2_1": 0,
    "gg_2_2": 3,
    "gg_2_3": 0,
    "gg_2_4": 1,
    "gv_0_0": 0,
    "gv_0_1": 2,
    "gv_0_2": 0,
    "gv_0_3": 1,
    "gv_1_0": 0,
    "gv_1_1": 2,
    "gv_1_2": 0,
    "gv_1_3": 1,
    "vv_0_0": 1,
    "vv_0_1": 0,
    "vv_0_2": 1,
}
multi_index_model = False
regularize_M_terms = None
