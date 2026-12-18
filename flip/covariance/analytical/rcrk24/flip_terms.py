import numpy as np
from scipy.special import erf


exact = False


def M_vv_0_0_0():
    def func(k):
        return (10000 / 9) / k**2

    return func


def N_vv_0_0_0(theta, phi, xp=np):
    return 3 * xp.cos(theta)


def M_vv_0_2_0():
    def func(k):
        return (10000 / 9) / k**2

    return func


def N_vv_0_2_0(theta, phi, xp=np):
    return (9 / 2) * xp.cos(2 * phi) + (3 / 2) * xp.cos(theta)


dictionary_terms = {"vv": ["0"]}
dictionary_lmax = {"vv": [2]}
dictionary_subterms = {"vv_0_0": 1, "vv_0_1": 0, "vv_0_2": 1}
multi_index_model = False
regularize_M_terms = None
