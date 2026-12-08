"""Широкосмуговий власний шум профілю за Brooks, Pope & Marcolini (NASA RP-1218, 1989).

Механізми (рівні в 1/3-октавних смугах, дБ):
  * TBL-TE: турбулентний примежовий шар на задній кромці (сторони тиску й розрідження + кут атаки/відрив);
  * LBL-VS: ламінарний примежовий шар, вихрове відривання (лише для нетурбулізованого шару);
  * TE bluntness: затуплена задня кромка;
  * Tip vortex: вихор на кінці лопаті.

Константи звірені з відкритою реалізацією OpenFAST (AeroDyn/AeroAcoustics).
Модель відкалібрована на NACA 0012 при Re_c ~ 4e4 .. 3e6: для FPV-пропелерів це межа застосовності.
"""
from __future__ import annotations

import numpy as np

STALL_ALPHA = 12.5  # град, як у BPM / OpenFAST


def _log10(x):
    return np.log10(np.maximum(x, 1e-30))


# ---------------- примежовий шар ----------------

def bl_thickness(chord, re_c, alpha_star, trip: str = "heavy"):
    """Повертає (delta_p, dstar_s, dstar_p) у метрах. alpha_star — град."""
    lr = _log10(re_c)
    a = alpha_star
    if trip == "none":
        d0 = 10 ** (1.6569 - 0.9045 * lr + 0.0596 * lr ** 2) * chord
        ds0 = 10 ** (3.0187 - 1.5397 * lr + 0.1059 * lr ** 2) * chord
    else:
        d0 = 10 ** (1.892 - 0.9045 * lr + 0.0596 * lr ** 2) * chord
        ds0 = np.where(re_c <= 0.3e6, 0.0601 * np.maximum(re_c, 1.0) ** (-0.114) * chord,
                       10 ** (3.411 - 1.5397 * lr + 0.1059 * lr ** 2) * chord)
        if trip == "light":
            d0, ds0 = 0.6 * d0, 0.6 * ds0
    delta_p = 10 ** (-0.04175 * a + 0.00106 * a ** 2) * d0
    dstar_p = 10 ** (-0.0432 * a + 0.00113 * a ** 2) * ds0
    if trip == "heavy":
        dstar_s = np.where(a <= 5.0, 10 ** (0.0679 * a),
                           np.where(a <= STALL_ALPHA, 0.381 * 10 ** (0.1516 * a), 14.296 * 10 ** (0.0258 * a))) * ds0
    else:
        dstar_s = np.where(a <= 7.5, 10 ** (0.0679 * a),
                           np.where(a <= STALL_ALPHA, 0.0162 * 10 ** (0.3066 * a), 52.42 * 10 ** (0.0258 * a))) * ds0
    return delta_p, dstar_s, dstar_p


# ---------------- директивність ----------------

def directivity_high(M, theta, phi):
    Mc = 0.8 * M
    return 2 * np.sin(theta / 2) ** 2 * np.sin(phi) ** 2 / ((1 + M * np.cos(theta)) * (1 + (M - Mc) * np.cos(theta)) ** 2)


def directivity_low(M, theta, phi):
    return (np.sin(theta) * np.sin(phi)) ** 2 / (1 + M * np.cos(theta)) ** 4


# ---------------- спектральні функції ----------------

def _amin(a):
    x = np.abs(a)
    return np.where(x <= 0.204, np.sqrt(np.maximum(67.552 - 886.788 * x ** 2, 0)) - 8.219,
                    np.where(x <= 0.244, -32.665 * x + 3.981, -142.795 * x ** 3 + 103.656 * x ** 2 - 57.757 * x + 6.006))


def _amax(a):
    x = np.abs(a)
    return np.where(x <= 0.13, np.sqrt(np.maximum(67.552 - 886.788 * x ** 2, 0)) - 8.219,
                    np.where(x <= 0.321, -15.901 * x + 1.098, -4.669 * x ** 3 + 3.491 * x ** 2 - 16.699 * x + 1.149))


def _bmin(b):
    x = np.abs(b)
    return np.where(x <= 0.13, np.sqrt(np.maximum(16.888 - 886.788 * x ** 2, 0)) - 4.109,
                    np.where(x <= 0.145, -83.607 * x + 8.138, -817.81 * x ** 3 + 355.21 * x ** 2 - 135.024 * x + 10.619))


def _bmax(b):
    x = np.abs(b)
    return np.where(x <= 0.10, np.sqrt(np.maximum(16.888 - 886.788 * x ** 2, 0)) - 4.109,
                    np.where(x <= 0.187, -31.313 * x + 1.854, -80.541 * x ** 3 + 44.174 * x ** 2 - 39.381 * x + 2.344))


def _a0(re):
    return np.where(re < 9.52e4, 0.57, np.where(re < 8.57e5, -9.57e-13 * (re - 8.57e5) ** 2 + 1.13, 1.13))


def _b0(re):
    return np.where(re < 9.52e4, 0.30, np.where(re < 8.57e5, -4.48e-13 * (re - 8.57e5) ** 2 + 0.56, 0.56))


def _A(a, re):
    a0 = _a0(re)
    ar = (20 + _amin(a0)) / (_amin(a0) - _amax(a0))
    return _amin(a) + ar * (_amax(a) - _amin(a))


def _B(b, re):
    b0 = _b0(re)
    br = (20 + _bmin(b0)) / (_bmin(b0) - _bmax(b0))
    return _bmin(b) + br * (_bmax(b) - _bmin(b))


# ---------------- механізми ----------------

def tbl_te(f, alpha_star, chord, U, L, r_obs, theta, phi, c0, nu, trip="heavy"):
    """Повертає (SPL_p, SPL_s, SPL_alpha) — масиви за частотою f."""
    M = U / c0
    re = U * chord / nu
    a = alpha_star
    _, ds_s, ds_p = bl_thickness(chord, re, a, trip)
    Dh = directivity_high(M, theta, phi)
    Dl = directivity_low(M, theta, phi)
    st1 = 0.02 * M ** (-0.6)
    st2 = st1 * (1.0 if a <= 1.333 else (10 ** (0.0054 * (a - 1.333) ** 2) if a <= STALL_ALPHA else 4.72))
    st1bar = 0.5 * (st1 + st2)
    lr = _log10(re)
    K1 = -4.31 * lr + 156.3 if re < 2.47e5 else (-9.0 * lr + 181.6 if re <= 8.0e5 else 128.5)
    r_dsp = ds_p * U / nu
    dK1 = -a * (5.29 - 1.43 * _log10(r_dsp)) if r_dsp <= 5000 else 0.0
    gamma = 27.094 * M + 3.31
    gamma0 = 23.43 * M + 4.651
    beta = 72.65 * M + 10.74
    beta0 = -34.19 * M - 13.82
    if a <= gamma0 - gamma:
        K2 = -1000.0
    elif a <= gamma0 + gamma:
        K2 = np.sqrt(max(beta ** 2 - (beta / gamma) ** 2 * (a - gamma0) ** 2, 0.0)) + beta0
    else:
        K2 = -12.0
    K2 += K1
    stall = (a >= gamma0) or (a > STALL_ALPHA)

    st_p = f * ds_p / U
    st_s = f * ds_s / U
    if not stall:
        spl_p = _A(_log10(st_p / st1), re) + K1 - 3 + 10 * _log10(ds_p * M ** 5 * Dh * L / r_obs ** 2) + dK1
        spl_s = _A(_log10(st_s / st1bar), re) + K1 - 3 + 10 * _log10(ds_s * M ** 5 * Dh * L / r_obs ** 2)
        spl_a = _B(_log10(st_s / st2), re) + K2 + 10 * _log10(ds_s * M ** 5 * Dh * L / r_obs ** 2)
    else:
        spl_p = np.full_like(f, -100.0)
        spl_s = np.full_like(f, -100.0)
        spl_a = _A(_log10(st_s / st2), 3 * re) + K2 + 10 * _log10(ds_s * M ** 5 * Dl * L / r_obs ** 2)
    return np.maximum(spl_p, -100), np.maximum(spl_s, -100), np.maximum(spl_a, -100)


def lbl_vs(f, alpha_star, chord, U, L, r_obs, theta, phi, c0, nu):
    M = U / c0
    re = U * chord / nu
    a = alpha_star
    delta_p, _, _ = bl_thickness(chord, re, a, "none")
    Dh = directivity_high(M, theta, phi)
    st1p = 0.18 if re <= 1.3e5 else (0.001756 * re ** 0.3931 if re <= 4.0e5 else 0.28)
    stpk = 10 ** (-0.04 * a) * st1p
    rc0 = 10 ** (0.215 * a + 4.978) if a <= 3.0 else 10 ** (0.120 * a + 5.263)
    d = re / rc0
    ld = np.log10(d)
    if d <= 0.3237:
        G2 = 77.852 * ld + 15.328
    elif d <= 0.5689:
        G2 = 65.188 * ld + 9.125
    elif d <= 1.7579:
        G2 = -114.052 * ld ** 2
    elif d <= 3.0889:
        G2 = -65.188 * ld + 9.125
    else:
        G2 = -77.852 * ld + 15.328
    G3 = 171.04 - 3.03 * a
    e = (f * delta_p / U) / stpk
    le = _log10(e)
    G1 = np.where(e <= 0.5974, 39.8 * le - 11.12,
         np.where(e <= 0.8545, 98.409 * le + 2.0,
         np.where(e <= 1.17, -5.076 + np.sqrt(np.maximum(2.484 - 506.25 * le ** 2, 0)),
         np.where(e <= 1.674, -98.409 * le + 2.0, -39.8 * le - 11.12))))
    return np.maximum(G1 + G2 + G3 + 10 * _log10(delta_p * M ** 5 * Dh * L / r_obs ** 2), -100)


def _g5(hd, eta):
    mu = 0.1211 if hd < 0.25 else (-0.2175 * hd + 0.1755 if hd <= 0.62 else (-0.0308 * hd + 0.0596 if hd < 1.15 else 0.0242))
    if hd <= 0.02:
        m = 0.0
    elif hd < 0.5:
        m = 68.724 * hd - 1.35
    elif hd <= 0.62:
        m = 308.475 * hd - 121.23
    elif hd <= 1.15:
        m = 224.811 * hd - 69.354
    elif hd < 1.2:
        m = 1583.28 * hd - 1631.592
    else:
        m = 268.344
    m = max(m, 0.0)
    eta0 = -np.sqrt(m * m * mu ** 4 / (6.25 + m * m * mu * mu))
    k = 2.5 * np.sqrt(max(1 - (eta0 / mu) ** 2, 0)) - 2.5 - m * eta0
    return np.where(eta <= eta0, m * eta + k,
           np.where(eta <= 0, 2.5 * np.sqrt(np.maximum(1 - (eta / mu) ** 2, 0)) - 2.5,
           np.where(eta <= 0.03615995, np.sqrt(np.maximum(1.5625 - 1194.99 * eta ** 2, 0)) - 1.25,
                    -155.543 * eta + 4.375)))


def bluntness(f, alpha_star, chord, U, L, r_obs, theta, phi, c0, nu, h, psi_deg, trip="heavy"):
    if h <= 0:
        return np.full_like(f, -100.0)
    M = U / c0
    re = U * chord / nu
    _, ds_s, ds_p = bl_thickness(chord, re, alpha_star, trip)
    hd = h / (0.5 * (ds_s + ds_p))
    Dh = directivity_high(M, theta, phi)
    if hd >= 0.2:
        stpk = (0.212 - 0.0045 * psi_deg) / (1 + 0.235 / hd - 0.0132 / hd ** 2)
    else:
        stpk = 0.1 * hd + 0.095 - 0.00243 * psi_deg
    G4 = 17.5 * np.log10(hd) + 157.5 - 1.114 * psi_deg if hd <= 5 else 169.7 - 1.114 * psi_deg
    eta = _log10((f * h / U) / stpk)
    g514 = _g5(hd, eta)
    hdp = 6.724 * hd ** 2 - 4.019 * hd + 1.107
    g50 = _g5(hdp, eta)
    G5 = np.minimum(g50 + 0.0714 * psi_deg * (g514 - g50), 0.0)
    return np.maximum(G4 + G5 + 10 * _log10(h * M ** 5.5 * Dh * L / r_obs ** 2), -100)


def tip_vortex(f, alpha_tip, chord, U, r_obs, theta, phi, c0, round_tip=True):
    a = abs(alpha_tip)
    if a == 0:
        return np.full_like(f, -100.0)
    M = U / c0
    Dh = directivity_high(M, theta, phi)
    if round_tip:
        ell = 0.008 * a * chord
    else:
        ell = (0.023 + 0.0169 * a) * chord if a <= 2 else (0.0378 + 0.0095 * a) * chord
    Mm = (1 + 0.036 * a) * M
    Um = Mm * c0
    st = f * ell / Um
    return np.maximum(126 - 30.5 * (_log10(st) + 0.3) ** 2 + 10 * _log10(M * M * Mm ** 3 * ell ** 2 * Dh / r_obs ** 2), -100)
