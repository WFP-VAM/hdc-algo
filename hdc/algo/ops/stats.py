"""Numba accelerated statistical funtions."""

from math import erf, exp, log, pi, sin, sqrt

import numpy as np

try:
    import bottleneck as bn  # type: ignore[import-not-found]
    import scipy.special as sc
except ImportError as exc:
    raise RuntimeError("bottleneck and scipy are required for this module") from exc

from numba import guvectorize, njit

from ..vendor.numba_scipy import _init_extension
from ._helper import lazycompile

_init_extension()


@njit
def brentq(xa, xb, s):
    """
    Root finding optimization using Brent's method.

    adapted from:

    https://github.com/scipy/scipy/blob/f2ef65dc7f00672496d7de6154744fee55ef95e9/scipy/optimize/Zeros/brentq.c#L37
    Copyright (c) 2001-2002 Enthought, Inc.  2003-2019, SciPy Developers.
    All rights reserved.
    """
    xpre = xa
    xcur = xb
    xblk = 0.0
    fblk = 0.0
    spre = 0.0
    scur = 0.0
    maxiter = 100
    xtol = 2e-12
    rtol = 8.881784197001252e-16

    func = lambda a: log(a) - sc.digamma(a) - s  # noqa: E731

    fpre = func(xpre)
    fcur = func(xcur)

    if (fpre * fcur) > 0:
        return 0.0

    if fpre == 0:
        return xpre

    if fcur == 0:
        return xcur

    iterations = 0

    for _ in range(maxiter):
        iterations += 1

        if (fpre * fcur) < 0:
            xblk = xpre
            fblk = fpre
            spre = scur = xcur - xpre

        if abs(fblk) < abs(fcur):
            xpre, xcur = xcur, xblk
            xblk = xpre

            fpre, fcur = fcur, fblk
            fblk = fpre

        delta = (xtol + rtol * abs(xcur)) / 2
        sbis = (xblk - xcur) / 2

        if fcur == 0 or (abs(sbis) < delta):
            return xcur

        if (abs(spre) > delta) and (abs(fcur) < abs(fpre)):
            if xpre == xblk:
                # interpolate
                stry = -fcur * (xcur - xpre) / (fcur - fpre)
            else:
                # extrapolate
                dpre = (fpre - fcur) / (xpre - xcur)
                dblk = (fblk - fcur) / (xblk - xcur)
                stry = -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre))

            if (2 * abs(stry)) < min(abs(spre), 3 * abs(sbis) - delta):
                # good short step
                spre = scur
                scur = stry
            else:
                # bisect
                spre = sbis
                scur = sbis

        else:
            # bisect
            spre = sbis
            scur = sbis

        xpre = xcur
        fpre = fcur

        if abs(scur) > delta:
            xcur += scur
        else:
            xcur += delta if sbis > 0 else -delta

        fcur = func(xcur)

    return xcur


@njit
def gammafit(x):
    # pylint: disable=line-too-long
    """
    Calculate gamma distribution parameters for timeseries.

    Adapted from:
    https://github.com/scipy/scipy/blob/f2ef65dc7f00672496d7de6154744fee55ef95e9/scipy/stats/_continuous_distns.py#L2554
    Copyright (c) 2001-2002 Enthought, Inc.  2003-2019, SciPy Developers.
    All rights reserved.
    """
    n = 0
    xts = 0.0
    logs = 0.0

    for xx in x:
        if xx > 0:
            xts += xx
            logs += log(xx)
            n += 1

    if n == 0:
        return (0, 0)

    xtsbar = xts / n
    s = log(xtsbar) - (logs / n)

    if s == 0:
        return (0, 0)

    a_est = (3 - s + sqrt((s - 3) ** 2 + 24 * s)) / (12 * s)
    xa = a_est * (1 - 0.4)
    xb = a_est * (1 + 0.4)
    a = brentq(xa, xb, s)
    if a == 0:
        return (0, 0)

    b = xtsbar / a

    return (a, b)


@njit
def gammastd(x, nodata, cal_start, cal_stop, a=0, b=0):
    """Calculate a standardized index for observations based on fitted gamma distribution.

    The standardized index are anomalies relative to a variable's statistics
    based on a fitted gamma distribution.

    Args:
        x: observations as 1-d array
        cal_start: start index for values of x used to perform gammafit
        cal_stop: end index for values of x used to perform gammafit
        a: override for alpha parameter of gamma distribution (only together with beta)
        b: override for beta parameter of gamma distribution (only together with alpha)
    """
    t = len(x)

    n_zero = 0
    n_valid = 0

    for val in x:
        if val == nodata:
            continue
        if val == 0:
            n_zero += 1
        if val >= 0:
            n_valid += 1

    p_zero = n_zero / n_valid

    if p_zero > 0.9:  # noqa: PLR2004
        return np.full_like(x, nodata, dtype="float64")

    if (a == 0) and (b == 0):
        alpha, beta = gammafit(x[cal_start:cal_stop])
    else:
        alpha, beta = (a, b)

    if alpha == 0 or beta == 0:
        return np.full_like(x, nodata, dtype="float64")

    y = np.full(t, nodata, dtype="float64")  # type: ignore

    for ix in range(t):
        if x[ix] == nodata:
            continue

        if x[ix] >= 0:
            y[ix] = p_zero + (
                (1 - p_zero) * sc.gammainc(alpha, x[ix] / beta)  # pylint: disable=no-member
            )
            y[ix] = sc.ndtri(y[ix])

    return y


@njit
def gammastd_yxt(
    x,
    nodata,
    cal_start=None,
    cal_stop=None,
):
    """Calculate `gammastd` on 3d y,x,t array.

    The function `gammastd` is applied over 3d each row and column
    of the array with the assumption the time dimension is the last one.
    The outputs are scaled by 1000 and cast to in16.
    """
    r, c, t = x.shape

    if cal_start is None:
        cal_start = 0

    if cal_stop is None:
        cal_stop = t

    y = np.full_like(x, nodata, dtype="int16")

    for ri in range(r):
        for ci in range(c):
            xt = x[ri, ci, :]
            if (xt != nodata).sum() == 0:
                y[ri, ci, :] = nodata
                continue
            s = gammastd(xt, nodata, cal_start, cal_stop)
            if (s != nodata).sum() > 0:
                for ti in range(t):
                    if s[ti] == nodata:
                        continue
                    s[ti] = s[ti] * 1000
                np.round(s, 0, s)
                y[ri, ci, :] = s[:]

    return y


@lazycompile(
    guvectorize(
        [
            "(int16[:], int16[:], float64, float64, int16[:, :], int16[:])",
            "(float32[:], int16[:], float64, float64, int16[:, :], int16[:])",
        ],
        "(n),(m),(),(),(o, p) -> (n)",
    )
)
def gammastd_grp(xx, groups, num_groups, nodata, cal_indices, yy):
    """Calculate the gammastd for specific groups.

    This calculates gammastd across xx for indivual groups
    defined in `groups`. These need to be in ascending order from
    0 to num_groups - 1.

    `cal_indices` is an array of shape (num_groups, 2) where each row
    contains the start and end index for the calibration period for each group.
    """
    for grp in range(num_groups):
        grp_ix = groups == grp

        cal_start = cal_indices[grp, 0]
        cal_stop = cal_indices[grp, 1]

        pix = xx[grp_ix]
        if (pix != nodata).sum() == 0:
            yy[grp_ix] = nodata
            continue
        res = gammastd(pix, nodata, cal_start, cal_stop)
        if (res != nodata).sum() > 0:
            valid_ix = res != nodata
            res[valid_ix] = res[valid_ix] * 1000
            np.round(res, 0, res)
        yy[grp_ix] = res[:]


@lazycompile(
    guvectorize(
        [
            "(int16[:], float64, float32[:], float32[:], int16[:], int16[:])",
            "(float32[:], float64, float32[:], float32[:], int16[:], int16[:])",
            "(float64[:], float64, float32[:], float32[:], int16[:], int16[:])",
        ],
        "(n),() -> (),(),(),()",
    )
)
def spi_fit(xx, nodata, alpha, beta, n0, n):
    """Fit the SPI gamma parameters along the last axis, for use with `spi_apply`.

    Returns `alpha` and `beta` fitted on the values above 0, the number of zeros `n0`
    and the number of valid values `n`. NaN, `nodata` and negative values are skipped.
    A failed fit sets `alpha` and `beta` to `nodata` and keeps the counts. There is no
    minimum number of values above 0: check `n - n0`.
    """
    wet = np.empty(xx.size, dtype="float64")
    n_wet = 0
    n_zero = 0
    for x in xx:
        if x == nodata:
            continue
        if x > 0:
            wet[n_wet] = x
            n_wet += 1
        elif x == 0:
            n_zero += 1

    n0[0] = n_zero
    n[0] = n_zero + n_wet
    alpha[0] = beta[0] = nodata

    wet = wet[:n_wet]
    # gammafit only fails on identical values if its logs cancel exactly
    if n_wet == 0 or wet.min() == wet.max():
        return

    a, b = gammafit(wet)
    if 0 < a < np.inf and 0 < b < np.inf:
        alpha[0] = a
        beta[0] = b


@lazycompile(
    guvectorize(
        ["(float64, float64, float64, float64, float64, float64, boolean, float32[:])"],
        "(),(),(),(),(),(),() -> ()",
    )
)
def spi_apply(x, alpha, beta, n0, n, nodata, center, yy):
    """Calculate the SPI of `x` from the parameters returned by `spi_fit`.

    The share of zeros is `n0 / n`, which is also the probability of 0. With `center`
    the share is `n0 / (n + 1)` and the probability of 0 is `(n0 + 1) / (2 * (n + 1))`
    (Stagge et al. 2015, doi:10.1002/joc.4267).

    The SPI is neither scaled nor clipped: it is `-inf` or `inf` where the probability
    is 0 or 1, such as for 0 without `center` if `n0` is 0. Missing `x` (NaN, `nodata`
    or negative) and invalid parameters give `nodata`.
    """
    yy[0] = nodata
    if nodata in (x, alpha, beta):
        return
    # negated so that NaN fails as well
    if not (x >= 0 and alpha > 0 and beta > 0 and n > 0 and n0 >= 0):
        return

    if x == 0 and center:
        yy[0] = sc.ndtri((n0 + 1) / (2 * (n + 1)))
        return

    q = n0 / (n + 1) if center else n0 / n
    yy[0] = sc.ndtri(q + (1 - q) * sc.gammainc(alpha, x / beta))


@njit
def lmoments_ub(x):
    """Calculate L-moments `l1`, `l2` and L-skewness `t3` from unbiased PWMs (Hosking 1986).

    `x` must be sorted ascending, with at least 3 values.
    """
    n = x.size
    b0 = 0.0
    b1 = 0.0
    b2 = 0.0
    for j in range(n):
        b0 += x[j]
        b1 += x[j] * j / (n - 1)
        b2 += x[j] * j * (j - 1) / ((n - 1) * (n - 2))
    b0 /= n
    b1 /= n
    b2 /= n

    l2 = 2 * b1 - b0
    l3 = 6 * b2 - 6 * b1 + b0
    if l2 <= 0:
        return b0, l2, 0.0
    return b0, l2, l3 / l2


@njit
def glo_fit(x):
    """Fit the generalized logistic distribution to `x` with unbiased PWMs.

    Equivalent to `lmom::pelglo` on unbiased L-moments, as used by the R SPEI package.
    For `k < 0` this is the 3-parameter log-logistic of Vicente-Serrano et al. (2010).
    Returns `(xi, alpha, k)`, with `alpha == 0` if the fit is degenerate.
    """
    xs = np.sort(x)
    l1, l2, t3 = lmoments_ub(xs)
    if l2 <= 0 or abs(t3) >= 1:
        return 0.0, 0.0, 0.0

    k = -t3
    if abs(k) <= 1e-6:  # noqa: PLR2004
        return l1, l2, 0.0

    kk = k * pi / sin(k * pi)
    alpha = l2 / kk
    return l1 - alpha * (1 - kk) / k, alpha, k


@njit
def glo_cdf(x, xi, alpha, k):
    """Generalized logistic CDF, `0` or `1` outside the support (as `lmom::cdfglo`)."""
    y = (x - xi) / alpha
    if k != 0:
        arg = 1 - k * y
        if arg <= 0:
            return 0.0 if k < 0 else 1.0
        y = -log(arg) / k
    return 1 / (1 + exp(-y))


@njit
def glo_fit_nd(x, nodata):
    """Apply `glo_fit` to the valid values of `x`, skipping NaN and `nodata`.

    Returns `(xi, alpha, k, n)` with the number of valid values `n`. `alpha` is `0` if
    the fit is degenerate or `n` is below 4.
    """
    valid = np.empty(x.size, dtype="float64")
    n = 0
    for v in x:
        if v != nodata and not np.isnan(v):
            valid[n] = v
            n += 1

    if n < 4:  # noqa: PLR2004
        return 0.0, 0.0, 0.0, n

    xi, alpha, k = glo_fit(valid[:n])
    return xi, alpha, k, n


@njit
def glo_z(x, xi, alpha, k, nodata):
    """Calculate the standard normal quantile of the generalized logistic CDF of `x`.

    Missing `x` (NaN or `nodata`) gives `nodata`, values outside the support `-inf` or `inf`.
    """
    if x == nodata or np.isnan(x):
        return nodata
    return sc.ndtri(glo_cdf(x, xi, alpha, k))


@njit
def glostd(x, nodata, cal_start, cal_stop):
    """Calculate a standardized index from a fitted generalized logistic distribution.

    Basis of the SPEI. The distribution is fitted on the valid values of
    `x[cal_start:cal_stop]`. Values outside the fitted support (CDF of 0 or 1)
    and all values of series with a degenerate fit or fewer than 4 valid
    calibration values are set to `nodata`.
    """
    y = np.full(x.size, nodata, dtype="float64")

    xi, alpha, k, _ = glo_fit_nd(x[cal_start:cal_stop], nodata)
    if alpha == 0:
        return y

    for ix in range(x.size):
        z = glo_z(float(x[ix]), xi, alpha, k, float(nodata))
        # np.isfinite would raise a RuntimeWarning for inf
        if abs(z) < np.inf:
            y[ix] = z

    return y


@lazycompile(
    guvectorize(
        [
            "(float32[:], float64, int64, int64, int16[:])",
            "(float64[:], float64, int64, int64, int16[:])",
            "(int16[:], float64, int64, int64, int16[:])",
        ],
        "(n),(),(),() -> (n)",
    )
)
def glostd_gu(xx, nodata, cal_start, cal_stop, yy):
    """Calculate `glostd` along the last axis, scaled by 1000 and cast to int16."""
    res = glostd(xx, nodata, cal_start, cal_stop)
    for ix in range(xx.size):
        yy[ix] = nodata if res[ix] == nodata else round(res[ix] * 1000)


@lazycompile(
    guvectorize(
        [
            "(float32[:], int16[:], int64, float64, int16[:, :], int16[:])",
            "(float64[:], int16[:], int64, float64, int16[:, :], int16[:])",
            "(int16[:], int16[:], int64, float64, int16[:, :], int16[:])",
        ],
        "(n),(m),(),(),(o, p) -> (n)",
    )
)
def glostd_grp(xx, groups, num_groups, nodata, cal_indices, yy):
    """Calculate `glostd` for each group, scaled by 1000 and cast to int16.

    `groups` need to be in ascending order from 0 to `num_groups - 1`. `cal_indices`
    has shape `(num_groups, 2)` with the calibration start and stop index per group,
    relative to the group's own values.
    """
    for grp in range(num_groups):
        grp_ix = np.where(groups == grp)[0]
        res = glostd(xx[grp_ix], nodata, cal_indices[grp, 0], cal_indices[grp, 1])
        for jj in range(grp_ix.size):
            yy[grp_ix[jj]] = nodata if res[jj] == nodata else round(res[jj] * 1000)


@lazycompile(
    guvectorize(
        [
            "(int16[:], float64, float32[:], float32[:], float32[:], int16[:])",
            "(float32[:], float64, float32[:], float32[:], float32[:], int16[:])",
            "(float64[:], float64, float32[:], float32[:], float32[:], int16[:])",
        ],
        "(n),() -> (),(),(),()",
    )
)
def spei_fit(xx, nodata, xi, alpha, kappa, n):
    """Fit the SPEI parameters along the last axis, for use with `spei_apply`.

    Returns the generalized logistic parameters `xi`, `alpha` and `kappa` and the number
    of valid values `n`. NaN and `nodata` are skipped, negative values are valid. A failed
    fit (identical values, degenerate, or `n` below 4) sets the parameters to `nodata` and keeps `n`.
    """
    xi[0] = alpha[0] = kappa[0] = nodata
    loc, scale, shape, n[0] = glo_fit_nd(xx, nodata)

    lo, hi = np.inf, -np.inf
    for x in xx:
        if x != nodata and not np.isnan(x):
            lo = min(lo, x)
            hi = max(hi, x)
    # glo_fit only fails on identical values if its L-moments cancel exactly
    if lo == hi:
        return

    # inf in the input gives a NaN scale
    if 0 < scale < np.inf:
        xi[0] = loc
        alpha[0] = scale
        kappa[0] = shape


@lazycompile(
    guvectorize(
        ["(float64, float64, float64, float64, float64, float32[:])"],
        "(),(),(),(),() -> ()",
    )
)
def spei_apply(x, xi, alpha, kappa, nodata, yy):
    """Calculate the SPEI of `x` from the parameters returned by `spei_fit`.

    The SPEI is neither scaled nor clipped: it is `-inf` or `inf` where the CDF is 0 or 1.
    Missing `x` (NaN or `nodata`) and invalid parameters give `nodata`.
    """
    yy[0] = nodata
    # kappa is within [-1, 1], so this also catches a nodata that differs from the fit's
    if alpha != nodata and alpha > 0 and abs(kappa) <= 1 and not np.isnan(xi):
        yy[0] = glo_z(x, xi, alpha, kappa, nodata)


@njit
def mk_score(x):
    """Calculate MK score (S) and Kendall's Tau.

    https://vsp.pnnl.gov/help/vsample/design_trend_mann_kendall.htm

    Hussain et al., (2019). pyMannKendall:
    a python package for non parametric Mann Kendall family of trend tests..
    Journal of Open Source Software, 4(39), 1556, https://doi.org/10.21105/joss.01556
    """
    n = len(x)
    _s1 = 0
    _s2 = 0

    for k in range(0, n - 1):
        for kk in range(k + 1, n):
            if x[kk] > x[k]:
                _s1 += 1
            if x[kk] < x[k]:
                _s2 += 1

    s = _s1 - _s2
    tau = s / (0.5 * n * (n - 1))
    return s, tau


@njit
def mk_variance_s(x):
    """Mann-Kendall's variance S.

    https://vsp.pnnl.gov/help/vsample/design_trend_mann_kendall.htm

    Hussain et al., (2019). pyMannKendall:
    a python package for non parametric Mann Kendall family of trend tests..
    Journal of Open Source Software, 4(39), 1556, https://doi.org/10.21105/joss.01556
    """
    xu = np.unique(x)
    n = len(x)

    if len(xu) == n:
        return (n * (n - 1) * (2 * n + 5)) / 18

    tp = 0
    for i in range(len(xu)):  # pylint: disable=consider-using-enumerate
        _tp = 0
        for ii in range(n):
            if xu[i] == x[ii]:
                _tp += 1

        tp += _tp * (_tp - 1) * (2 * _tp + 5)

    return ((n * (n - 1) * (2 * n + 5)) - tp) / 18


@njit
def mk_z_score(s, vs):
    """Calculate Mann-Kendall's Z (MKZ).

    https://vsp.pnnl.gov/help/vsample/design_trend_mann_kendall.htm

    Hussain et al., (2019). pyMannKendall:
    a python package for non parametric Mann Kendall family of trend tests..
    Journal of Open Source Software, 4(39), 1556, https://doi.org/10.21105/joss.01556
    """
    if s > 0:
        return (s - 1) / sqrt(vs)

    if s < 0:
        return (s + 1) / sqrt(vs)

    return 0


@njit
def mk_p_value(z, alpha=0.05):
    """Calculate Mann-Kendall's p value and significance.

    https://vsp.pnnl.gov/help/vsample/design_trend_mann_kendall.htm

    Hussain et al., (2019). pyMannKendall:
    a python package for non parametric Mann Kendall family of trend tests..
    Journal of Open Source Software, 4(39), 1556, https://doi.org/10.21105/joss.01556
    """
    p = 2 * (1 - (0.5 * (1.0 + erf(abs(z) * sqrt(0.5)))))
    h = int(abs(z) > sc.ndtri(1 - alpha / 2))

    return p, h


@njit
def mk_sens_slope(x):
    """Calculate Sen's slope and intercept for Mann-Kendall test.

    Hussain et al., (2019). pyMannKendall:
    a python package for non parametric Mann Kendall family of trend tests..
    Journal of Open Source Software, 4(39), 1556, https://doi.org/10.21105/joss.01556
    """
    ix = 0
    n = x.size
    nd = int(n * (n - 1) / 2)
    d = np.ones(nd)
    for i in range(n - 1):
        for j in range(i + 1, n):
            d[ix] = (x[j] - x[i]) / (j - i)
            ix += 1

    slope = np.nanmedian(d)
    intercept = np.nanmedian(x) - (n - 1) / 2 * slope

    return slope, intercept


@njit
def mann_kendall_trend_yxt(x):
    """Calculate Mann-Kendall trend over y, x, t array.

    This function calculates MK trend for each pixel over a
    3-d y, x, t array and returns an array of shape (y, x, 4)
    containing Kendall's Tau, P value, Sen's slope and a trend indicator
    in the last array dimension.
    The trend indicator can be -1, 0 or +1 and signifies a significand decresing trend,
    no (significant) trend or a significant upward trend, respectively.
    """
    ys, xs, ts = x.shape

    r = np.zeros(shape=(ys, xs, 4), dtype="float32")

    for yix in range(ys):
        for xix in range(xs):
            s, tau = mk_score(x[yix, xix, 0:ts])
            sv = mk_variance_s(x[yix, xix, 0:ts])
            z = mk_z_score(s, sv)
            p, h = mk_p_value(z)
            slope, _ = mk_sens_slope(x[yix, xix, 0:ts])

            trend = 0
            if h:
                if z > 0:
                    trend = 1
                if z < 0:
                    trend = -1

            r[yix, xix, 0] = tau
            r[yix, xix, 1] = p
            r[yix, xix, 2] = slope
            r[yix, xix, 3] = trend

    return r


@njit
def mann_kendall_trend_1d(x):
    """Caluclate Mann-Kendall trend metric on 1-d array.

    This function calculates MK tend metrics
    (Kendall's Tau, P value, Sen's slope and a trend indicator).
    The trend indicator can be -1, 0 or +1 and signifies a significand decresing trend,
    no (significant) trend or a significant upward trend, respectively.
    """
    s, tau = mk_score(x)
    sv = mk_variance_s(x)
    z = mk_z_score(s, sv)
    p, h = mk_p_value(z)
    slope, _ = mk_sens_slope(x)

    if not h:
        return tau, p, slope, 0

    if z > 0:
        trend = 1
    elif z < 0:
        trend = -1
    else:
        trend = 0

    return tau, p, slope, trend


@lazycompile(
    guvectorize(
        [
            "(int16[:], float64, float32[:], float32[:], float32[:], int8[:])",
            "(float32[:], float64, float32[:], float32[:], float32[:], int8[:])",
        ],
        "(n),() -> (),(),(),()",
        nopython=True,
    )
)
def _mann_kendall_trend_gu_nd(x, nodata, tau, p, slope, trend):
    """Guvectorize wrapper for mann_kendall_trend_1d with nodata."""
    if (x != nodata).any():
        tau[0], p[0], slope[0], trend[0] = mann_kendall_trend_1d(x)

    else:
        tau[0] = nodata
        p[0] = nodata
        slope[0] = nodata
        trend[0] = -2


@lazycompile(
    guvectorize(
        [
            "(int16[:], float32[:], float32[:], float32[:], int8[:])",
            "(float32[:], float32[:], float32[:], float32[:], int8[:])",
        ],
        "(n) -> (),(),(),()",
        nopython=True,
    )
)
def _mann_kendall_trend_gu(x, tau, p, slope, trend):
    """Guvectorize wrapper for mann_kendall_trend_1d."""
    tau[0], p[0], slope[0], trend[0] = mann_kendall_trend_1d(x)


@lazycompile(
    guvectorize(
        [
            "(float32[:], int16[:], float64, float64, float32[:])",
            "(int16[:], int16[:], float64, float64, float32[:])",
            "(int32[:], int16[:], float64, float64, float32[:])",
            "(int64[:], int16[:], float64, float64, float32[:])",
        ],
        "(n),(m),(),() -> (n)",
    )
)
def mean_grp(xx, groups, num_groups, nodata, yy):
    """Calculate grouped mean."""
    for grp in range(num_groups):
        grp_ix = groups == grp
        pix = xx[grp_ix]
        n = 0
        for pixv in pix:
            if pixv == nodata:
                continue
            if n == 0:
                avg = pixv
            else:
                avg += pixv
            n += 1
        if n == 0:
            avg = nodata
        else:
            avg = avg / n

        yy[grp_ix] = avg


@lazycompile(
    guvectorize(
        [
            "(float32[:], float64, float64, float32[:])",
            "(int16[:], float64, float64, float32[:])",
            "(int64[:], float64, float64, float32[:])",
        ],
        "(n),(),() -> (n)",
    )
)
def rolling_sum(xx, window_size, nodata, yy):
    """Calculate moving window sum over specified size."""
    n = xx.size
    yy[:] = 0
    for ii in range(n):
        if ii - window_size + 1 < 0:
            yy[ii] = nodata
            continue

        for jj in range(ii - window_size + 1, ii + 1):
            if xx[jj] == nodata:
                yy[ii] = nodata
                break
            yy[ii] += xx[jj]


def percentileofscores(x, axis: int = 0) -> np.ndarray:
    """Calculate percentile of scores.

    Calculates the percentiles of scores based on the rank data.
    Note: this differs from scipy.stats.percentilesofscore

    Args:
        x: array of scores
        axis: axis to calculate percentiles along

    Returns
    -------
        array of percentiles
    """
    if axis > x.ndim - 1:
        raise ValueError(f"Axis {axis} is out of bounds for array with {x.ndim} dimensions")

    return (bn.nanrankdata(x, axis) - 1 / 3) / (x.shape[axis] + 1 / 3)


def apply_logit(x: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
    """Apply logit transformation to array.

    This is a wrapper around the scipy.special.logit function.

    Args:
        x: array to apply logit transformation to

    Returns
    -------
        array of logit transformed values
    """
    return sc.logit(x, out)


def apply_invlogit(x: np.ndarray) -> np.ndarray:
    """Apply inverse logit transformation to array.

    This is a wrapper around the scipy.special.expit function.

    Args:
        x: array to apply inverse logit transformation to

    Returns
    -------
        array of inverse logit transformed values
    """
    return sc.expit(x)
