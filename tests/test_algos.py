"""Tests for pixel alogrithms"""

# pylint: disable=no-name-in-module,redefined-outer-name,no-value-for-parameter
# pyright: reportGeneralTypeIssues=false
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from hdc.algo.ops import (
    autocorr,
    autocorr_1d,
    autocorr_tyx,
    lroo,
    ws2dgu,
    ws2doptv,
    ws2doptvp,
    ws2doptvplc,
    ws2dpgu,
    ws2dwcv,
    ws2dwcvp,
)
from hdc.algo.ops.stats import (
    apply_invlogit,
    apply_logit,
    brentq,
    gammafit,
    gammastd,
    gammastd_grp,
    gammastd_yxt,
    glo_cdf,
    glo_fit,
    glostd,
    glostd_grp,
    glostd_gu,
    lmoments_ub,
    mann_kendall_trend_1d,
    mean_grp,
    mk_p_value,
    mk_score,
    mk_sens_slope,
    mk_variance_s,
    mk_z_score,
    percentileofscores,
    rolling_sum,
    spei_apply,
    spei_fit,
    spi_apply,
    spi_fit,
)


@pytest.fixture
def ts():
    """Testdata"""
    np.random.seed(42)
    x = np.random.gamma(1, size=10)
    return x


def test_lroo(ts):
    x_lroo = lroo(np.array((ts > 0.9) * 1, dtype="uint8"))
    assert x_lroo == 3


def pearson_reference(X, Y):
    return ((X - X.mean()) * (Y - Y.mean())).mean() / (X.std() * Y.std())


def autocorr_1d_reference(x, nodata=None):
    if nodata is not None:
        _x = x.astype("float64")
        _x[x == nodata] = np.nan
        x = _x

    X = x[:-1]
    Y = x[1:]
    if np.isnan(x).any():
        X, Y = X.copy(), Y.copy()
        X[np.isnan(X)] = np.nanmean(X)
        Y[np.isnan(Y)] = np.nanmean(Y)

    return pearson_reference(X, Y)


def test_autocorr(ts):
    ac = autocorr(ts.reshape(1, 1, -1))
    np.testing.assert_almost_equal(ac, 0.00398337)

    np.testing.assert_almost_equal(autocorr_1d.py_func(ts), 0.00398337)
    np.testing.assert_almost_equal(autocorr_1d_reference(ts), 0.00398337)
    np.testing.assert_almost_equal(autocorr_tyx(ts.reshape(-1, 1, 1)), 0.00398337)


def test_autocorr_nodata(ts_ndvi):
    nodata, ts = ts_ndvi
    rr = autocorr_1d.py_func(ts, nodata)
    rr_ref = autocorr_1d_reference(ts, nodata)
    assert rr == pytest.approx(rr_ref, rel=1e-3)


def test_brentq():
    x = brentq.py_func(xa=0.6446262296476516, xb=1.5041278691778537, s=0.5278852360624721)
    assert x == pytest.approx(1.083449238500003)


def test_gammafit(ts):
    parameters = gammafit.py_func(ts)
    assert parameters == pytest.approx((1.083449238500003, 0.9478709674697126))


def test_gammastd_yxt(ts):
    xspi = gammastd_yxt.py_func(ts.reshape(1, 1, -1), -9999)
    assert xspi.shape == (1, 1, 10)
    np.testing.assert_array_equal(
        xspi[0, 0, :],
        [-382.0, 1654.0, 588.0, 207.0, -1097.0, -1098.0, -1677.0, 1094.0, 213.0, 514.0],
    )


def test_gammastd(ts):
    xspi = gammastd.py_func(ts, -9999, 0, 10)

    np.testing.assert_array_equal(
        (xspi * 1000).round(),
        [-382.0, 1654.0, 588.0, 207.0, -1097.0, -1098.0, -1677.0, 1094.0, 213.0, 514.0],
    )


def test_gammastd_nodata(ts):
    nodata = -9999.0
    ts[2] = nodata
    xspi = gammastd.py_func(ts, nodata, 0, 10)
    valid_ix = xspi != nodata
    xspi[valid_ix] = xspi[valid_ix] * 1000

    np.testing.assert_array_equal(
        xspi.round(),
        [
            -312.0,
            1655.0,
            nodata,
            257.0,
            -1001.0,
            -1001.0,
            -1560.0,
            1113.0,
            263.0,
            554.0,
        ],
    )


def test_gammastd_nofit(ts):
    xspi = gammastd.py_func(ts, -9999, 0, len(ts), a=1, b=2)
    np.testing.assert_array_equal(
        (xspi * 1000).round(),
        [
            -809.0,
            765.0,
            -44.0,
            -341.0,
            -1396.0,
            -1396.0,
            -1889.0,
            343.0,
            -336.0,
            -101.0,
        ],
    )


def test_gammastd_selfit(ts):
    xspi = gammastd_yxt.py_func(ts.reshape(1, 1, -1), -9999, cal_start=0, cal_stop=3)
    assert xspi.shape == (1, 1, 10)
    np.testing.assert_array_equal(
        xspi[0, 0, :],
        [
            -1211.0,
            1236.0,
            -32.0,
            -492.0,
            -2099.0,
            -2099.0,
            -2833.0,
            572.0,
            -484.0,
            -120.0,
        ],
    )


def test_gammastd_selfit_2(ts):
    cal_start = 2
    cal_stop = 8
    nodata = -9999
    a, b = gammafit.py_func(ts[cal_start:cal_stop])
    xspi_ref = gammastd.py_func(ts, nodata, cal_start=cal_start, cal_stop=cal_stop, a=a, b=b)
    xspi = gammastd.py_func(ts, nodata, cal_start=cal_start, cal_stop=cal_stop)
    np.testing.assert_equal(xspi, xspi_ref)


def test_gammastd_grp(ts):
    tts = np.repeat(ts, 5).astype("float32")
    grps = np.tile(np.arange(5), 10).astype("int16")
    indices = np.array([[0, 10]] * 10, dtype="int16")
    xspi = gammastd_grp(tts, grps, np.unique(grps).size, 0, indices)

    res = [
        -0.38238713,
        1.6544422,
        0.5879236,
        0.20665395,
        -1.0974495,
        -1.0975538,
        -1.6773673,
        1.093621,
        0.21322519,
        0.5144766,
    ]

    np.testing.assert_almost_equal(xspi, (np.repeat(res, 5) * 1000).round())


def test_mean_grp(ts):
    tts = np.repeat(ts, 5).astype("float32")
    grps = np.tile(np.arange(5), 10).astype("int16")
    res = mean_grp(tts, grps, np.unique(grps).size, 0)
    assert (res == 1.02697).all()


def test_rolling_sum():
    res = rolling_sum(np.arange(10).astype("float32"), 3, 0)
    np.testing.assert_almost_equal(
        res,
        np.array([0.0, 0.0, 0.0, 6.0, 9.0, 12.0, 15.0, 18.0, 21.0, 24.0], dtype="float32"),
    )


def test_rolling_sum_nodata():
    x = np.array([1, 2, -9999, 4, 5, 6], dtype="float32")
    res = rolling_sum(x, 3, -9999)
    np.testing.assert_array_equal(res, [-9999, -9999, -9999, -9999, -9999, 15])


def test_ws2dgu(ts):
    _ts = ts * 10
    z = ws2dgu(_ts, 10, 0)
    np.testing.assert_array_equal(z, [15, 14, 12, 9, 8, 7, 7, 9, 10, 12])


def test_ws2dpgu(ts):
    _ts = ts * 10
    z = ws2dpgu(_ts, 10, 0, 0.9)
    np.testing.assert_array_equal(z, [26, 24, 22, 20, 18, 17, 16, 15, 15, 14])


def test_ws2doptv(ts):
    _ts = ts * 10
    z, l = ws2doptv(_ts, 0, np.arange(-2, 2))
    np.testing.assert_array_equal(z, [10, 21, 16, 9, 3, 2, 5, 13, 12, 12])
    assert l == pytest.approx(0.31622776601683794)


def test_ws2doptvp(ts):
    _ts = ts * 10
    z, l = ws2doptvp(_ts, 0, 0.9, np.arange(-2, 2))
    np.testing.assert_array_equal(z, [13, 28, 19, 9, 3, 2, 7, 19, 15, 12])
    assert l == pytest.approx(0.03162277660168379)


def test_ws2doptvplc(ts):
    _ts = (ts * 10).astype("int16")
    z, l = ws2doptvplc(_ts, 0, 0.9, 0.9)
    np.testing.assert_array_equal(z, [12, 28, 19, 9, 3, 4, 13, 19, 14, 12])
    assert l == pytest.approx(0.03162277660168379)


def test_ws2dwcv(ts):
    _ts = ts * 10

    z, l = ws2dwcv(_ts, 0, np.arange(-2, 2), False)
    np.testing.assert_array_equal(z, [15, 14, 12, 9, 8, 7, 7, 9, 10, 12])
    assert l == 10.0

    z, l = ws2dwcv(_ts, 0, np.arange(-2, 2), True)
    np.testing.assert_array_equal(z, [16, 15, 12, 10, 8, 7, 8, 9, 11, 12])
    assert l == 10.0


def test_ws2dwcvp(ts):
    _ts = ts * 10
    z, l = ws2dwcvp(_ts, 0, 0.8, np.arange(-2, 2), False)
    np.testing.assert_array_equal(z, [22, 20, 18, 16, 14, 13, 13, 13, 13, 13])
    assert l == 10.0

    _ts = ts * 10
    z, l = ws2dwcvp(_ts, 0, 0.8, np.arange(-2, 2), True)
    np.testing.assert_array_equal(z, [23, 21, 19, 16, 15, 13, 13, 13, 13, 13])
    assert l == 10.0


def test_mk_score(ts):
    assert mk_score.py_func(ts) == pytest.approx((-5, -0.1111111))


def test_mk_variance_s(ts):
    assert mk_variance_s.py_func(ts) == pytest.approx(125)


def test_mk_z_score(ts):
    s, _ = mk_score.py_func(ts)
    sv = mk_variance_s.py_func(ts)
    assert mk_z_score.py_func(s, sv) == pytest.approx(-0.35777087639996635)


def test_mk_p_value(ts):
    s, _ = mk_score.py_func(ts)
    sv = mk_variance_s.py_func(ts)
    z = mk_z_score.py_func(s, sv)

    assert mk_p_value(z) == pytest.approx((0.7205147871362552, 0))


def test_mk_sens_slope(ts):
    assert mk_sens_slope.py_func(ts) == pytest.approx((-0.054893050926832804, 1.1630310828723567))


def test_mann_kendall_trend_1d(ts):
    assert mann_kendall_trend_1d.py_func(ts) == pytest.approx(
        (-0.1111111111111111, 0.7205147871362552, -0.054893050926832804, 0)
    )


def test_mann_kendall_trend_1d_na(ts):
    ts[-1] = np.nan
    *_, slope, _t = mann_kendall_trend_1d.py_func(ts)
    assert slope == pytest.approx(-0.06725773844053026)


def test_mann_kendall_trend_1d_trend(ts):
    *_, trend = mann_kendall_trend_1d.py_func(ts + np.arange(ts.size))
    assert trend == 1

    *_, trend = mann_kendall_trend_1d.py_func(ts - np.arange(ts.size))
    assert trend == -1


def test_percentileofscores():
    """Test percentileofscores function."""
    x = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    result = percentileofscores(x, axis=0)
    assert result.shape == x.shape
    # Percentiles should be between 0 and 1
    assert (result >= 0).all()
    assert (result <= 1).all()


def test_percentileofscores_axis_error():
    """Test percentileofscores raises error for invalid axis."""
    x = np.array([[1, 2, 3], [4, 5, 6]])
    with pytest.raises(ValueError, match="Axis 2 is out of bounds"):
        percentileofscores(x, axis=2)


def test_apply_logit():
    """Test apply_logit function."""
    x = np.array([0.1, 0.5, 0.9])
    result = apply_logit(x)
    assert result.shape == x.shape
    # Logit of values in (0, 1) should be finite
    assert np.isfinite(result).all()
    # Logit of 0.5 should be close to 0
    assert abs(result[1]) < 0.01


def test_apply_invlogit():
    """Test apply_invlogit function."""
    x = np.array([-2, 0, 2])
    result = apply_invlogit(x)
    assert result.shape == x.shape
    # Invlogit should always be between 0 and 1
    assert (result >= 0).all()
    assert (result <= 1).all()
    # Invlogit of 0 should be 0.5
    assert abs(result[1] - 0.5) < 0.01


def test_logit_invlogit_roundtrip():
    """Test that logit and invlogit are inverse operations."""
    x = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    logit_result = apply_logit(x)
    invlogit_result = apply_invlogit(logit_result)
    np.testing.assert_allclose(x, invlogit_result, rtol=1e-5)


@pytest.fixture
def ts_fisk():
    """Log-logistic sample with origin -50, like a water balance."""
    return stats.fisk(c=4, loc=-50, scale=60).rvs(size=500, random_state=42)


def test_lmoments_ub():
    l1, l2, t3 = lmoments_ub.py_func(np.arange(1, 6, dtype="float64"))
    assert (l1, l2, t3) == pytest.approx((3, 1, 0))


def test_glo_fit_symmetric():
    xi, alpha, k = glo_fit.py_func(np.arange(1, 6, dtype="float64"))
    assert (xi, alpha, k) == (3, 1, 0)


def test_glo_fit_degenerate():
    assert glo_fit.py_func(np.full(10, 5.0))[1] == 0


def test_glo_fit_recovers():
    x = stats.fisk(c=4, loc=-50, scale=60).rvs(size=100_000, random_state=42)
    xi, alpha, k = glo_fit(x)
    # log-logistic parameters: shape -1/k, origin xi + alpha/k, scale -alpha/k
    assert -1 / k == pytest.approx(4, rel=0.02)
    assert xi + alpha / k == pytest.approx(-50, rel=0.02)
    assert -alpha / k == pytest.approx(60, rel=0.02)


def test_glo_cdf_matches_fisk():
    xi, alpha, k = 10.0, 15.0, -0.25
    ref = stats.fisk(c=-1 / k, loc=xi + alpha / k, scale=-alpha / k)
    x = np.linspace(-49, 200, 50)
    res = [glo_cdf.py_func(v, xi, alpha, k) for v in x]
    np.testing.assert_allclose(res, ref.cdf(x), rtol=1e-12)


def test_glo_cdf_support():
    assert glo_cdf.py_func(0.0, 0.0, 1.0, 0.0) == 0.5
    assert glo_cdf.py_func(-10.0, 0.0, 1.0, -0.5) == 0
    assert glo_cdf.py_func(10.0, 0.0, 1.0, 0.5) == 1


def test_glostd(ts_fisk):
    z = glostd(ts_fisk, -9999.0, 0, ts_fisk.size)
    assert z.mean() == pytest.approx(0, abs=0.05)
    assert z.std() == pytest.approx(1, abs=0.05)
    assert z[ts_fisk.argmin()] == z.min()


def test_glostd_nodata(ts_fisk):
    x = ts_fisk.copy()
    x[[3, 7]] = -9999
    x[5] = np.nan
    z = glostd(x, -9999.0, 0, x.size)
    assert (z[[3, 5, 7]] == -9999).all()
    assert (z[[0, 1, 2, 4, 6]] != -9999).all()


def test_glostd_too_short(ts_fisk):
    assert (glostd(ts_fisk, -9999.0, 0, 3) == -9999).all()


def test_glostd_out_of_support(ts_fisk):
    x = np.append(ts_fisk, -1000.0)
    z = glostd(x, -9999.0, 0, ts_fisk.size)
    assert z[-1] == -9999
    assert (z[:-1] != -9999).all()


def test_glostd_calibration(ts_fisk):
    x = ts_fisk.copy()
    x[300:] += 100
    z = glostd(x, -9999.0, 0, 300)
    np.testing.assert_allclose(z[:300], glostd(ts_fisk[:300], -9999.0, 0, 300))


def test_glostd_gu(ts_fisk):
    x = ts_fisk.astype("float32")
    res = glostd_gu(np.stack([x, x[::-1]]), -9999.0, 0, x.size)
    ref = glostd(x, -9999.0, 0, x.size)
    assert res.dtype == "int16"
    np.testing.assert_array_equal(res[0], np.round(ref * 1000))
    np.testing.assert_array_equal(res[1], res[0][::-1])


def test_glostd_grp(ts_fisk):
    x = ts_fisk[:400].astype("float32")
    grps = np.tile(np.arange(4), 100).astype("int16")
    indices = np.array([[0, 100]] * 4, dtype="int16")
    res = glostd_grp(x, grps, 4, -9999.0, indices)
    for g in range(4):
        ref = glostd(x[grps == g], -9999.0, 0, 100)
        np.testing.assert_array_equal(res[grps == g], np.round(ref * 1000))


@pytest.fixture(scope="module")
def spei_r(data_dir):
    """SPEI reference values from R `SPEI::spei` 1.8.1 (log-Logistic, ub-pwm, scale 1)."""
    return pd.read_csv(data_dir / "spei-r.csv")


R_CASES = [
    ("plain", (0, 200)),
    ("calib", (50, 150)),
    ("leftskew", (0, 200)),
    ("gaps", (0, 200)),
    ("support", (0, 200)),
]


@pytest.mark.parametrize("case, cal", R_CASES)
def test_glostd_r_reference(spei_r, case, cal):
    df = spei_r[spei_r.case == case]
    x = df.x.fillna(-9999).to_numpy("float64")
    ref = df.spei.to_numpy()
    z = glostd(x, -9999.0, *cal)
    # R gives NA for gaps and -Inf/Inf outside the fitted support, we give nodata
    np.testing.assert_array_equal(z == -9999, ~np.isfinite(ref))
    np.testing.assert_allclose(z[np.isfinite(ref)], ref[np.isfinite(ref)], rtol=0, atol=1e-10)


def test_glostd_grp_r_reference(spei_r):
    df = spei_r[spei_r.case == "grouped"]
    grps = (np.arange(len(df)) % 12).astype("int16")
    res = glostd_grp(
        df.x.to_numpy("float64"), grps, 12, -9999.0, np.array([[0, 30]] * 12, dtype="int16")
    )
    np.testing.assert_allclose(res, np.round(df.spei.to_numpy() * 1000), rtol=0, atol=1)


@pytest.mark.parametrize("case, cal", R_CASES)
def test_spei_fit_apply_r_reference(spei_r, case, cal):
    df = spei_r[spei_r.case == case]
    x = df.x.to_numpy("float64")
    ref = df.spei.to_numpy()
    xi, alpha, kappa, _ = spei_fit(x[slice(*cal)], np.nan)
    # covers the gaps (NaN) and the -Inf outside the support; float32 limits the precision
    np.testing.assert_allclose(spei_apply(x, xi, alpha, kappa, np.nan), ref, rtol=0, atol=1e-6)


def test_spei_fit_apply_grouped_r_reference(spei_r):
    df = spei_r[spei_r.case == "grouped"]
    x = df.x.to_numpy("float64").reshape(30, 12)
    xi, alpha, kappa, _ = spei_fit(x.T, -9999)
    res = spei_apply(x, xi, alpha, kappa, -9999)
    np.testing.assert_allclose(res, df.spei.to_numpy().reshape(30, 12), rtol=0, atol=1e-6)


@pytest.mark.parametrize("dtype", ["int16", "float32", "float64"])
def test_spei_fit(ts_fisk, dtype):
    x = (ts_fisk - 200).astype(dtype)
    assert (x < 0).any()
    res = spei_fit(x, -9999)
    assert [v.dtype for v in res] == ["float32", "float32", "float32", "int16"]
    np.testing.assert_allclose(res[:3], glo_fit(x.astype("float64")), rtol=1e-6)
    assert res[3] == x.size


@pytest.mark.parametrize("nodata", [-9999.0, 9999.0, np.nan])
def test_spei_fit_missing(nodata):
    x = np.array([-40, 3, 12, 0, -7, 30], dtype="float32")
    gaps = np.array([-40, nodata, 3, 12, np.nan, 0, -7, 30], dtype="float32")
    np.testing.assert_array_equal(spei_fit(gaps, nodata), spei_fit(x, nodata))
    assert spei_fit(gaps, nodata)[3] == 6


@pytest.mark.parametrize("nodata", [-9999.0, 9999.0, np.nan])
@pytest.mark.parametrize(
    ("x", "n"),
    [([], 0), ([-3, 1, 8], 3), ([-5] * 8, 8), ([-3, 1, 8, 20, np.inf], 5)],
    ids=["missing", "too short", "identical", "inf"],
)
def test_spei_fit_failed(x, n, nodata):
    x = np.array([*x, nodata, nodata], dtype="float32")
    *params, n_valid = spei_fit(x, nodata)
    np.testing.assert_array_equal(params, [nodata] * 3)
    assert n_valid == n
    np.testing.assert_array_equal(spei_apply(-5.0, *params, nodata), nodata)
    # a different nodata for apply doesn't turn a failed fit into a valid one
    assert spei_apply(-5.0, *params, -1.0) == -1


def test_spei_fit_identical():
    """Rounding makes `glo_fit` return parameters for some series of identical values."""
    c = np.random.default_rng(3).normal(0, 50, 5000).astype("float32")
    slipped = 0
    for n in (20, 30, 35, 40):
        x = np.repeat(c[:, None], n, axis=1)
        slipped += sum(glo_fit(v)[1] > 0 for v in x.astype("float64"))
        gaps = np.append(x, np.full((c.size, 2), [-9999, np.nan], dtype="float32"), axis=1)
        *params, n_valid = spei_fit(gaps, -9999)
        assert (np.array(params) == -9999).all()
        assert (n_valid == n).all()
    assert slipped > 0


def test_spei_fit_min_length():
    *params, n = spei_fit(np.array([-3.0, 1, 8, 20]), -9999)
    assert n == 4
    assert params[1] > 0


@pytest.mark.parametrize("nodata", [-9999.0, 9999.0, np.nan])
def test_spei_apply_missing(nodata):
    x = np.array([nodata, np.nan], dtype="float32")
    np.testing.assert_array_equal(spei_apply(x, 10, 15, -0.25, nodata), [nodata] * 2)


@pytest.mark.parametrize(
    "params", [(np.nan, 15, -0.25), (10, np.nan, -0.25), (10, 15, np.nan), (10, 0, -0.25), (10, -1, 0)]
)
def test_spei_apply_bad_params(params):
    assert spei_apply(5.0, *params, -9999) == -9999


def test_spei_apply_out_of_support():
    """The support is bounded below for negative and above for positive `kappa`."""
    assert spei_apply(-1000.0, 10, 15, -0.25, -9999) == -np.inf
    assert spei_apply(1000.0, 10, 15, 0.25, -9999) == np.inf
    assert np.isfinite(spei_apply(1000.0, 10, 15, -0.25, -9999))
    assert np.isfinite(spei_apply(-1000.0, 10, 15, 0.25, -9999))


def test_spei_nan_nodata_keeps_9999(ts_fisk):
    """With NaN as nodata, -9999 is a value like any other."""
    x = np.round(ts_fisk) - 9999
    x[0] = -9999
    *params, n = spei_fit(x, np.nan)
    assert n == x.size
    np.testing.assert_allclose(params, glo_fit(x), rtol=1e-6)
    res = spei_apply(x, *params, np.nan)
    assert np.isfinite(res).all()
    # fitted on x + 9999, where -9999 becomes 0
    ref = spei_apply(x + 9999, *spei_fit(x + 9999, np.nan)[:3], np.nan)
    np.testing.assert_allclose(res, ref, rtol=0, atol=1e-3)
    assert spei_fit(x, -9999)[3] == (x != -9999).sum()


def test_spi_fit():
    x = np.array([0, 3, 12, -9999, 0, 7, 30, -1], dtype="int16")
    alpha, beta, n0, n = spi_fit(x, -9999)
    assert [v.dtype for v in (alpha, beta, n0, n)] == ["float32", "float32", "int16", "int16"]
    np.testing.assert_allclose((alpha, beta), gammafit(np.array([3.0, 12, 7, 30])), rtol=1e-6)
    assert (n0, n) == (2, 6)


@pytest.mark.parametrize("nodata", [-9999.0, 9999.0, np.nan])
def test_spi_fit_missing(nodata):
    x = np.array([0, 3, 12, 7, 30], dtype="float32")
    gaps = np.array([0, nodata, 3, 12, np.nan, 7, 30, -5], dtype="float32")
    np.testing.assert_array_equal(spi_fit(gaps, nodata), spi_fit(x, nodata))


@pytest.mark.parametrize(
    ("x", "n0", "n"),
    [
        ([0] * 8, 8, 8),
        ([-9999] * 8, 0, 0),
        ([0] * 7 + [5], 7, 8),
        ([10] * 7, 0, 7),
    ],
    ids=["dry", "missing", "one wet", "identical"],
)
def test_spi_fit_failed(x, n0, n):
    res = spi_fit(np.array(x, dtype="int16"), -9999)
    assert res == (-9999, -9999, n0, n)
    assert spi_apply(0.0, *res, -9999, False) == -9999
    assert spi_apply(5.0, *res, -9999, True) == -9999


def test_spi_fit_identical():
    """Rounding makes `gammafit` return parameters for some series of identical values."""
    for n in range(1, 41):
        x = np.repeat(np.arange(1, 2001, dtype="int16")[:, None], n, axis=1)
        alpha, beta, _, _ = spi_fit(x, -9999)
        assert (alpha == -9999).all()
        assert (beta == -9999).all()


def test_spi_apply_standard():
    """Standard mode on the calibration data is `spi` without scaling and rounding."""
    rng = np.random.default_rng(0)
    x = np.round(rng.gamma(1.5, 20, (20, 10, 40))).astype("int16")
    x[rng.random(x.shape) < 0.3] = 0
    x[rng.random(x.shape) < 0.05] = -9999
    params = [v[..., None] for v in spi_fit(x, -9999)]
    res = spi_apply(x, *params, -9999, False)
    ref = gammastd_yxt(x, -9999)
    assert res.dtype == "float32"
    np.testing.assert_array_equal(res == -9999, x == -9999)
    valid = x != -9999
    np.testing.assert_allclose(res[valid] * 1000, ref[valid], atol=0.51)


def test_spi_apply_center():
    """Stagge et al. 2015, eq. 2-4."""
    x = np.array([0, 1, 5, 20, 80], dtype="float32")
    alpha, beta, n0, n = 1.5, 20.0, 12, 40
    res = spi_apply(x, alpha, beta, n0, n, -9999, True)
    p = n0 / (n + 1) + (1 - n0 / (n + 1)) * stats.gamma.cdf(x, alpha, scale=beta)
    p[0] = (n0 + 1) / (2 * (n + 1))
    np.testing.assert_allclose(res, stats.norm.ppf(p), rtol=1e-5)


@pytest.mark.parametrize("nodata", [-9999.0, 9999.0, np.nan])
def test_spi_apply_missing(nodata):
    x = np.array([nodata, np.nan, -1], dtype="float32")
    np.testing.assert_array_equal(spi_apply(x, 1.5, 20, 0, 40, nodata, False), [nodata] * 3)


@pytest.mark.parametrize(
    "params",
    [
        (np.nan, np.nan, 0, 40),
        (0, 0, 0, 40),
        (9999, 9999, 0, 40),
        (1.5, 20, 0, 0),
        (1.5, 20, np.nan, 40),
    ],
)
def test_spi_apply_bad_params(params):
    assert spi_apply(5.0, *params, 9999, False) == 9999


def test_spi_apply_inf():
    assert spi_apply(0.0, 1.5, 20, 0, 40, -9999, False) == -np.inf
    assert np.isfinite(spi_apply(0.0, 1.5, 20, 0, 40, -9999, True))
    assert spi_apply(5000.0, 1.5, 20, 0, 40, -9999, False) == np.inf
