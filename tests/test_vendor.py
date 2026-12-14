"""Test the vendored numba-scipy."""

from hdc.algo.vendor.numba_scipy.special import signatures as sig


def test_signatures_skip_fused_names(monkeypatch):
    capi = dict(sig.cysc.__pyx_capi__)
    capi["gammainc[double,double]"] = capi["gammainc"]
    monkeypatch.setattr(sig.cysc, "__pyx_capi__", capi)

    names = {k[0] for k in sig.get_signatures_from_pyx_capi()}
    assert "gammainc" in names
    assert not any("[" in n for n in names)
