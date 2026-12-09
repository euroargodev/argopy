import numpy as np
import pytest
import xarray as xr

from argopy.utils.computers import (
    linear_interpolation_remap,
    pchip_interpolation_remap,
    mrst_pchip_interpolation_remap,
    _increasing_pres_mask,
    _std_level_boxes
)
from argopy.extensions.interpolation import StandardLevels
from argopy.tests.helpers.utils import _importorskip

has_gsw, requires_gsw = _importorskip("gsw")

# pchip and mrst-pchip rely on gsw
METHODS = ["linear", pytest.param("pchip", marks=requires_gsw), pytest.param("mrst-pchip", marks=requires_gsw)]


def _remap(method, ds, **kwargs):
    """Interpolate TEMP (and PSAL for mrst-pchip) with one of the remap functions

    Always return a tuple of DataArrays, so that tests can loop over the outputs whatever the method:
    1 output for linear and pchip, 2 outputs (SA, CT) for mrst-pchip.
    """
    if method == "linear":
        return (linear_interpolation_remap(ds["PRES"], ds["TEMP"], ds["Z_LEVELS"], **kwargs),)
    if method == "pchip":
        return (pchip_interpolation_remap(ds["PRES"], ds["TEMP"], ds["Z_LEVELS"], **kwargs),)
    return mrst_pchip_interpolation_remap(ds["PRES"], ds["PSAL"], ds["TEMP"], ds["Z_LEVELS"], **kwargs)


@pytest.mark.parametrize("method", METHODS)
class Test_interpolation_remap:
    @pytest.fixture(autouse=True)
    def create_data(self):
        # create fake data to test interpolation:
        temp = np.random.rand(200, 100)
        psal = np.random.rand(200, 100)
        pres = np.sort(
            np.floor(
                np.zeros([200, 100])
                + np.linspace(50, 950, 100)
                + np.random.randint(-5, 5, [200, 100])
            )
        )
        self.dsfake = xr.Dataset(
            {
                "TEMP": (["N_PROF", "N_LEVELS"], temp),
                "PSAL": (["N_PROF", "N_LEVELS"], psal),
                "PRES": (["N_PROF", "N_LEVELS"], pres),
            },
            coords={
                "N_PROF": ("N_PROF", range(200)),
                "N_LEVELS": ("N_LEVELS", range(100)),
                "Z_LEVELS": ("Z_LEVELS", np.arange(100, 900, 20)),
            },
        )

    def test_interpolation(self, method):
        # Run it with success
        for dsi in _remap(method, self.dsfake, z_dim="N_LEVELS"):
            assert dsi.dims == ("N_PROF", "PRES_INTERPOLATED")
            assert dsi.sizes["PRES_INTERPOLATED"] == self.dsfake.sizes["Z_LEVELS"]

    def test_interpolation_1d(self, method):
        # Run it with success, z_dim inferred from a 1D pressure axis
        for dsi in _remap(method, self.dsfake.isel(N_PROF=0)):
            assert dsi.dims == ("PRES_INTERPOLATED",)

    def test_output_dim(self, method):
        # Custom name for the new vertical dimension
        for dsi in _remap(method, self.dsfake, z_dim="N_LEVELS", output_dim="STD_LEVELS"):
            assert "STD_LEVELS" in dsi.dims

    def test_error_zdim(self, method):
        # Test error:
        # catches error from _regular_interp linked to z_dim
        with pytest.raises(RuntimeError):
            _remap(method, self.dsfake)

    def test_not_enough_points(self, method):
        # A profile with a single valid point is not interpolated, without error
        self.dsfake["PRES"][0, 1:] = np.nan
        for dsi in _remap(method, self.dsfake, z_dim="N_LEVELS"):
            assert dsi.isel(N_PROF=0).isnull().all()


@pytest.mark.parametrize(
    "pres, expected",
    [
        ([50, 10, 20, 30, 60], [10, 20, 30, 60]),  # reversal at the surface
        ([10, 20, 30, 25, 28, 35], [10, 20, 25, 28, 35]),  # reversal in the middle
        ([10, 20, 20, 30], [10, 20, 30]),  # repeated pressure
    ],
)
def test_increasing_pres_mask(pres, expected):
    x = np.array(pres)
    keep = _increasing_pres_mask(x)
    assert x[keep].tolist() == expected


def test_std_level_boxes():
    """Test box edges for standard levels"""
    levels = StandardLevels.from_product("EasyOneArgoLite").value
    lo, hi = _std_level_boxes(levels)

    assert (lo[0], hi[0]) == (0.5, 3.5)  # 2 dbar
    assert (lo[-1], hi[-1]) == (5900.0, 6100.0)  # 6000 dbar


