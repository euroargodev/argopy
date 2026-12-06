import pytest
import warnings
import numpy as np

from argopy import DataFetcher as ArgoDataFetcher
from argopy.extensions.interpolation import StandardLevels
from argopy.tests.helpers.utils import _importorskip, _connectskip
from argopy.tests.helpers.mocked_http import mocked_httpserver

has_gsw, requires_gsw = _importorskip("gsw")
has_nogsw, requires_nogsw = _connectskip(not has_gsw, "that GSW module is NOT installed")


@pytest.fixture(scope="module")
def ds_bgc(mocked_httpserver):
    """
    Create a dictionary of datasets to be used by tests:

    - standard mode: float 5903248 (T/S, DOXY)
    - expert mode: float 6904241 (T/S, DOXY, NITRATE, PH_IN_SITU_TOTAL, radiometry, CHLA, BBP700)

    """
    data = {}
    try:
        for user_mode, wmo in [('standard', 5903248), ('expert', 6904241)]:
            data[user_mode] = (
                ArgoDataFetcher(src="erddap", ds="bgc", mode=user_mode, server=mocked_httpserver)
                .float(wmo)
                .load()
                .data
            )
    except Exception as e:
        warnings.warn("Error when fetching tests data: %s" % str(e.args))
        pass

    if "expert" not in data:
        # We don't have what we need for testing, skip this test module:
        pytest.xfail("Cannot retrieve erddap data in expert mode")
    elif "standard" not in data:
        # We don't have what we need for testing, skip this test module:
        pytest.xfail("Cannot retrieve erddap data in standard mode")
    else:
        return data


class Test_StandardLevels:
    def test_from_product(self):
        assert StandardLevels.from_product("EasyOneArgoLite").value.size == 107

    def test_from_product_error(self):
        with pytest.raises(ValueError):
            StandardLevels.from_product("wrong_product_name")

    @pytest.mark.parametrize("levels", [[20, 10], [-10, 10], [10]])
    def test_error(self, levels):
        # Unsorted, negative or less than 2 levels
        with pytest.raises(ValueError):
            StandardLevels(np.array(levels, dtype=float))


@requires_gsw
class Test_interp:
    @pytest.mark.parametrize("mode", ["standard", "expert"])
    def test_interpolation(self, ds_bgc, mode):
        """Run with success, each variable is interpolated on its own pressure axis"""
        ds = ds_bgc[mode].argo.interp()
        assert ds["TEMP"].dims == ("N_PROF", "PRES_INTERPOLATED")
        assert ds.sizes["PRES_INTERPOLATED"] == 107
        for v in ds.data_vars:
            if "PRES_INTERPOLATED" in ds[v].dims:
                expected = "PRES_ADJUSTED" if v.endswith("_ADJUSTED") else "PRES"  # 6904241 has defined PRES_ADJUSTED so OK.
                assert ds[v].attrs["pressure_axis_for_interpolation"] == expected

    def test_custom_levels(self, ds_bgc):
        ds = ds_bgc["standard"].argo.interp([10, 20, 50])
        assert ds.sizes["PRES_INTERPOLATED"] == 3

    @pytest.mark.parametrize("levels", ["unknown", 12, [50, 10], [-10, 10]])
    def test_levels_error(self, ds_bgc, levels):
        with pytest.raises(ValueError):
            ds_bgc["standard"].argo.interp(levels)

    @pytest.mark.parametrize("keep_sa_ct", [True, False])
    def test_keep_sa_ct(self, ds_bgc, keep_sa_ct):
        ds = ds_bgc["expert"].argo.interp(keep_sa_ct=keep_sa_ct)
        for v in ["SA", "CT", "SA_ADJUSTED", "CT_ADJUSTED"]:
            assert (v in ds.data_vars) == keep_sa_ct

    def test_bgc(self, ds_bgc):
        ds = ds_bgc["expert"].argo.interp()
        for param in ["DOXY", "NITRATE", "PH_IN_SITU_TOTAL", "DOWNWELLING_PAR", "DOWN_IRRADIANCE380", "CHLA", "BBP700"]:
            assert ds[param].dims == ("N_PROF", "PRES_INTERPOLATED")


@requires_gsw
class Test_spl:
    @pytest.mark.parametrize("method", ["linear", "pchip", "mrst-pchip"])
    def test_interpolation(self, ds_bgc, method):
        ds = ds_bgc["expert"].argo.interp.spl(method=method)
        assert ds["TEMP_ADJUSTED"].dims == ("N_PROF", "PRES_INTERPOLATED")
        assert ds["TEMP_ADJUSTED"].attrs["pressure_axis_for_interpolation"] == "PRES_ADJUSTED"

    def test_method_error(self, ds_bgc):
        with pytest.raises(ValueError):
            ds_bgc["expert"].argo.interp.spl(method="wrong_method")


@requires_nogsw
def test_gsw_not_available(ds_bgc):
    """interp() needs gsw"""
    with pytest.raises(ModuleNotFoundError):
        ds_bgc["standard"].argo.interp()