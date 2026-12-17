import pytest
import warnings
import numpy as np

from argopy import DataFetcher as ArgoDataFetcher
from argopy.extensions.interpolation import StandardLevels
from argopy.tests.helpers.easyoneargo_ref import (
    REF_TS_6902746_1,
    REF_TS_6902746_12,
    REF_BGC_6904241_13,
    REF_BGC_1902370_21
)
from argopy.tests.helpers.utils import _importorskip, _connectskip
from argopy.tests.helpers.mocked_http import mocked_httpserver

has_gsw, requires_gsw = _importorskip("gsw")
has_nogsw, requires_nogsw = _connectskip(not has_gsw, "that GSW module is NOT installed")


# Tolerances for comparison with EasyOneArgoBGC product (super strict)
ATOL_BGC = {
    "TEMP": 1e-3,
    "PSAL": 1e-3,
    "DOXY": 1e-3,
    "CHLA": 1e-4,
    "CHLA_FLUORESCENCE": 1e-4,
    "BBP700": 1e-7,
    "NITRATE": 1e-3,
    "PH_IN_SITU_TOTAL": 1e-3,
    "DOWN_IRRADIANCE380": 1e-3,
    "DOWN_IRRADIANCE412": 1e-3,
    "DOWN_IRRADIANCE443": 1e-3,
    "DOWN_IRRADIANCE490": 1e-3,
    "DOWN_IRRADIANCE555": 1e-3,
    "DOWNWELLING_PAR": 1e-3,
}

# Less strict tolerance for comparison with EasyOneArgoBGC product (for DOXY, NITRATE and PH_IN_SITU_TOTAL)
ATOL_BGC2 = {
    "TEMP": 1e-3,
    "PSAL": 1e-3,
    "DOXY": 5e-01,
    "CHLA": 1e-4,
    "CHLA_FLUORESCENCE": 1e-4,
    "BBP700": 1e-7,
    "NITRATE": 5e-1,
    "PH_IN_SITU_TOTAL": 5e-3,
    "DOWN_IRRADIANCE380": 1e-3,
    "DOWN_IRRADIANCE412": 1e-3,
    "DOWN_IRRADIANCE443": 1e-3,
    "DOWN_IRRADIANCE490": 1e-3,
    "DOWN_IRRADIANCE555": 1e-3,
    "DOWNWELLING_PAR": 1e-3,
}

@pytest.fixture(scope="module")
def ds_bgc(mocked_httpserver):
    """
    Create a dictionary of datasets to be used by tests:

    - standard mode: float 5903248 (T/S, DOXY)
    - expert mode: float 6904241 (T/S, DOXY, NITRATE, PH_IN_SITU_TOTAL, radiometry, CHLA, BBP700)

    """
    data = {}
    try:
        for user_mode, wmo in [("standard", 5903248), ("expert", 6904241)]:
            data[user_mode] = (
                ArgoDataFetcher(src="erddap", ds="bgc", mode=user_mode, server=mocked_httpserver).float(wmo).load().data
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


@pytest.fixture(scope="module")
def ds_phy(mocked_httpserver):
    """Float 6902746, cycles 1 and 12, phy dataset in expert mode"""
    try:
        return (
            ArgoDataFetcher(src="erddap", ds="phy", mode="expert", server=mocked_httpserver)
            .profile(6902746, [1, 12])
            .load()
            .data
        )
    except Exception as e:
            warnings.warn("Error when fetching tests data: %s" % str(e.args))
            pass


@pytest.fixture(scope="module")
def ds_bgc_not_on_mocked_httpserver():
    """Float 1902370, cycle 21, bgc dataset in expert mode"""
    try:
        return (
            ArgoDataFetcher(src="erddap", ds="bgc", mode="expert")
            .profile(1902370, [21])
            .load()
            .data
        )
    except Exception as e:
        warnings.warn("Error when fetching tests data: %s" % str(e.args))
        pass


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


# Test the reference values from EasyOneArgoTSLite product
@pytest.fixture(scope="module")
def ds_phy(mocked_httpserver):
    """Float 6902746, cycles 1 and 12, phy dataset in expert mode (request recorded in the mocked test data)"""
    try:
        return (
            ArgoDataFetcher(src="erddap", ds="phy", mode="expert", server=mocked_httpserver)
            .profile(6902746, [1, 12]) 
            .load()
            .data
        )
    except Exception as e:
            warnings.warn("Error when fetching tests data: %s" % str(e.args))
            pass


@requires_gsw
class Test_product:
    def test_validate_against_easyoneargo_ts(self, ds_phy):
        """Validate interp.product() against the official EasyOneArgoTSLite product (float 6902746, cycles 1 and 12, ascending)"""
        ds = ds_phy.argo.interp.product()
        refs = [REF_TS_6902746_1, REF_TS_6902746_12]
        cycles = [1, 12]
        for cycle, ref in zip(cycles, refs):
            i_prof = np.flatnonzero((ds["CYCLE_NUMBER"] == cycle) & (ds["DIRECTION"] == "A"))[0]
            ds_test = ds.sel(N_PROF=i_prof).sel(PRES_INTERPOLATED=ref["PRES"])
            # Same values as the official product (rounded to 3 decimals), NaN at the same levels
            for param in ["TEMP", "PSAL"]:
                np.testing.assert_allclose(ds_test[param].values, ref[param], atol=1e-3)

    def test_validate_against_easyoneargo_bgc(self, ds_bgc):
        """Validate interp.product() against the official EasyOneArgoBGC product (float 6904241, cycle 13, ascending)"""
        ds = ds_bgc["expert"].argo.interp.product()
        ref = REF_BGC_6904241_13
        i_prof = np.flatnonzero((ds["CYCLE_NUMBER"] == 13) & (ds["DIRECTION"] == "A"))[0]
        ds_test = ds.sel(N_PROF=i_prof).sel(PRES_INTERPOLATED=ref["PRES"])
        # Same values as the official product (rounded as in the product), NaN at the same levels
        for param, atol in ATOL_BGC.items():
            if param not in ds_test.variables:
                continue
            elif np.isnan(ref[param]).all():
                assert np.isnan(ds_test[param]).all()
            else:
                np.testing.assert_allclose(ds_test[param].values, ref[param], atol=atol)

    def test_validate_against_easyoneargo_bgc2(self, ds_bgc_not_on_mocked_httpserver):
        """
        Validate interp.product() against the official EasyOneArgoBGC product (float 1902370, cycle 21, ascending)
        Note: Using a different tolerance (less strict)
        """
        ds = ds_bgc_not_on_mocked_httpserver.argo.interp.product()
        ref = REF_BGC_1902370_21
        i_prof = np.flatnonzero((ds["CYCLE_NUMBER"] == 21) & (ds["DIRECTION"] == "A"))[0]
        ds_test = ds.sel(N_PROF=i_prof).sel(PRES_INTERPOLATED=ref["PRES"])
        # Same values as the official product (rounded as in the product), NaN at the same levels
        for param, atol in ATOL_BGC2.items():
            if param not in ds_test.variables:
                continue
            elif np.isnan(ref[param]).all():
                assert np.isnan(ds_test[param]).all()
            else:
                np.testing.assert_allclose(ds_test[param].values, ref[param], atol=atol)

    # Haven't been able to compare CHLA_FLUORESCENCE outputs because argopy.ArgoFloat (https://argopy.readthedocs.io/en/latest/generated/argopy.ArgoFloat.html) does
    # not provide TIME_QC hence we cannot filter the data as done in EasyOneArgoBGC product.