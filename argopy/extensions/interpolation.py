import numpy as np
import xarray as xr
from typing import Literal
from dataclasses import dataclass

from argopy.extensions.utils import register_argo_accessor, ArgoAccessorExtension
from argopy.utils.computers import (
    linear_interpolation_remap,
    pchip_interpolation_remap,
    mrst_pchip_interpolation_remap,
    _check_gsw,
)

try:
    import gsw

    with_gsw = True
except ModuleNotFoundError:
    with_gsw = False


# BGC parameters criteria from EasyOneArgoBGC (Wong et al. 2026) with their ADJUSTED_QC flags.
QC_EASYONEARGO_BGC = {
    "DOXY": [1],
    "NITRATE": [1],
    "PH_IN_SITU_TOTAL": [1],
    "CHLA": [1, 5],
    "CHLA_FLUORESCENCE": [1, 5],
    "BBP700": [1, 5],
    "DOWN_IRRADIANCE380": [1],
    "DOWN_IRRADIANCE412": [1],
    "DOWN_IRRADIANCE443": [1],
    "DOWN_IRRADIANCE490": [1],
    "DOWN_IRRADIANCE555": [1],
    "DOWNWELLING_PAR": [1],
}


def _pres_axis(ds: xr.Dataset, da: str) -> str:
    """Pressure axis used to interpolate a variable"""
    if da.endswith("_ADJUSTED") and "PRES_ADJUSTED" in ds and not np.isnan(ds["PRES_ADJUSTED"]).all():
        return "PRES_ADJUSTED"
    return "PRES"


def _median_filter(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Wong et al.(2026) median filter.
    Used to filter out isolated spikes in CHLA, CHLA_FLUORESCENCE and BBP700 data.
    The window size of the median filter depends on PROF_RES, the median value of the pressure
    differences such that:

    PROF_RES = MEDIAN(PRESn-PRESn-1) for all n levels of the selected data.
    For PROF_RES >= 3 dbar, w = 5.
    For 1 dbar < PROF_RES < 3 dbar, w = 7.
    For PROF_RES <= 1 dbar, w = 11.
    """

    # Keep only valid values for x (pressure) and y (parameter to filter)
    mask = ~np.isnan(x) & ~np.isnan(y)
    y_filtered = y.copy()
    if np.count_nonzero(mask) < 2:  # PROF_RES needs at least 2 points
        return y_filtered
    xv = x[mask]
    yv = y[mask]

    prof_res = np.median(np.diff(xv))
    w = 5 if prof_res >= 3 else (7 if prof_res > 1 else 11)  # window size
    if yv.size < w:  # Not enough points to apply the median filter
        return y_filtered
    h = int((w - 1) / 2)  # half window size
    y_filtered[mask] = np.array([np.median(yv[max(0, i - h) : i + h + 1]) for i in range(yv.size)])
    return y_filtered


def _mrst_pchip_ts(this_dsp: xr.Dataset, datavars: list, keep_sa_ct: bool = False) -> xr.Dataset:
    """Interpolate TEMP/PSAL following Barker and McDougall (2020).

    TEMP/PSAL are converted to Conservative Temperature/Absolute Salinity, interpolated then
    converted back to TEMP/PSAL at the standard pressure levels.
    """
    # Create a dataset that will hold interpolation results
    ds_ts = xr.Dataset()
    # Save some keyword arguments for the interpolation functions
    kwargs = dict(z_dim="N_LEVELS", z_regridded_dim="Z_LEVELS", output_dim="PRES_INTERPOLATED")

    for suffix in ["", "_ADJUSTED"]:
        temp, psal = f"TEMP{suffix}", f"PSAL{suffix}"
        if temp in datavars and psal in datavars:
            # this_dsp.teos10(['SA', 'CT'], inplace=True) -> not adapted to ADJUSTED variables
            # so computing it all here.
            pres = this_dsp[_pres_axis(this_dsp, temp)]  # Get pressure axis used to interpolate
            lon, lat = this_dsp["LONGITUDE"], this_dsp["LATITUDE"]
            sa = xr.apply_ufunc(gsw.SA_from_SP, this_dsp[psal], pres, lon, lat, dask="allowed")
            ct = xr.apply_ufunc(gsw.CT_from_t, sa, this_dsp[temp], pres, dask="allowed")

            sa_i, ct_i = mrst_pchip_interpolation_remap(pres, sa, ct, this_dsp["Z_LEVELS"], **kwargs)

            # Convert SA and CT back to S and T at the standard pressure levels
            pres_i = sa_i["PRES_INTERPOLATED"]
            ds_ts[psal] = xr.apply_ufunc(gsw.SP_from_SA, sa_i, pres_i, lon, lat, dask="allowed")
            ds_ts[temp] = xr.apply_ufunc(gsw.t_from_CT, sa_i, ct_i, pres_i, dask="allowed")

            if keep_sa_ct:
                ds_ts[f"SA{suffix}"] = sa_i.assign_attrs(
                    long_name="Interpolated Absolute Salinity", standard_name="sea_water_absolute_salinity", units="g/kg"
                )
                ds_ts[f"CT{suffix}"] = ct_i.assign_attrs(
                    long_name="Interpolated Conservative Temperature",
                    standard_name="sea_water_conservative_temperature",
                    units="degree_Celsius",
                )

    return ds_ts


def _easyoneargo_ts(ds: xr.Dataset) -> xr.Dataset:
    """Apply EasyOneArgoTS method (Wong et al., 2026)"""

    # TODO - Remove profiles detected by the MinMax method
    # TODO - Deal with the error fields... -> Looks like there is only one value per ADJUSTED profile so may be a simple way to add it
    # See https://github.com/euroargodev/EasyOneArgo/blob/main/src/matlab/generate_easy_one_argo_core.m#L822 (and L848)

    # Keep primary sampling profiles only
    if "VERTICAL_SAMPLING_SCHEME" in ds:
        is_primary = ds["VERTICAL_SAMPLING_SCHEME"].str.startswith("Primary sampling")
        ds = ds.argo._where(is_primary, drop=True)

    # Keep points with QC in '1', '5', '8' for position and date.
    ds = ds.argo.filter_qc(QC_list=[1, 5, 8], QC_fields=["POSITION_QC", "TIME_QC"], mode="all")

    # Data mode: 'R' -> PRES/TEMP/PSAL (+ _QC), 'A' or 'D' -> *_ADJUSTED (+ _ADJUSTED_QC, _ADJUSTED_ERROR)
    ds = ds.argo.datamode.merge(params=["PRES", "TEMP", "PSAL"])

    # Keep points where all 3 QC are '1', otherwise the whole triplet is ignored
    ds = ds.argo.filter_qc(QC_list=[1], QC_fields=["PRES_QC", "TEMP_QC", "PSAL_QC"], mode="all")

    return ds


def _easyoneargo_bgc(ds: xr.Dataset) -> xr.Dataset:
    """Apply EasyOneArgoBGC method (Wong et al., 2026)"""
    bgc_params = [p for p in QC_EASYONEARGO_BGC if f"{p}_ADJUSTED" in ds]  # BGC parameters in the dataset

    # TODO - Remove profiles detected by the MinMax method
    # TODO - Deal with the error fields (check _easyoneargo_ts)

    # No VERTICAL_SAMPLING_SCHEME check because BGC profiles are synthetic profiles

    # Keep points with QC in '1', '5', '8' for position and date.
    ds = ds.argo.filter_qc(QC_list=[1, 5, 8], QC_fields=["POSITION_QC", "TIME_QC"], mode="all")

    # Data mode: 'R' -> PRES/TEMP/PSAL (+ _QC), 'A' or 'D' -> *_ADJUSTED (+ _ADJUSTED_QC, _ADJUSTED_ERROR)
    ds = ds.argo.datamode.merge(params=["PRES", "TEMP", "PSAL"] + bgc_params)

    # Keep points where all 3 QC for P, T, S are in '1', '2', '8'
    ds = ds.argo.filter_qc(QC_list=[1, 2, 8], QC_fields=["PRES_QC", "TEMP_QC", "PSAL_QC"], mode="all")

    # Deal with BGC parameters following specifications of Wong et al. (2026).
    for param in bgc_params:
        datamode_ok = ds[f"{param}_DATA_MODE"].isin(["A", "D"])
        qc_ok = ds.argo.filter_qc(QC_list=QC_EASYONEARGO_BGC[param], QC_fields=[f"{param}_QC"], mask=True)
        ok = datamode_ok & qc_ok
        ds[param] = ds[param].where(ok)

    return ds

@dataclass(frozen=True)
class StandardLevels:
    """A dataclass for standard pressure levels"""

    value: np.array

    def __post_init__(self):
        if np.any(sorted(self.value) != self.value) | (np.any(self.value < 0.0)):
            raise ValueError("Standard levels must be a list or a numpy array of positive and sorted values")
        if self.value.size < 2:
            raise ValueError("Standard levels must have at least 2 values")

    @classmethod
    def from_product(cls, product_name: str):
        valid_products = ["easyoneargolite"]
        if product_name.lower() not in valid_products:
            raise ValueError(f"Invalid pre-defined standard levels '{product_name}'. Must be one in: {valid_products}")

        if product_name.lower() == "easyoneargolite":
            # EasyOneArgo product standard levels (107 levels) based on Wong et al. (2026)
            # See https://archimer.ifremer.fr/doc/00960/107206/
            std_lev = np.concatenate(
                [
                    [2.0],
                    np.arange(5, 250, 5.0),
                    np.arange(250, 350, 10.0),
                    np.arange(350, 500, 25.0),
                    np.arange(500, 1000, 50.0),
                    np.arange(1000, 2000, 100.0),
                    np.arange(2000, 6000, 200.0),
                    [6000.0],
                ]
            ).astype(np.float32)

            return cls(value=std_lev)


def read_da_list(dsp: xr.Dataset) -> tuple[xr.DataArray]:
    """Get some lists of xr.DataArray"""

    # List all variables to interpolate:
    datavars = [
        str(dv)
        for dv in list(dsp.variables)
        if set(["N_LEVELS", "N_PROF"]) == set(dsp[dv].dims) and "QC" not in dv and "ERROR" not in dv and "DATA_MODE" not in dv
    ]
    # List coordinates to preserve:
    coords = [str(dv) for dv in list(dsp.coords)]

    # List variables depending on N_PROF only
    # (hence not needing interpolation and that will be replicated in the output dataset):
    solovars = [
        str(dv)
        for dv in list(dsp.variables)
        if dv not in datavars and dv not in coords and "QC" not in dv and "ERROR" not in dv
    ]

    return datavars, coords, solovars


@register_argo_accessor("interp")
class Interpolator(ArgoAccessorExtension):
    """Interpolation methods

    Examples
    --------
    .. code-block:: python
        :caption: Interpolate onto standard pressure levels following Wong et al. (2026)

        from argopy import DataFetcher

        ds = DataFetcher(ds="bgc", mode="expert").float(6904240).to_xarray()
        ds_interp1 = ds.argo.interp([10, 20, 50, 100])
        ds_interp2 = ds.argo.interp('EasyOneArgoLite')
        ds_interp3 = ds.argo.interp()  # Default = 'EasyOneArgoLite' standard levels if none provided.

    .. code-block:: python
        :caption: Choose standard levels and the interpolation method

        ds_interp = ds.argo.interp.spl([10, 20, 50, 100], method="linear")
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def __call__(self, levels: list[list, np.array, str] = "EasyOneArgoLite", keep_sa_ct: bool = False):
        """Interpolate measurements to standard pressure levels following Wong et al. (2026).

        Each variable (TEMP, PSAL, DOXY, etc.) is interpolated with its own specifications.

        - ``TEMP``, ``PSAL``: MRST-PCHIP method following Barker and McDougall (2020)
        - ``DOXY``, ``NITRATE``, ``PH_IN_SITU_TOTAL``: linear interpolation
        - ``DOWN_IRRADIANCE*``, ``DOWNWELLING_PAR``: log transformation followed by linear interpolation and then antilog transformation
        - ``CHLA``, ``CHLA_FLUORESCENCE``, ``BBP700``: median filter (to remove spikes) followed by linear interpolation

        Interpolated values are removed where there is no observation in the "box" of a standard level or deeper than 1% below the deepest observation.

        Parameters
        ----------
        levels: list or np.array or str, optional, default = 'EasyOneArgoLite'
            Standard pressure levels used for interpolation. It has to be 1-dimensional and monotonic.

            Some pre-defined levels are available with keywords:

            - ``EasyOneArgoLite`` (default)

            See Notes for details.

        keep_sa_ct: bool, default: False
            If True, also return the interpolated absolute salinity (``SA``) and conservative temperature (``CT``)
            used by the MRST-PCHIP method.

        Returns
        -------
        :class:`xarray.Dataset`

        Notes
        -----
        Pre-defined standard pressure levels are available for:

        - ``EasyOneArgoLite``: 107 vertical levels from 2 dbar to 6000 dbar following Wong et al. (2026)

        Only the interpolation part of Wong et al. (2026) is applied (no data mode and QC selection pre-interpolation).

        Each variable is interpolated on its own pressure axis:

          - ``PRES`` for raw variables,
          - ``PRES_ADJUSTED`` for ``*_ADJUSTED`` variables, if ``PRES_ADJUSTED`` exists and is not all NaN
            in the dataset. Otherwise ``PRES`` is used, e.g. a dataset with ``DOXY_ADJUSTED`` (data mode 'A')
            but no adjusted CTD data (data mode 'R').

        The pressure axis used is stored in the ``pressure_axis_for_interpolation`` attribute of each interpolated variable.
        Note that the pressure axis is chosen once for the whole dataset, not per profile: if some profiles
        have ``PRES_ADJUSTED`` and others don't, ``*_ADJUSTED`` variables are interpolated on ``PRES_ADJUSTED``
        and profiles without ``PRES_ADJUSTED`` will not be interpolated (because there are no pressure values, only NaN).

        References
        ----------
        Barker, P. M., and T. J. McDougall, 2020: Two Interpolation Methods Using Multiply-Rotated
        Piecewise Cubic Hermite Interpolating Polynomials. J. Atmos. Oceanic Technol., 37, 605-619,
        https://doi.org/10.1175/JTECH-D-19-0211.1.

        Wong Annie, Rannou Jean-Philippe, Carval Thierry, Fontaine Laure, Schmechtig Catherine, Bittig Henry (2026).
        EasyOneArgo data product specification. Ifremer. https://doi.org/10.13155/107206.
        """

        # Check gsw installation and version
        _check_gsw()

        if isinstance(levels, str):
            std_lev = StandardLevels.from_product(levels)
        elif (type(levels) is np.ndarray) | (type(levels) is list):
            std_lev = StandardLevels(np.array(levels))
        else:
            raise ValueError(
                "Standard levels must be a string for pre-defined values or list or a numpy array of positive and sorted values."
            )

        # Handle input data structure: points or profiles -> need to work with profiles
        if self._argo._type == "point":
            this_dsp = self._argo.point2profile()
        else:
            this_dsp = self._obj.copy(deep=True)

        # Add new vertical dimension
        this_dsp["Z_LEVELS"] = xr.DataArray(std_lev.value, dims={"Z_LEVELS": std_lev.value})

        # Get some lists of xr.DataArray
        datavars, coords, solovars = read_da_list(this_dsp)

        # Save some keyword arguments for the interpolation functions
        kwargs = dict(z_dim="N_LEVELS", z_regridded_dim="Z_LEVELS", output_dim="PRES_INTERPOLATED")

        # T/S: MRST-PCHIP method following Barker and McDougall (2020)
        ds_out = _mrst_pchip_ts(this_dsp, datavars, keep_sa_ct=keep_sa_ct)

        # Other parameters
        for da in datavars:
            param = da.removesuffix("_ADJUSTED")
            pres = this_dsp[_pres_axis(this_dsp, da)]

            if da in ds_out:
                continue

            elif param in ["PRES", "DOXY", "NITRATE", "PH_IN_SITU_TOTAL"]:
                ds_out[da] = linear_interpolation_remap(pres, this_dsp[da], this_dsp["Z_LEVELS"], **kwargs)

            elif param in [
                "DOWN_IRRADIANCE380",
                "DOWN_IRRADIANCE412",
                "DOWN_IRRADIANCE443",
                "DOWN_IRRADIANCE490",
                "DOWN_IRRADIANCE555",
                "DOWNWELLING_PAR",
            ]:
                log_da = np.log(this_dsp[da].where(this_dsp[da] > 0))  # log transformation, only for positive values
                # Any NaN remaining in log_da will be discarded in linear_interpolation_remap
                ds_out[da] = linear_interpolation_remap(pres, log_da, this_dsp["Z_LEVELS"], **kwargs)
                ds_out[da] = np.exp(ds_out[da])  # antilog transformation

            elif param in ["CHLA", "CHLA_FLUORESCENCE", "BBP700"]:
                # Median filter to remove spikes, profile by profile
                filtered_da = xr.apply_ufunc(
                    _median_filter,
                    pres,
                    this_dsp[da],
                    input_core_dims=[["N_LEVELS"], ["N_LEVELS"]],
                    output_core_dims=[["N_LEVELS"]],
                    vectorize=True,
                    dask="parallelized",
                    output_dtypes=[this_dsp[da].dtype],
                )
                # Any NaN remaining in filtered_da will be discarded in linear_interpolation_remap
                ds_out[da] = linear_interpolation_remap(pres, filtered_da, this_dsp["Z_LEVELS"], **kwargs)

            else:
                continue  # Skip variables that are not in the list of parameters to interpolate

        for da in ds_out.data_vars:
            if da in this_dsp:  # SA/CT are not in this_dsp but their attributes are already set
                ds_out[da].attrs = this_dsp[da].attrs.copy()  # Preserve attributes
                if "long_name" in ds_out[da].attrs:
                    ds_out[da].attrs["long_name"] = f"Interpolated {ds_out[da].attrs['long_name']}"
            ds_out[da].attrs["pressure_axis_for_interpolation"] = _pres_axis(this_dsp, da)

        ds_out["PRES_INTERPOLATED"].attrs = this_dsp["PRES"].attrs.copy()
        if "long_name" in ds_out["PRES_INTERPOLATED"].attrs:
            ds_out["PRES_INTERPOLATED"].attrs["long_name"] = "Standard pressure levels"

        for sv in solovars:
            ds_out[sv] = this_dsp[sv]

        for co in coords:
            ds_out.coords[co] = this_dsp[co]

        ds_out = ds_out.drop_vars(["N_LEVELS", "Z_LEVELS"])
        ds_out = ds_out[np.sort(ds_out.data_vars)]
        ds_out = ds_out.argo.cast_types()
        ds_out.attrs = self._argo.attrs.copy()  # Preserve original attributes
        ds_out.argo.add_history(
            "Interpolated on standard pressure levels following the interpolation specifications from Wong et al. (2026) (see Argopy documentation for details)"
        )

        return ds_out

    def product(self, product_name: str = "EasyOneArgoLite", version: str = "v2.0"):
        """Select data and interpolate measurements to standard pressure levels following product specifications.

        Parameters
        ----------
        product_name: str, optional, default = 'EasyOneArgoLite'
            Name of the product. Currently only 'EasyOneArgoLite' is supported (see Wong et al. (2026)).

        version: str, optional, default = 'v2.0'
            Version of the product specifications. Currently only 'v2.0' is supported.

        Returns
        -------
        :class:`xarray.Dataset`

        References
        ---------
        Wong Annie, Rannou Jean-Philippe, Carval Thierry, Fontaine Laure, Schmechtig Catherine, Bittig Henry (2026).
        EasyOneArgo data product specification. Ifremer. https://doi.org/10.13155/107206.
        """
        if self._argo._mode != "expert":
            raise ValueError("The 'product' method is only available in 'expert' mode. Please use DataFetcher(mode='expert').")
        if product_name.lower() != "easyoneargolite":
            raise ValueError(f"Invalid product name '{product_name}'. Only 'EasyOneArgoLite' is supported.")
        if version != "v2.0":
            raise ValueError(f"Invalid version '{version}'. Only 'v2.0' is supported.")

        # Handle input data structure: selection methods (e.g. filter_qc) need a collection of points
        if self._argo._type == "profile":
            this_dsp = self._argo.profile2point()
        else:
            this_dsp = self._obj.copy(deep=True)

        # Core dataset -> EasyOneArgoTS, BGC dataset -> EasyOneArgoBGC
        data_id = self._obj.attrs.get("DATA_ID")
        if data_id == "ARGO":
            ds = _easyoneargo_ts(this_dsp)
        else:  # data_id == "ARGO-BGC":
            ds = _easyoneargo_bgc(this_dsp)

        return ds.argo.interp(levels="EasyOneArgoLite")

    def spl(
        self,
        levels: list[list, np.array, str] = "EasyOneArgoLite",
        method: Literal["mrst-pchip", "pchip", "linear"] = "mrst-pchip",
        keep_sa_ct: bool = False,
    ):
        """Interpolate measurements to standard pressure levels

        Parameters
        ----------
        levels: list or np.array or str, optional, default = 'EasyOneArgoLite'
            Standard pressure levels used for interpolation. It has to be 1-dimensional and monotonic.

            Some pre-defined levels are available with keywords:

            - ``EasyOneArgoLite`` (default)

            See Notes for details.

        method: str, LiteralString['mrst-pchip', 'pchip', 'linear'], default='mrst-pchip'
            Available interpolation methods:

            - ``mrst-pchip`` (default): Apply:

                - Multiply-Rotated Salinity-Temperature PCHIP Method on temperature and salinity (Barker and McDougall, 2020)
                - Piecewise Cubic Hermite Interpolating Polynomial method on all other parameters
            - ``pchip``: Apply the Piecewise Cubic Hermite Interpolating Polynomial method on all parameters
            - ``linear``: Apply :class:`scipy.interpolate.interp1d` on all parameters

        keep_sa_ct: bool, default: False
            If True, also return the interpolated absolute salinity (``SA``) and conservative temperature (``CT``)
            used by the MRST-PCHIP method.

        Returns
        -------
        :class:`xarray.Dataset`

        Notes
        -----
        Pre-defined standard pressure levels are available for:

        - ``EasyOneArgoLite``: 107 vertical levels from 2dbar to 6000 decibar.
            The spacings between the vertical levels are:

            - 2dbar@0-2dbar,
            - 5dbar@5-250dbar,
            - 10dbar@250-350dbar,
            - 25dbar@350-500dbar,
            - 50dbar@500-1000dbar,
            - 100dbar@1000-2000dbar,
            - 200dbar@2000-6000dbar.

        - ``GLORYS``
        - ``ISAS``
        - ``IPRC``
        - ``ECCO V4``
        - ``RG``
        - ``MOAA``
        - ``CORA5``

        Each variable is interpolated on its own pressure axis:

        - ``PRES`` for raw variables,
        - ``PRES_ADJUSTED`` for ``*_ADJUSTED`` variables, if ``PRES_ADJUSTED`` exists and is not all NaN
        in the dataset. Otherwise ``PRES`` is used, e.g. a dataset with ``DOXY_ADJUSTED`` (data mode 'A')
          but no adjusted CTD data (data mode 'R').

        The pressure axis used is stored in the ``pressure_axis_for_interpolation`` attribute of each interpolated variable.
        Note that the pressure axis is chosen once for the whole dataset, not per profile: if some profiles
        have ``PRES_ADJUSTED`` and others don't, ``*_ADJUSTED`` variables are interpolated on ``PRES_ADJUSTED``
        and profiles without ``PRES_ADJUSTED`` will not be interpolated (because there are no pressure values, only NaN).


        References
        ----------
        Barker, P. M., and T. J. McDougall, 2020: Two Interpolation Methods Using Multiply-Rotated
        Piecewise Cubic Hermite Interpolating Polynomials. J. Atmos. Oceanic Technol., 37, 605-619,
        https://doi.org/10.1175/JTECH-D-19-0211.1.

        Wong Annie, Rannou Jean-Philippe, Carval Thierry, Fontaine Laure, Schmechtig Catherine, Bittig Henry (2026). EasyOneArgo data product specification. Ifremer. https://doi.org/10.13155/107206.

        """
        if isinstance(levels, str):
            std_lev = StandardLevels.from_product(levels)
        elif (type(levels) is np.ndarray) | (type(levels) is list):
            std_lev = StandardLevels(np.array(levels))
        else:
            raise ValueError(
                "Standard levels must be a string for pre-defined values or list or a numpy array of positive and sorted values."
            )

        # Handle input data structure: points or profiles
        # (we need to work with profiles)
        to_point = False
        if self._argo._type == "point":
            to_point = True
            this_dsp = self._argo.point2profile()
        else:
            this_dsp = self._obj.copy(deep=True)

        # Add new vertical dimensions, this has to be in the datasets to apply ufunc later
        this_dsp["Z_LEVELS"] = xr.DataArray(std_lev.value, dims={"Z_LEVELS": std_lev.value})

        # Get some lists of xr.DataArray:
        datavars, coords, solovars = read_da_list(this_dsp)

        # Save some keyword arguments for the interpolation functions
        kwargs = dict(z_dim="N_LEVELS", z_regridded_dim="Z_LEVELS", output_dim="PRES_INTERPOLATED")

        if method == "linear":
            # Profile parameters are linearly interpolated, one after the other
            ds_out = xr.Dataset()
            for da in datavars:
                pres = this_dsp[_pres_axis(this_dsp, da)]
                ds_out[da] = linear_interpolation_remap(pres, this_dsp[da], this_dsp["Z_LEVELS"], **kwargs)

        elif method == "pchip":
            _check_gsw()
            # Profile parameters are interpolated with pchip, one after the other
            ds_out = xr.Dataset()
            for da in datavars:
                pres = this_dsp[_pres_axis(this_dsp, da)]
                ds_out[da] = pchip_interpolation_remap(pres, this_dsp[da], this_dsp["Z_LEVELS"], **kwargs)

        elif method == "mrst-pchip":
            _check_gsw()
            # T/S: MRST-PCHIP method following Barker and McDougall (2020)
            # For all other parameters, the interpolation uses PCHIP, one after the other
            ds_out = _mrst_pchip_ts(this_dsp, datavars, keep_sa_ct=keep_sa_ct)
            for da in datavars:
                pres = this_dsp[_pres_axis(this_dsp, da)]
                if da not in ds_out:
                    ds_out[da] = pchip_interpolation_remap(pres, this_dsp[da], this_dsp["Z_LEVELS"], **kwargs)

        else:
            raise ValueError(f"Invalid interpolation method '{method}'. Must be one of: 'mrst-pchip', 'pchip', 'linear'.")

        for da in ds_out.data_vars:
            if da in this_dsp:  # SA/CT are not in this_dsp but their attributes are already set
                ds_out[da].attrs = this_dsp[da].attrs.copy()  # Preserve attributes
                if "long_name" in ds_out[da].attrs:
                    ds_out[da].attrs["long_name"] = f"Interpolated {ds_out[da].attrs['long_name']}"
            ds_out[da].attrs["pressure_axis_for_interpolation"] = _pres_axis(this_dsp, da)

        ds_out["PRES_INTERPOLATED"].attrs = this_dsp["PRES"].attrs.copy()
        if "long_name" in ds_out["PRES_INTERPOLATED"].attrs:
            ds_out["PRES_INTERPOLATED"].attrs["long_name"] = "Standard pressure levels"

        for sv in solovars:
            ds_out[sv] = this_dsp[sv]

        for co in coords:
            ds_out.coords[co] = this_dsp[co]

        ds_out = ds_out.drop_vars(["N_LEVELS", "Z_LEVELS"])
        ds_out = ds_out[np.sort(ds_out.data_vars)]
        ds_out = ds_out.argo.cast_types()
        ds_out.attrs = self._argo.attrs.copy()  # Preserve original attributes
        ds_out.argo.add_history(
            f"Interpolated on standard pressure levels with the '{method}' method (see Argopy documentation for details)"
        )

        return ds_out
