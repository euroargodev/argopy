Manipulating data
=================

.. currentmodule:: xarray

Once you fetched Argo data, **argopy** comes with a handy :class:`xarray.Dataset` accessor ``argo`` to perform specific manipulation of the data. This means that if your dataset is named ``ds``, then you can use ``ds.argo`` to access more **argopy** functions. The full list is available in the API documentation page :ref:`Dataset.argo (xarray accessor)`.

In this section, we present how **argopy** can help in manipulating Argo measurements and parameters.

.. contents::
   :local:


Points vs profiles
------------------

.. currentmodule:: xarray

By default, fetched data are returned as a 1D array collection of measurements:

.. ipython:: python
    :okwarning:

    from argopy import DataFetcher

    f = DataFetcher().region([-75,-55,30.,40.,0,100., '2011-01-01', '2011-01-15'])
    ds_points = f.data
    ds_points

If you prefer to work with a 2D array collection of vertical profiles, simply transform the dataset with :meth:`Dataset.argo.point2profile`:

.. ipython:: python
    :okwarning:

    ds_profiles = ds_points.argo.point2profile()
    ds_profiles

You can simply reverse this transformation with the :meth:`Dataset.argo.profile2point`:

.. ipython:: python
    :okwarning:

    ds = ds_profiles.argo.profile2point()
    ds

Pressure levels: Interpolation
------------------------------

.. currentmodule:: xarray

You can interpolate variables on standard pressure levels using :meth:`Dataset.argo.interp`. By default, the 107 levels of the EasyOneArgoLite
product (from 2 to 6000 dbar) are used, following the interpolation specifications from Wong et al. (2026) [Wong2026]_.

.. ipython:: python
    :okwarning:

    ds_interp = ds_profiles.argo.interp()
    ds_interp

You can also provide your own standard pressure levels:

.. ipython:: python
    :okwarning:

    ds_interp = ds_profiles.argo.interp([10, 20, 50, 100])
    ds_interp

Each variable (TEMP, PSAL, DOXY, etc.) is interpolated with its own specifications.

- ``TEMP``, ``PSAL``: MRST-PCHIP method following Barker and McDougall (2020) [Barker2020]_
- ``DOXY``, ``NITRATE``, ``PH_IN_SITU_TOTAL``: linear interpolation
- ``DOWN_IRRADIANCE*``, ``DOWNWELLING_PAR``: log transformation followed by linear interpolation and then antilog transformation
- ``CHLA``, ``CHLA_FLUORESCENCE``, ``BBP700``: median filter (to remove spikes) followed by linear interpolation

Interpolated values are removed where there is no observation in the "box" of a standard level or deeper than 1% below the deepest observation (see Wong et al. (2026)).

Each variable is interpolated on its own pressure axis: ``PRES`` for raw variables, ``PRES_ADJUSTED`` (if available) for ``*_ADJUSTED`` variables.
The pressure axis used is stored in the ``pressure_axis_for_interpolation`` attribute of each interpolated variable.

If you prefer to apply a single interpolation method to all parameters, use :meth:`Dataset.argo.interp.spl` with ``method`` set to ``'mrst-pchip'`` (default), ``'pchip'`` or
``'linear'``:

.. code-block:: python

    ds_interp = ds_profiles.argo.interp.spl([10, 20, 50, 100], method="linear")

.. note::

    :meth:`Dataset.argo.interp_std_levels` is deprecated since v1.6.0 and will be removed in a future release. Use :meth:`Dataset.argo.interp` instead.

.. rubric:: References

.. [Wong2026] Wong, A., Rannou, J.-P., Carval, T., Fontaine, L., Schmechtig, C., Bittig, H. (2026).
    EasyOneArgo data product specification. Ifremer. `10.13155/107206 <https://doi.org/10.13155/107206>`_

.. [Barker2020] Barker, P. M., and McDougall, T. J. (2020). Two Interpolation Methods Using Multiply-Rotated
    Piecewise Cubic Hermite Interpolating Polynomials. Journal of Atmospheric and Oceanic Technology, 37(4),
    605-619. `10.1175/JTECH-D-19-0211.1 <https://doi.org/10.1175/JTECH-D-19-0211.1>`_


Pressure levels: Group-by bins
------------------------------

.. currentmodule:: xarray

If you prefer to avoid interpolation, you can opt for a pressure bins grouping reduction using :meth:`Dataset.argo.groupby_pressure_bins`. This method can be used to subsample and align an irregular dataset (pressure not being similar in all profiles) on a set of pressure bins. The output dataset could then be used to perform statistics along the N_PROF dimension because N_LEVELS will corresponds to similar pressure bins.

To illustrate this method, let's start by fetching some data from a low vertical resolution float:

.. ipython:: python
    :okwarning:

    f = DataFetcher(src='erddap', mode='expert').float(2901623)  # Low res float
    ds = f.data

Let's now sub-sample these measurements along 250db bins, selecting values from the **deepest** pressure levels for each bins:

.. ipython:: python
    :okwarning:

    bins = np.arange(0.0, np.max(ds["PRES"]), 250.0)
    ds_binned = ds.argo.groupby_pressure_bins(bins=bins, select='deep')
    ds_binned

See the new ``STD_PRES_BINS`` variable that hold the pressure bins definition.

The figure below shows the sub-sampling effect:

.. code-block:: python

    import matplotlib as mpl
    import matplotlib.pyplot as plt
    import cmocean

    fig, ax = plt.subplots(figsize=(18,6))
    ds.plot.scatter(x='CYCLE_NUMBER', y='PRES', hue='PSAL', ax=ax, cmap=cmocean.cm.haline)
    plt.plot(ds_binned['CYCLE_NUMBER'], ds_binned['PRES'], 'r+')
    plt.hlines(bins, ds['CYCLE_NUMBER'].min(), ds['CYCLE_NUMBER'].max(), color='k')
    plt.hlines(ds_binned['STD_PRES_BINS'], ds_binned['CYCLE_NUMBER'].min(), ds_binned['CYCLE_NUMBER'].max(), color='r')
    plt.title(ds.attrs['Fetched_constraints'])
    plt.gca().invert_yaxis()

.. image:: ../../_static/groupby_pressure_bins_select_deep.png

The bin limits are shown with horizontal red lines, the original data are in the background colored scatter and the group-by pressure bins values are highlighted in red marks

The ``select`` option can take many different values, see the full documentation of :meth:`Dataset.argo.groupby_pressure_bins` , for all the details. Let's show here results from the ``random`` sampling:

.. code-block:: python

    ds_binned = ds.argo.groupby_pressure_bins(bins=bins, select='random')

.. image:: ../../_static/groupby_pressure_bins_select_random.png


Filters
-------

.. currentmodule:: xarray

If you fetched data with the ``expert`` mode, you may want to use *filters* to help you curate the data.

- **QC flag filter**: :meth:`Dataset.argo.filter_qc`. This method allows you to filter measurements according to QC flag values. This filter modifies all variables of the dataset.
- **Data mode filter**: :meth:`Dataset.argo.datamode.filter`. This method allows you to filter variables according to their data mode.
- **OWC variables filter**: :meth:`Dataset.argo.filter_scalib_pres`. This method allows you to filter variables according to OWC salinity calibration software requirements. This filter modifies pressure, temperature and salinity related variables of the dataset.

