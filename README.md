# clumPyLen

## Introduction

**clumPyLen** is a Python package designed to simulate strongly lensed galaxies hosting populations of star clusters and stellar clumps.

The code generates synthetic galaxies consisting of a diffuse stellar component (a disk, a bulge, or both) and a population of stellar clumps. The structural, physical, and photometric properties of the galaxy and its clumps can be specified by the user.

The simulated sources are gravitationally lensed using a user-provided lens model. High-resolution images are then convolved with the instrumental point spread function (PSF), resampled to the instrument pixel scale, and combined with observational noise to produce realistic JWST images.

The current implementation supports:

- GLAFIC and Lenstool lens models.
- Sérsic disk and bulge components.
- Optional spiral arms and Perlin noise in the disk.
- Synthetic populations of stellar clumps.
- Inclusion of previously observed stellar clumps.
- User-provided stellar population photometry.
- JWST NIRCam short- and long-wavelength filters.
- High-resolution and realistic observational images in both the source and image planes.
- HDF5 catalogues containing the physical, photometric, and lensing properties of the simulated sources.

**Note:** clumPyLen relies on the pyLensLib package for gravitational lensing calculations.

## 1. Installation

### Requirements

Python 3.9 or later is recommended.

The main Python dependencies are:

- NumPy
- SciPy
- Astropy
- Matplotlib
- Photutils
- scikit-image
- Numba
- h5py
- tqdm
- noise
- Shapely
- simple-term-menu
- pyLensLib

The Python dependencies can be installed from the main project directory using:

```bash
pip install -r requirements.txt
```

The pyLensLib package must be obtained and installed separately if it is not already available in your Python environment.

To install clumPyLen, run:

```bash
pip install .
```

For development purposes, the package can also be installed in editable mode:

```bash
pip install -e .
```

## 2. Project structure

The project is organized as follows:

```text
clumPyLen/
├── clumPyLib/
├── input/
│   ├── input_file.txt
│   ├── def_ang/
│   ├── photometry/
│   ├── PSF/
│   └── clumps_observed.txt
├── output/
│   ├── cl_catalogue/
│   ├── host_catalogue/
│   ├── fits/
│   └── immagini/
├── clumPySim.py
├── requirements.txt
├── setup.py
└── README.md
```

The `clumPyLib/` directory contains the Python modules used by the simulation pipeline.

All input and output paths are specified in `input/input_file.txt` and are resolved relative to the main project directory.

Output directories are automatically created when running the code.

## 3. Input files

Before running a simulation, the user must provide the lens model, stellar population photometry, instrumental PSFs, and simulation parameters.

### 3.1. Lens model

Lens model files should be placed in:

```text
input/def_ang/
```

Two lens modelling software packages are supported.

#### GLAFIC

The current implementation requires a three-dimensional FITS cube containing the lensing maps in the primary HDU, with shape 
`(N_layers, N_pix, N_pix)`.

The first two layers must contain:

- `cube[0]`: x-component of the deflection angle (in arcsec).
- `cube[1]`: y-component of the deflection angle (in arcsec).

Additional layers may be present but are not used by clumPyLen.

The deflection angle maps must be square and have the same pixel scale along both spatial axes.

The FITS header must contain the following keywords:

- `CDELT1`: pixel scale along the x-axis (in degrees).
- `CDELT2`: pixel scale along the y-axis (in degrees).
- `ZS`: source redshift at which the deflection maps are normalized.

The center of the maps is assumed to correspond to the origin of the angular coordinate system.

To use a GLAFIC lens model, specify the following parameters 
in `input_file.txt`:

```text
glafic      # Lens modelling software       lens_model
filename.fits       # GLAFIC FITS cube      glafic_file
```

The source redshift `zs` specified in the configuration file 
must match the normalization redshift `ZS` in the FITS header, 
as redshift rescaling is currently disabled in the main pipeline.

The default cosmology adopted for GLAFIC models is a flat 
LambdaCDM cosmology with H0 = 70 km/s/Mpc, Omega_m = 0.3 
and Omega_Lambda = 0.7. The input lens model must be consistent 
with this cosmology.

#### Lenstool

For a Lenstool lens model, provide the parameter file and the two deflection angle maps.

Specify the following parameters:

```text
lens_model = lenstool
lenstool_parfile
lenstool_filex
lenstool_filey
zsnorm
```

The lens and source redshifts must also be specified in the configuration file through the parameters `zl` and `zs`, respectively.

The parameter `zsnorm` specifies the source redshift at which the Lenstool deflection angle maps are normalized.

### 3.2. Stellar population photometry

The photometric properties of synthetic stellar clumps are assigned using user-provided photometric tables.

These files should be placed in:

```text
input/photometry/
```

For each simulated system, two photometric tables are required, following the naming convention:

```text
<cluster>_JWST_SW.txt
<cluster>_JWST_LW.txt
```

For example:

```text
SPT0615_JWST_SW.txt
SPT0615_JWST_LW.txt
```

Each table must contain:

1. Stellar population age in years.
2. Reference stellar mass in solar masses.
3. AB magnitudes in the corresponding filters.

For the currently configured filters, the expected column order is:

**JWST_SW**

```text
Age_yr  Mass_Msun  F150W  F200W
```

**JWST_LW**

```text
Age_yr  Mass_Msun  F277W  F356W  F410M  F444W
```

The column order must match the filter order specified in `input_file.txt`.

The tables can be obtained from any stellar population synthesis model, provided that they follow the required format.

For each synthetic clump, the code selects the stellar population with the closest available age and rescales its magnitude according to the stellar mass of the clump:

```text
m = m_ref - 2.5 log10(M / M_ref)
```

The photometric tables must therefore cover the relevant age range of the simulated stellar populations.

### 3.3. Point spread functions

The instrumental PSFs should be placed in:

```text
input/PSF/
```

The PSF files must be provided in FITS format and follow the naming convention:

```text
<telescope>_PSF_<filter>.fits
```

For example:

```text
JWST_SW_PSF_F150W.fits
JWST_SW_PSF_F200W.fits
JWST_LW_PSF_F277W.fits
JWST_LW_PSF_F356W.fits
JWST_LW_PSF_F410M.fits
JWST_LW_PSF_F444W.fits
```

The original pixel scale of each PSF must be specified in the configuration file.

The code automatically resamples and normalizes the PSFs before convolving the simulated images.

### 3.4. Observed stellar clumps (optional)

The code allows the user to include previously observed stellar clumps alongside a synthetic clump population.

The observed clumps must be provided in a comma-separated file containing the following columns:

| Column | Description | Unit |
|---|---|---|
| `mass` | Stellar mass | Solar masses |
| `reff_pc` | Effective radius | pc |
| `age_yr` | Stellar population age | yr |
| `x_arcsec` | Source-plane x coordinate | arcsec |
| `y_arcsec` | Source-plane y coordinate | arcsec |
| `flux_<filter>_uJy` | Observed flux density in each filter | µJy |
| `Av` | Dust attenuation | mag |
| `magnif` | Lensing magnification | Dimensionless |

For the currently configured filters, the header is:

```text
mass,reff_pc,age_yr,x_arcsec,y_arcsec,flux_F150W_uJy,flux_F200W_uJy,flux_F277W_uJy,flux_F356W_uJy,flux_F410M_uJy,flux_F444W_uJy,Av,magnif
```

The file must contain photometric measurements for all filters specified in the configuration file.

The observed fluxes are corrected for lensing magnification and dust attenuation before being used in the simulations.

When observed clumps are included, their stellar mass is subtracted from the total stellar mass allocated to the synthetic clump population.

## 4. Simulation configuration

All simulation parameters are specified in:

```text
input/input_file.txt
```

The user does not need to modify the main Python script to configure a standard simulation.

The configuration file contains the following groups of parameters.

### 4.1. General parameters

| Parameter | Description |
|---|---|
| `cluster` | Name of the simulated system |
| `scenario` | Name of the simulation scenario |
| `zl` | Lens redshift |
| `zs` | Source redshift |
| `ra_c`, `dec_c` | Reference sky coordinates in degrees |
| `gal_x`, `gal_y` | Galaxy center in the source plane, in arcsec |
| `mass_source` | Total stellar mass of the galaxy, in solar masses |

The combination of `cluster` and `scenario` determines the location of the simulation outputs.

Different physical configurations should be assigned different scenario names to avoid overwriting existing results or mixing incompatible catalogues.

### 4.2. Image configuration

| Parameter | Description |
|---|---|
| `size` | Default centered square image-plane field of view in arcsec |
| `sizex`, `sizey` | Optional explicit image-plane bounds in arcsec, each as `[min, max]` |
| `region` | Optional identifier for a separate FITS output subdirectory |
| `pix_scale` | High-resolution image-plane pixel scale in arcsec/pixel |
| `size_unl` | Source-plane field of view in arcsec |
| `pix_scale_unl` | High-resolution source-plane pixel scale in arcsec/pixel |
| `overs` | Oversampling factor used to render stellar clumps |
| `patch_size` | Size of the image-plane rendering patches in arcsec |

The source-plane image is centered on the intrinsic galaxy position specified by `gal_x` and `gal_y`.

#### Explicit image-plane bounds and rebinning

If both `sizex` and `sizey` are absent or `None`, the centered square field defined by `size` is used. Otherwise, provide both bounds explicitly. They describe pixel edges in the image plane; pixel centers are half a high-resolution pixel inside the boundaries. The source-plane configuration is independent of these bounds.

For each axis, the field width must be an integer multiple of `pix_scale` and of every selected instrumental pixel scale. The ratio `pix_scl_instr / pix_scale` must also be an integer for flux-conserving sum rebinning. Otherwise, the pipeline may raise `ValueError: Image dimensions are incompatible with rebinning.`

For example, the following configuration supports both NIRCam channels:

```text
0.001                     # HR pixel scale       pix_scale
[0.031, 0.063]            # SW and LW scales     pix_scl_instr
[-42.3355, -28.6645]      # x bounds             sizex
[11.6645, 25.3355]        # y bounds             sizey
0.4                       # patch width          patch_size
10                        # oversampling         overs
```

Both field widths are 13.671 arcsec, giving 13671 HR pixels, 441 SW pixels and 217 LW pixels per axis. The minimum common field-width increment is 1.953 arcsec (1953 HR pixels, the least common multiple of 31 and 63).

`patch_size` must be an integer multiple of `pix_scale`. Prefer field widths that are also multiples of `patch_size` when practical. Otherwise, boundary patches are clipped to the image extent; rectangular fields and partial boundary patches should be checked when validating a new configuration. The clump rendering pixel scale within a patch is `pix_scale / overs`.

### 4.3. Host galaxy

The diffuse stellar component can consist of a disk, a bulge, or both.

The desired configuration is selected through:

| Parameter | Description |
|---|---|
| `ask_disk` | Include a disk (`yes` or `no`) |
| `ask_bulge` | Include a bulge (`yes` or `no`) |
| `B_T` | Bulge-to-total stellar mass ratio of the galaxy |
| `fsub` | Fraction of the disk stellar mass allocated to stellar clumps when a disk is included |

At least one diffuse component must be included.

When both components are included, the bulge-to-total ratio is applied before allocating the clump mass budget:

```text
M_bulge = M_source × B_T
M_disk_total = M_source × (1 - B_T)
M_clumps_budget = M_disk_total × fsub
M_disk_diffuse = M_disk_total × (1 - fsub)
```

For a disk-only galaxy, `M_disk_total = M_source`. The sampled clump mass can differ from its target budget because individual masses are drawn discretely. For example, `mass_source = 1e8`, `B_T = 0.1` and `fsub = 0.8` give a bulge mass of 1e7, a diffuse disk mass of 1.8e7 and a clump mass budget of 7.2e7 solar masses.

#### Structural and photometric parameters

Both components are described by Sérsic profiles.

| Disk parameter | Bulge parameter | Description |
|---|---|---|
| `mass_disk_ref` | `mass_bulge_ref` | Reference stellar mass |
| `n_disk` | `n_bulge` | Sérsic index |
| `Re_disk` | `Re_bulge` | Effective radius in arcsec |
| `q_disk` | `q_bulge` | Axis ratio |
| `pa_disk` | `pa_bulge` | Position angle in radians |
| `mag_disk_ref_SW` | `mag_bulge_ref_SW` | Reference AB magnitudes in SW filters |
| `mag_disk_ref_LW` | `mag_bulge_ref_LW` | Reference AB magnitudes in LW filters |

The reference magnitudes are rescaled according to the stellar mass assigned to each component.

The order of the reference magnitudes must match the corresponding filter list.

Parameters associated with an inactive component can be set to `None`.

#### Spiral arms (optional)

Spiral arms can be added to the disk by setting `ask_spiral` to `yes`.

The spiral structure follows the implementation based on Metcalf et al. (2019).

The corresponding parameters are:

| Parameter | Description |
|---|---|
| `A_spiral` | Spiral amplitude parameter |
| `Na_spiral` | Number of spiral arms |
| `Phid_spiral` | Disk phase |
| `alpha_spiral` | Spiral winding parameter |
| `phi_spiral` | Disk inclination angle |

Spiral arms affect both the spatial distribution of synthetic stellar clumps and the morphology of the final simulated disk.

#### Perlin noise (optional)

Additional small-scale brightness fluctuations can be introduced into the disk by setting `ask_Perlin` to `yes`.

The Perlin noise map is generated in the source plane and mapped to the image plane using the ray-traced source coordinates.

A common normalization factor is applied to the lensed and unlensed images to preserve the intrinsic disk flux without imposing a fixed lensing magnification.

Perlin noise affects only the morphology of the disk in the final simulated images. It does not affect the spatial distribution of stellar clumps.

Neither spiral arms nor Perlin noise are applied to the bulge.

### 4.4. Stellar clump population

The physical properties of synthetic stellar clumps are controlled through the following parameters:

| Parameter | Description |
|---|---|
| `mass_min` | Minimum stellar mass in solar masses |
| `mass_max` | Maximum stellar mass in solar masses |
| `alpha` | Power-law index of the stellar clump mass function |
| `age_min` | Minimum stellar population age in years |
| `age_max` | Maximum stellar population age in years |
| `other_ages` | Optional fixed/alternative age specification |
| `alpha_t` | Optional age-sampling exponent on a logarithmic age grid |
| `reff_median` | Median effective radius in pc |
| `reff_sigma` | Standard deviation of the natural logarithm of the effective radius |
| `n_clump` | Sérsic index of the clumps |
| `q_clump` | Axis ratio of the clumps |

The stellar clump mass function is described by a power law:

```text
dN/dM ∝ M^(-alpha)
```

The effective radii are sampled from a lognormal distribution.

When `other_ages` is not specified, synthetic ages are sampled uniformly in linear age if `alpha_t` is `None`. Otherwise, ages are drawn from a logarithmically spaced grid between `age_min` and `age_max`, with discrete probabilities proportional to `t**(-alpha_t)`. In the continuous limit this corresponds to `dN/dlog(t) ∝ t^(-alpha_t)` or `dN/dt ∝ t^(-alpha_t-1)`. For example, `alpha_t = 0.5` favors young clumps relative to a uniform linear-age distribution. Set `alpha_t` explicitly to `None` for uniform sampling.

The spatial distribution of synthetic clumps is sampled according to the intrinsic surface brightness of the host galaxy in a reference filter.

When a disk is included, the clump positions are sampled from the disk surface brightness distribution, including spiral arms if enabled.

When only a bulge is included, the clump positions are sampled from the bulge surface brightness distribution.

The reference filter is specified through:

```text
ref_telescope
ref_filter
```

The reference filter must currently belong to the JWST short-wavelength filter list.

### 4.5. Observational parameters

The observational configuration is defined separately for the JWST NIRCam short- and long-wavelength channels.

| Parameter | Description |
|---|---|
| `telescope` | Available instrument configurations |
| `filters_JWST_SW` | Short-wavelength filters |
| `filters_JWST_LW` | Long-wavelength filters |
| `ZP_J_SW`, `ZP_J_LW` | Photometric zero points |
| `Texp_J_SW`, `Texp_J_LW` | Exposure times in seconds |
| `Sigma_real_10nJy_J_SW`, `Sigma_real_10nJy_J_LW` | Background RMS per pixel in units of 10 nJy |
| `lambda_obs_SW`, `lambda_obs_LW` | Observed filter wavelengths in µm |
| `pix_scl_instr` | Instrument pixel scales in arcsec/pixel |
| `pix_scl_PSF_J_SW`, `pix_scl_PSF_J_LW` | Original PSF pixel scales in arcsec/pixel |

All filter-dependent lists must follow the same order as the corresponding filter list.

The background RMS can be estimated from real observational images to reproduce the desired observational conditions. It is a standard deviation, not the mean sky level or a sky count rate.

#### 4.5.1. Measuring the background RMS with SAOImage DS9

Repeat the following procedure independently for each filter:

1. Download the calibrated science image (for JWST, typically a Level 3 `*_i2d.fits` product). Use the exposure or mosaic appropriate to the observation being reproduced.
2. Open the FITS file in DS9 and select the `SCI` extension, not the `ERR`, `WHT` or exposure map. Check the science header and its `BUNIT`.
3. Draw several source-free circular or rectangular regions close to the lensed galaxy. Avoid stars, galaxies, bright intracluster light gradients, diffraction spikes, bad pixels and image edges. Prefer regions with similar exposure coverage to the target. Use comparable sky positions across filters where possible.
4. Select a region and open its statistics (double-click the region and use **Statistics**, or the region statistics command in your DS9 version). Record `Mean`, `Median` and `StdDev`. Repeat for each region. Mean and median help diagnose contamination; `StdDev` is the quantity used for the noise calibration.
5. Calculate the arithmetic mean of the regional standard deviations for comparable, clean regions. Investigate anomalously noisy regions before accepting the estimate. More regions can improve robustness; three regions are a practical starting point, not a requirement.
6. Read `BUNIT`, `PIXAR_SR`, `PIXAR_A2`, `PHOTMJSR` and `XPOSURE` from the science FITS header. Use the local exposure map if coverage varies significantly across the target.

For a science image in MJy/sr, convert the measured RMS to flux density per pixel:

```text
sigma_Jy_per_pix = sigma_MJy_per_sr × 1e6 × PIXAR_SR
sigma_10nJy = sigma_MJy_per_sr × PIXAR_SR × 1e14
pixel_scale_arcsec = sqrt(PIXAR_A2)
```

One unit of 10 nJy is 1e-8 Jy. For example, the M0416 F444W science image has three regional RMS measurements of 0.00263452, 0.00331186 and 0.00283436 MJy/sr, and `PIXAR_SR = 9.30115022346302e-14` sr. Their mean is 0.0029269133 MJy/sr, corresponding to approximately 0.02722 in units of 10 nJy/pixel. Enter this RMS in the F444W position of `Sigma_real_10nJy_J_LW`.

If the image uses a different `BUNIT`, use the appropriate conversion instead. For example, an image in 10 nJy/pixel requires no conversion. Do not apply `PHOTMJSR` again to an image already calibrated in MJy/sr.

The measured RMS applies to the observational pixel scale. Ideally use the same scale for the simulation (or a sufficiently close rounded value compatible with integer rebinning). If a different scale is required, measure the RMS on a real image resampled to that scale with an appropriate flux-conserving method. Simple scaling with pixel width assumes independent noise and is only approximate for drizzled data.

#### 4.5.2. Exposure time and photometric zero point

Use `XPOSURE` (seconds) for the effective exposure time when representative of the target region. For a JWST science header where `PHOTMJSR` converts count rate to MJy/sr, the AB zero point for count rate is:

```text
flux_Jy_per_count_rate = PHOTMJSR × PIXAR_SR × 1e6
ZP_AB = -2.5 × log10(flux_Jy_per_count_rate / 3631)
```

Use the filter-specific calibration and keep the order of the zero points, exposure times and RMS values consistent with the filter lists. The PSF pixel scale describes the original PSF file and need not equal the output instrument pixel scale.

#### 4.5.3. Noise model implemented in clumPyLen

The pipeline renders the host and clumps in count/s, convolves the lensed high-resolution image with a normalized PSF and rebins by summing pixels to preserve flux. Observational noise is then added at the instrumental pixel scale.

The AB magnitude to count-rate conversion and the conversion to the final flux units are:

```text
count_rate = 10**(0.4 × (ZP_AB - m_AB))
conv = 10**(-0.4 × (ZP_AB - 28.9))
flux_10nJy = count_rate × conv
```

The input background RMS is converted to count/s, and the equivalent Poisson background count rate is calculated internally:

```text
sigma_counts = sigma_10nJy / conv
flux_sky = sigma_counts**2 × Texp
```

This follows from `sigma_counts = sqrt(flux_sky / Texp)`. The equivalent background rate is passed to the instrumental noise routine (`bkg_counts_in=True`), together with the source image and exposure time. The noise realization is added to the PSF-convolved, rebinned source image, and the result is converted to 10 nJy/pixel. For an ideal background-subtracted Poisson model, the expected variance in count-rate units is `(source_count_rate + flux_sky) / Texp`.

`flux_sky` is therefore an effective noise-equivalent background, not necessarily the physical mean sky brightness measured in the science image. Changing the zero point consistently changes the count-rate conversion and equivalent sky rate, while preserving the noiseless physical flux and target background RMS; the source Poisson contribution can change.

#### 4.5.4. Validation and limitations

Open the final simulated FITS image in DS9, measure `StdDev` in empty regions and compare it directly with `Sigma_real_10nJy` for that filter. Use multiple regions or realizations to account for statistical fluctuations. Also compare source morphology and aperture-based noise or limiting magnitudes if relevant to the scientific analysis.

Matching the per-pixel RMS does not reproduce the spatial noise correlations introduced by drizzling, variable exposure coverage, residual background structures or all detector effects. The equivalent Poisson model is an approximation; matching aperture noise or detection completeness may require additional calibration.


## 5. Running the code

Once all input files and simulation parameters have been prepared, run the main script from the project directory:

```bash
python clumPySim.py
```

The code uses an interactive terminal menu to configure each run.

### Step 1 — Generate or reuse a clump population

The user is asked whether to generate a new stellar clump population.

- **Yes:** generate a new population and compute its lensed image positions and magnifications.
- **No:** load the previously generated HDF5 catalogues for the selected cluster and scenario.

When generating a new population, the user is also asked whether to include previously observed stellar clumps.

### Step 2 — Select the instrument

Select one of the available instrument configurations:

```text
JWST_SW
JWST_LW
```

### Step 3 — Select the filter

Select one of the filters associated with the chosen instrument.

The code then constructs the host galaxy, assigns photometric properties to the clumps, renders the lensed and unlensed images, and simulates the corresponding observations.

Each run produces images in one selected filter.

To simulate the same galaxy in multiple filters, generate the clump population during the first run and reuse the saved catalogues in subsequent runs.

This ensures that the intrinsic physical properties, spatial distribution, and lensed positions of the clumps remain unchanged across filters. Photometry is recalculated for the selected filter. Reuse catalogues only when the intrinsic source configuration, clump population and lens model are unchanged. Changing only the field bounds, instrumental sampling, PSF, exposure time, zero point or background RMS does not require regenerating the clumps.

## 6. Output files

The simulation outputs are organized according to the selected cluster and scenario.

### 6.1. Stellar clump catalogues

The stellar clump catalogues are saved in:

```text
output/cl_catalogue/<cluster>/<scenario>/
```

Two HDF5 files are generated.

#### `clumps_unlensed.h5`

Contains the intrinsic properties of the stellar clumps, including:

- Stellar masses.
- Stellar population ages.
- Effective radii in pc and arcsec.
- Sérsic indices.
- Axis ratios.
- Position angles.
- Source-plane positions.
- Intrinsic AB magnitudes in the simulated filters.
- Information about the inclusion of observed clumps.

#### `clumps_lensed.h5`

Contains the lensing properties of the stellar clumps, including:

- Clump identifiers.
- Lensed image positions.
- Total lensing magnifications.
- Tangential lensing magnifications.

A single intrinsic clump can be associated with multiple lensed images.

### 6.2. Host galaxy catalogue

The host galaxy properties are saved in:

```text
output/host_catalogue/<cluster>/<scenario>/host_parameters.h5
```

The disk and bulge properties are stored separately.

The HDF5 file follows this structure:

```text
host_parameters.h5
├── disk/
│   ├── parameters/
│   └── photometry/
│       ├── JWST_SW/
│       └── JWST_LW/
└── bulge/
    ├── parameters/
    └── photometry/
        ├── JWST_SW/
        └── JWST_LW/
```

Only the components included in the simulation are saved in a newly created catalogue.

The photometry is stored separately for each instrument and filter, allowing additional filters to be simulated without removing previously saved photometric information.

### 6.3. Simulated FITS images

The simulated images are saved in:

```text
output/fits/<cluster>/<scenario>/
```

When `region` is specified, FITS images are instead stored under `output/fits/<cluster>/<scenario>/<region>/`. The clump catalogues remain shared at the cluster/scenario level. Repeating a run with the same output identifiers and filter can overwrite existing images; use a different region or preserve the previous files when needed.

For each instrument and filter, five FITS files are produced:

| Filename suffix | Description | Unit |
|---|---|---|
| `_HR.fits` | High-resolution lensed image | count/s |
| `_HR_unl.fits` | High-resolution unlensed image | count/s |
| `_psf.fits` | PSF-convolved high-resolution lensed image | count/s |
| `.fits` | Final simulated lensed observation | 10 nJy |
| `_unl.fits` | Final simulated unlensed observation | 10 nJy |

For example, a simulation in the F150W filter produces:

```text
F150W_JWST_SW_HR.fits
F150W_JWST_SW_HR_unl.fits
F150W_JWST_SW_psf.fits
F150W_JWST_SW.fits
F150W_JWST_SW_unl.fits
```

The final simulated observations include PSF convolution, resampling to the instrument pixel scale, and observational noise.

### 6.4. Diagnostic plots

Diagnostic plots are saved in:

```text
output/immagini/<cluster>/<scenario>/
```

These include:

- Stellar clump mass distributions.
- Effective radius distributions.
- Stellar population age distributions.
- Stellar mass surface density distributions.
- Intrinsic galaxy morphology and stellar clump positions.

## 7. Recommended workflow

To simulate a strongly lensed galaxy in multiple filters:

1. Prepare the lens model files.
2. Prepare the stellar population photometric tables.
3. Provide the instrumental PSFs and measure the observational RMS and calibration for each filter.
4. Configure the galaxy, clump population, and observational parameters in `input_file.txt`.
5. Assign a unique scenario name.
6. Run the code and generate a new clump population.
7. Select the first instrument and filter.
8. Run the code again for each additional filter, reusing the existing clump catalogues.

A new clump population should be generated whenever the intrinsic galaxy configuration, clump population parameters, source position, or lens model is changed.

## 8. Citation

If you use clumPyLen in your research, please cite the associated publication:

Mini, I., et al. (2025), *Astronomy & Astrophysics*, aa55682-25.

## 9. Contact

For questions, suggestions, or issues related to clumPyLen, please contact the developer or open an issue in the project repository.
