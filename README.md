# ZTFphot

Difference-image aperture photometry pipeline for ZTF data. Given a sky position, it queries IRSA for field coverage, downloads science and reference images, runs forced aperture photometry (photutils) on the difference images, calibrates light curves per epoch, and assembles per-object light curves across multiple field/CCD/quadrant combinations.

---

## Requirements

- Python 3.10+
- [Miniconda or Mambaforge](https://github.com/conda-forge/miniforge)
- An [IRSA account](https://irsa.ipac.caltech.edu) (free) for image downloads

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/franzebauer/ZTFphot.git
cd ZTFphot
```

### 2. Create the conda environment

```bash
conda env create -f environment.yml
conda activate ztf
```

This installs Python, numpy, astropy, scipy, matplotlib, pandas, photutils, and ztfquery.

> **Note:** an existing env gets photutils with `conda install -n ztf -c conda-forge photutils`.

### 3. Configure IRSA credentials

IRSA credentials are required to download image products. An IRSA account is free at [irsa.ipac.caltech.edu](https://irsa.ipac.caltech.edu).

```bash
read -p "IRSA username: " IRSA_USER && read -sp "IRSA password: " IRSA_PASS && echo && \
printf 'machine irsa.ipac.caltech.edu\nlogin %s\npassword %s\n' "$IRSA_USER" "$IRSA_PASS" >> ~/.netrc && \
chmod 600 ~/.netrc && echo "Credentials written to ~/.netrc"
```

Then register them with ztfquery:

```bash
python -c "from ztfquery import io; io.set_account('irsa')"
```

### 4. Data directory

By default, all pipeline data is written to `data/` in your current working directory, created automatically on first use. To use a different location pass `--base-dir /path/to/data` to any command.

---

## Quick start

### Full pipeline from scratch

```bash
python ZTFphot/scripts/run_pipeline.py --ra 182.635755 --dec 39.405849
```

This runs all steps in order: field lookup → image download → reference catalog → photometry → vet → calibrate → flatfield → recalibrate → light curves → merge → plots. The `recalibrate` step is identical to `calibrate` but runs after `flatfield` so the spatial correction is applied; it force-overwrites the first pass automatically (see the step table).

### Common quality cuts for download (all optional)

```bash
python ZTFphot/scripts/run_pipeline.py --ra 182.635755 --dec 39.405849 \
    --max-seeing 3.0          \  # skip epochs with seeing FWHM > 3.0 arcsec
    --min-maglim 19.5         \  # skip epochs with 5σ limiting mag < 19.5
    --mjd-min 59000           \  # skip epochs before this MJD
    --mjd-max 60000           \  # skip epochs after this MJD
    --skip-flagged            \  # also skip cautionary-flagged epochs
    --min-epochs-per-quad 30
```

### Re-run specific steps on existing data

Steps are idempotent — existing outputs are skipped unless `--force` is passed.

```bash
# Re-calibrate and rebuild light curves for one quadrant
python ZTFphot/scripts/run_pipeline.py --steps calibrate lightcurves \
    --ra 182.635755 --dec 39.405849 \
    --field 443 --bands zg --ccdid 16 --qid 2 --force

# Check what's on disk
python ZTFphot/scripts/run_pipeline.py --status
```

### Recommended workflow for a new field

```bash
# 1. Lookup + download
python ZTFphot/scripts/run_pipeline.py --steps lookup download \
    --ra 182.635755 --dec 39.405849 --download-workers 50

# 2. Reference catalog and photometry
python ZTFphot/scripts/run_pipeline.py --steps catalog phot \
    --ra 182.635755 --dec 39.405849

# 3. Calibrate → flatfield → recalibrate → light curves
python ZTFphot/scripts/run_pipeline.py --steps calibrate flatfield recalibrate lightcurves \
    --ra 182.635755 --dec 39.405849 --force
```

### Low-disk mode

On systems with limited disk space, use `--purge-batch N` to process images in batches of N epochs. After each batch's photometry step, the large imaging products (difference images, `refimg.fits`) are deleted. The photometry catalogs (~5 MB/epoch), the reference CSV catalogs (`Catalogs/`), and the small reference source catalog (`refsexcat.fits`) are kept.

```bash
# Full pipeline, 5 epochs at a time (~4 GB peak disk usage per quadrant):
python ZTFphot/scripts/run_pipeline.py --ra 182.635755 --dec 39.405849 --purge-batch 10 --download-workers 50

# Preview what would be deleted without touching disk:
python ZTFphot/scripts/run_pipeline.py --ra 182.635755 --dec 39.405849 --purge-batch 10 --dry-run
```

After a full run (without `--purge-batch`), you can also clean up imaging products retroactively:

```bash
python ZTFphot/scripts/run_pipeline.py --clean-up          # delete all imaging products
python ZTFphot/scripts/run_pipeline.py --clean-up --dry-run  # preview first
```

**Typical disk budget** (10 quadrants, ~400 epochs each):

| Stage | Peak disk |
|-------|-----------|
| During `--purge-batch 5` | ~4 GB |
| Photometry catalogs (end state) | ~20 GB |
| Calibrated FITS (end state) | ~8 GB |
| **Total at completion** | **~28 GB** |

### Re-calibrating after a purge (no re-download needed)

Calibration reads no image pixels. Every input it needs survives `--purge-batch`/`--clean-up`:

- **Per-epoch photometry and headers** — the LDAC catalogs in `PhotCatalogs/` embed a full copy of the diff-image header (`OBSMJD`, `MAGZP_DIF`, `SEEING`, `MAGLIM`, `INFOBITS_DIF`, …) in their `LDAC_IMHEAD` extension, alongside the source fluxes. These are never purged.
- **Reference magnitudes** — the `Catalogs/*.csv` files (built once by the `catalog` step) hold `MAGZP_REF` and the aperture magnitudes; purge never touches `Catalogs/`.
- **Discovery key** — `refsexcat.fits` is retained through purge (it is small), so quadrants stay discoverable via the primary `Reference/` scan.

So to test changes to the calibration procedure, re-run **only** the calibration-and-later steps — never `catalog` or `phot`, which are the image-dependent steps:

```bash
python ZTFphot/scripts/run_pipeline.py --base-dir data \
    --steps calibrate flatfield recalibrate lightcurves \
    --field 509 --no-target --force
```

Quadrant discovery (`find_quadrants`) additionally falls back to `LightCurves/` and then to `PhotCatalogs/`, so a quadrant remains discoverable even if `refsexcat.fits` and the light-curve parquets were both removed. If `--status` reports quadrants but a re-run says "No quadrants found", make sure the retained `PhotCatalogs/` tree is present under `--base-dir`.

---

## Directory layout

```
ZTFphot/                    ← this repository
  scripts/
    run_pipeline.py         ← main entry point
    batch_pipeline.py       ← batch processing for lists of targets
    ztf_field_lookup.py
    download_coordinator.py
    photometry.py
    aperture_photometry.py
    make_catalog.py
    calib_catalogs.py
    calibrate.py
    lightcurves.py
    merge_fields.py
    vet_calibration_stars.py
    transient_catalog.py
    lc_viewer.py
    plot_rms.py
    plot_diagnostics.py
    plot_lightcurve.py
    plot_precision.py
    plot_spatial.py
  deprecated_scripts/       ← unmaintained one-off diagnostics and parquet fix-up tools

data/                       ← created in your working directory on first run
  Epochs/                   ← IRSA epoch cache and download logs
  Science/                  ← difference images per field/fc/ccd/qid
  Reference/                ← reference images and catalogs
  Catalogs/                 ← reference star CSV catalogs
  PhotCatalogs/             ← per-epoch photometry LDAC catalogs (ref-pos)
  PhotCatalogs_sci/         ← per-epoch photometry LDAC catalogs (sci-pos)
  Calibrated/               ← calibrated FITS catalogs per epoch (ref-pos)
  Calibrated_sci/           ← calibrated FITS catalogs per epoch (sci-pos)
  FlatfieldResiduals/       ← per-epoch NPZ residual maps (ref-pos)
  FlatfieldResiduals_sci/   ← per-epoch NPZ residual maps (sci-pos)
  LightCurves/              ← assembled light curves (parquet); both variants share this root
  Plots/                    ← diagnostic plots (ref-pos)
  Plots_sci/                ← diagnostic plots (sci-pos)
```

### Output file locations

| Output | Path |
|--------|------|
| Epoch metadata | `data/Epochs/lookup_{ra}_{dec}_{bands}.epochs.parquet` |
| Reference catalog | `data/Catalogs/{field}_{fc}_c{ccd}_q{qid}(REFERENCE)[OBJECTS].csv` |
| Photometry LDAC catalogs | `data/PhotCatalogs/000/{field}/{fc}/{ccd}/{qid}/*_phot.fits` |
| Calibrated FITS | `data/Calibrated/000/{field}/{fc}/{ccd}/{qid}/*_cal.fits` |
| NPZ residuals | `data/FlatfieldResiduals/000/{field}/{fc}/{ccd}/{qid}/*_resid.npz` |
| Flatfield map | `data/Calibrated/000/{field}/{fc}/{ccd}/{qid}/flatfield.npz` |
| Vet catalog | `data/Calibrated/000/{field}/{fc}/{ccd}/{qid}/vet_calib_stars.fits` |
| Light curves | `data/LightCurves/{field}/{fc}/ccd{ccd}/q{qid}/lightcurves.parquet` |
| Merged LCs | `data/LightCurves/merged/{ra}_{dec}/{fc}/*.parquet` |
| Plots | `data/Plots/{ra}_{dec}/{field}_{fc}_c{ccd}_q{qid}/*.png` |

---

## Pipeline steps

| Step | CLI name | Description |
|------|----------|-------------|
| Field lookup | `lookup` | Query IRSA for ZTF field/CCD/quadrant coverage at the target position |
| Download | `download` | Fetch science and reference images from IRSA. With `--ra/--dec`, the small reference products are fetched first and any quadrant whose target falls outside the reference detector area is **dropped before the costly science download** (see [Target coverage diagnostics](#target-coverage-diagnostics)) |
| Reference catalog | `catalog` | Build reference CSV from `refsexcat.fits`; checks target coverage (see [Target coverage diagnostics](#target-coverage-diagnostics)) |
| Photometry (ref-pos) | `phot` | Forced aperture photometry on the difference images at the reference positions (plus the target if absent from the reference catalog). Writes `PhotCatalogs/…_phot.fits` |
| Photometry (sci-pos) | `phot_sci` | Forced aperture photometry at the per-epoch science-catalog (`*_sexcat.fits`) positions, tied to the reference within `--assoc-radius-sci`. Writes `PhotCatalogs_sci/…_phot.fits`. Runs with `--both` / `--scipos` |
| Vet | `vet` | Flag variable/bad calibration stars by multi-epoch RMS |
| Calibrate | `calibrate` | Linear ZP → 3σ clip → 2D polynomial → flatfield; 4 px aperture correction to 10 px |
| Flatfield | `flatfield` | Rebuild spatial flatfield from post-polynomial residuals |
| Recalibrate | `recalibrate` | Second calibration pass; identical to `calibrate` but runs after `flatfield` to apply the spatial correction. Because it shares output paths with `calibrate`, it **always force-overwrites** them (no `--force` needed) — otherwise the existing `_cal.fits` would be skipped and the flatfield never applied. |
| Light curves | `lightcurves` | Assemble per-object parquet light curves from calibrated FITS |
| Merge | `merge` | Cross-calibrate and merge multiple quadrants per band |
| Plots | `plots` | Diagnostic plots (spatial residuals, RMS, precision, light curves). The light-curve plot overlays a binned series (open squares, `--lc-bin-days`, default 50 d) on the target and on each comparison star. Generates a placeholder if the target is not found (see [Target coverage diagnostics](#target-coverage-diagnostics)) |

---

## Key CLI options

### Target and scope

| Option | Description |
|--------|-------------|
| `--base-dir PATH` | Data directory (default: `./data`) |
| `--ra / --dec` | Target RA/Dec (deg) — required for lookup, download, merge, and plots - forced if no match |
| `--bands zg zr zi` | Bands to process (default: all present on disk) |
| `--field N` | Restrict to a specific ZTF field number |
| `--ccdid N` | Restrict to a specific CCD |
| `--qid N` | Restrict to a specific quadrant |
| `--steps STEP ...` | Run only named steps (default: all) |
| `--workers N` | Parallel workers for photometry/calibrate (default: 4) |
| `--download-workers N` | Parallel threads for image downloads (default: 50) |
| `--retry-404` | Ignore `Epochs/permanent_404s.log` and request every file again |
| `--perm404-max-age DAYS` | A recorded HTTP 404 is skipped for this many days, then retried (default 30; 0 = never expire). Only real 404s are recorded — an HTML response (IRSA error/maintenance page) is a retriable failure. Log entries without a timestamp count as expired |
| `--force` | Re-run even if output files already exist (does **not** bypass the 404 log — use `--retry-404`) |
| `--verbose` | Increase log verbosity |
| `--status` | Print file-existence summary and exit |
| `--no-target` | Suppress target-source plots (`make_lightcurves`, target marker in precision plot). Use when processing a whole quadrant without a specific target of interest. |
| `--footprint-margin-px PIX` | Reference-image edge margin for the footprint gate (default: 3 px ≈ the 4 px primary-aperture radius). A quadrant is dropped before its science download if the target lands within this many pixels of the `refimg` edge (or outside it). Larger = more conservative against edge artefacts; see [Target coverage diagnostics](#target-coverage-diagnostics). |
| `--lc-bin-days DAYS` | Bin width (days) for the binned overlay in the light-curve plot (default: 50). |

### Download quality cuts

Applied when `download` is in `--steps`. All optional; default is no cuts.

| Option | Description |
|--------|-------------|
| `--max-seeing ARCSEC` | Skip epochs with seeing FWHM above this value |
| `--min-maglim MAG` | Skip epochs with 5σ limiting magnitude below this value |
| `--mjd-min MJD` | Skip epochs before this MJD |
| `--mjd-max MJD` | Skip epochs after this MJD |
| `--skip-flagged` | Skip cautionary-flagged epochs (in addition to hard-rejected ones) |
| `--min-epochs-per-quad N` | Skip quadrants with fewer than N epochs after filtering |

### Calibration options

| Option | Description |
|--------|-------------|
| `--poly-degree N` | Degree of the spatial calibration polynomial (default: 2) |
| `--ff-bins N` | Number of spatial bins per axis for the flatfield grid (default: 16) |
| `--ff-min-count N` | Minimum detections per flatfield bin to use (default: 5) |
| `--ff-edge-split N` | Subdivide the outer flatfield bin on each axis into N thinner bins — elongated edge cells (full width along the edge, 1/N deep perpendicular) to resolve the steep vignetting gradient at the field boundary. Default 3; 1 = uniform grid |
| `--vet-catalog PATH` | Path to a vet catalog FITS file (overrides the default location in `Calibrated/`) |
| `--target-match-radius ARCSEC` | Target association radius (default: 1.0 arcsec). One radius for two coupled operations: the target is **injected** as a new reference-catalog source (in the `catalog` step, like `--inject-targets`) if no catalog source lies within it, and the input RA/Dec is **matched** to a source in the calibrated catalog within it. Because a target with no nearby reference source is injected (at the input position) and then recovered by the match, this radius never causes a spurious "target not found". |
| `--aper-bkg {box,local,mesh,none}` | Aperture-photometry background: `box` (default) = 3σ-clipped mean in a square annulus (1.58×SEEING to +35 px) computed with integral images; `local` = clipped median in the equivalent circular annulus (same precision, ~2.5× slower photometry); `mesh` = Background2D level (`--aper-bkg-mesh`, default 64 px; degrades i band — fringing); `none` |
| `--assoc-radius-sci ARCSEC` | Radius tying each **sci-pos** science-catalog source to its reference entry (default: 1.5; allows epoch-to-epoch science-centroid shifts) |
| `--merge-match-radius ARCSEC` | Cross-match radius for common sources between overlapping quadrants in the merge step (default: 1.5) |
| `--inject-targets CSV` | CSV of targets (`ra,dec[,name]`) to inject as sources absent from the reference catalog; the `--ra/--dec` target is always injected the same way (unless `--no-target`), so several targets can share a base dir, each a fixed catalog row. In the `catalog` step, targets inside each quadrant footprint and farther than `--target-match-radius` from any reference source are added to a non-destructive `*_refsexcat_augmented.fits` that `make_catalog` and the photometry step then prefer automatically. Injected sources get their reference magnitudes measured on the quadrant's `refimg` (3/4/6/10 px apertures, put on IRSA's `MAG_APER` system by the median offset of the clean refsexcat stars, 1–5 mmag scatter) and carry `CLASS_STAR_OBJ = NaN`, the one injected marker; where nothing can be measured (NaN/saturated pixels in the 10 px aperture, off the image, flux ≤ 0) `MAG_4_REF > 90` (FLAGS `NO_REFERENCE`) and the light curve is difference flux. A target within the match radius of a reference source that `make_catalog` drops (refsexcat `FLAGS ≥ 4`: saturated/truncated) is injected too (flagged `REF_BLEND`), so it always gets a light curve. With `--purge-batch` the injection runs per quadrant once its reference products are on disk. Forces the `catalog` step; use `--force` so `phot`/`calibrate`/`lightcurves` also rebuild if outputs already exist. |
| `--grabTNSobjs` | Inject real transients from the TNS public bulk catalog that overlap the processed quadrants (same injection path as `--inject-targets`; may be combined with it). Requires `--tns-cred-file` (JSON with `tns_id`/`type`/`name`) and `--tns-key-file` (API key). The bulk catalog is cached under `--tns-cache-dir` (default `<base-dir>/TNS`); pass `--tns-force-download` to refresh. |
| `--merge-mag-bin W` | Magnitude-bin width (mag) for the per-magnitude quadrant cross-calibration in the merge step (default: 0.1; a very large value reduces to a single scalar offset) |

### Photometry variant

| Option | Description |
|--------|-------------|
| `--scipos` | Run calibrate/lightcurves/plots using sci-pos photometry (reads `PhotCatalogs_sci/`, writes `Calibrated_sci/`, `Plots_sci/`) |
| `--both` | Run photometry for both ref-pos and sci-pos (sharing the same diff images), then run calibrate/lightcurves/plots for both variants in sequence |

With `--both` and `--purge-batch`, sci-pos steps run within each batch before the diff images are deleted.

### Disk management

| Option | Description |
|--------|-------------|
| `--purge-batch N` | Low-disk mode: process N epochs at a time, deleting imaging products after each batch |
| `--clean-up` | Delete all imaging products (Science/, Reference/) and exit |
| `--dry-run` | Preview what `--purge-batch` or `--clean-up` would delete, without touching disk |
| `--purge-hard-reject` | Delete on-disk files for hard-rejected epochs and exit |
| `--epochs-parquet PATH` | Path to epoch cache parquet (used with `--purge-hard-reject`) |

---

## Calibration sequence

Within `calibrate`, each epoch is corrected in four stages:

1. **Linear ZP fit** — per-epoch magnitude offset + slope fit against calibrators (14–19 mag, CLASS_STAR ≥ 0.7, FLAGS=0, err < 0.3 mag)
2. **3σ iterative clip** — outlier calibrators removed, fit repeated
3. **2D polynomial** — low-order spatial polynomial fitted to calibrator residuals and applied to all sources
4. **Spatial flatfield** — stacked median residual map applied if a saved flatfield exists on disk. The grid spans the full source range (ref-pos positions are exact, so no percentile clipping) with **elongated edge cells** (`--ff-edge-split`, outer bins subdivided perpendicular to the edge) to resolve the steep vignetting gradient at the boundary. Query positions are clamped to the grid-centre range, so the outer half-cell receives the nearest cell's correction instead of zero.

The linear fit is evaluated at each measurement's instrumental magnitude; for an epoch whose total flux is ≤ 0 (no magnitude) at the magnitude of |total flux|, so the correction is symmetric in sign and continuous through zero flux.

Finally the primary 4 px magnitude and flux are aperture-corrected to 10 px (`APCORR410`: median 4 px − 10 px reference magnitude of the unblended calibrators).

---

## Optional: calibration star vetting

Bad reference stars inflate calibration scatter. After an initial calibration run:

```bash
python ZTFphot/scripts/vet_calibration_stars.py \
    --field 443 --band zg --ccd 16 --qid 2

python ZTFphot/scripts/run_pipeline.py --steps calibrate flatfield recalibrate lightcurves plots \
    --field 443 --bands zg --ccdid 16 --qid 2 --force
```

The vet catalog is discovered automatically from its standard location in `data/Calibrated/`.

---

## Light curve parquet columns

Two variants are produced per quadrant, sharing the same `LightCurves/` root but with different filenames:

| File | Positions used | Epoch position column |
|------|----------------|-----------------------|
| `lightcurves.parquet` | Reference catalog (fixed) | — (forced positions) |
| `lightcurves_sci.parquet` | Per-epoch science sexcat | `DRA_SCI`, `DDEC_SCI` |

Both files share the same `object_index` and can be joined on `(object_index, OBSMJD)`. Sources not detected in the science image for a given epoch are absent from `lightcurves_sci.parquet` for that epoch (no forced photometry).

### Per-quadrant (`LightCurves/{field}/{fc}/ccd{ccd}/q{qid}/lightcurves.parquet`)

#### Source identity (reference catalog)
| Column | Type | Description |
|--------|------|-------------|
| `ALPHAWIN_REF` | float64 | Reference catalog RA (deg) |
| `DELTAWIN_REF` | float64 | Reference catalog Dec (deg) |
| `object_index` | int32 | 0-based index into the reference catalog |
| `MAG_4_REF` | float32 | 4 px reference AB magnitude of the source (`MAG_APER_4px + MAGZP_REF`). Enables a per-source measured-vs-reference calibration check from the parquet alone. Injected sources (the `--ra/--dec` target without a reference source among them) carry the magnitude measured on the reference image; `> 90` (sentinel `MAG_APER = 99`) where it gives none: no reference flux. |

#### Per-detection measurement
| Column | Type | Description |
|--------|------|-------------|
| `CLASS_STAR_OBJ` | float32 | Reference-catalog star/galaxy classifier (0=galaxy, 1=star); NaN for injected sources (no IRSA catalog entry) |
| `FLAGS` | Int32 | **The** quality bitmask (`scripts/ztfphot_flags.py`). Per epoch: 1 neighbour within 5 px, **8 the 4 px aperture crosses the image edge**, **16 masked/saturated pixels in the 4 px aperture**, 32 edge/masked only in the larger apertures. 64 too few calibrators on the last calibration pass, so the epoch keeps its previous-pass calibration (no flatfield correction). Per source, from the IRSA refsexcat `FLAGS`: 256 bright neighbour (refsexcat bit 1), 512 deblended (bit 2) — `F.REF_BLEND` = 256 \| 512 —, 32768 saturated/truncated/other (≥ 4); 1024 no reference source (flux is difference flux). Files written before 2026-10-22 carry 256 for any refsexcat `FLAGS` ≠ 0. Summaries: 2048 aperture flags unknown (epoch rebuilt from an older parquet), 4096 cautionary ZTF INFOBITS this epoch, 8192 reference image has INFOBITS, 16384 (merged files) quadrant could not be cross-calibrated to the dominant one (merged with `norm_offset` = 0; also listed in metadata `not_cross_calibrated`). Only **8 and 16 corrupt the 4 px measurement** → default rejection: `from ztfphot_flags import good; good(lc)`; add bits as needed, e.g. `good(lc, reject=F.DEFAULT_REJECT \| F.CAUTIONARY_EPOCH \| F.REF_BLEND)`. The reference-image INFOBITS are file metadata `INFOBITS_REF_{tag}` |

#### Photometry (`--lc-columns slim`, the default)

| Column | Type | Units | Calibrated | Aperture-corrected | Merge offset | Description |
|--------|------|-------|-----------|--------------------|--------------|-------------|
| `MAG_4_TOT_AB` | float32 | AB mag | yes | **yes, 4→10 px** | yes | The calibrated light curve. **NaN when the total flux ≤ 0** (fainter-than-reference epoch) — use `FLUX_4_TOT_uJy` there, or a 3σ upper limit 23.9 − 2.5 log10(3 × `FERR_4_TOT_uJy`) |
| `MERR_4_TOT_AB` | float32 | mag | — | — | — | Error of `MAG_4_TOT_AB`: the larger of the photometric error and the epoch's calibrator scatter at that magnitude (5σ-clipped rms per magnitude bin, 14–19.5 mag, of the calibrator residuals after all calibration steps, i.e. linear ZP, 2-D polynomial and flatfield). Files calibrated before 2026-12-02 took the scatter before the spatial steps, which inflates it for epochs with a zero-point gradient; refresh them with `update_parquet.py --recalibrate` |
| `FLUX_4_TOT_uJy` | float32 | μJy | yes | **yes, 4→10 px** | yes | Same measurement as `MAG_4_TOT_AB` as a **bipolar** total flux (reference + difference): keeps the negative epochs the magnitude drops. For a source without a reference flux (`MAG_4_REF` NaN or > 90, FLAGS 1024) it is the difference flux |
| `FERR_4_TOT_uJy` | float32 | μJy | — | — | — | Error of `FLUX_4_TOT_uJy` |
| `FLUX_4_DIF_uJy` | float32 | μJy | **no** (ZTF's per-epoch `MAGZP_DIF` only) | **no** | **no** | Raw 4 px difference-image flux (variable part only, no reference flux), converted from counts with ZTF's zero point: counts × 10^(−0.4(`MAGZP_DIF` − 23.9)). **Not on the pipeline's calibration** — to use it, apply the epoch's calibration and `APCORR410`; for analysis use `FLUX_4_TOT_uJy`. Kept so the light curve can be recalibrated/extended (`update_parquet.py`) |
| `FERR_4_DIF_uJy` | float32 | μJy | — | — | — | Error of `FLUX_4_DIF_uJy` |
| `APCORR410` | float32 | mmag | — | — | — | Per-epoch 4 px → 10 px aperture correction: median `MAG_APER_4px − MAG_APER_10px` of the reference calibrators. Already applied to `MAG_4_TOT_AB` (subtracted) and `FLUX_4_TOT_uJy` (× 10^(0.4·APCORR410/1000)); add it back for 4 px values |
| `MAG_4_REF` | float32 | AB mag | reference | no | no | 4 px reference magnitude of the source (`MAG_APER_4px + MAGZP_REF`); for injected sources (`CLASS_STAR_OBJ` NaN) measured on the reference image, > 90 where it cannot be (saturated, flux ≤ 0). Reference flux in μJy = 10^(−0.4(`MAG_4_REF` − 23.9)) |

`--lc-columns full` adds the 3, 6 and 10 px apertures with the same columns each (k = 3, 6, 10), e.g. to check the aperture correction (`MAG_10_TOT_AB` ≈ `MAG_4_TOT_AB` for point sources):

| Column | Type | Units | Calibrated | Aperture-corrected | Merge offset | Description |
|--------|------|-------|-----------|--------------------|--------------|-------------|
| `MAG_k_TOT_AB`, `MERR_k_TOT_AB` | float32 | AB mag | yes | no | yes | Calibrated k px magnitude (10 px is the reference of the aperture correction) |
| `FLUX_k_TOT_uJy`, `FERR_k_TOT_uJy` | float32 | μJy | yes | no | yes | Calibrated bipolar k px total flux |
| `FLUX_k_DIF_uJy`, `FERR_k_DIF_uJy` | float32 | μJy | **no** | **no** | **no** | Raw k px difference flux on ZTF's `MAGZP_DIF`, as `FLUX_4_DIF_uJy` |

Parquets written before 2026-10-21 use `FLUX_k_TOT_AB` (μJy), `FLUX_4_DIF` (counts), `MAG_4_TOT_AB_org` and a 4→6 px correction `APCORR46`. `from ztfphot_lc import read_lc; lc = read_lc(path)` reads any version with the current names and units (it does not change their calibration — `update_old_parquet.py` recalibrates them).

#### Per-epoch metadata (broadcast from image header)
| Column | Type | Description |
|--------|------|-------------|
| `OBSMJD` | float64 | Observation MJD |
| `AIRMASS` | float32 | Airmass at time of observation |
| `SEEING` | float32 | Seeing FWHM (arcsec) |
| `MAGLIM` | float32 | 5σ limiting magnitude |
| `MAGZP_DIF` | float32 | ZTF photometric zero point |
| `MAGZPRMS_DIF` | float32 | Zero point RMS |
| `CLRCOEFF` | float32 | Color coefficient (already applied internally by ZTF) |
| `NMATCHES` | int32 | Number of calibration stars used |
| `INFOBITS_DIF` | int32 | ZTF's raw per-epoch image quality bits, verbatim (see ZTF documentation); summarised in `FLAGS` bit 4096 |

File-level metadata keys: `field`, `filtercode`, `ccdid`, `qid`, `MAGZP_REF_{tag}`, `MAGZPRMS_REF_{tag}`, `target_sep_arcsec` (arcsec distance from target to the nearest real, not injected, reference catalog source; `nan` if `--ra`/`--dec` not provided), `target_ref_mag` (reference AB mag of the target's matched source, or `nan` if the target has **no** reference detection — see [Target coverage diagnostics §2](#2-target_sep_arcsec--target_ref_mag-metadata-in-the-parquet)).

### Per-quadrant sci-pos (`LightCurves/{field}/{fc}/ccd{ccd}/q{qid}/lightcurves_sci.parquet`)

Identical schema to the ref-pos file above, plus the per-epoch science-catalog position as an offset from the reference position:

| Column | Type | Description |
|--------|------|-------------|
| `DRA_SCI` | float32 | Science-image RA offset of the detection from `ALPHAWIN_REF` (arcsec, × cos Dec, 0.01") |
| `DDEC_SCI` | float32 | Science-image Dec offset from `DELTAWIN_REF` (arcsec, 0.01") |

---

### Merged (`LightCurves/merged/{ra}_{dec}/{fc}/lightcurves_merged.parquet`)

Contains all per-quadrant columns above, with `norm_offset` already applied to the calibrated `MAG_*_TOT_AB` columns (and as a factor 10^(−0.4·norm_offset) to the calibrated `FLUX/FERR_*_TOT_uJy`; the raw `*_DIF_uJy` stay uncorrected) so that magnitudes from different field/ccdid/qids are on a common photometric scale. Plus:

| Column        | Type    | Description |
|---------------|---------|-------------|
| `field`       | int64   | ZTF field number |
| `filtercode`  | str     | Filter code (`zg`, `zr`, `zi`) |
| `ccdid`       | int64   | CCD number |
| `qid`         | int64   | Quadrant number |
| `norm_offset` | float32 | Per-row magnitude-dependent correction (mag) applied to all `MAG_*` columns to bring this quadrant onto the dominant photometric scale; 0.0 for dominant-quadrant rows |

**`object_index` in the merged file is globally unique across quadrants.** Each secondary quadrant's indices are offset above the dominant quadrant's block so no two different physical stars share the same index. Sources detected in multiple quadrants (spatial overlap) are linked to one `object_index`: each quadrant is matched against all quadrants linked before it (dominant first) and only **mutual** nearest neighbours within `--merge-match-radius` (1.5 arcsec) are linked, so the same physical star has a single index throughout the merged file and two distinct sources never share one. The dominant quadrant is the one with the most clean epochs (distinct `OBSMJD` with `INFOBITS_DIF` = 0), ties broken by number of sources.

The cross-calibration measures the per-source median-magnitude difference between each secondary quadrant and the dominant quadrant (`dominant − secondary`; per source, the magnitude of its median `FLUX_4_TOT_uJy` over all clean epochs with no error cut, so faint sources are not biased bright by dropping their noisy epochs; matched within 1.5 arcsec, ≥5 clean epochs in both quadrants, ≥10 common sources required) **as a function of magnitude**. The difference is binned by the dominant quadrant's `MAG_4_REF` over 14–19 mag (the calibrator range; fainter sources get the offset at the faint end of the curve) in bins of width `--merge-mag-bin` (default: 0.1 mag), per bin the inverse-variance weighted mean after a 3σ clip of the normalised residuals (≥5 sources required per bin; each difference weighted by the errors of the two median magnitudes, 1.2533 σ/√n with σ the larger of the robust flux scatter, which includes variability, and the median `FERR_4_TOT_uJy`), forming a correction curve. The curve is applied as one offset per source, interpolated at the source's `MAG_4_REF` (a source without a reference source: at the magnitude of its median flux in its quadrant; flat extrapolation beyond the populated range), so a variable source's amplitude is not distorted. A quadrant that cannot be cross-calibrated (too few common sources) is merged without offset and flagged (`FLAGS` 16384, metadata `not_cross_calibrated`). It falls back to a single scalar (weighted) offset when fewer than two bins are populated. Inter-quadrant offsets in this data set are magnitude-dependent (driven by the per-epoch science calibration of shallow, few-epoch quadrants), not spatial, and a scalar or spatial fit left a residual tilt across magnitude.

Quadrant discovery (`find_quadrants`) is primarily driven by `Reference/*_refsexcat.fits` (retained through purge), then supplements from `LightCurves/.../lightcurves*.parquet`, then from `PhotCatalogs/.../*_phot.fits`, so quadrants whose reference products were purged are still picked up by the merge (and `--status`). See [Re-calibrating after a purge](#re-calibrating-after-a-purge-no-re-download-needed).

File-level metadata includes `MAGZP_REF_{tag}`, `MAGZPRMS_REF_{tag}` and `INFOBITS_REF_{tag}` for each contributing quadrant, per-quadrant copies `target_sep_arcsec_{tag}`, `target_ref_mag_{tag}`, `ztfphot_run_{tag}`, `ztfphot_download_{tag}`, plus `dominant_quadrant` (e.g. `000521_zg_c15_q3`) identifying the photometric reference quadrant and `flux_norm_applied`. The top-level `field`/`filtercode`/`ccdid`/`qid`, `ztfphot_run` and `ztfphot_download` are those of the dominant quadrant; the top-level `target_sep_arcsec`/`target_ref_mag` those of the quadrant whose nearest reference source is closest to the target.

**Run provenance** (JSON strings in the file metadata, per-quadrant and merged files):

| Key | Content |
|-----|---------|
| `ztfphot_run` | The invocation that built the light curves: ZTFphot git commit (+ `dirty` if uncommitted changes), UTC time, full `argv`, every CLI option, Python/package versions, host |
| `ztfphot_download` | The most recent logged invocation that ran `download` (or `--purge-batch`) for the same target — its options are the epoch selection cuts (`min_maglim`, `max_seeing`, `skip_flagged`, MJD range, …), which a later calibrate/lightcurves-only run does not repeat. `null` if no such run was logged |
| `epoch_summary_{tag}` | From the data, per quadrant: `n_epochs`, `mjd_min`/`mjd_max`, `maglim_min` and `seeing_max` (difference-image header values), `n_infobits_set` |

Every `run_pipeline` invocation is appended to `<base-dir>/Epochs/ztfphot_runs.jsonl`, which is where `ztfphot_download` is looked up. Read them with e.g. `json.loads(pq.read_schema(path).metadata[b"ztfphot_download"])["args"]["min_maglim"]`. `check_missing_epochs.py` (LC tools) uses `ztfphot_download` automatically; for parquets without it, `--infer-cuts` derives the cuts from the IRSA maglimit/seeing range of the epochs present.

---

## Calibrated FITS header keywords

| Keyword | Description |
|---------|-------------|
| `OBSMJD` | Observation MJD |
| `SEEING` | Seeing FWHM (arcsec) |
| `MAGLIM` | 5σ limiting magnitude |
| `num_stars` | Number of calibration stars used |
| `NC_RMS0` | Calibrator RMS before any correction (mmag) |
| `NC_RMS1` | Calibrator RMS after linear ZP fit (mmag) |
| `NC_RMS2` | Calibrator RMS after 3σ clip (mmag) |
| `NC_RMS3` | Calibrator RMS after 2D polynomial (mmag) |
| `NC_RMS4` | Calibrator RMS after spatial flatfield (mmag) |
| `NC_RMSFC` | Calibrator RMS entering the 2D polynomial (≈ after 3σ clip) (mmag) |
| `CALIB_N` | Linear fit intercept (mag) |
| `CALIB_M` | Linear fit slope |
| `CALIB_ZP` | ZP correction evaluated at mag 17 (mag) |
| `TGT_MRAW` | Raw instrumental mag of target (mmag; −999 if not detected) |
| `TGT_DCLIN` | Linear ZP correction applied to target (mmag) |
| `TGT_DCPOL` | 2D polynomial correction applied to target (mmag) |
| `TGT_DCFF` | Flatfield correction applied to target (mmag) |

---

## Aperture photometry

`aperture_photometry.py` measures forced circular apertures with photutils directly on each difference image; there is no detection step.

- **Positions**: ref-pos = every reference-catalog source, injected ones included (the `--ra/--dec` target and `--inject-targets` sources with no reference source within `--target-match-radius`, added by the `catalog` step); each photometry catalog records the reference catalog it was measured with (`REFCAT`: rows and position checksum) and is re-measured when that catalog changes; sci-pos = every source of the epoch's ZTF `*_sexcat.fits`, tied to the nearest reference entry within `--assoc-radius-sci` (unmatched dropped). `VECTOR_ASSOC`/`object_index` is the 1-based reference index.
- **Which sources**: centre on the frame and > 50% finite pixels within 0.75×SEEING.
- **Apertures**: diameters 3, 4, 6, 10 px (radii 1.5, 2, 3, 5), exact pixel overlap; masked (NaN) pixels excluded. Primary aperture k=1 (4 px) → `MAG_4_TOT_AB` / `FLUX_4_TOT_uJy`.
- **Background** (`--aper-bkg`): `box` (default) = 3σ-clipped mean in a square annulus from 1.58×SEEING to +35 px, for all sources at once via integral images (pixels clipped against the 64 px background level/RMS first); `local` = clipped median in the circular annulus. Tested on J1025 (642 epochs, g/r/i): per-star σ identical to `local` in g/r (ratio 1.000) and within 0–1.2% in i; photometry 2.5× faster. A 64 px `mesh` matches in g/r but degrades i (fringes: +6% faint σ, +20 mmag faint bias).
- **Errors**: background RMS (64 px `Background2D` mesh, evaluated at the source positions) × √(unmasked aperture area) (background-only error).
- **Per-epoch flags** (bits 0–7 of the parquet `FLAGS`): 1 = another catalog source within 5 px, 8 = the 4 px aperture crosses the image edge, 16 = masked (NaN) pixels in the 4 px aperture, 32 = edge/masked pixels only in the larger 6/10 px apertures. Calibration rejects calibrator measurements with 8, 16 or 32 (all apertures are calibrated) and requires the calibrator to be clean in the reference (`FLAG_SE_REF == 0` in the reference catalog). On est_084892 0.1% edge, 0.3% masked, 0.6% outer-only.
- **Output**: LDAC catalogs `PhotCatalogs/…/*_phot.fits` (`LDAC_IMHEAD` = difference-image header, `LDAC_OBJECTS` with `FLUX_APER(4)`, `FLUXERR_APER(4)`, `VECTOR_ASSOC`, …), written to a temp file and renamed, so a crash cannot leave a partial catalog. Directories `SExCatalogs{,_sci}/` and files `*_sexout.fits` found under `--base-dir` are renamed to this layout at startup.

---

## Target coverage diagnostics

ZTF field/CCD/quadrant assignments are based on nominal grid footprints, and ztfquery returns every quadrant *near* the target — not only those that contain it. Occasionally a target that nominally falls within a quadrant's bounding box actually lands outside the active **reference** detector area — in a CCD gap or right at the chip boundary. The pipeline detects and handles this at four levels.

### 1. Reference-footprint gate before the science download

Whenever `--ra/--dec` is given, the pipeline fetches each candidate quadrant's small reference products first, opens `refimg.fits`, converts the target RA/Dec to pixel coordinates via the WCS, and drops any quadrant where the target lands outside the active area — within `--footprint-margin-px` pixels of the edge (default 3 ≈ the 4 px aperture radius):

```
000782_zi_c07_q3: target pixel (1420, 3277) outside active area [3:3069, 3:3077] — dropping quadrant
000782/zi/ccd07/q3: target outside reference footprint — skipping quadrant
```

This runs in **both** the normal and `--purge-batch` download paths, **before any science images are fetched**, so an out-of-footprint quadrant costs neither the (bulk) science download nor spurious photometry. The discriminator is deliberately the *reference* footprint: individual science epochs dither and can cover a target that the reference coadd — which defines where sources are actually measured — does not. The same WCS check also re-runs at startup on any quadrants already on disk. No manual intervention is needed.

### 2. `target_sep_arcsec` / `target_ref_mag` metadata in the parquet

Every per-quadrant light curve parquet records target metadata as file-level keys:

```python
import pyarrow.parquet as pq
meta = pq.read_schema("lightcurves.parquet").metadata
print(meta[b"target_sep_arcsec"])   # nearest ref source to target, arcsec, e.g. b"117.968"
print(meta[b"target_ref_mag"])      # reference AB mag of the target, or b"nan" if NONE
```

**You must check `target_ref_mag`.** If it is `nan`, the target has **no reference-image
detection** — so its `FLUX_4_TOT_uJy` is the **bipolar *difference* flux** (`flux_ref = 0`,
total = difference), *not* a total flux, and the magnitude columns are NaN whenever that
difference is negative. Such a target may also be **blended** with a nearby reference
source (its flux then contaminated by that source's subtraction residual). To recover a
clean light curve you would need the correct deblended reference magnitude and to confirm
the blended neighbour is non-variable. Batch runs also surface this: the target's
`sources_status.csv` reason is **`LACKS_REFIMG_DETECTION`** (rather than `OK`).

A value much larger than the typical inter-source spacing (~5–10 arcsec in a ZTF field) indicates the target position is in an unpopulated or masked region that the WCS check did not catch (e.g. a vignetted corner with valid pixel coordinates but no real detections).

### 3. Placeholder lightcurves plot

When the plots step cannot find any parquet source within 3 arcsec of the target, instead of producing no file it writes a red-text placeholder:

```
lightcurves_000396_zg_c15_q1.png   ← "Target not found: nearest source 117.9" away — likely masked/edge pixels"
```

This makes the failure **visible in the plots directory** rather than requiring users to notice a missing file.

### 4. Per-target reason codes (`target_status.csv` / `sources_status.csv`)

For a `--ra/--dec` run the pipeline records **why** the target did or did not get photometry. The photometry step (`phot`) writes each epoch's target fate under `TargetStatus/` (a directory `--purge-batch` never deletes), and at the end of the run `<base-dir>/target_status.csv` is written as one line `ra,dec,reason` with the coarse, best-across-quadrants reason:

| Reason | Meaning |
|--------|---------|
| `OK` | target has a light curve — ≥1 finite **flux** measurement, **positive or negative** (a fainter-than-reference detection is still a detection; difference photometry is bipolar) — *and* has a reference detection |
| `LACKS_REFIMG_DETECTION` | has a flux light curve but **no reference flux** (`MAG_4_REF` > 90: injected and not measurable on the reference image, e.g. saturated) — `FLUX_4_TOT_uJy` is bipolar *difference* flux, not total; check for blends (see [§2](#2-target_sep_arcsec--target_ref_mag-metadata-in-the-parquet)) |
| `MATCHED_NEIGHBOR` | within `--target-match-radius` of a catalog source (photometered as that source), which was measurable in ≥1 epoch but did not reach the light curve. Runs whose `TargetStatus/` predates 2026-12-14 report any matched target without a light curve here, masked or not |
| `NOT_RECOVERED` | measurable (in frame, unmasked) in ≥1 epoch but no row reached the light curve |
| `ON_MASK` | in-frame but never measurable — `_valid_frac ≤ 0.5` every epoch (target pixel persistently masked); applies to a target matched to a reference source as well as to an injected one |
| `OUTSIDE_FOOTPRINT` | never in-frame in any epoch |
| `NO_EPOCHS` | no epochs were measured |
| `IRSA_EMPTY` | the IRSA lookup returned no epochs for the position: no ZTF coverage, or an IRSA-side problem (the empty answer is not cached; re-run to query again — a target that stays `IRSA_EMPTY` is most likely not covered). An IRSA error page that persists through the retries is a pipeline failure instead (`PIPELINE_FAILED` in batch runs) |
| `QUADRANTS_DEFERRED` | (batch runs) the run finished, but IRSA did not deliver the reference products of one or more quadrants, so they are missing from the light curves; the results are saved, the quadrants are listed in the parquet metadata `quadrants_deferred`, and `update_parquet.py --retry-deferred` adds them (see [Filling in after IRSA outages](#filling-in-after-irsa-outages)) |

`batch_pipeline.py` collects these into `<results-dir>/sources_status.csv` (one `ra,dec,reason` line per target run; the last line per target is current), so a whole batch's good/failed targets — and the reason for each failure — are summarised in one file.

To re-run the targets whose current status is `IRSA_EMPTY` (or `PIPELINE_FAILED`) after a batch has finished:

```bash
awk -F, 'NR > 1 {r[$1","$2] = $3} END {print "ra,dec"; for (k in r) if (r[k] == "IRSA_EMPTY") print k}' \
    RESULTS_DIR/sources_status.csv > rerun_irsa_empty.csv
python ZTFphot/scripts/batch_pipeline.py rerun_irsa_empty.csv [the batch's other options]
```

### Filling in after IRSA outages

IRSA's intermittent 503 / error pages are not waited out: a download that still fails after a few short retries is **deferred**, and the gap is filled by a later update, when IRSA is healthier. What is missing is always determined from the parquet itself, not from the run's directory: `update_parquet.py` compares the parquet's epochs and quadrants with IRSA's current list for the target, so a moved or copied file is filled in the same way.

- **Epochs.** A difference image that cannot be downloaded (or not measured) is left out and recorded in the light-curve metadata: `epochs_deferred` (count) and `deferred_filefracdays` (JSON list; merged files: per quadrant as `{key}_{tag}`, with the top-level `epochs_deferred` the total). Only a genuine HTTP 404 (IRSA's `404 Not Found` page) is a permanent miss (`Epochs/permanent_404s.log`); every other failure is retried by the next run or update.
- **Quadrants.** A quadrant whose reference products (refimg / refsexcat) cannot be downloaded, or whose reference catalog cannot be built, is left out of this run's light curves and recorded in the metadata as `quadrants_deferred` (JSON list of `{field}_{fc}_c{ccd}_q{qid}`). `run_pipeline.py` finishes the other quadrants and exits with code **3**; in batch runs the target is saved as usual with status `QUADRANTS_DEFERRED`.
- **The updater adds quadrants.** Every quadrant IRSA lists for the target that the parquet lacks (deferred, or lost by an older pipeline version) is added with all its epochs — unless the file's quadrant set is fixed: a quadrant-mode batch output (`{field}_{fc}_c{ccd}_q{qid}_…` name) or a run restricted with `--field` / `--ccdid` / `--qid`. A quadrant whose reference image does not contain the target is recorded as `quadrants_off_footprint` and not tried again; one for which IRSA has no reference image at all (a genuine HTTP 404, e.g. some secondary-grid fields) is recorded as `quadrants_no_reference` and not tried again either (if that was all there was to add, the file's deferred flags are cleared without re-running the pipeline); one whose reference products fail for any other reason stays in `quadrants_deferred`. `ztfphot_update` lists the `quadrants_added`.

To fill in later:

```bash
# light curves with deferred epochs or quadrants: re-updated, adding the epochs and quadrants still
# missing within their cuts (plus newer epochs unless --no-new); _updated files are refreshed in place
python ZTFphot/scripts/update_parquet.py RESULTS_DIR --retry-deferred
# batch targets that failed (no parquet, e.g. every quadrant deferred): re-run them (resumes the kept work dirs)
awk -F, 'NR > 1 {r[$1","$2] = $3} END {print "ra,dec"; for (k in r) if (r[k] == "PIPELINE_FAILED") print k}' \
    RESULTS_DIR/sources_status.csv > rerun_failed.csv
python ZTFphot/scripts/batch_pipeline.py rerun_failed.csv [the batch's other options]
```

`update_parquet.py` itself retries a failed reference download only on the next run (`--ref-passes`, default 0); the targets concerned are reported in its summary.

---

## Standalone utilities

These scripts are not wired into `run_pipeline.py` but can be run directly from the `scripts/` directory (unmaintained one-off tools are in `deprecated_scripts/`):

| Script | Function |
|--------|----------|
| `transient_catalog.py` | Augments a reference catalog with additional sources from a CSV (`ra,dec[,name]`) before the photometry step, writing `*_refsexcat_augmented.fits` (which `make_catalog` then prefers). Needed when the target brightened after the ZTF reference epoch and is therefore absent from the reference catalog. Run: `python ZTFphot/scripts/transient_catalog.py --input targets.csv --refsexcat REFSEXCAT [--diffimg DIFF --output OUT]`, or `--base-dir DIR` for every quadrant there. Within the pipeline use `run_pipeline --inject-targets CSV` or `--grabTNSobjs` (TNS public objects catalog). |
| `update_parquet.py` | Adds missing (and, unless `--no-new`, newer) epochs, and missing quadrants (see [Filling in after IRSA outages](#filling-in-after-irsa-outages)), to existing light-curve parquets **without re-downloading the epochs already in them**, recalibrating all photometry with the current pipeline. Inputs must be in the current format (`FLUX_4_DIF_uJy`, `APCORR410`); older files are refused — use `update_old_parquet.py`. A ref-pos parquet and its `_sci` sibling are updated together. Epoch cuts come from the `ztfphot_download` metadata, or `--infer-cuts`. The old epochs are rebuilt as per-epoch catalogs from `FLUX_4_DIF_uJy` (and `FLUX_10_DIF_uJy` in `--lc-columns full` files); the rebuilt reference catalog is completed with every source of the old parquet it lacks (from refsexcat, or as an injected source), so no light curve is lost; then vet → calibrate → flatfield → recalibrate → lightcurves → merge run over old + new epochs. All photometric columns of old and new epochs come from the current pipeline; the output keeps the input's `--lc-columns` preset. Images already on disk are reused instead of downloaded: `--image-dir DIR` (repeatable) and the `base_dir` recorded in the parquet metadata. Writes `<stem>_updated.parquet` (+ `ztfphot_update` metadata) next to the input, or in `--outdir` (pipeline-tree inputs `…/merged/{ra}_{dec}/{band}/lightcurves_merged.parquet` are then named `{ra}_{dec}_{band}_merged_updated.parquet`). Validated on est_084892: restoring 5 removed epochs reproduces a fresh run row for row in all apertures (≤0.004 mmag). Run: `python ZTFphot/scripts/update_parquet.py X_zg_merged.parquet [--dry-run]`, or on a whole directory: `update_parquet.py RESULTS_DIR [--plan] [--recursive] [--redo]` — per target/band/variant it uses whichever of `X_recal.parquet` and `X.parquet` has more epochs (ties: the newer file), pairs ref + `_sci`, skips targets that already have an `_updated` output, continues past failures and prints a summary. Downloads that still fail after short retries (`--download-retries 2`, `--retry-wait 15` s) are **deferred** rather than waited for (recorded as `epochs_deferred` in the output metadata); `update_parquet.py RESULTS_DIR --retry-deferred` later re-runs just those targets (from their `_updated` files, refreshed in place; or batch outputs whose run deferred epochs), adding the epochs still missing within their cuts — the deferred ones, plus newer ones unless `--no-new` |
| `update_old_parquet.py` | Same options and procedure as `update_parquet.py`, for parquets written before 2026-10-21 (no `FLUX_4_DIF_uJy` / `APCORR410`); writes a current-format `slim` parquet. Current-format files are skipped (refresh those with `update_parquet.py`), so both can be run over the same directory. Every old row's raw 4 px difference flux is rebuilt: from `MAG_4_TOT_AB_org` (exact), or — for epochs with total flux ≤ 0 — from `FLUX_4_TOT_AB` and that epoch's calibration factor fitted on its other rows; the reference flux is removed with the zero point the file was built with (`MAG_4_REF`, else `MAGZP_REF_{tag}` metadata). Epochs where the **target** has no 4 px photometry are measured again from the images; rows of other sources without any 4 px photometry are dropped. Validated on est_084892 (old file without `FLUX_4_DIF`): 4 px identical to a fresh run (MAG_4 p99 0.006 mmag; negative-flux rows within 0.0015σ). Run: `python ZTFphot/scripts/update_old_parquet.py RESULTS_DIR --from-updated --recalibrate --infer-cuts` |
| `batch_pipeline.py` | Process a list of targets in sequence, keeping only the final LC parquets and plots for each. Supports two input modes auto-detected by column count: **RA/Dec mode** (2 columns: `ra,dec`) runs the full pipeline including merge; **quadrant mode** (4 columns: `field,ccdid,qid,filtercode`) skips merge, derives the quadrant center from ztfquery field tables for lookup, suppresses target plots (`--no-target`). `--skip-existing` is band-aware in RA/Dec mode (a target is skipped only when a parquet exists for *every* requested band, and the sci variant with `--both`). Writes a coarse good/failed summary to `<results-dir>/sources_status.csv` (see [Target coverage diagnostics](#target-coverage-diagnostics)); it is a log — a re-run appends a line, the last one per target is current. A target whose `run_pipeline` run fails (non-zero exit) is **not saved** (its outputs may be intermediate, e.g. pass-1 light curves) and is recorded as `PIPELINE_FAILED`; its work dir is kept and listed at the end, and re-running the same command resumes it (completed steps are skipped). With `--purge-batch` (always on in batch runs unless 0) the kept work dir is reduced to its catalogs: the difference and reference images are deleted (`run_pipeline --clean-up`), so the resumed run re-downloads only the epochs of the batch that was in progress. Run: `python ZTFphot/scripts/batch_pipeline.py targets.txt [--both] [--bands zg zr] [--workers 20] [--skip-existing]` |
| `replot_merged.py` | Regenerate precision and light curve plots from a merged parquet when the original working directory has been deleted (e.g. after `batch_pipeline.py` cleanup). The light-curve plot includes the binned overlay (`--bin-days`, default 50). Run: `python ZTFphot/scripts/replot_merged.py lightcurves_merged.parquet --ra RA --dec DEC --out-dir plots/ [--bin-days 50]` |
| `lc_viewer.py` | Interactive GUI for browsing merged (or single-quadrant) light curve parquets. Left panel: overview scatter (median mag vs. RMS); click any point to load that object. Right panel: light curve coloured by MAGLIM. Controls: text box for direct object index entry, Prev/Next buttons (ranked by RMS), checkboxes to toggle individual quadrants, MAGLIM ≥ slider to discard shallow epochs, SEEING ≤ slider to discard poor-seeing epochs. Run: `python ZTFphot/scripts/lc_viewer.py path/to/lightcurves_merged.parquet` |
