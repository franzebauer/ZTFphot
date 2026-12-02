import functools
import numpy as np
import pandas as pd
import astropy.io.fits as pf
import os
from pathlib import Path

from astropy.table import Table
from astropy.coordinates import SkyCoord
from astropy.coordinates.matching import match_coordinates_sky

from scipy.optimize import curve_fit
from scipy.interpolate import RegularGridInterpolator

from ztfphot_flags import F


# ── Spatial-correction helpers ────────────────────────────────────────────────

def _unwrap_ra(ra, ra_ref):
    """RA (deg) made continuous across 0/360 around `ra_ref`: values more than 180°
    from ra_ref are shifted by ∓360. Returns the input values unchanged otherwise."""
    ra = np.asarray(ra, dtype=float)
    d  = ra - ra_ref
    return np.where(d >= 180.0, ra - 360.0, np.where(d < -180.0, ra + 360.0, ra))


def _poly2d_basis(ra, dec, ra0, dec0, degree):
    """Design matrix for 2-D polynomial in normalised (u, v) = (RA-ra0, Dec-dec0)."""
    u, v = _unwrap_ra(ra, ra0) - ra0, dec - dec0
    cols = [np.ones_like(u), u, v]
    if degree >= 2:
        cols += [u * u, u * v, v * v]
    if degree >= 3:
        cols += [u**3, u**2 * v, u * v**2, v**3]
    return np.column_stack(cols)


def _fit_poly2d(ra, dec, dm, ra0, dec0, degree):
    """Least-squares 2-D polynomial fit. Returns (coefficients, fitted_values)."""
    A = _poly2d_basis(ra, dec, ra0, dec0, degree)
    coeffs, _, _, _ = np.linalg.lstsq(A, dm, rcond=None)
    return coeffs, A @ coeffs


def _apply_flatfield(ra, dec, ff):
    """Bilinear interpolation of a pre-built flatfield grid at (RA, Dec) positions.

    Parameters
    ----------
    ff : dict with keys 'stat' (2-D array, shape [n_ra, n_dec]),
         'ra_edges', 'dec_edges'  (1-D bin-edge arrays)
    Returns correction in magnitude units (subtract from mag to apply).

    Query positions are clamped to the grid-centre range, so sources in the outer
    half-cell (between the grid edge and the first/last cell centre) and beyond the
    grid receive the nearest cell's correction instead of zero. Without this the
    whole field perimeter — where vignetting makes the correction most needed —
    was left uncorrected (linear interpolation over cell centres extrapolates to
    the fill value outside [centre_0, centre_-1]).
    """
    ra      = _unwrap_ra(ra, 0.5 * (ff['ra_edges'][0] + ff['ra_edges'][-1]))
    ra_cen  = 0.5 * (ff['ra_edges'][:-1]  + ff['ra_edges'][1:])
    dec_cen = 0.5 * (ff['dec_edges'][:-1] + ff['dec_edges'][1:])
    interp  = RegularGridInterpolator(
        (ra_cen, dec_cen), ff['stat'],
        method='linear', bounds_error=False, fill_value=None)
    ra_q  = np.clip(ra,  ra_cen[0],  ra_cen[-1])
    dec_q = np.clip(dec, dec_cen[0], dec_cen[-1])
    return interp(np.column_stack([ra_q, dec_q]))


# ── LDAC reader ───────────────────────────────────────────────────────────────

_HDR_KEYS = ['OBSMJD', 'AIRMASS', 'NMATCHES', 'MAGZP_DIF', 'MAGZPRMS_DIF',
             'CLRCOEFF', 'SATURATE', 'INFOBITS_DIF', 'SEEING', 'MAGLIM', 'PHOTCODE']

# Photometry catalogs (PHOTCODE = 'ztfphot-aper') carry per-epoch flags of the difference
# image: calibrator measurements with an aperture off the image edge or on masked pixels
# (8 | 16 | 32) are rejected. Catalogs without that PHOTCODE have their FLAGS zeroed.
_AP_PHOTCODE = 'ztfphot-aper'


# ── Reference / vetting catalogs, cached per worker process (same file for every epoch) ─

@functools.lru_cache(maxsize=4)
def _ref_table(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path)


@functools.lru_cache(maxsize=4)
def _vet_good(vet_path: str, mtime: float, ref_path: str, ref_mtime: float) -> np.ndarray:
    """IS_GOOD per reference row. The vetting catalog is the reference catalog with an
    IS_GOOD column: used by index when its rows coincide with the reference catalog,
    else matched by position (1")."""
    ref = _ref_table(ref_path, ref_mtime)
    ra, dec = ref['ALPHAWIN_J2000'].to_numpy(float), ref['DELTAWIN_J2000'].to_numpy(float)
    with pf.open(vet_path) as h:
        v = h[1].data
        vra, vdec, vgood = (np.asarray(v['ALPHAWIN_J2000'], float), np.asarray(v['DELTAWIN_J2000'], float),
                            np.asarray(v['IS_GOOD'], bool))
    if len(vra) == len(ra) and np.allclose(vra, ra, atol=1e-7) and np.allclose(vdec, dec, atol=1e-7):
        return vgood
    good = np.ones(len(ra), dtype=bool)
    idx, sep, _ = match_coordinates_sky(SkyCoord(ra=vra, dec=vdec, unit='deg'),
                                        SkyCoord(ra=ra, dec=dec, unit='deg'), nthneighbor=1)
    m = sep.arcsec < 1.0
    good[idx[m]] = vgood[m]
    return good


def _read_ldac(catalog_path):
    """Read an LDAC FITS catalog. Returns (header_dict, astropy Table)."""
    hdul = pf.open(catalog_path)
    data = {}
    for line in hdul[1].data[0][0]:
        key = line[0:line.find('=')].strip()
        if key in _HDR_KEYS:
            data[key] = line[line.find('=') + 1: line.find('/')].strip()
        if key.startswith("INFOBITS"):
            data['INFOBITS_DIF'] = line[line.find('=') + 1: line.find('/')].strip()
        if key.startswith("MAGZPRMS"):
            data['MAGZPRMS_DIF'] = line[line.find('=') + 1: line.find('/')].strip()
        elif key.startswith("MAGZP") and not key.startswith("MAGZPUNC"):
            data['MAGZP_DIF'] = line[line.find('=') + 1: line.find('/')].strip()
    table = Table(hdul[2].data)
    hdul.close()
    return data, table


# ── Main calibration entry point ──────────────────────────────────────────────

def calib_catalog(ref_catalog, input_catalog, output_catalog, img_kind, vet_catalog=None,
                  poly_degree=2, flatfield=None,
                  target_ra=None, target_dec=None,
                  target_match_radius=1.0,
                  residuals_out=None):

    ref_catalog = str(ref_catalog)
    table_ref = _ref_table(ref_catalog, os.path.getmtime(ref_catalog))

    raref  = table_ref['ALPHAWIN_J2000'].values
    decref = table_ref['DELTAWIN_J2000'].values

    # Vetting mask (bad calibration stars flagged by vet_calibration_stars.py); an
    # unreadable vetting catalog raises (calibrate reports it)
    is_good_calib = np.ones(len(table_ref), dtype=bool)
    if vet_catalog is not None and os.path.isfile(str(vet_catalog)):
        is_good_calib = _vet_good(str(vet_catalog), os.path.getmtime(str(vet_catalog)),
                                  ref_catalog, os.path.getmtime(ref_catalog)).copy()

    ref_zp = table_ref['MAGZP_REF'].values
    mag_ref_tot     = [[], [], [], []]
    mag_ref_tot_err = [[], [], [], []]
    for k, px in enumerate(['3px', '4px', '6px', '10px']):
        mag_ref_tot[k]     = table_ref[f'MAG_APER_{px}'].values  + ref_zp
        mag_ref_tot_err[k] = table_ref[f'MAGERR_APER_{px}'].values

    fit_fun = lambda x, n, m: m * x + n
    p0 = [0, 0]

    data, table = _read_ldac(input_catalog)

    alpha = table['ALPHAWIN_J2000']
    delta = table['DELTAWIN_J2000']
    alp   = table['ALPHA_J2000']
    dlt   = table['DELTA_J2000']

    seeing      = data['SEEING']
    saturate    = data['SATURATE']
    airmass     = data['AIRMASS']
    maglim      = data['MAGLIM']
    nmatches    = data['NMATCHES']
    clrcoeff    = data['CLRCOEFF']
    magzp_dif   = data['MAGZP_DIF']
    magzprms_dif = data['MAGZPRMS_DIF']
    infobits_dif = data['INFOBITS_DIF']
    mjd         = data['OBSMJD']

    flags = table['FLAGS']
    is_aper = _AP_PHOTCODE in str(data.get('PHOTCODE', ''))
    if img_kind.casefold() == 'sim' and not is_aper:
        for i in range(len(flags)):
            flags[i] = 0
    cal_reject = F.CAL_REJECT if is_aper else ~0

    clas = table_ref['CLASS_STAR'].values
    # Calibrators must be clean in the reference image (FLAG_SE_REF == 0: no bright
    # neighbour / blend), the same criterion vet_calibration_stars uses.
    ref_clean = (pd.to_numeric(table_ref['FLAG_SE_REF'], errors='coerce').fillna(0).values == 0
                 if 'FLAG_SE_REF' in table_ref.columns else np.ones(len(table_ref), dtype=bool))

    flux_dif     = table['FLUX_APER']
    flux_dif_err = table['FLUXERR_APER']

    # ASSOC-mode object index (1-based; 0 = unmatched)
    _va_raw = table['VECTOR_ASSOC'] if 'VECTOR_ASSOC' in table.colnames else None
    if _va_raw is not None:
        _va_flat = np.array(_va_raw)
        if _va_flat.ndim > 1:
            _va_flat = _va_flat[:, 0]
        vector_assoc = _va_flat.astype(int)
    else:
        vector_assoc = np.zeros(len(table), dtype=int)

    # VECTOR_ASSOC is 1-based; every row indexes the reference catalog (injected
    # targets are catalog rows too). Rows beyond it (a catalog measured with another
    # reference catalog) are dropped.
    matched_mask = (vector_assoc > 0) & (vector_assoc <= len(table_ref))
    if (vector_assoc > len(table_ref)).any():
        print(f"  {int((vector_assoc > len(table_ref)).sum())} row(s) beyond the reference "
              f"catalog dropped (photometry catalog made with another reference catalog)")
    n   = vector_assoc[matched_mask] - 1  # 0-based ref catalog indices
    pos = np.where(matched_mask)[0]        # sexout row indices

    # Reference frame centre for polynomial normalisation
    ra0  = float(np.mean(_unwrap_ra(raref, raref[0])))
    dec0 = float(np.mean(decref))

    # Find target in matched-source array (same position for all apertures)
    tgt_in_matched = -1
    if target_ra is not None and target_dec is not None and len(n) > 0:
        _ra_m   = np.array(alpha[pos])
        _dec_m  = np.array(delta[pos])
        _dra    = (_unwrap_ra(_ra_m, target_ra) - target_ra) * np.cos(np.radians(target_dec))
        _sep_sq = _dra**2 + (_dec_m - target_dec)**2
        _j = int(np.argmin(_sep_sq))
        if np.sqrt(_sep_sq[_j]) < target_match_radius / 3600.0:
            tgt_in_matched = _j

    # Per-step RMS accumulators (recorded for k=1, primary aperture)
    _nc_rms0 = _nc_rms1 = _nc_rms2 = _nc_rmsfc = _nc_rms3 = _nc_rms4 = np.nan
    _tgt_mraw = _tgt_dclin = _tgt_dcpoly = _tgt_dcff = np.nan
    _calib_n  = _calib_m = np.nan

    flux_ref_tot = [[], [], [], []]
    flux_tot     = [[], [], [], []]
    Q_cal        = [[], [], [], []]
    Q_err        = [[], [], [], []]
    flux_ab      = [[], [], [], []]
    fluxerr_ab   = [[], [], [], []]
    magQi        = [[], [], [], []]
    errmagQi     = [[], [], [], []]

    # Intermediate-stage snapshot arrays (k=1 only)
    _ra_c_pre = _dec_c_pre = None
    _dm_st0   = _dm_st1 = _dm_st2 = None

    write = False

    # ── Aperture correction from the reference catalog (4 px → 10 px) ─────────
    # Uses calibration stars in the refcat; ref_zp cancels in the difference so
    # this is purely MAG_APER_4px − MAG_APER_10px on the reference image PSF. The
    # primary aperture is calibrated against the 4 px reference magnitudes and the
    # correction is applied to the calibrated MAG_4 / FLUX_4 at the end (APCORR410
    # header; MAG_4_TOT_AB_org and FLUX_4_DIF stay uncorrected).
    _apcorr_4_10 = 0.0
    _ac_mask = (
        (clas >= 0.7) &
        (mag_ref_tot[1] > 14.) & (mag_ref_tot[1] < 19.0) &
        (mag_ref_tot_err[1] < 0.3) &
        is_good_calib & ref_clean       # unblended: a neighbour would bias the 10 px flux
    )
    if tgt_in_matched >= 0:
        _ac_mask[n[tgt_in_matched]] = False       # nor the target
    if _ac_mask.sum() >= 5:
        _apcorr_4_10 = float(np.median(
            mag_ref_tot[1][_ac_mask] - mag_ref_tot[3][_ac_mask]))
        print(f"  AperCorr 4→10px: {_apcorr_4_10*1000:.1f} mmag  ({_ac_mask.sum()} stars)")

    for k in range(4):
        if len(n) == 0:
            continue

        flags_tmp = flags[pos]
        flagsfin  = flags_tmp
        alphafin  = alpha[pos]
        deltafin  = delta[pos]
        class_star = clas[n]
        alpfin    = alp[pos]
        vector_assoc_fin = vector_assoc[pos]
        dltfin    = dlt[pos]

        flux_dif_tmp     = flux_dif[:, k][pos]
        flux_dif_err_tmp = flux_dif_err[:, k][pos]

        q_mag = mag_ref_tot[k][n]
        q_err = mag_ref_tot_err[k][n]

        flux_ref_tot[k] = 10.0**(0.4 * (np.float64(magzp_dif) - np.float64(q_mag)))
        flux_tot[k]     = np.float64(flux_ref_tot[k]) + np.float64(flux_dif_tmp)

        maginst  = np.where(
            flux_tot[k] > 0,
            np.float64(magzp_dif) - 2.5 * np.log10(np.maximum(flux_tot[k], 1e-30)),
            np.nan,
        )
        magQi[k] = maginst

        errinst    = 1.0857 / (flux_tot[k] / flux_dif_err_tmp)
        errmagQi[k] = errinst

        # Save full matched arrays before calibrator selection (all-source diagnostics)
        maginst_all  = maginst.copy()
        errinst_all  = errinst.copy()
        q_mag_all    = q_mag.copy()

        # ── Calibrator selection ────────────────────────────────────────────
        good_ref_mask = is_good_calib[n] & ref_clean[n]
        if tgt_in_matched >= 0:         # the target is never a calibrator
            good_ref_mask[tgt_in_matched] = False
        fn = np.where(
            (class_star >= 0.7) & ((np.asarray(flags_tmp).astype(int) & cal_reject) == 0) &
            (q_mag > 14.) & (q_mag < 19.0) & (q_err < 0.3) &
            (maginst < 19.0) & (maginst > 14.) & (errinst < 0.3) &
            good_ref_mask
        )
        maginst = maginst[fn]
        ra_c    = alphafin[fn]
        dec_c   = deltafin[fn]

        if len(maginst) <= 15:
            continue

        errinst = errinst[fn]
        q_mag   = q_mag[fn]
        q_err   = q_err[fn]
        errf    = np.sqrt((errinst**2) + (q_err**2))
        diff    = maginst - q_mag

        _nc_rms0_k = float(np.std(diff))
        if k == 1:
            _ra_c_pre  = ra_c.copy()
            _dec_c_pre = dec_c.copy()
            _dm_st0    = diff.copy()

        # ── Step 1: initial linear fit ──────────────────────────────────────
        coefficients, pcov = curve_fit(fit_fun, maginst, diff, p0=p0,
                                       sigma=errf, absolute_sigma=True)
        fit     = fit_fun(maginst, *coefficients)

        res1       = np.abs(diff - fit)
        rms        = np.sum((diff - fit)**2) / len(maginst)
        _nc_rms1_k = float(np.sqrt(rms))
        if k == 1:
            _dm_st1 = (diff - fit).copy()

        # ── Step 2: 3σ iterative rejection ─────────────────────────────────
        l1 = np.where((res1 / (rms**0.5)) <= 3)
        r1 = np.where((res1 / (rms**0.5)) > 3)

        diff2    = diff
        diff     = diff[l1]
        diff_rej = diff2[r1]
        errf     = errf[l1]
        maginst  = maginst[l1]
        ra_c     = ra_c[l1]
        dec_c    = dec_c[l1]

        if len(diff) > 10:
            while len(diff) > 10:
                if len(diff_rej) == 0:
                    break
                coefficients, pcov = curve_fit(fit_fun, maginst, diff, p0=p0,
                                               sigma=errf, absolute_sigma=True)
                fit     = fit_fun(maginst, *coefficients)

                res2     = np.abs(diff - fit)
                rms      = np.sum((diff - fit)**2) / len(maginst)
                l2       = np.where((res2 / (rms**0.5)) <= 3)
                r2       = np.where((res2 / (rms**0.5)) > 3)
                diff2    = diff
                diff     = diff[l2]
                diff_rej = diff2[r2]
                errf     = errf[l2]
                maginst  = maginst[l2]
                ra_c     = ra_c[l2]
                dec_c    = dec_c[l2]

            coefficients, pcov = curve_fit(fit_fun, maginst, diff, p0=p0,
                                           sigma=errf, absolute_sigma=True)
            fit     = fit_fun(maginst, *coefficients)
            var_fit = pcov[0, 0] + maginst**2 * pcov[1, 1] + 2 * maginst * pcov[0, 1]
            final_fit  = fit_fun(magQi[k], *coefficients)
            _nc_rms2_k = float(np.std(diff - fit))
            if k == 1:
                _dm_st2 = (diff - fit).copy()

            Q_cal[k] = magQi[k] - final_fit

            # ── Step 3: 2-D polynomial spatial correction ───────────────────
            # Fit on the linear-ZP calibrator residuals (14–19 mag calibrators).
            _dm_for_poly = (diff - fit)
            if k == 1:
                _nc_rmsfc_k = float(np.std(_dm_for_poly))

            _poly_corr   = np.zeros(len(alphafin))
            _nc_rms3_k   = _nc_rms2_k
            _poly_fitted = np.zeros(len(ra_c))
            try:
                _poly_coeffs, _poly_fitted = _fit_poly2d(
                    ra_c, dec_c, _dm_for_poly, ra0, dec0, poly_degree)
                _poly_corr = _poly2d_basis(
                    alphafin, deltafin, ra0, dec0, poly_degree) @ _poly_coeffs
                _nc_rms3_k = float(np.std(_dm_for_poly - _poly_fitted))
            except Exception as _pe:
                print(f"  Warning: poly2d fit failed k={k}: {_pe}")
            Q_cal[k] = Q_cal[k] - _poly_corr
            # ── end polynomial correction ───────────────────────────────────

            # ── Step 4: stacked flatfield correction ────────────────────────
            _ff_corr   = np.zeros(len(alphafin))
            _ff_at_c   = np.zeros(len(ra_c))
            _nc_rms4_k = np.nan
            if flatfield is not None:
                try:
                    # A sparse quadrant can produce a degenerate flatfield whose
                    # grid is (partly) NaN — too few sources per bin.
                    # Applying it verbatim subtracts NaN and poisons every
                    # magnitude, so treat undefined cells as a zero correction.
                    _ff_corr   = _apply_flatfield(alphafin, deltafin, flatfield)
                    _ff_corr   = np.where(np.isfinite(_ff_corr), _ff_corr, 0.0)
                    _ff_at_c   = _apply_flatfield(ra_c, dec_c, flatfield)
                    _ff_at_c   = np.where(np.isfinite(_ff_at_c), _ff_at_c, 0.0)
                    _nc_rms4_k = float(np.std(_dm_for_poly - _poly_fitted - _ff_at_c))
                except Exception as _fe:
                    print(f"  Warning: flatfield apply failed k={k}: {_fe}")
                Q_cal[k] = Q_cal[k] - _ff_corr
            # ── end flatfield correction ────────────────────────────────────

            # Per-bin RMS for the error floor (7 bins, 14–19.5 mag), from the calibrator
            # residuals after ALL corrections (linear ZP, 2-D polynomial, flatfield).
            # Taken before the spatial steps it would include the zero-point gradients
            # they remove: epochs with a gradient got floors 4-5x the true scatter.
            _res_final   = _dm_for_poly - _poly_fitted - _ff_at_c
            _bin_edges   = [14, 15.5, 17, 17.5, 18, 18.5, 19, 19.5]
            rms_per_bin        = []
            median_mag_per_bin = []
            for _lo, _hi in zip(_bin_edges[:-1], _bin_edges[1:]):
                _bm = (maginst >= _lo) & (maginst < _hi)
                if _bm.sum() < 2:
                    continue
                _r   = _res_final[_bm]
                _rms = np.sum(_r**2) / _bm.sum()
                if _rms == 0:
                    continue
                _l = (np.abs(_r) / _rms**0.5) <= 5
                if _l.sum() > 1:
                    rms_per_bin.append(
                        np.sqrt(np.sum((_r[_l] - np.mean(_r[_l]))**2) / (_l.sum() - 1)))
                    median_mag_per_bin.append(float(np.median(maginst[_bm][_l])))

            # ── Flux steps 1–4: same ZP/poly/flatfield corrections, applied
            # multiplicatively (sign-preserving) so FLUX_k_TOT_AB is calibrated
            # consistently with the magnitude. The linear-fit term is n + m·mag
            # for finite-mag epochs; the rare negative-flux epoch (mag = NaN) falls
            # back to the constant intercept n (m·mag ≲1% and undefined there).
            _zp_ujy      = 10.0**(-0.4 * (np.float64(magzp_dif) - 23.9))
            # epochs with total flux <= 0 (no magnitude): the fit evaluated at the
            # magnitude of |total flux| — symmetric in sign, continuous through 0
            with np.errstate(divide='ignore', invalid='ignore'):
                _mag_abs = np.float64(magzp_dif) - 2.5 * np.log10(np.abs(flux_tot[k]))
            _zp_corr     = np.where(np.isfinite(final_fit), final_fit,
                                    np.where(np.isfinite(_mag_abs), fit_fun(_mag_abs, *coefficients),
                                             coefficients[0]))
            _cal_corr    = _zp_corr + _poly_corr + _ff_corr
            _cal_factor  = 10.0**(0.4 * _cal_corr)
            flux_cal_k   = np.float64(flux_tot[k]) * _zp_ujy * _cal_factor
            flux_ref_ujy = np.float64(flux_ref_tot[k]) * _zp_ujy
            # ── end flux steps 1–4 ──────────────────────────────────────────

            # All-source residual after every correction (dm_3 diagnostic)
            residual_all = Q_cal[k] - q_mag_all if k == 1 else None   # dm_3 diagnostic

            # ── Accumulate diagnostics for k=1 (primary aperture) ──────────
            if k == 1:
                _calib_n  = float(coefficients[0])
                _calib_m  = float(coefficients[1])
                _nc_rms0  = _nc_rms0_k * 1000
                _nc_rms1  = _nc_rms1_k * 1000
                _nc_rms2  = _nc_rms2_k * 1000
                _nc_rmsfc = _nc_rmsfc_k * 1000 if np.isfinite(_nc_rmsfc_k) else np.nan
                _nc_rms3  = _nc_rms3_k * 1000
                _nc_rms4  = _nc_rms4_k * 1000 if np.isfinite(_nc_rms4_k) else np.nan
                if tgt_in_matched >= 0:
                    _tgt_mraw    = float(magQi[k][tgt_in_matched])
                    _tgt_dclin  = float(final_fit[tgt_in_matched]) * 1000
                    _tgt_dcpoly = float(_poly_corr[tgt_in_matched]) * 1000
                    _tgt_dcff   = (float(_ff_corr[tgt_in_matched]) * 1000
                                   if flatfield is not None else np.nan)
                if residuals_out is not None:
                    _dm_st4  = (_dm_for_poly - _poly_fitted).astype(float)
                    _ff_save = (_ff_at_c if flatfield is not None
                                else np.zeros(len(ra_c), dtype=float))
                    _dm_st5  = (_dm_st4 - _ff_save).astype(float)
                    # dm_3: all-source residual after all corrections; dm_4/dm_5:
                    # calibrators post-poly / post-flatfield (the flatfield build reads dm_4).
                    _rtmp = open(str(residuals_out) + '.tmp', 'wb')          # atomic write
                    np.savez(_rtmp,
                             ra_0=_ra_c_pre,  dec_0=_dec_c_pre,
                             dm_0=_dm_st0.astype(float),
                             ra_1=_ra_c_pre,  dec_1=_dec_c_pre,
                             dm_1=_dm_st1.astype(float),
                             ra_2=ra_c,        dec_2=dec_c,
                             dm_2=_dm_st2.astype(float),
                             ra_3=alphafin.astype(float), dec_3=deltafin.astype(float),
                             dm_3=residual_all.astype(float),
                             ra_4=ra_c,        dec_4=dec_c,
                             dm_4=_dm_st4,
                             ra_5=ra_c,        dec_5=dec_c,
                             dm_5=_dm_st5,
                             ra_all=alphafin.astype(float),
                             dec_all=deltafin.astype(float),
                             mag_all=Q_cal[k].astype(float),
                             # Reference magnitude: the unbiased x-axis for the
                             # residual-vs-magnitude panels. mag_all (calibrated) is
                             # censored — epochs with total flux ≤0 have no magnitude
                             # and cannot be binned — so binning by it selects only
                             # the bright-scattered survivors at faint mags and
                             # manufactures a spurious positive residual ramp.
                             qmag_all=np.asarray(q_mag_all, dtype=float),
                             dm_all_pre=(maginst_all - q_mag_all).astype(float),
                             dm_all_post=(Q_cal[k] - q_mag_all).astype(float),
                             # Bipolar FLUX residual (fractional): the uncensored
                             # counterpart of dm_all_post. The magnitude residual is
                             # NaN wherever total flux ≤0, so the faint end of any
                             # all-source panel drawn from it keeps only the
                             # bright-scattered survivors. This keeps every epoch,
                             # negative flux included, and cannot be recovered by
                             # converting dm_all_post after the fact.
                             dflux_all_post=np.asarray(
                                 np.where(flux_ref_ujy > 0,
                                          flux_cal_k / np.where(flux_ref_ujy > 0,
                                                                flux_ref_ujy, np.nan) - 1.0,
                                          np.nan), dtype=float),
                             apcorr_4_10=np.float64(_apcorr_4_10))
                    _rtmp.close()
                    os.replace(str(residuals_out) + '.tmp', str(residuals_out))

            # error floor from the calibrator scatter per magnitude bin (none populated:
            # the photometric error alone)
            interpolation = (np.interp(Q_cal[k], median_mag_per_bin, rms_per_bin)
                             if rms_per_bin else np.zeros(len(Q_cal[k])))
            Q_err[k]      = np.where(errmagQi[k] > interpolation, errmagQi[k], interpolation)

            # Bipolar flux (μJy), fully calibrated (flux_cal_k, steps 1–4 above).
            # Sign-preserving — epochs fainter than the reference survive as NEGATIVE
            # flux (where the magnitude is NaN), so the flux mean is unbiased where the
            # magnitude median is censored. The multiplicative factors carry into the
            # error (fractional error preserved).
            flux_ab[k]    = flux_cal_k
            fluxerr_ab[k] = np.abs(np.float64(flux_dif_err_tmp)) * _zp_ujy * _cal_factor

            # Primary aperture: aperture-correct magnitude and flux to 10 px
            if k == 1:
                Q_cal[k]      = Q_cal[k] - _apcorr_4_10
                _apc_factor   = 10.0**(0.4 * _apcorr_4_10)
                flux_ab[k]    = flux_ab[k] * _apc_factor
                fluxerr_ab[k] = fluxerr_ab[k] * _apc_factor

            if k == 1:                                  # header statistics: primary aperture
                rms_hdr = np.sum((diff - fit)**2) / len(maginst)
                chi_red = (np.sum(((diff - fit)**2) / (errf**2 + var_fit)) / (len(maginst) - 2))
                n_stars = len(maginst)
                write   = True

    # ── Write output catalog ──────────────────────────────────────────────────
    # The epoch is written only if the primary 4 px aperture was calibrated; another
    # aperture without enough calibrators gets NaN columns (not zeros)
    if not write:
        print(f'  {input_catalog}: too few calibration stars in the 4 px aperture — skipped')
        return
    for k in range(4):
        if len(Q_cal[k]) == 0:
            Q_cal[k] = Q_err[k] = flux_ab[k] = fluxerr_ab[k] = np.full(len(pos), np.nan)

    cols = [
        pf.Column(name='ALPHAWIN_J2000',    format='D', array=alphafin),
        pf.Column(name='DELTAWIN_J2000',    format='D', array=deltafin),
        pf.Column(name='MAG_3_TOT_AB',      format='D', array=Q_cal[0]),
        pf.Column(name='MERR_3_TOT_AB',     format='D', array=Q_err[0]),
        pf.Column(name='FLUX_3_TOT_AB',     format='D', array=flux_ab[0]),
        pf.Column(name='FERR_3_TOT_AB',     format='D', array=fluxerr_ab[0]),
        pf.Column(name='MAG_4_TOT_AB',      format='D', array=Q_cal[1]),
        pf.Column(name='MERR_4_TOT_AB',     format='D', array=Q_err[1]),
        pf.Column(name='FLUX_4_TOT_AB',     format='D', array=flux_ab[1]),
        pf.Column(name='FERR_4_TOT_AB',     format='D', array=fluxerr_ab[1]),
        pf.Column(name='MAG_6_TOT_AB',      format='D', array=Q_cal[2]),
        pf.Column(name='MERR_6_TOT_AB',     format='D', array=Q_err[2]),
        pf.Column(name='FLUX_6_TOT_AB',     format='D', array=flux_ab[2]),
        pf.Column(name='FERR_6_TOT_AB',     format='D', array=fluxerr_ab[2]),
        pf.Column(name='MAG_10_TOT_AB',     format='D', array=Q_cal[3]),
        pf.Column(name='MERR_10_TOT_AB',    format='D', array=Q_err[3]),
        pf.Column(name='FLUX_10_TOT_AB',    format='D', array=flux_ab[3]),
        pf.Column(name='FERR_10_TOT_AB',    format='D', array=fluxerr_ab[3]),
        pf.Column(name='FLAGS',             format='D', array=flagsfin),
        pf.Column(name='CLASS_STAR',        format='D', array=class_star),
        pf.Column(name='MAG_4_TOT_AB_org',  format='D', array=magQi[1]),
        pf.Column(name='MERR_4_TOT_AB_org', format='D', array=errmagQi[1]),
        # Raw difference-image flux and error per aperture (counts, MAGZP_DIF units) —
        # the pre-calibration input, kept so a light curve can be recalibrated (or
        # extended with new epochs) from the parquet alone, negative-flux epochs included.
        pf.Column(name='FLUX_4_DIF',        format='E', array=np.asarray(flux_dif[:, 1])[pos]),
        pf.Column(name='FERR_4_DIF',        format='E', array=np.asarray(flux_dif_err[:, 1])[pos]),
        pf.Column(name='FLUX_3_DIF',        format='E', array=np.asarray(flux_dif[:, 0])[pos]),
        pf.Column(name='FERR_3_DIF',        format='E', array=np.asarray(flux_dif_err[:, 0])[pos]),
        pf.Column(name='FLUX_6_DIF',        format='E', array=np.asarray(flux_dif[:, 2])[pos]),
        pf.Column(name='FERR_6_DIF',        format='E', array=np.asarray(flux_dif_err[:, 2])[pos]),
        pf.Column(name='FLUX_10_DIF',       format='E', array=np.asarray(flux_dif[:, 3])[pos]),
        pf.Column(name='FERR_10_DIF',       format='E', array=np.asarray(flux_dif_err[:, 3])[pos]),
        pf.Column(name='ALPHA_J2000',       format='D', array=alpfin),
        pf.Column(name='DELTA_J2000',       format='D', array=dltfin),
        pf.Column(name='VECTOR_ASSOC',      format='J', array=vector_assoc_fin),
    ]
    # the complete file (table + header) is written to a temporary name and renamed,
    # so an interrupted run never leaves a catalog without its header
    hdul = pf.HDUList([pf.PrimaryHDU(), pf.BinTableHDU.from_columns(cols)])
    head = hdul[0].header

    def _hv(v):
        f = float(v)
        return -999.0 if np.isnan(f) else f

    head['fit_rms']      = np.sqrt(rms_hdr)
    head['chi_red']      = chi_red
    head['num_stars']    = n_stars
    head['CALIB_N']      = _hv(_calib_n)
    head['CALIB_M']      = _hv(_calib_m)
    head['CALIB_ZP']     = _hv(_calib_n + _calib_m * 17.0)
    head['APCORR410']    = _hv(_apcorr_4_10 * 1000)       # mmag, 4px→10px, applied to MAG_4/FLUX_4

    head['NC_RMS0']      = _hv(_nc_rms0)
    head['NC_RMS1']      = _hv(_nc_rms1)
    head['NC_RMS2']      = _hv(_nc_rms2)
    head['NC_RMSFC']     = _hv(_nc_rmsfc)
    head['NC_RMS3']      = _hv(_nc_rms3)
    head['NC_RMS4']      = _hv(_nc_rms4)

    head['TGT_MRAW']     = _hv(_tgt_mraw)
    head['TGT_DCLIN']    = _hv(_tgt_dclin)
    head['TGT_DCPOL']    = _hv(_tgt_dcpoly)
    head['TGT_DCFF']     = _hv(_tgt_dcff)

    head['SEEING']       = seeing
    head['SATURATE']     = saturate
    head['AIRMASS']      = airmass
    head['MAGLIM']       = maglim
    head['NMATCHES']     = nmatches
    head['CLRCOEFF']     = clrcoeff
    head['MAGZP_DIF']    = magzp_dif
    head['MAGZPRMS_DIF'] = magzprms_dif
    head['INFOBITS_DIF'] = infobits_dif
    head['OBSMJD']       = mjd
    _tmp = output_catalog + '.tmp'
    hdul.writeto(_tmp, overwrite=True)
    os.replace(_tmp, output_catalog)
