"""
Analytical (conventional) tight-binding fit of NdNiO3 from MDC-derived points.
Everything needed for the fit is in this one file.  Run:  python analytical_fit.py

DATA   'MDC-derived FS and dispersion data/'
       kF_{75,80,90,150,155}eV.xlsx   Fermi-surface points  (kx, ky in pi/a; MDC direction 'kx' or 'ky')
       Ek_dispersion_{80,150}eV.xlsx  dispersion along X-M  (E-E_F in eV; k_half = distance from X in pi/a)
       All 420 points are used and every point is treated as a band crossing point.

MODEL  Two e_g bands of the tight-binding Hamiltonian that also generated the ML training set
       (same expressions as utils.Spectral_Intensity).  Parameters: t1 (eV), t2/t1, u/t1.
       kz follows from the photon energy: kz = sqrt(0.4*(hv - 4.4 + V) - kx^2 - ky^2), V = 12 eV (units pi/a).
       One kz per point: no kz broadening, no lifetime broadening.

FIT    For every measured point walk along its MDC direction and find where a model band equals the point's
       energy (E_F = 0 for Fermi-surface points, E for dispersion points).  Both bands are searched and the
       crossing nearest to the measured point is taken.
           residual_i = k_measured,i - k_crossing,i          (pi/a)
       Least absolute deviations (L1): minimise sum_i |residual_i| over (t1, t2, u).  NO parameter bounds.
       (The sum of squares has no minimum at finite t1 > 0: it decreases monotonically towards t1 -> 0, driven
        by the 75 eV points; see unbounded_study.py / robust_check.py.)
       The objective is not smooth, so the search is global: differential evolution of the absolute parameters
       (t1, t2, u in eV) in a very wide starting box, 3 seeds, then an unbounded Nelder-Mead refinement.
       Errors: standard deviation over 12 bootstrap resamples of the points.

OUTPUT analytical_fit_all_results.csv   parameters, errors, rms and mean |residual| on all 420 points
       analytical_fit_all_params.npy    [all-data fit, fit without the 75 eV Fermi surface]  as (t1, t2/t1, u/t1)
"""
import os, re, zipfile
import xml.etree.ElementTree as ET
import numpy as np
from scipy.optimize import differential_evolution, minimize

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'MDC-derived FS and dispersion data')
V = 12                                            # inner potential (eV), as in the ML fit
FS_E = [75, 80, 90, 150, 155]                     # photon energies of the Fermi-surface maps
EK_E = [80, 150]                                  # photon energies of the E-k cuts
SEARCH = [(-1.2, 1.2), (-0.4, 0.4), (-2.0, 3.0)]   # t1, t2, u (eV): starting box of the global search, not a bound
NW = int(os.environ.get('SLURM_CPUS_PER_TASK', 1))
REFS = {'ML fit (corrected energy)': (0.3076, 0.0559, 1.9514), "Yong's fit": (0.36, 0.10, 1.85)}


# ------------------------------------------------------------------ 1. data
_NS = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'


def read_xlsx(path):
    """rows of the first sheet (title and header rows dropped); no openpyxl needed"""
    z = zipfile.ZipFile(path)
    strings = []
    if 'xl/sharedStrings.xml' in z.namelist():
        for si in ET.fromstring(z.read('xl/sharedStrings.xml')).findall(_NS + 'si'):
            strings.append(''.join(t.text or '' for t in si.iter(_NS + 't')))
    rows = []
    for r in ET.fromstring(z.read('xl/worksheets/sheet1.xml')).iter(_NS + 'row'):
        row = []
        for c in r.findall(_NS + 'c'):
            v = c.find(_NS + 'v')
            if v is not None:
                row.append(strings[int(v.text)] if c.get('t') == 's' else float(v.text))
        rows.append(row)
    return rows[2:]


def load():
    """list of data sets; each is a dict with
       name, hv (photon energy), kx, ky (pi/a), E (eV, 0 for Fermi-surface points),
       dirx (True: the MDC was taken along kx; False: along ky)"""
    sets = []
    for hv in FS_E:                       # columns: kx, ky, kx_err, ky_err, FWHM, MDC_direction
        r = read_xlsx(os.path.join(DATA, f'kF_{hv}eV.xlsx'))
        sets.append(dict(name=f'FS_{hv}eV', hv=hv,
                         kx=np.array([x[0] for x in r]), ky=np.array([x[1] for x in r]),
                         E=np.zeros(len(r)), dirx=np.array([x[5] == 'kx' for x in r])))
    for hv in EK_E:                       # columns: E-E_F, k_half ; the cut runs along X-M at fixed 1.0
        r = read_xlsx(os.path.join(DATA, f'Ek_dispersion_{hv}eV.xlsx'))
        sets.append(dict(name=f'Ek_{hv}eV', hv=hv,
                         kx=np.array([x[1] for x in r]), ky=np.ones(len(r)),
                         E=np.array([x[0] for x in r]), dirx=np.ones(len(r), bool)))
    return sets


# ------------------------------------------------------------------ 2. model
def both_bands(kx, ky, hv, t1, t2r, ur):
    """lower and upper e_g band (eV) at (kx, ky) on the kz surface of photon energy hv"""
    t2, u = t2r * t1, ur * t1
    kz = np.sqrt(0.4 * (hv - 4.4 + V) - kx**2 - ky**2)
    cx, cy, cz = np.cos(np.pi * kx), np.cos(np.pi * ky), np.cos(np.pi * kz)
    a = -t1 * (cx + cy + 4 * cz) / 2 - 2 * t2 * (cx * cy - 2 * cx * cz - 2 * cy * cz) + u
    d = -t1 * (3 * cx + 3 * cy) / 2 - 2 * t2 * (-3 * cx * cy) + u
    b = -t1 * np.sqrt(3) * (cy - cx) / 2 - 2 * t2 * np.sqrt(3) * (cx * cz - cy * cz)
    r = np.sqrt((a - d)**2 + 4 * b**2) / 2
    return (a + d) / 2 - r, (a + d) / 2 + r


def band(kx, ky, hv, t1, t2r, ur):
    """lower band only (the band of the Fermi-surface arms and of the X-M dispersion)"""
    return both_bands(kx, ky, hv, t1, t2r, ur)[0]


# ------------------------------------------------------------------ 3. residuals
W = 0.35                                  # half-length of the search window along the MDC line (pi/a)
GRID = np.linspace(-W, W, 1401)           # offsets from the measured point, step 0.0005 pi/a


def crossing_residuals(p, s):
    """k_measured - k_crossing for every point of data set s; p = (t1, t2/t1, u/t1).
       A point whose MDC line has no crossing inside +-W gets the residual W."""
    out = np.empty(len(s['kx']))
    for i, (kx, ky, E, dx) in enumerate(zip(s['kx'], s['ky'], s['E'], s['dirx'])):
        x = kx + GRID if dx else np.full_like(GRID, kx)          # the MDC line through the measured point
        y = np.full_like(GRID, ky) if dx else ky + GRID
        with np.errstate(invalid='ignore'):
            lower, upper = both_bands(x, y, s['hv'], *p)
        offsets = []
        for f in (lower - E, upper - E):                         # sign changes = crossings, linearly interpolated
            j = np.where(np.sign(f[:-1]) * np.sign(f[1:]) < 0)[0]
            if len(j):
                offsets.append(GRID[j] - f[j] * (GRID[j + 1] - GRID[j]) / (f[j + 1] - f[j]))
        if not offsets:
            out[i] = W
            continue
        offsets = np.concatenate(offsets)
        out[i] = -offsets[np.argmin(np.abs(offsets))]            # nearest crossing
    return out


def residuals(p, sets):
    return np.concatenate([crossing_residuals(p, s) for s in sets])


# ------------------------------------------------------------------ 4. L1 fit without bounds
def ratios(q):
    """absolute (t1, t2, u) in eV  ->  (t1, t2/t1, u/t1)"""
    t1 = q[0] if abs(q[0]) > 1e-9 else 1e-9
    return np.array([t1, q[1] / t1, q[2] / t1])


def l1(q, sets, w):
    return float((w * np.abs(residuals(ratios(q), sets))).sum())


def l1_minimum(sets, w, seed):
    de = differential_evolution(l1, SEARCH, args=(sets, w), seed=seed, popsize=20, maxiter=80, tol=1e-7,
                                polish=False, workers=NW, updating='deferred')
    nm = minimize(l1, de.x, args=(sets, w), method='Nelder-Mead', options=dict(xatol=1e-6, fatol=1e-9, maxiter=800))
    return (nm.x, nm.fun) if nm.fun < de.fun else (de.x, de.fun)


def fit(sets, label, n_boot=12):
    n = sum(len(s['kx']) for s in sets)
    best = None
    for seed in range(3):
        q, v = l1_minimum(sets, np.ones(n), seed)
        print(f'   seed {seed} -> t1={q[0]:.4f} t2={q[1]:.4f} u={q[2]:.4f} eV   mean|dk| {v / n:.4f}', flush=True)
        if best is None or v < best[1]:
            best = (q, v)
    p = ratios(best[0])
    boot = []
    for b in range(n_boot):                    # bootstrap: resample the points with replacement
        w = np.bincount(np.random.default_rng(100 + b).integers(0, n, n), minlength=n).astype(float)
        boot.append(ratios(l1_minimum(sets, w, b)[0]))
        print(f'   bootstrap {b}: {np.round(boot[-1], 4)}', flush=True)
    err = np.std(boot, axis=0)
    print(f'[{label}] N={n}  mean|dk|={best[1] / n:.4f} pi/a   t1={p[0]:.4f}+-{err[0]:.4f}  '
          f't2/t1={p[1]:.4f}+-{err[1]:.4f}  u/t1={p[2]:.4f}+-{err[2]:.4f}', flush=True)
    return p, err


def table(p, sets, label):
    """rms residual of parameter set p on every data set; returns (rms, mean |residual|) over all points"""
    print(f'\n{label}: t1={p[0]:.4f} t2/t1={p[1]:.4f} u/t1={p[2]:.4f}')
    print('   data set     n   rms (pi/a)   points without crossing')
    tot = []
    for s in sets:
        r = crossing_residuals(np.array(p, float), s); tot.append(r)
        print(f'   {s["name"]:9s} {len(r):4d}   {np.sqrt((r**2).mean()):.4f}       {int((r == W).sum())}')
    tot = np.concatenate(tot)
    print(f'   {"all":9s} {len(tot):4d}   {np.sqrt((tot**2).mean()):.4f}       {int((tot == W).sum())}')
    print(f'   mean |residual| over all points: {np.abs(tot).mean():.4f}')
    return np.sqrt((tot**2).mean()), np.abs(tot).mean()


# ------------------------------------------------------------------ 5. model intensity (figures only, not used in the fit)
def intensity(kx, ky, hv, E, t1, t2r, ur):
    """TB spectral intensity of utils.Spectral_Intensity (both bands, 51-point kz broadening)"""
    t2, u = t2r * t1, ur * t1 - E
    kz0 = np.sqrt(0.4 * (hv - 4.4 + V) - kx**2 - ky**2)
    cx, cy = np.cos(np.pi * kx), np.cos(np.pi * ky)
    M = 0
    for k in range(51):
        zk = kz0 + 0.004 * (k - 25)
        cz = np.cos(np.pi * zk)
        a = -t1 * (cx + cy + 4 * cz) / 2 - 2 * t2 * (cx * cy - 2 * cx * cz - 2 * cy * cz) + u
        d = -t1 * (3 * cx + 3 * cy) / 2 - 2 * t2 * (-3 * cx * cy) + u
        b = -t1 * np.sqrt(3) * (cy - cx) / 2 - 2 * t2 * np.sqrt(3) * (cx * cz - cy * cz)
        r = np.sqrt((a - d)**2 + 4 * b**2) / 2
        w = 1 / ((zk - kz0)**2 + 0.1**2)
        M = M + w / (((a + d) / 2 - r)**2 + 0.1**2) + w / (((a + d) / 2 + r)**2 + 0.1**2)
    return M


# ------------------------------------------------------------------ main
if __name__ == '__main__':
    sets = load()
    print('points per data set:', {s['name']: len(s['kx']) for s in sets}, 'total', sum(len(s['kx']) for s in sets))

    print('\n=== all points ===')
    p_all, e_all = fit(sets, 'all data')
    print('\n=== without the 75 eV Fermi surface ===')
    p_no75, e_no75 = fit([s for s in sets if s['name'] != 'FS_75eV'], 'without FS 75 eV')

    rows = []
    for lab, p, e in [('all data', p_all, e_all), ('without FS 75eV', p_no75, e_no75)] + \
                     [(k, v, [np.nan] * 3) for k, v in REFS.items()]:
        rows.append((lab, *p, *e, *table(p, sets, lab)))          # every parameter set is scored on all 420 points
    with open(os.path.join(HERE, 'analytical_fit_all_results.csv'), 'w') as f:
        f.write('fit,t1_eV,t2_over_t1,u_over_t1,t1_err,t2r_err,ur_err,rms_dk_all_420_points,mean_abs_dk_all_420_points\n')
        for r in rows:
            f.write(','.join([r[0]] + [f'{x:.5f}' for x in r[1:]]) + '\n')
    np.save(os.path.join(HERE, 'analytical_fit_all_params.npy'), np.array([p_all, p_no75]))
