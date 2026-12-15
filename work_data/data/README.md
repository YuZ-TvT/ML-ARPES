# Experimental data

The ARPES data are not distributed with this repository. They are available from the authors upon
reasonable request. The scripts expect the following layout in this folder.

## `NdNiO3/`

| Folder | Content | Files |
|---|---|---|
| `75eV_1st`, `80eV_1st`, `90eV_1st`, `150eV_1st`, `155eV_1st` | Fermi-surface maps, first Brillouin zone | `FSdata.txt`, `columnlabel.txt`, `rowlabel.txt` |
| `80eV_XtoM`, `150eV_XtoM` | Band dispersion along X-M | `FSdata.txt`, `energy.txt`, `momentum.txt` |

## `Manganites/`

| Folder | Content | Files |
|---|---|---|
| `82eV`, `88eV`, `120eV`, `150eV` | Fermi-surface maps | `FSdata.txt`, `columnlabel.txt`, `rowlabel.txt` |
| `Ek_82eV` | Band dispersion | `FSdata.txt`, `energy.txt`, `momentum.txt` |

`columnlabel.txt` / `rowlabel.txt` / `momentum.txt` are momenta in inverse angstrom, `energy.txt` is
E - E_F in eV, and `FSdata.txt` is the intensity matrix.

The MDC-derived peak positions used for the peak-position fit (`Notebook/analytical_fit/`) are expected in
`Notebook/analytical_fit/MDC-derived FS and dispersion data/` (`kF_<hv>eV.xlsx`, `Ek_dispersion_<hv>eV.xlsx`).
