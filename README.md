# Balmer-Spectrum-of-Equivariant-Stable-Homotopy-Category
Visualisation of the Balmer spectrum of the equivariant stable homotopy category, the Zariski Spectrum of the Burnside ring and the subgroup lattice, given a group presentation for a finite group.
# Balmer spectrum tools
Python 3, no external packages needed for the HTML output (matplotlib only for PNGs).

python group_spectra.py S4
python group_spectra.py Z2xZ4 --out Z2xZ4_all.html
python orbit_category.py A4
python orbit_category.py --pres 'a,b | a^4, b^2, (ab)^2' --out D4_orbit_category
