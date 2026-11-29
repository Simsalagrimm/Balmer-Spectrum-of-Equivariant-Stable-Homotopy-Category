# Balmer-Spectrum-of-Equivariant-Stable-Homotopy-Category
Visualisation of the Balmer spectrum of the equivariant stable homotopy category, the Zariski Spectrum of the Burnside ring and the subgroup lattice, given a group presentation for a finite group. You can type in a presentation as --pres '<Generators> | <Relations>' or just type in a famous group like Zn (cyclic group), Sn (symmetric group), An (alternating group), Dn (dihedral group), for a specified natural number n. You can also form a product of these groups using x, for example Z2xZ4 
# Balmer spectrum tools
Python 3, no external packages needed for the HTML output (matplotlib only for PNGs).
python group_spectra.py S4
python group_spectra.py Z2xZ4 --out Z2xZ4_all.html
python orbit_category.py A4
python orbit_category.py --pres 'a,b | a^4, b^2, (ab)^2' --out D4_orbit_category
