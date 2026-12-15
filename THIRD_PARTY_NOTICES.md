# Sources and licenses

The colocx repository includes the GNU Affero General Public License version 3
in [LICENSE](LICENSE). The following components retain their source notices.

## pycoloc

The ABF and SuSiE interfaces, regional plots and tests were adapted from
[Wenxin Jiang's pycoloc 0.2.2](https://github.com/LucaJiang/pycoloc),
distributed under GPL-3.0-or-later. See [LICENSE.pycoloc](LICENSE.pycoloc).
The adaptations include `_single.py`, `_pairing.py`, `_math.py`, `_validation.py`,
`result.py`, parts of `plotting.py` and the corresponding ABF, pairing and numerical tests. The public
function names, shared validation, Wakefield calculations and package imports
were updated for colocx. The block method is from the blockcoloc research
project.

## coloc

The [R coloc project](https://github.com/chr1swallace/coloc) declares GPL.
The ABF and SuSiE work in pycoloc follows coloc 6.0.3, commit
`8f20f0bc5e60ffc99e4c2f787bd55fd30cfe7c45`, including `R/claudia.R`,
`R/susie.R` and `R/check.R`. The original authors include Chris Wallace,
Claudia Giambartolomei, Tom Willis and Jeffrey Pullin, with contributions
from Vincent Plagnol.

The Python signals implementation follows Chris Wallace's algorithms in
`R/split.R` from coloc 5.2.3. Authors of that release include Chris Wallace
and Claudia Giambartolomei, with contributions from Vincent Plagnol.
The [reference generator](tests/generate_signals_reference.R) runs that
release on synthetic data. See [the method documentation](docs/method.md)
for implementation differences.

Dataset diagnostics, prior sensitivity and fine mapping follow the R coloc
5.2.3 and 6.0.3 workflows. See the [R interface guide](docs/r-api.md) for
the Python equivalents and differences.

NumPy, SciPy, pandas, Matplotlib, optional Numba and fine-mapping tools are distributed
separately. The package includes no susieR or prusie source code.
