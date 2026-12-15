# Sources and licenses

colocx is distributed under the GNU Affero General Public License, version 3
or any later version; see [LICENSE](LICENSE).

## coloc

The [R coloc project](https://github.com/chr1swallace/coloc) declares GPL.
The ABF and SuSiE implementations follow coloc 6.0.3, commit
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
5.2.3 and 6.0.3 workflows. See the [user guide](docs/guide.md) for the
Python equivalents.

NumPy, SciPy, pandas, Matplotlib and the optional prusie fine-mapping
package are distributed separately. colocx includes no susieR or prusie
source code.
