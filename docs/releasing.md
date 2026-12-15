# Tests and builds

Run the following from a checkout of the colocx repository.

```sh
python -m pip install '.[test]' build twine
python -m pytest
python examples/synthetic.py
python examples/plots.py --out /tmp/colocx-figures
python -m build
python -m twine check dist/*
```

The core suite uses synthetic inputs. Optional checks use prusie (install `.[test,susie]`), Numba (install
`.[test,jit]`) and an independently installed pycoloc 0.2.2. No R installation
is needed to run the Python tests. To regenerate the signals reference data
with R coloc 5.2.3 and jsonlite, run the following from the same directory.

```sh
Rscript tests/generate_signals_reference.R
```

For a clean install check, create a new virtual environment, install the wheel
there and run the tests from outside the checkout. Repeat with the source
distribution. The GitHub Actions workflow checks Python 3.10, 3.12 and 3.13.
It has no package publishing step.
