# Contributing to cme_toolkit

Thanks for your interest in improving `cme_toolkit`. This document describes
how to get a development environment set up, how to run the tests, and what
to keep in mind when proposing changes.

## Development setup

Clone and install in editable mode:

```bash
git clone https://github.com/corentinbriat/SRNTools.git
cd SRNTools
pip install -e ".[test,plot,analysis,sbml]"
```

The runtime requirements are NumPy, SciPy and SymPy. The optional `test` extra
adds `pytest` and `pytest-cov`; `plot` adds Matplotlib, `analysis` adds CVXPY
and NetworkX for the SDP and graph-based certificates, and `sbml` adds
`python-libsbml`. Parts of the test suite import each of these, so install all
four extras for a full local run — this is exactly what CI installs.

## Running the tests

```bash
pytest tests/
```

CI runs this same command on every push and pull request, across Python
3.9-3.13 on Linux and macOS, and reports coverage. To see the coverage report
locally:

```bash
pytest tests/ --cov=cme_toolkit --cov-report=term-missing
```

Each test module is additionally runnable as a standalone script (`python3
tests/test_all.py`), which prints one line per check and exits non-zero on
failure. That is handy while iterating, but `pytest tests/` is the
authoritative run — the single-file scripts cover only a fraction of the
package.

The full suite runs in roughly ten seconds on a laptop.

## Building the manual

The LaTeX manual lives in `docs/manual.tex` with bibliography in
`docs/refs.bib`. To build:

```bash
cd docs
pdflatex manual.tex
bibtex manual
pdflatex manual.tex
pdflatex manual.tex
```

## Rebuilding the notebooks

The example notebooks under `notebooks/` are checked in with their outputs
embedded. If you change an example, regenerate the notebooks with

```bash
python3 build_notebooks.py
```

(this script is not shipped in releases but lives at the repository root for
maintainers).

## Coding style

- Two-space or four-space indentation is fine, but match the surrounding
  file; the existing code uses four spaces.
- Public functions and classes need a NumPy-style docstring summarising
  what they do, their parameters, and what they return.
- Cite the relevant theorem or paper section in the docstring when
  implementing a published algorithm. `solve_sfsp` references Gupta et al.
  (2017), `TensorOperator` references Kazeev et al. (2014), and so on.

## Conventions

The package stores generators in column-source convention,
`A[i, j]` is the rate from state `j` to state `i`,
so `dp/dt = A p` and the stationary distribution lies in the right
nullspace of `A`. Some references (notably Gupta et al. 2017) use the
transposed convention; when porting equations from a paper, transpose if
necessary.

## Reporting bugs

Please open an issue with:

- A minimal reproducing script.
- The expected behaviour and the observed behaviour.
- The Python, NumPy, and SciPy versions in use.

## Submitting changes

1. Fork the repository and create a feature branch.
2. Add tests covering your change.
3. Run `pytest tests/` and confirm everything passes.
4. Open a pull request describing the change and linking to any relevant issues.
