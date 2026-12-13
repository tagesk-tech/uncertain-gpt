# Technical report

[`main.pdf`](main.pdf) is the default four-page technical report linked from
the repository README. [`main.tex`](main.tex) is its LaTeX source. It covers
the shared GPT-2 architecture, the mathematics of the four methods,
optimization, recorded results, verification, and limitations.

## Build and checks

```bash
make -C paper check
make -C paper
```

The build requires Python 3 and TeX Live (`latexmk`, or `pdflatex`). The
bibliography is included in `main.tex`; a separate BibTeX pass is not needed.
The existing GitHub Actions workflow rebuilds and commits `main.pdf` on
report changes, so GitHub visitors can read the PDF directly.

For a local Tectonic build after generating the compact tables:

```bash
python3 paper/tables/make_report_tables.py
cd paper
tectonic main.tex
```

## Where the numbers come from

The existing generators retain the full measured tables under
`tables/generated/`. With run artifacts present, `make_tables.py` and
`make_figures.py` regenerate them. Without `runs/`, they preserve committed
fragments rather than replacing real measurements with placeholders.

`make_report_tables.py` then reads those fragments and generates:

- `report-fusion.tex`: batch-one rows for all four methods, keeping targeted
  parameter work separate from complete training-step time.
- `report-quality.tex`: mixture NLPD, ECE, and epistemic uncertainty for
  every method on both validation and test, retaining each sample count.
- `report-values.tex`: prose timing values, the percentage reduction against
  the unfused baseline, and the maximum reported posterior-region spread.

These are selections and derived values, not new measurements. The generator
rejects duplicate or missing selected rows and mismatched sample counts.
All three fragments are regenerated before the PDF. Never edit generated
values by hand. The compact generator's `--selftest` checks a known-answer
fixture and invalid-evidence cases; `make check` runs it with the existing
table and figure generator checks.

The complete source tables remain available for inspection. `tab-cost.tex`
is retained as the older training-run record; its timing protocol differs
from the fusion benchmark and it is not included in the condensed report.
The unfused posterior-region table and synthetic OOD table also remain
available. Old `sections/`, `preamble.tex`, and `references.bib` files are
retained for historical detail; the default report is self-contained in
`main.tex` and does not include those older sections.

## Scope and reproducibility

The report reuses existing results and does not claim new GPU experiments.
Timings apply to the stated GPU and configuration. Training and quality
results remain limited by their fixed budget, single runs, differing
posterior coverage, and evaluation sample counts.

Raw logs and checkpoints are excluded from Git. A fresh checkout can build
the report from retained fragments, but reproducing the measured values
requires the original run artifacts or new experiments. Source fragments
retain their generation stamps; these are not printed as page footers.

The low-rank Gaussian KL equation uses the normalized prior. The report
documents the constant-term sign discrepancy in the current code's printed
diagnostic without changing the training implementation.
