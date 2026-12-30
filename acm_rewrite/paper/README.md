# Paper: ACM sigconf submission

Anonymized LaTeX source for the resubmission, built from the results in `../analysis/`.

| File | What it is |
|---|---|
| `main.tex` | The paper (`acmart`, `sigconf,review,anonymous`) |
| `references.bib` | Bibliography (literature from the earlier draft, plus data sources) |
| `acmart.cls`, `ACM-Reference-Format.bst` | Copied unchanged from `template/acm_template/` (acmart v2.22) |
| `figures/make_figures.py` | Builds `figures/*.pdf` and `tables/*.tex` from `../analysis/**/tables/*.csv` and `../data/processed/` (read only) |
| `tables/*.tex` | Generated table rows; regenerate rather than edit |

Build (about 1 minute):

```
cd acm_rewrite/paper
/opt/anaconda3/envs/cs474/bin/python figures/make_figures.py   # after any rerun of the analysis
latexmk -pdf main.tex
```

Figures embed TrueType fonts (`pdf.fonttype = 42`), so the PDF has no Type 3 fonts.
Page budget: 9 pages including the appendix, references excluded.
