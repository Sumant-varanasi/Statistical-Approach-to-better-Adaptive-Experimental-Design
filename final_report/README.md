# Final report

`ACOD310_Final_Report.pdf`: the final report of the project (ACL template, 4 pages + references).

| File | What it is |
|---|---|
| `ACOD310_final_report.tex` | the report, on the ACL template (final version) |
| `acl.sty`, `acl_natbib.bst` | the ACL style files |
| `custom.bib` | the references |
| `fig_real_data.pdf` | Figure 1, drawn by `make_report_figure.py` from the stored results in `../validation/results/` |

To rebuild:

```bash
python make_report_figure.py .. fig_real_data.pdf     # Figure 1 (needs matplotlib)
pdflatex ACOD310_final_report && bibtex ACOD310_final_report && pdflatex ACOD310_final_report && pdflatex ACOD310_final_report
```

It also compiles on Overleaf: upload the six source files of this folder.
