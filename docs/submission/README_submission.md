# Submission package — Statistics and Computing

Target journal: **Statistics and Computing** (Springer Nature). This folder collects what is needed
to assemble the submission. The verified English manuscript is `docs/paper_en.tex` (compiles in the
standard `article` class as a faithful preview); the Springer-template port uses
`sn_frontmatter.tex`.

## Author info — status

- **Author**: Mathias Rodríguez Castro.
- **Affiliation**: Facultad de Ingeniería, Universidad de la República, Montevideo, Uruguay.
- **Corresponding-author email**: `mathiasr@fing.edu.uy`.
- **ORCID**: not registered (optional; free at orcid.org — add later if desired).
- **Funding**: "The author received no specific funding for this work."
- **Repository**: <https://github.com/MathiasRodriguezCastro/latent-moment-diagnostics>.
- **Still to add**: the **Zenodo DOI** (create a GitHub release, then mint a DOI via Zenodo); the
  data-availability statement cites the GitHub URL now and the DOI upon acceptance.

## Porting to the Springer template ([iicol])

1. Get the template (ships `sn-jnl.cls` and the `sn-*.bst` styles):
   Overleaf gallery → *"Springer Nature LaTeX Template"*, or the journal's author area.
   `sn-jnl.cls` is **not** on CTAN, so it must be added to the project.
2. Take `sn_frontmatter.tex` (preamble + title/abstract/keywords) and paste the **body** of
   `paper_en.tex` after `\maketitle` (everything from `\section{Introduction}` to `\end{document}`,
   including *Statements and Declarations* and the appendices).
3. Set the bibliography style to a Springer `.bst` (e.g. `sn-basic` or `sn-mathphys-num`); keep
   `\bibliography{references}`.
4. Compile: `pdflatex → bibtex → pdflatex → pdflatex`.

## Submission checklist (Springer)

- [ ] Manuscript in the Springer Nature template, `[iicol]`, English.
- [ ] **Both** the compiled PDF **and** the editable sources: `*.tex`, `references.bib`,
      `figuras/*.png`, and the `sn-jnl.cls` / `.bst` files. (Missing editable sources can prevent
      the manuscript from being considered for review.)
- [ ] Abstract 150–250 words (current: **203**) and 4–6 keywords (current: **6**).
- [ ] Title page: title, author, affiliation (city/country), corresponding-author email, ORCID.
- [ ] **Statements and Declarations**: competing interests, funding, data & code availability,
      author contributions. (Also entered in the submission system.)
- [ ] Data/code with a persistent identifier: **public GitHub repo + Zenodo DOI**;
      `results/frozen/` CSVs; `run_small.sh` / `run_full.sh` / `reproduce_paper.sh`; `pyproject.toml`;
      `pytest` suite; README with exact commands.
- [ ] Cover letter (`cover_letter.md`) explaining the fit to *Statistics and Computing*.

## Files here

| File | Purpose |
|------|---------|
| `cover_letter.md`     | Cover letter to the editors (fill date/affiliation/ORCID). |
| `sn_frontmatter.tex`  | Springer `sn-jnl` front matter to host the `paper_en.tex` body. |
| `README_submission.md`| This checklist and porting guide. |

The English manuscript itself is `../paper_en.tex` (PDF: `../paper_en.pdf`).
