# Submission package — Electronic Journal of Statistics (EJS)

Target journal: **Electronic Journal of Statistics** (IMS co-sponsored). The submission manuscript is
**`docs/paper_ejs.tex`**, written in the official IMS `imsart` class (`\documentclass[ejsv2]{imsart}`).
It compiles to `docs/paper_ejs.pdf` (18 pp.). `docs/paper_en.tex` (standard `article` class) is kept as
a readable preview; `sn_frontmatter.tex` is the legacy Springer port (superseded — ignore for EJS).

## Ready-to-upload bundle

**`ejs_submission.zip`** is the self-contained upload bundle (15 files: `paper_ejs.tex`,
`paper_ejs.bbl`, `references.bib`, `imsart.cls/.sty/.bst`, the 7 figures used by the manuscript
`figuras/{F1,F2,F3,F4,F5,F7,F8}.png`, `paper_ejs.pdf`). It is
verified to compile standalone from the `.bbl` alone (no BibTeX), exactly as EJS processes it. Rebuild
it any time with **`bash docs/submission/make_ejs_bundle.sh`**.

## Author info — status

- **Author**: Mathias Rodríguez Castro.
- **Affiliation**: Independent researcher, Montevideo, Uruguay.
- **Corresponding-author email**: `mrodriguezcastro24@gmail.com`.
- **ORCID**: not registered (optional; free at orcid.org — add via `\orcid{...}` in `\author` if desired).
- **Funding**: none (`\begin{funding}` in the manuscript).
- **Repository**: <https://github.com/MathiasRodriguezCastro/latent-moment-diagnostics>.
- **Zenodo DOI**: [10.5281/zenodo.20692879](https://doi.org/10.5281/zenodo.20692879).
  ⚠️ Re-mint a fresh version DOI from a new GitHub release that matches the submitted PDF.

## How to compile `paper_ejs.tex`

The IMS class/style/bst files are vendored next to the manuscript (`imsart.cls`, `imsart.sty`,
`imsart-number.bst`), so it compiles out of the box:

```
cd docs
pdflatex paper_ejs       # writes paper_ejs.pdf
bibtex   paper_ejs       # creates paper_ejs.bbl from references.bib (imsart-number style)
pdflatex paper_ejs
pdflatex paper_ejs
```

Structure already in place (per `ejs-sample.tex`): `\begin{frontmatter}` with `\title` / `\runtitle` /
`\begin{aug}` (author + address + `\runauthor`) / `\begin{abstract}` (200 words, within the EJS
200-word limit) / `\begin{keyword}[class=MSC]` (Primary 62F12, 62H12; secondary 62D20) /
`\begin{keyword}` (6 keywords); body §1–§8; `\begin{appendix}` A–D; `\begin{acks}` (competing interests
+ data/code availability); `\begin{funding}`; `\bibliographystyle{imsart-number}`.

## Submission checklist (EJS / IMS)

- [ ] Manuscript in the `imsart` class, option `ejsv2` (done: `paper_ejs.tex`).
- [ ] Upload the compiled **PDF** and the **editable sources**: `paper_ejs.tex`, `paper_ejs.bbl`
      (EJS does not run BibTeX — submit the `.bbl`), `references.bib`, `figuras/*.png`, and
      `imsart.cls` / `imsart.sty` / `imsart-number.bst`.
- [ ] Abstract ≤ 200 words (current: **200**) and keywords + MSC2020 codes (done).
- [ ] Frontmatter complete: title, running head, author, affiliation (city/country), email; ORCID optional.
- [ ] Acknowledgments (competing interests + data/code availability) and Funding sections (done).
- [ ] Reproducibility: public GitHub repo + Zenodo DOI; `results/frozen/` CSVs; `pytest` suite;
      `run_small.sh` / `run_full.sh` / `reproduce_paper.sh`; `pyproject.toml`; README with exact commands.
- [ ] Cover letter (`cover_letter.md`) explaining the fit to EJS.
- [ ] Response-to-reviewers letter (`response_to_reviewers.md`) — only if EJS requests it / for a revision.

## Files here

| File | Purpose |
|------|---------|
| `cover_letter.md`          | Cover letter to the EJS editors (fill the date). |
| `response_to_reviewers.md` | Item-by-item R→A→C record of the simulated review rounds (for a revision). |
| `sn_frontmatter.tex`       | Legacy Springer `sn-jnl` front matter (superseded by `paper_ejs.tex`). |
| `README_submission.md`     | This checklist. |

The EJS manuscript is `../paper_ejs.tex` (PDF: `../paper_ejs.pdf`); the `article`-class preview is
`../paper_en.tex`.
