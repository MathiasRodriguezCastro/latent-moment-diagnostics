# Cover letter — Electronic Journal of Statistics

*[Date]*

Dear Editors,

We submit for your consideration the manuscript **"A finite-sample diagnostic for sparsity and weak
identification in latent moment estimation"** for publication in the *Electronic Journal of
Statistics*.

Estimators of joint probabilities of potential outcomes (e.g. Shingaki & Kuroki, 2021; Kawakami et
al., 2023) recover causal quantities that average effects cannot, but they are notoriously unstable in
finite samples, and a practitioner has no principled signal for when to trust a point estimate. We
show that this instability is the superposition of two distinct, often-conflated failure modes —
**sparsity** (few observations per observable cell) and **weak identification** (a near-singular
mixing matrix) — and that they combine into a single, one-line, data-computable scalar
ρ̂ = σ_min(Â)·√(n·m̂_min).

We believe the paper is a good fit for the *Electronic Journal of Statistics* for several reasons:

- **A computable diagnostic with a decision rule.** Beyond a theoretical scale (proved by the delta
  method), we provide a *collapse law* (RMSE ≈ c/ρ̂, slope ≈ −1) and an *actionable, held-out-validated
  rule* that turns ρ̂ into a reliability verdict on a single dataset — the analogue, for this estimator
  family, of the first-stage F statistic for weak instruments.
- **Honest scope and partial-identification fallback.** When the rule flags "unreliable", we show that
  point-based confidence intervals are valid-but-vacuous or invalid, and we provide identified-set
  bounds with a finite-sample coverage guarantee (proved in the appendix, including a non-degenerate
  Hoeffding band for the sparse regime).
- **Methodological breadth.** The phenomenon is validated across latent dimensions, two distinct
  estimators, several DGP families, the *estimated* (non-oracle) mixing matrix, and random /
  overidentified mixtures — with an explicit, honest characterization of where the law is sharp and
  where ρ̂ is only an ordering device.
- **Reproducibility.** All experiments are driven by a documented Python package with a `pytest` suite,
  frozen result CSVs, and one-command scripts; the code is openly available at
  <https://github.com/MathiasRodriguezCastro/latent-moment-diagnostics> and archived on Zenodo
  (DOI [10.5281/zenodo.20692879](https://doi.org/10.5281/zenodo.20692879)).

The work is original, has not been published elsewhere, and is not under consideration by another
journal. The author has no competing interests to declare. We are not aware of related manuscripts
under review that would affect the assessment of this submission.

Thank you for your consideration.

Sincerely,

Mathias Rodríguez Castro
Universidad de la República · Montevideo, Uruguay · mrodriguezcastro24@gmail.com
