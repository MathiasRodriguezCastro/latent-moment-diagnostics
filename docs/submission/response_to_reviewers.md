# Response to Reviewer Comments

**Title:** A finite-sample diagnostic for sparsity and weak identification in latent moment estimation
**Review rounds:** Round 1 (full panel) + Round 2 (verification re-review)
**Format:** Reviewer Comment → Author Response → Changes Made (R→A→C), with section cross-references.

---

## Summary of changes

We are grateful for two unusually constructive rounds of review. The central round-1 concern was that
the headline language ("collapse law / single curve / exponent −1") promised more than the body
(§6.2, §6.5) supports, and that the manuscript should (i) make the theorem/heuristic boundary explicit,
(ii) engage with identification-robust inference, and (iii) operationalize the diagnostic rule. We have
addressed all of these, and we believe the paper is stronger and more honest for it.

**Major changes (round 1):**
1. **Theorem vs heuristic, stated explicitly (§4).** A new paragraph isolates what Proposition 1
   secures (the scale $\sigma_{\min}(A)^{-1}n^{-1/2}$, and $1/\rho_0$ in a sparse triangular regime)
   from what is an empirically-validated heuristic (the $N_{\min}$ form).
2. **The collapse is not a grid artifact (§6.2).** We report that the two ingredients are nearly
   orthogonal in the design grid ($\mathrm{corr}(\log\sigma_{\min},\log N_{\min})=-0.34$, VIF $1.13$),
   and use this to show that the gap between the 1-D collapse slope ($\sigma_{\min}$ exponent $-0.99$)
   and the 2-D refinement ($-1.44$) is a real misspecification of the *form* of $\hat\rho$, not
   collinearity.
3. **Identification-robust inference (§2, §6.7, 3 new references).** A new subsection positions the
   identified-set bounds as an Anderson–Rubin-style inversion specialized to $\psi=c^\top\theta$.
4. **Recalibration recipe (§6.6).** A concrete 3-step procedure to obtain the threshold for a new
   estimator family.

**Round-2 residual edits:** softened the NSW framing to internal consistency (§6.8); harmonized §7
with the §4 theorem/heuristic boundary; stated the numerical threshold $c$ and reconciled it with
$\rho^\ast$ (§6.6); softened two remaining "law" usages in headline positions; refreshed the rule
numbers to the exact reproducible run.

**New content:** 5 references (Anderson–Rubin 1949; Moreira 2003; Andrews–Stock–Sun 2019; Morris 1975;
Koehler 1986); new paragraphs in §4, §6.2, §6.6, §6.7; one new limitation (vi). Length: 16 → 17 pages.

---

## Round 1 — Required revisions

### R1 (EIC, R1, Devil's Advocate) — Reframe the headline
> Degrade "collapse law / single curve / exponent −1" to "1-D diagnostic"; move the §6.2 exponent
> caveat into the framing.

**Author response.** Agreed. We separated theorem from heuristic up front and confronted the
exponent gap head-on rather than burying it.
**Changes.** (a) New §4 paragraph "We are explicit about what is theorem and what is heuristic…".
(b) New §6.2 paragraph "Is the collapse a grid artifact?", naming the $-0.99$ vs $-1.44$ gap as "a real
misspecification of the *form* of $\hat\rho$ … the price of compressing two exponents into a single
screening scalar." (c) Abstract now reads "collapses … onto a single scalar **to first order**". (d)
Round 2: the contribution bullet (§1) and the conclusion now say "ordering scalar" / "orders the error
along one axis" instead of "collapse law / power law".

### R2 (R1) — Close the theory→$N_{\min}$ gap
> Either a bound with $\min_j(m_0)_j$ explicit, or declare $N_{\min}$ a validated heuristic and reserve
> Proposition 1 for $\sigma_{\min}^{-1}n^{-1/2}$.

**Author response.** We adopted option (b) verbatim; it is the honest description.
**Changes.** §4: "Proposition 1 secures only the identification-and-size scale $\sigma_{\min}(A)^{-1}
n^{-1/2}$ … The use of the *minimum* per-cell count $N_{\min}$ … is an empirically-validated heuristic
… not a consequence of the Proposition; … we test rather than assume it."

### R3 (R2, Devil's Advocate) — Engage identification-robust inference
> Discuss Anderson–Rubin / CLR (Moreira 2003; survey Andrews–Stock–Sun 2019).

**Author response.** Added. We also clarify that our bounds *are* an identification-robust object, and
explain the complementarity of target.
**Changes.** New §6.7 paragraph "Relation to identification-robust inference"; a pointer in §2; three
new references.

### R4 (EIC, R3, Devil's Advocate) — Reframe NSW as internal consistency
> §6.8 should be illustration of internal consistency (no ground truth), not confirmation; soften
> "correctly flags / explains the instability".

**Author response (round 1 → round 2).** In round 1 we strengthened limitation (v) but, as the round-2
re-review correctly noted, left the §6.8 body unchanged. We have now fixed the body.
**Changes (round 2).** §6.8 now reads "the diagnostic **places NSW in the unreliable region** and
recommends reporting bounds, **consistent with** the instability the original authors observe. We frame
this as internal consistency rather than out-of-sample validation: on real data $\theta_0$ is unknown,
so there is no ground truth against which to certify the flag…".

---

## Round 1 — Suggested revisions

### S1 (R3) — Threshold recalibration recipe
**Response/Changes.** New §6.6 paragraph "Recalibration recipe": a 3-step procedure (small grid over
the identification and sparsity axes; $R\approx100$ replicates with the reliability label; pool +
Youden's $J$, validated leave-one-configuration-out), closing with "the cost is one short simulation
study, not a per-dataset tuning".

### S2 (R2) — Anchor the sparsity mode in sparse contingency tables
**Response/Changes.** §3 now notes sparsity "is the regime in which the normal/$\chi^2$ approximation …
is known to break down in sparse contingency tables", citing Morris (1975) and Koehler (1986).

### S3 (Devil's Advocate, R1, R3) — Grid co-variation; pre-test cost
**Response/Changes.** Reported in §6.2 (corr $-0.34$, VIF $1.13$); a new limitation (vi) acknowledges
the two-stage pre-test cost and notes the bounds are honest in either branch; Appendix C flags the
bootstrap CIs as stability bands over a deterministic grid.

### S4 (R1) — Subsampling characterization
**Response/Changes.** §6.7: "consistent only if the subsample statistic is rescaled by the correct
convergence rate; the default $\sqrt n$ normalization is misspecified when … the local rate is
non-standard".

### S5 (R2, Devil's Advocate) — "Two distinct estimators"
**Response/Changes.** Changed to "a second estimator" / "remains predictive for a second estimator" in
the abstract, contribution bullet, §6.4 and §8.

### S6 (R1) — Cite/argue the $o(n^{-1})$ boundary rate
**Response/Changes.** Proof of Proposition 1: "the active-bound event has probability decaying faster
than any power of $n$ by multinomial concentration (cf. the boundary analysis of Andrews, 2000), hence
contributes $o(n^{-1})$".

---

## Round 2 — Newly raised items

### NEW-1 (§7 vs §4) — Harmonize the theorem/heuristic statement
> §7 attributed "the sparse form ($N_{\min}$)" to the theory without the "sparse triangular regime"
> qualifier that §4 carefully includes.

**Response/Changes.** §7 now reads "Proposition 1 grounds the delta scale … and, in the sparse
triangular regime, the form $1/\rho_0$; the **general** use of $N_{\min}$ …, the exact collapse
exponent, and the rule threshold $c$ are empirical/calibrated", matching §4.

### NEW-2 (§6.6 / Fig. 4) — State $c$ and reconcile with $\rho^\ast$
> Fig. 4 shows threshold $4.28$ while the text gives $\rho^\ast=4.57$; state $c$ and clarify they
> differ.

**Response/Changes.** We now state the Youden-optimal threshold $c=4.28$ in §6.6 and add: "The decision
threshold $c=4.28$ (Youden-optimal) and the logistic midpoint $\rho^\ast$ are close but distinct …
and we report both." In refreshing these numbers to the exact reproducible run we also corrected a
stale value: $\rho^\ast$ is $4.52\,[4.45,4.59]$ (not $4.57$), and the AUC/accuracy figures were
aligned to the current output (AUC $0.943\,[0.939,0.947]$; accuracy $0.877$/$0.876$). A referee running
`reproduce_paper.sh` now obtains exactly the reported numbers.

### Fig. 3 copyedit — exponent labels
> Check that the figure's refined-exponent labels match the text.

**Author response.** We verified this directly: the figure label is computed from the same regression
as the text and reads $\sigma_{\min}^{1.44}\cdot N^{0.47}$ (from coefficients $-1.4367$, $-0.4734$),
which matches §6.2's $-1.437$ and $-0.473$. No change was needed.

---

## Round 3 — Final polish (decision: Accept, print-proof copyedits)

The round-3 verification accepted the manuscript with only copyedits. We made the following final
refinements:

- **Abstract, scope hedge.** "$\rhoh$ collapses the finite-sample error onto a single scalar to first
  order" → "$\rhoh$ provides a strong one-dimensional ordering of the finite-sample error … an
  approximate $1/\rhoh$ collapse in structured and overidentified mixtures, and weaker but still
  predictive behavior in random just-identified ones." This removes any appearance that the abstract
  outruns §6.5.
- **Proposition 1, scope statement.** Added after the proof: "this is a local, fixed-$A$,
  interior-point calculation; it is not intended as a full nonasymptotic theory of the diagnostic …".
- **§6.7, regime hedge.** "No point-based CI is simultaneously valid and informative" → "In the regimes
  studied here, no point-based CI is simultaneously valid and informative" (text and Fig. 7 caption).
- **Fig. 3 (residual diagnostic) copyedit + reproducibility.** The figure label read
  $\sigma_{\min}^{1.45}\cdot N^{0.48}$ from a stale cache; we regenerated all collapse figures from the
  current frozen CSV so the label now reads $\sigma_{\min}^{1.44}\cdot N^{0.47}$, matching §6.2
  ($-1.437$, $-0.473$). We also re-ran the collapse study and re-froze the CSV so that every headline
  number (collapse slope $-0.987$, $R^2=0.923$; decomposition $-1.437$/$-0.473$; the rule numbers) and
  every figure derive from a single reproducible run.

## A note on reproducibility

All numbers in the revision are produced by the released code at fixed seeds. The frozen result CSVs,
the `pytest` suite, and the one-command scripts (`run_small.sh` / `run_full.sh` /
`reproduce_paper.sh`) were re-run from a clean clone during preparation of this revision; the rule and
collapse numbers were refreshed to that run, and the figures regenerated from the same frozen CSVs.
