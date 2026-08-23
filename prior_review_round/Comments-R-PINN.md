# Reviewer Comments — R-PINN Manuscript

### General assessment

The manuscript presents a residual physics-informed neural network
framework for predicting the nonlinear forced response of mistuned
bladed disks with geometric nonlinearity. The central idea is to predict
the nonlinear correction to a closed-form linear mistuned response
rather than the full nonlinear response. This is combined with a
Petrov-Craig component-mode-synthesis reduction, a cubic stiffness
tensor identified in the reduced basis, AFT-HBM reference solutions, and
a four-stage curriculum training procedure.

Mistuning, nonlinear forced response, and fast surrogate prediction are
important issues for aero-engine bladed disks, particularly when Monte
Carlo studies over many mistuning patterns and forcing levels are
required. The proposed residual formulation is physically well motivated
and potentially valuable. The manuscript also contains a substantial
computational study, including ablation comparisons, blind-spot tests
over held-out force bands, and computational speedup estimates.

However, the manuscript requires significant revision before it can be
considered for publication. The main issues concern the clarity and
consistency of the mathematical formulation, the definition of the
nonlinear stiffness tensor, the harmonic-balance setup, the amplitude
normalization, the ablation design, and the interpretation of some
physical conclusions. The paper is promising, but in its present form
some claims are stronger than what is fully supported by the methodology
and validation.

### Main strengths

1.  **Relevant and timely problem.**\
    The paper addresses a clear bottleneck in nonlinear mistuned
    bladed-disk analysis: the high computational cost of repeated
    nonlinear frequency-response calculations over many mistuning
    patterns and force levels.

2.  **Physically meaningful residual formulation.**\
    Predicting the nonlinear correction to a closed-form linear response
    is a strong modelling choice. It reduces the dynamic range of the
    learning problem and anchors the surrogate to a physically
    interpretable baseline.

3.  **Integration of ROM, nonlinear dynamics, and scientific machine
    learning.**\
    The workflow combines established structural-dynamics tools --- CMS
    reduction, cubic stiffness identification, AFT-HBM, and continuation
    --- with a modern physics-informed learning framework.

4.  **Useful validation strategy.**\
    The inclusion of blind-spot tests over held-out force-level bands is
    valuable. It is more convincing than a purely random train/test
    split because it probes interpolation across physically distinct
    nonlinear regimes.

5.  **Computational impact.**\
    The reported speedup from nonlinear AFT-HBM calculations to
    millisecond-scale surrogate inference is potentially important for
    design-space exploration and uncertainty quantification.

### Major comments

#### 1. The cubic nonlinear stiffness tensor must be defined more rigorously

The most important technical issue is the definition and use of the
cubic stiffness tensor. The manuscript refers to a cubic tensor, cubic
slabs, self-coupling coefficients, and a cubic restoring force, but the
exact mathematical object being stored and contracted is not
sufficiently clear.

You should explicitly define whether the nonlinear restoring force is
written as

$$[g_3(q)]_i = \sum_{j,k,l} K^{(3)}_{ijkl}\, q_j q_k q_l$$

or whether an approximate slab-based expression is used. If the
implementation does not store the full fourth-order tensor, the
manuscript should clearly state the reduced contraction actually used
and explain its equivalence or approximation relative to the full cubic
force.

The factor (1/6), the symmetry assumptions, and the relation between the
finite-difference tangent-stiffness derivatives and the final cubic
force should be stated explicitly. This is central to the physical
credibility of the work.

#### 2. The harmonic-balance formulation is internally unclear

The manuscript introduces a fundamental-harmonic ansatz, but later
discusses third-harmonic outputs, H = 3 versus H = 5 convergence checks,
and multi-harmonic balance. The exact harmonic content used in the
solver, stored in the dataset, predicted by the network, and enforced in
the physics loss is not consistently described.

You should add a dedicated paragraph or table clarifying:

-   the number of harmonics retained in the AFT-HBM solver;
-   which harmonics are included in the training labels;
-   whether the R-PINN predicts only the fundamental response or also
    the third harmonic;
-   whether the physics residual is enforced on the fundamental only or
    on multiple harmonics;
-   how harmonic convergence was assessed.

This clarification is essential for reproducibility and for assessing
the validity of the physics-informed residual.

#### 3. The amplitude definitions and validity envelope are inconsistent

The manuscript uses several amplitude measures: (u/t), percentages of
blade thickness, physical displacement in millimetres, and tabulated
dimensionless values. These are not always consistent.

For example, some passages refer to perturbations of (u/t = 0.001),
others to (0.1%), and later to validity limits around 2.65%, 3%, or even
4% of blade thickness. Table values such as (u/t = 0.001676) need to be
reconciled with the text describing amplitudes such as 0.17, 2.65%, or
4%.

You should define (u/t) once and use it consistently throughout the
manuscript. If values are reported as percentages, this should be
written explicitly as (100u/t). If millimetre displacements are used,
the blade thickness used for conversion should be given.

This issue is important because the validity of the cubic-only geometric
nonlinearity depends directly on the amplitude range.

#### 4. The ablation study should be strengthened

The current comparison between MLP, PINN, and R-PINN is useful but does
not fully isolate the contribution of each component. The proposed
method combines at least three ingredients: residual prediction,
physics-informed loss, and curriculum training. The present ablation
does not fully separate them.

At minimum, you should add:

-   a **Residual MLP**: residual target and linear anchor, but no
    physics loss;
-   an **R-PINN without curriculum**: same architecture and loss,
    trained directly on the final mistuned nonlinear dataset.

These two additions would allow the paper to distinguish the effect of
the residual formulation from the effect of the physics loss and the
effect of the curriculum.

The interpretation of the current ablation table should also be
corrected. The reported Stage 4 difference between R-PINN and PINN is
much smaller than the difference between PINN and MLP. This indicates
that the physics loss contributes more than the residual anchor in that
comparison, whereas parts of the text imply the opposite.

#### 5. The dataset split and leakage prevention need clearer explanation

The manuscript reports 200 mistuning patterns and train/validation/test
splits of 154/23/23 patterns. This is a good approach if the split is
truly performed at the mistuning-pattern level. However, the paper
should state this explicitly.

A "sample" appears to correspond to a specific combination of mistuning
pattern, mode, engine order, force level, frequency point, and sweep
direction. If so, you should define this clearly. They should also state
that all samples from one mistuning pattern are kept in the same split.
This is necessary to avoid train/test leakage through nearly identical
frequency-response points.

The handling of the tuned stages S1 and S3 also needs explanation, since
pattern-level splitting is less meaningful when there is no mistuning.

#### 6. The treatment of non-converged and branch-jump samples requires more discussion

The manuscript reports that non-converged samples are concentrated in
the deeply nonlinear fold region and are filtered. At the same time,
branch jumps are said to be retained because the surrogate must learn
them. This distinction should be made much clearer.

You should specify:

-   which samples are discarded;
-   which branch-jump samples are retained;
-   whether the same physical operating point can correspond to multiple
    stable responses;
-   how the surrogate handles multi-valued regions;
-   whether errors are separately evaluated near folds.

A global (R²) may hide local failures in the fold region, which is
precisely the region of greatest nonlinear-dynamics interest.

#### 7. Some physical claims are too strong

Several statements should be softened or supported by additional
evidence.

The manuscript repeatedly connects the surrogate to fatigue prediction.
While nonlinear forced-response amplitudes are clearly relevant to
fatigue, the paper does not appear to perform stress recovery,
critical-location analysis, mean-stress correction, or fatigue-damage
accumulation. Therefore, you should avoid wording that implies direct
fatigue-life prediction. A more precise formulation would be: "response
prediction relevant to fatigue assessment."

The statement that cubic hardening in a passive structure does not
increase total modal energy and only redistributes response in frequency
also requires caution. In a frequency-response sense, a hardening
Duffing oscillator may show larger response than the corresponding
linear oscillator over parts of the high-frequency shoulder. If the
dissipative penalty is retained, it should be presented as a
regularization motivated by observed behaviour in the present dataset,
not as a universal physical law.

The claim that linear mistuning analysis is conservative for fatigue
life is also too broad. Without stress and fatigue calculations, this
conclusion is not demonstrated.

#### 8. The discussion of nonlinear cluster compression needs stronger physical support

The observation that the 1B cluster bandwidth compresses with increasing
amplitude is interesting. However, the explanation currently given is
qualitative and not entirely rigorous. You should provide a clearer
modal-eigenvalue argument or additional numerical evidence showing how
the mode-dependent cubic self-couplings cause the observed compression.

If this point is retained as a major physical conclusion, it should be
supported more strongly, for example with a plot of hardening
coefficient versus linear modal frequency or nodal diameter.

#### 9. The figures and captions require careful checking

Several figures appear to carry substantial interpretative weight,
especially those related to blind-spot generalization, ablation,
nonlinear activation, and per-blade localization. The captions should be
made more precise and self-contained.

Each figure should clearly state:

-   the dataset split used;
-   whether the data are training, validation, or held-out test data;
-   the physical quantity plotted;
-   the units or normalization;
-   the meaning of annotations and thresholds.

Figures reporting (u/t), frequency shift, and amplitude should use
consistent notation and units.

#### 10. The paper is too long and repetitive

The Introduction and Discussion are both lengthy and contain repeated
explanations of the same central idea. The paper would be stronger if
reduced and sharpened.

In particular, the Introduction should be shortened and reorganized
around:

1.  mistuned bladed-disk response and computational bottleneck;
2.  nonlinear geometric effects and harmonic-balance cost;
3.  limitations of existing ML/PINN surrogates;
4.  specific contribution of the residual PINN framework.

The novelty statement should be concise and explicit. You should avoid
repeating the same contribution list in the abstract, introduction,
methodology, results, discussion, and conclusion.

### Minor comments

1.  The term "Models and theories" is unusual. "Model formulation" or
    "Methodology" would be more appropriate.

2.  The phrase "secondary eigen basis" and "compact eigen basis" are
    both used. One terminology should be selected and used consistently.

3.  The notation for real and imaginary components contains "lm" in
    places where "Im" appears to be intended.

4.  Several sentences need grammatical correction, for example "Early
    stopping ... terminate a stage" should be "terminates a stage."

5.  The references should be audited carefully. Some references appear
    to be only weakly connected to the claims they support, and some
    recent or future-year references should be checked for complete
    bibliographic information.

6.  "All relevant data are within the paper" is not fully convincing for
    a paper relying on more than 600,000 HBM samples. You should clarify
    whether the trained models, scripts, and dataset can be made
    available, at least partially.

7.  The computational cost comparison should state the hardware and
    precision used for both AFT-HBM and R-PINN inference.

8.  The blind-spot tests should report whether the held-out force bands
    are removed for all modes, all mistuning families, and all patterns.

9.  You should consider adding a table summarizing all model parameters:
    number of modes, number of harmonics, number of mistuning patterns,
    force levels, frequency points, train/validation/test split, network
    size, and loss weights.
