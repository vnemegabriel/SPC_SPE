# Learning Pathway: Neural Operators as Surrogate Functions for Well Design (SPE SPC 2027)

> **Document Type:** Living Study Guide & Research Workbench (Markdown, vendor-neutral)  
> **Target Outcome:** Move from zero prior knowledge of neural operators to designing, validating, and pitching an original, **2027 SPE Student Paper Contest (SPC)-compliant** research abstract on neural-operator surrogates for well design.  
> **Estimated Core Effort:** 9–13 hours (Core Anchor + Stages 1–5), plus chosen specialization track.

---

## Abstract & Executive Orientation (3-Minute Grasp)

### Why This Pathway Exists
1. **The engineering problem (`[Sourced]`):** High-fidelity PDE/CFD/reservoir simulators are too slow to evaluate thousands of candidate well designs, trajectories, or control schedules. Classical ML surrogates (MLPs, CNNs, low-dimensional polynomials) break when grid resolution, well counts, or operating boundaries change. **Neural operators** learn mappings between infinite-dimensional function spaces ($\mathcal{G}_\theta: a(\cdot) \mapsto u(\cdot)$), running $10^3\text{–}10^6\times$ faster across unseen well configurations.
2. **The real research bottleneck (`[Inference]`):** Fast prediction is no longer enough—the central challenge is turning an operator's output into a **physically valid, optimization-ready surrogate function** (monotonic, conservative, well-behaved at zero drive and flow reversal), especially compared to closed-form algebraic surrogates like the ALAMO $\to$ GAMS MIQCP workflow in your workspace papers.
3. **The 2027 SPC compliance constraint (`[Sourced]`):** Under Rules 4.1, 4.2, and 4.6 of [spc_manual_2027_-_final.pdf](./spc_manual_2027_-_final.pdf), **AI-generated abstract or paper text is strictly prohibited and causes disqualification** (AI is permitted only for spelling/grammar checks on text you author). Building real technical mastery first ensures your work and prose are genuinely yours.

### Document Architecture
```mermaid
flowchart TD
    S0["Sec 1: Concept Anchor"] --> S1["Stage 1: FNO & DeepONet"]
    S1 --> S2["Stage 2: Physics Constraints"]
    S2 --> S3["Stage 3: Well-Design Literature"]
    S3 --> S4["Stage 4: Surrogate Optimization"]
    S4 --> S5["Stage 5: Hands-On Code"]
    S5 --> TR["Amplification Tracks (A-D)"]
    TR --> SPC["2027 SPE SPC Gate"]
```

### Section-by-Section Summary
- **Section 1 — Core Concept Anchor:** One clean comparison separating standard NNs, PINNs, Neural Operators, and algebraic surrogates (ALAMO).
- **Section 2 — Core Learning Stages (1–5):** Sequenced reading, code, and workspace-comparison modules with explicit *Read / Skip* scopes and mastery checkpoints.
- **Section 3 — State-of-the-Art Reference Matrix:** Single canonical lookup of 2024–2026 well-design applications and surrogate-optimization deployment patterns.
- **Section 4 — Amplification Tracks & Extensible Logs:** Plug-and-play specialization branches (Tracks A–D) and blank templates for adding new papers, experiments, and notes without restructuring the document.
- **Section 5 — 2027 SPE SPC Compliance & Abstract Gate:** Mandatory contest rules, judging rubric weights, and an author-owned abstract scaffold.

---

## 1. Core Concept Anchor (Read Once, Refer Back)

| Paradigm | What It Learns | When You Must Retrain | Optimization Compatibility |
| :--- | :--- | :--- | :--- |
| **Classical ML (MLP / CNN)** | Fixed vector or fixed grid $\to$ fixed output | New mesh resolution, different well count, or changed layout | Fast black-box or smooth continuous |
| **PINN** | Solution $u(x,t)$ of **one** PDE instance | Any change to permeability, well layout, or boundary condition | Poor for design loops (retrain per design) |
| **Sparse Algebraic Surrogate (e.g., ALAMO)** | Closed-form polynomial/basis equations from ~30–40 runs `[Sourced]` | New manifold geometry or out-of-range fluid composition | **Exact global optimization** (MIQCP/MINLP with integer binaries) `[Sourced]` |
| **Neural Operator (FNO / DeepONet)** | **Entire PDE solver** mapping input function $a(\cdot) \mapsto$ output function $u(\cdot)$ `[Sourced]` | Only outside trained physics/parameter distribution | **Differentiable** (auto-diff gradients) or `<1 s` black-box for BO/PSO/GA `[Sourced]` |

### Minimal Term Glossary
- **FNO (Fourier Neural Operator):** Applies learned linear weights to low-frequency FFT modes plus a local skip connection; resolution-invariant on regular grids `[Sourced]`.
- **U-FNO / LR-FNO (TFNO):** *U-FNO* adds a parallel U-Net path to sharpen near-well gradients; *LR-FNO / TFNO* applies low-rank tensor (CP) decomposition to slash 3D GPU memory (~66%) `[Sourced]`.
- **DeepONet (Branch + Trunk):** *Branch Net* encodes the input design/function; *Trunk Net* encodes arbitrary continuous query coordinates $(x,y,z,t)$; combined via dot product for mesh-free evaluation `[Sourced]`.
- **PINO / PI-DeepONet:** Neural operators penalized with PDE residuals during training to enforce conservation laws under scarce data `[Sourced]`.
- **Well-mask / Source-sink Channels:** Spatial input channels encoding arbitrary well locations and BHP/rate controls so one FNO handles variable well layouts `[Sourced]`.
- **Autoregressive Rollout Drift:** Error accumulation when feeding step $t$'s prediction back as input to predict step $t+1$ over multi-year production horizons `[Sourced]`.

---

## 2. Core Learning Pathway (Stages 1–5)

> **How to use each stage:** Complete the readings in order, check off the **Mastery Check** before advancing, and record your own takeaways under *My Notes* (kept empty so this file doubles as your study notebook).

### Stage 1: Foundational Architectures — FNO & DeepONet (~3–4 hrs)
- **Goal:** Understand how neural operators map functions to functions and why FNO (spectral/grid) and DeepONet (branch-trunk/coordinate) serve different geometries.
- **Core Readings (`[Sourced]`):**
  1. *Start here for visual intuition (15–20 min):* Karthik Vedula, *Fourier Neural Operators Visually Explained* — [karthikvedula.com](https://karthikvedula.com/) *(live in-browser Darcy Flow & Navier–Stokes FFT walkthrough; replaces Zongyi Li's 2020 blog whose images broke — original GIFs remain viewable via [Wayback Machine](https://web.archive.org/web/*/https://zongyi-li.github.io/blog/2020/fourier-pde/)).*
  2. *Modern practical guide:* Duruisseaux, Kossaifi & Anandkumar (2025), *Fourier Neural Operators Explained: A Practical Perspective* — [arXiv:2512.01421](https://arxiv.org/abs/2512.01421) *(covers FNO, TFNO, PINO, practical pitfalls, and `neuraloperator` v2.0).*
  3. Li et al. (2021), *Fourier Neural Operator for Parametric PDEs* — [arXiv:2010.08895](https://arxiv.org/abs/2010.08895)  
     - *Read:* Sections 1–4, Figure 2. *Skip on first pass:* Theoretical appendix, turbulence details.
  4. Lu et al. (2021), *Learning Nonlinear Operators via DeepONet* — [arXiv:1910.03193](https://arxiv.org/abs/1910.03193)  
     - *Read:* Introduction, Branch/Trunk architecture figure, PDE benchmarks.
  5. *(Optional theory reference)* Kovachki et al. (2023), *Neural Operator: Learning Maps Between Function Spaces* — [arXiv:2108.08481](https://arxiv.org/abs/2108.08481) *(skim Sections 1–2 only).*
- **Mastery Check:**
  - [ ] Explain why FNO achieves zero-shot super-resolution whereas a standard CNN does not.
  - [ ] Explain why DeepONet handles irregular wellbore/manifold boundaries more naturally than vanilla FNO.
- **My Notes:** *(add key equations, questions, or sketches here)*

---

### Stage 2: Physics Constraints & Generalization (~2 hrs)
- **Goal:** Understand why unconstrained data-driven operators fail inside optimization loops and how physics losses stabilize extrapolation.
- **Core Readings (`[Sourced]`):**
  1. Li et al. (2021/2024), *Physics-Informed Neural Operator (PINO)* — [arXiv:2111.03794](https://arxiv.org/abs/2111.03794) *(Read Sections 1–3).*
  2. Wang, Wang & Perdikaris (2021), *Physics-Informed DeepONets* — [arXiv:2103.10974](https://arxiv.org/abs/2103.10974) *(Read Sections 1–2).*
- **Mastery Check:**
  - [ ] Explain how automatic differentiation through DeepONet's Trunk Net enforces PDE residuals without extra mesh discretization.
  - [ ] Identify one failure mode where high $R^2$ on training points still yields an unusable optimization surrogate.
- **My Notes:**

---

### Stage 3: Petroleum Engineering & Well-Design Applications (~3–4 hrs)
- **Goal:** See how Stage 1–2 architectures are adapted to multiphase flow, variable well configurations, long-horizon rollouts, and well control.
- **Core Readings (`[Sourced]`):**
  1. Wen et al. (2022), *U-FNO for Multiphase Flow* — [arXiv:2109.03697](https://arxiv.org/abs/2109.03697) *(sharp near-well saturation/pressure fronts).*
  2. Badawi et al. (2024), *Neural Operator-Based Proxy for Reservoir Simulations Considering Varying Well Settings, Locations, and Permeability Fields* — [arXiv:2407.09728](https://arxiv.org/abs/2407.09728) *(binary well-mask encoding).*
  3. *Sequential Physics-Constrained Neural Operator Forward Modeling for the Norne Reservoir System* (May 2026) — [arXiv:2605.28909](https://arxiv.org/abs/2605.28909) *(skim Abstract + Methods: spectral regularization against rollout drift).*
  4. *Deep Learning-Accelerated Surrogate Optimization for High-Dimensional Well Control in Stress-Sensitive Reservoirs* (Apr 2026) — [arXiv:2604.00352](https://arxiv.org/abs/2604.00352) *(skim Abstract + Methods: surrogate-in-the-loop control).*
- **Mastery Check:**
  - [ ] Sketch how you would encode 3 candidate wells (location + BHP schedule) as input tensors for an FNO vs. a DeepONet.
  - [ ] Explain how spectral regularization mitigates autoregressive drift over long production timelines.
- **My Notes:**

---

### Stage 4: Surrogate Output $\to$ Optimization Model (Local Workspace Synthesis, ~1 hr)
- **Goal:** Contrast neural operators against the exact algebraic-surrogate optimization paradigm already in your repository.
- **Core Readings (Local Workspace `[Sourced]`):**
  1. [CMU_Surrogate-Based_Production_Optimization_2026-09-16.pdf](./papers/CMU_Surrogate-Based_Production_Optimization_2026-09-16.pdf) — focus on **Slides 13–19** (ALAMO sparse fitting, signed $\sqrt{\Delta P}$ transform, prediction-first validation, between-point acceptance tests, and 4-line GAMS MIQCP integration).
  2. [ShutIn_nine_pairs_summary.pdf](./papers/ShutIn_nine_pairs_summary.pdf) — focus on **Slides 9–11** (how discrete shut-in binaries change physical boundary conditions from open pressure to a closed wall, and how calibration handles out-of-distribution topology changes).
- **Mastery Check:**
  - [ ] List 3 physical acceptance tests from the CMU deck (e.g., zero-differential closure, monotonicity, flow-direction sign) that a neural operator surrogate should also pass before optimization.
  - [ ] Articulate when to use an algebraic surrogate (exact MIQCP) vs. a neural operator (high-dimensional fields / variable geometry) vs. a hybrid two-stage coupling.
- **My Notes:**

---

### Stage 5: Minimal Hands-On Implementation (~1–2 hrs)
- **Goal:** Demystify operator code by running one Darcy-flow benchmark end-to-end.
- **Resource (`[Sourced]`):** Official PyTorch library — [github.com/neuraloperator/neuraloperator](https://github.com/neuraloperator/neuraloperator).
- **Exercise:**
  1. Run the **2D Darcy Flow** quickstart (`k(x,y) -> p(x,y)` — single-phase porous-media flow).
  2. Inspect tensor shapes before/after the spectral convolution layer and test evaluation at $2\times$ grid resolution.
  3. Swap `FNO` for `TFNO` (low-rank) and compare parameter count and relative $L_2$ error.
- **Mastery Check:**
  - [ ] Trained and evaluated a 2D Darcy FNO/TFNO locally and measured inference latency per forward pass.
- **My Notes:**

---

## 3. State-of-the-Art Reference Matrix (2024–2026)

### A. Well-Design Domains (`[Sourced]` / `[Inference]`)

| Domain | Maturity | Leading Architectures | Open Research Gaps (SPC Opportunities) |
| :--- | :--- | :--- | :--- |
| **Subsurface Well Placement, Trajectory & Control** | High | FNO, U-FNO, LR-FNO / TFNO, Sequential PINO | Near-well singularities, deviated/multilateral trajectories, hard mass conservation under extrapolation |
| **Wellbore Hydraulics, Drilling & Geomechanics** | Emerging | FNO (annular hydraulics/ECD), PI-DeepONet (horizontal drift-flux VLP–IPR), physics-encoded stress operators | Costly transient CFD/FEM data; irregular eccentric annular/casing geometries |
| **Completion & Hydraulic Fracturing** | Active frontier | Physics-informed En-DeepONet (phase-field fracturing), RTA-validated FNO | Moving fracture-tip discontinuities, multi-well stress shadowing, joint discrete-continuous stage design |

### B. Four Ways Operator Outputs Act as Surrogate Functions (`[Sourced]` / `[Inference]`)
1. **Differentiable Continuous Surrogate:** Auto-diff gradients $\nabla_x J(\mathcal{G}_\theta(x))$ feed SQP / L-BFGS / Adam for continuous BHP/rate/choke optimization without numerical adjoints.
2. **Fast Black-Box Evaluator:** Sub-second forward passes inside Bayesian Optimization, PSO, or Genetic Algorithms for discrete well count/coordinates/trajectories.
3. **Multi-Fidelity & Physics-Constrained Surrogate:** Pre-train on coarse grids and fine-tune on sparse high-fidelity runs (~75% data-cost reduction reported in 2025–2026 studies) with conservation/spectral penalties.
4. **Functional-to-Decision Bridge (Workspace Synergy):** Operator predicts high-dimensional near-well/wellbore/manifold physics, projected into optimization-ready functionals (IPR/VLP curves, pressure drops, lock-out/erosional bounds) and validated with **prediction-first, between-point acceptance tests** before entering a network optimizer.

---

## 4. Amplification Framework (How to Expand This Document)

### Choose Your Specialization Track (Activate One After Stage 5)
- **Track A — Subsurface Well Placement & Production Control:** Add papers on Geo-FNO / GINO for corner-point grids, multi-fidelity transfer learning, and ensemble NPV optimization under geological uncertainty.
- **Track B — Drilling Hydraulics, Wellbore Flow & Geomechanics:** Add papers on FNO annular cuttings transport, PI-DeepONet horizontal drift-flux VLP, and operator surrogates for wellbore collapse / casing loads.
- **Track C — Completion & Hydraulic Fracture Design:** Add papers on En-DeepONet phase-field fracture propagation, EDFM-coupled operators, and multi-stage fracture spacing optimization.
- **Track D — Well-to-Manifold Surrogate Optimization (CMU Bridge):** Benchmark DeepONet/PINO vs. ALAMO on multiphase manifold/wellbore CFD, specifically testing discrete topology switches (well shut-in / lock-out) and bilevel MINLP integration.

### Extensible Literature Log *(Append New Papers Here)*

| # | Year | Authors / Link | Arch. | Well-Design Task | Dataset / Solver | Key Metric & Speedup | Takeaway for My Paper |
| :-: | :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | 2022 | Wen et al. ([2109.03697](https://arxiv.org/abs/2109.03697)) | U-FNO | Multiphase subsurface flow | $\text{CO}_2$-water simulator | $10^4\times$ speedup; sharp fronts | Baseline architecture for near-well gradients |
| 2 | 2024 | Badawi et al. ([2407.09728](https://arxiv.org/abs/2407.09728)) | FNO | Variable well count/location/control | Reservoir simulator | Generalizes to unseen layouts | Binary well-mask input design |
| 3 | 2026 | Norne PINO ([2605.28909](https://arxiv.org/abs/2605.28909)) | PINO | 3-phase black-oil long rollout | Norne benchmark | $R^2 > 0.99$; up to $10^4\times$ speedup | Spectral regularization for rollout stability |
| 4 | 2026 | Stress-Sensitive Control ([2604.00352](https://arxiv.org/abs/2604.00352)) | Deep proxy | Flow-geomechanics well control | Coupled simulator | Multi-order speedup | Problem-informed sampling for control |
| 5 | *TBD* | *Add Track A/B/C/D paper* | | | | | |

### Extensible Experiment & Verification Log *(Populate Once You Run Prototypes)*

| Exp ID | Physics Case | Surrogate Model | Training Samples | Held-Out Error ($L_2$ / MAE) | Between-Point Physics Tests (Pass/Fail) | Inference Time | Notes |
| :--- | :--- | :--- | :-: | :--- | :--- | :--- | :--- |
| `E01` | 2D Darcy (Stage 5) | FNO vs. TFNO | | | Monotonicity / BC check | | |
| `E02` | *My SPC problem* | | | | Zero-drive / conservation / sign | | |

---

## 5. 2027 SPE SPC Compliance & Authoring Gate

All rules below are `[Sourced]` from [spc_manual_2027_-_final.pdf](./spc_manual_2027_-_final.pdf) and standard SPE SPC submission requirements.

### Mandatory Compliance Checklist
- [ ] **Zero AI-generated prose (Rules 4.1, 4.2, 4.6 — NEW FOR 2027):** You personally write 100% of the abstract and paper text. AI is limited strictly to spelling/grammar checking of your own draft. Violation = disqualification.
- [ ] **Authorship (Rule 4.1):** Sole author, or at most **one supporting faculty advisor** as co-author (with permission; you remain lead writer and presenter). Other helpers listed as *Contributors* only.
- [ ] **Eligibility & Originality (Rules 2.1, 2.2, 2.6, 4.4, 4.7):** Active SPE member; graduated `< 12` months before regional contest (presenting work from that degree level); 1 entry per SPE year; coursework/theses allowed; not previously accepted in an SPE peer-reviewed journal or presented at an official SPE Regional SPC.
- [ ] **Scope & Language (Rules 4.3, 4.8):** English only; clearly tied to petroleum engineering (finding, development, or recovery of resources from wells).
- [ ] **Abstract Constraints (Rule 7.3 + SPE Portal):** Hard cap **425 words** (target 320–400); **anonymous body** (no names, university, or title inside abstract text); no figures, tables, references, or commercial promotion.
- [ ] **Deliverable Timing (Rules 3.2, 4.9):** Regional = abstract + 10–20 min presentation + Q&A. International (if you win your region) = full paper (1,000–7,000 words equivalent; 250 words per diagram).

### Judging Rubric Alignment (Section 8.0)
- **Subject Matter (45 pts):** Industry relevance, systematic rigor, originality, technical depth.
- **Supporting Evidence (25 pts):** Concrete quantitative results in abstract/slides, strong Q&A defense.
- **Clarity of Communication (30 pts):** Clear problem statement, method, and engineering takeaway.

### Author-Owned Abstract Drafting Scaffold *(Write Your Own Prose Here)*
1. **Objective / Scope (~60–80 words):** *State the exact well-design bottleneck, why numerical solvers limit optimization, and what surrogate mapping you target.*
2. **Methods, Procedures, Process (~110–140 words):** *Specify data-generating physics, sample count/ranges, operator architecture & input encoding, physics constraints/optimization coupling, and blind validation protocol.*
3. **Results, Observations, Conclusions (~110–140 words):** *Report concrete quantitative metrics (unseen-design accuracy, physical-test pass rate, speedup vs. simulator, and optimization gain—never "results will be discussed").*
4. **Novel / Additive Information (~50–70 words):** *State precisely what is new vs. prior ML proxies and existing petroleum engineering workflows.*
