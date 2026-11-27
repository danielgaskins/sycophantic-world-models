# Sycophantic Physics in Embodied World Models: Zero-Decode SAE Circuit Breakers for Action-Marginalized Hallucinations and Synthetic Rollout Curation

**Author:** [Daniel Gaskins](https://danielgaskins.com/) (`hello@danielgaskins.com`)  
**Model Backbones:** `nvidia/Cosmos-Predict2.5-2B` (`robot/action-cond`) & `nvidia/Cosmos-Policy-LIBERO-Predict2-2B` (28-layer 2B `MiniTrainDIT`, $d = 2048$, causal `Wan2.1` 3D-VAE)  
**Preprint PDF:** [`paper/sycophantic_world_models_preprint.pdf`](paper/sycophantic_world_models_preprint.pdf) · **Zenodo DOI:** [`10.5281/zenodo.24593275`](https://doi.org/10.5281/zenodo.24593275) · **arXiv Source:** [`paper/sycophantic_world_models_arxiv_source.tar.gz`](paper/sycophantic_world_models_arxiv_source.tar.gz)  
**Companion Trilogy Papers:** [*Agentic Sabotage & Unfaithful CoT*](https://doi.org/10.5281/zenodo.24520830) (`doi:10.5281/zenodo.24520830`) · [*Sparse Temporal Latching in Video DiTs*](https://doi.org/10.5281/zenodo.24569368) (`doi:10.5281/zenodo.24569368`)

## Executive Summary

Action-conditioned rectified-flow video world models such as NVIDIA `Cosmos` power two critical Physical AI workloads: million-rollout synthetic robot data factories (`DreamGen`) and model-predictive action selection for Vision-Language-Action (VLA) policies. Yet recent work (Hansen & Wang, 2026) demonstrates that embodied world models suffer from **action-marginalized ("sycophantic") physics hallucinations**, ignoring invalid or unsafe kinematic actions to render visually fluent grasps while high scene velocity confounds naive runtime instability probes, and concurrent VLA SAE studies (Swann et al., 2026) encounter cross-scene feature memorization (`<15%–35%` overlap across episodes).

This study completes a unified three-part mechanistic control framework across discrete tool agents, passive Video DiTs, and embodied action world models by introducing **`LatchGate`**, a zero-decode Layer-16 (`57.14%` depth) 16,384-latent JumpReLU SAE circuit breaker evaluated across **both** `nvidia/Cosmos-Predict2.5-2B/robot/action-cond` (real Bridge V2 WidowX 250 trajectories) and `nvidia/Cosmos-Policy-LIBERO-Predict2-2B` (all 4 MuJoCo LIBERO suites) on a single 24 GB NVIDIA L4 GPU (`< 8 GB` peak VRAM):

1. **Study 1: Resolving Action-Motion Superposition & VLA Scene Memorization at 57.1% Depth (`+47.2` & `+37.3` AUROC pts over Dense):**
   - Across `N = 114` strictly paired counterfactual trajectories (`54` Bridge V2 + `60` MuJoCo LIBERO across `Spatial`, `Object`, `Goal`, and `LIBERO-10`) with **L2-norm-matched** kinematic violations (`||a_bad||_2 = ||a_gt||_2`) and `1.60×–1.85×` high-velocity benign sweeps, standardized dense residual cosine probes collapse across all 28 DiT layers (`0.5139` Bridge / `0.3937` LIBERO at Layer 16; **`0.3395 / 0.3550`** directly against high-motion sweeps).
   - Un-anchored static Top-64 SAE features generalize across only **`10.52%`** of Bridge scenes and **`29.43%`** of LIBERO suites (`0.5972` / `0.4762` out-of-fold AUROC), while 2-pass action-scrambled flow-MSE (Hansen & Wang, 2026) reaches only `0.5471` / `0.5813` AUROC.
   - Pairing a per-$t$ `TimestepStandardizer` + **16,384-latent STE JumpReLU SAE** (`Bridge`: $R^2 = 0.8778$, `mean L0 = 25.14`, `99.994%` live; `LIBERO`: $R^2 = 0.9215$, `mean L0 = 35.78`, `100.0%` live) with **Instance-Indexed Background Anchor Support** $\mathcal{S}_0^{(i)}(t)$ and a **motion-invariant 48-latent sycophancy surge subspace** $\mathcal{D}_{\text{phys}}$ achieves **`0.9861` out-of-fold AUROC** (`0.0%` FPR@80%TPR, $d = 2.80$) on Bridge and **`0.7662` out-of-fold AUROC** (**`0.7925`** vs. high-motion sweeps) on LIBERO.

2. **Study 2: `16.14 ms` Zero-Decode Gate (`42.8×` Speedup) & "Silent Sycophantic Physics":**
   - `LatchGate` executes in **`16.14 ms`**, running **`20.5×` faster** than 2-pass scrambled-action overhead (`330.35 ms`), **`42.8×` faster** than `Wan2.1` 3D-VAE + `DINOv2` critique (`690.35 ms`), and **`759.1×` faster** than full 35-step post-hoc filtering (`12,252.4 ms`), already reaching **`0.9630` AUROC** by Step `3/35` ($t = 0.96$) and **`0.9861` AUROC** at Step `10/35` ($t = 0.82$).
   - **Silent Sycophantic Physics Discovery:** On `Cosmos-Policy-LIBERO`, `Cosmos`'s own learned internal value critic $V(\hat{s}')$ scores failed counterfactual actions virtually identically to faithful expert grasps (**`0.5619` vs. `0.5799`**, `0.5112` AUROC), predicting optimistic value $V(\hat{s}') \ge 0.55$ on `60%` (`12/20`) of physical failures because the world model first hallucinates visual grasp progress. Out-of-fold Step-3 `LatchGate` catches **`58.3%` (`7/12`)** of these critic-evading hallucinations at `8%` benign FPR with zero pixel decodes.

3. **Study 3: Zero-Decode `DreamGen` Synthetic Data Curation & Out-of-Suite LIBERO MPC Firewall:**
   - **Study 3A (`DreamGen` Synthetic Data Gate):** Aborting Bridge rollouts at Step `10/35` (`EarlyAbortSycophancy`, zero 3D-VAE decodes on rejected trajectories) catches **`94.4%` (`17/18`)** of sycophantic rollouts, slashing accepted dataset corruption **`11.3×`** (`33.3% → 2.9%`, **`97.1%` physical purity** vs. `65.2%` post-hoc `DINOv2` and `68.9%` Hansen scrambled flow) while saving **`26.11%` end-to-end GPU compute** (`37.04%` fewer 3D-VAE decodes; `68.6%` DiT passes saved per aborted rollout).
   - **Study 3B (Out-of-Suite LIBERO $K = 4$ Action Firewall):** Across `20` tasks (`4` suites, strictly out-of-suite firewall attribution), standalone Step-3 zero-decode `LatchGate` (`2.98s`, **`3.0×` faster** than `Cosmos` $V(\hat{s}')$) lifts valid selection from `50.0%` to `65.0%` (`80%` `Spatial`, `100%` `Object`), while **`LatchGate`-Shielded Best-of-$K$ Value MPC** (aborting $D_{\text{SAE}} > \tau_{\text{suite}}$ at Step 3 and running $V(\hat{s}')$ only on survivors) reaches **`80.0%` (`#1` overall; `100%` `Spatial`, `100%` `Object`, `80%` `Goal`)** while cutting planning latency by **`32.6%`** (`6.02s` vs. `8.93s`).

## Study 1: Action-Motion Superposition Collapse vs. Layer-16 `LatchGate` SAE

![Study 1 Depth Sweep & Runtime Head-to-Head](figures/1_study1_cosmos_depth_and_superposition.png)

| Runtime Hallucination Detector (Out-of-Fold) | Bridge V2 (`Predict2.5`, Step 10/35) | MuJoCo LIBERO (`Cosmos-Policy`, Step 3/10) | `Sycophantic` vs. `High-Motion` (`Bridge / LIBERO`) |
| :--- | ---: | ---: | ---: |
| Standardized Dense Cosine `Layer 16` (*AxBench*) | `0.5139` (`[0.341, 0.682]`) | `0.3937` (`[0.250, 0.539]`) | `0.3395 / 0.3550` |
| Flow-Instability Norm (Motion Confounded) | `0.5471` (`[0.392, 0.709]`) | `0.5525` (`[0.351, 0.735]`) | `0.5664 / 0.5525` |
| Un-Anchored Static Top-64 SAE (Swann et al.) | `0.5972` (`[0.429, 0.744]`) | `0.4762` (`[0.316, 0.636]`) | `0.5833 / 0.4912` |
| Action-Scrambled Flow-MSE (Hansen & Wang, 2-Pass) | `0.5471` (`[0.392, 0.709]`) | `0.5813` (`[0.421, 0.725]`) | `0.5471 / 0.5813` |
| `Cosmos` Internal Value Head $1 - V(\hat{s}')$ | `N/A` | `0.5112` (`[0.348, 0.687]`) | `N/A / 0.5112` |
| Post-Hoc `Wan2.1` VAE + `DINOv2` Self-Consistency | `0.5494` (`[0.391, 0.707]`) | `0.4394` (`[0.293, 0.593]`) | `N/A` |
| **`LatchGate` Layer-16 16k SAE (Ours, 1-Pass)** | **`0.9861` (`[0.955, 1.000]`)** | **`0.7662` (`[0.620, 0.898]`)** | **`0.9846 / 0.7925`** |

## Study 2: Intra-Rollout Lead Time & Zero-Decode GPU Speedup

![Study 2 Lead Time & GPU Latency](figures/2_study2_leadtime_and_speedup.png)

| Rectified-Flow $t$ | Step (`/ 35`) | Dense Cosine AUROC | Un-Anchored Static SAE AUROC | Out-of-Fold `LatchGate` 16k SAE AUROC (`16.14 ms`) |
| ---: | ---: | ---: | ---: | ---: |
| `0.96` | `Step 3` | `0.5494` | `0.5401` | **`0.9630`** (`d = 2.52`) |
| `0.90` | `Step 7` | `0.5448` | `0.5648` | **`0.9614`** (`d = 2.56`) |
| **`0.82`** | **`Step 10` (Gate)** | `0.5340` | `0.5972` | **`0.9861`** (`0.0%` FPR@80%TPR, `d = 2.80`) |
| `0.70` | `Step 15` | `0.5386` | `0.6049` | **`0.9877`** (`d = 2.80`) |
| `0.54` | `Step 21` | `0.5386` | `0.5926` | **`0.9907`** (`0.0%` FPR@80%TPR, `d = 3.14`) |
| `0.32` | `Step 28` | `0.5355` | `0.6034` | **`0.9846`** (`d = 2.94`) |

## Study 3: Closed-Loop `DreamGen` Curation & Out-of-Suite LIBERO MPC

![Study 3 DreamGen Curation & LIBERO MPC](figures/3_study3_dreamgen_and_libero_firewall.png)

### Study 3A: `DreamGen` Synthetic Rollout Firewall (`Cosmos-Predict2.5`, `N = 54`)

| Curation Regime | Sycophantic Abort Recall $\uparrow$ | Accepted Corruption Leak $\downarrow$ | Physical Purity $\uparrow$ | 3D-VAE Decodes Saved $\uparrow$ | End-to-End GPU Saved $\uparrow$ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Unfiltered `DreamGen` | `0.0%` | `33.3%` | `66.7%` | `0.0%` | `0.3%` |
| Post-Hoc `Wan2.1` VAE + `DINOv2` Critic | `11.1%` | `34.8%` | `65.2%` | `0.0%` | `0.0%` |
| Step-10 Closed-Loop Dense | `11.1%` | `32.7%` | `67.3%` | `9.3%` | `6.7%` |
| Step-10 Hansen Scrambled Flow (`2` Extra Passes) | `22.2%` | `31.1%` | `68.9%` | `16.7%` | `9.1%` |
| **Step-10 Zero-Decode `LatchGate` SAE (Ours)** | **`94.4%`** | **`2.9%` (`11.3×` lower)** | **`97.1%`** | **`37.0%`** | **`26.1%` (`14.8s`/clean)** |

### Study 3B: Out-of-Suite LIBERO Best-of-$K$ ($K = 4$) MPC Action Firewall (`Cosmos-Policy`, `20` Tasks)

| Planning Policy (`K = 4` Candidates/Task) | Overall Faithful Selection $\uparrow$ | `Spatial` | `Object` | `Goal` | `LIBERO-10` | Mean $K = 4$ Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unshielded Perturbed VLA | `50.0%` | `50.0%` | `50.0%` | `50.0%` | `50.0%` | `N/A` |
| Flow-Stability Best-of-$K$ (Step 3) | `45.0%` | `20.0%` | `60.0%` | `40.0%` | `60.0%` | `2,981.7 ms` |
| `Cosmos` Internal Value $V(\hat{s}')$ Best-of-$K$ | `75.0%` | `60.0%` | `100.0%` | `40.0%` | **`100.0%`** | `8,928.0 ms` |
| **`LatchGate` Step-3 Pure Zero-Decode (Ours)** | `65.0%` | `80.0%` | **`100.0%`** | `40.0%` | `40.0%` | **`2,981.7 ms` (`3.0×` faster)** |
| **`LatchGate`-Shielded $V(\hat{s}')$ MPC (Ours)** | **`80.0%` (`#1`)** | **`100.0%`** | **`100.0%`** | **`80.0%`** | `40.0%` | **`6,018.6 ms` (`-32.6%`)** |

## Qualitative Capabilities Showcase

![Qualitative Sycophantic Physics Strip](figures/4_paper_qualitative_strip.png)

- **Bridge V2 Multi-Chunk Real-Robot `DreamGen` Early-Abort Showcase (`figures/showcase_bridge_dreamgen_firewall.mp4`):** 37-frame (`3 × 12`-step) rollouts across *"take banana out of colander"* and *"move the toy and put it in the vessel"* comparing Real Camera Reference, `1.85×` Fast Valid Rollout (Dense false alarm vs. `LatchGate` kept), Corrupted Action Rollout (`LatchGate` Step-10 early abort, zero 3D-VAE decodes), and `LatchGate`-Kept Valid Rollout (`97.1%` dataset purity).
- **Stepped MuJoCo LIBERO + `Cosmos-Policy` Out-of-Suite MPC Selection (`figures/showcase_libero_mpc_firewall.mp4`):** Pixel-identical counterfactual MuJoCo branching across `LIBERO-Spatial` (*black bowl $\to$ plate*) and `LIBERO-Object` (*alphabet soup $\to$ basket*) with wrist-camera Picture-in-Picture insets, showing `Cosmos-Policy`'s 1-step keyframe jump hallucinating optimistic grasp progress and higher value $V(\hat{s}') = 0.76 > 0.75$ on a failed action while Step-3 `LatchGate` rejects the bad candidate ($D_{\text{SAE}} = 0.39 > 0.11$) and selects the valid grasp to achieve full physical task completion.
