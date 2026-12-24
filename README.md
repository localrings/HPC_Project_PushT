# Streaming Heterogeneous Generation

**Joint discrete decisions and continuous motion for robotic manipulation**

[Demo](#demo) · [Method](#method) · [Dataset](#dataset) · [Results](#experimental-results) · [Checkpoints](#getting-started) · [Reproduction](#reproduction)

## Overview

A robot can push the same object from several sides. Averaging those motions can send it between useful contact points. Our **Hybrid Streaming Policy (HSP)** picks an edge of the T-block, then generates a continuous movement conditioned on that choice. It observes the physical result before choosing again.

| State · confirmation | RGB + proprioception · confirmation | State policy size |
|:---:|:---:|:---:|
| **91.06%** | **73.73%** | **3.31M parameters** |

- **Native heterogeneous generation.** A unified Transformer jointly models discrete semantic decisions and continuous motor actions through modality-specific generation heads and explicit cross-modal conditioning.
- **Streaming closed-loop control.** The model continuously incorporates incoming observations and generates actions step by step, enabling low-latency, observation-conditioned control without action chunking.
- **Physically grounded and precise execution.** Discrete decisions directly influence physical contact behavior, while native continuous generation improves fine-grained control, motion smoothness, and task completion compared with fully discrete generation.
- **State-to-Vision Distillation.** A state teacher transfers both the distribution over contact edges and the continuous velocity conditioned on each edge. The student acts independently from RGB and pusher proprioception.

## Demo

[Watch all four · 90 s](docs/demo/PushT.mp4?raw=true) · [Download the offline rollout player](docs/demo/lab.html?raw=true)

| [Joint generation · 15 s](docs/demo/stream.mp4?raw=true) | [Contact intervention · 25 s](docs/demo/control.mp4?raw=true) |
|:---:|:---:|
| [![Contact decision and action](docs/demo/stream.gif)](docs/demo/stream.mp4?raw=true) | [![Free and forced edge](docs/demo/control.gif)](docs/demo/control.mp4?raw=true) |
| [Fine control · 30 s](docs/demo/precision.mp4?raw=true) | [Vision · 20 s](docs/demo/vision.mp4?raw=true) |
| [![Fully discrete and hybrid](docs/demo/precision.gif)](docs/demo/precision.mp4?raw=true) | [![RGB input and annotated rollout](docs/demo/vision.gif)](docs/demo/vision.mp4?raw=true) |

**Blue** marks the selected edge, **green** the action increment (arrow scaled ×3), and **orange** the forced edge. The intervention pairs free control on the left with a 12-step override on the right. Fine control pairs fully discrete on the left with hybrid on the right. Vision pairs the reconstructed RGB input with the annotated outcome.

All clips and player examples use [selected confirmation scenes](docs/replays.csv). End cards summarize the full eligible sample for each comparison. The intervention is a supplementary experiment. Open the downloaded HTML locally to pause, step, change speed or switch scenes. All data are embedded.

## Method

```mermaid
flowchart LR
  O["Observation + previous action"] --> T["Streaming Transformer"]
  H["Recurrent state"] --> T
  T --> H
  T --> C["Sample one of 8 edges"]
  T --> V["Conditional velocity"]
  C --> V
  V --> A["Update 2D target"]
  A --> E["Physics"]
  E --> O
  style C fill:#ddebff,stroke:#2671dc,color:#112238
  style V fill:#caf3e1,stroke:#148963,color:#112238
```

$$
p_\theta(c_t,a_t\mid h_t)=p_\theta(c_t\mid h_t)\,p_\theta(a_t\mid h_t,c_t).
$$

**HSP** maintains one recurrent state. Given the updated context, previous target and sampled edge, the velocity head is deterministic. It advances the normalized target by $v_t/16$ and clips the resulting pixel coordinates to the workspace. The environment executes one action at 10 Hz. Randomness enters through edge sampling.

For labeled steps, training combines edge cross-entropy with conditional velocity regression. For missing labels, the [objective](src/loss.py) marginalizes over eight edge-conditioned likelihoods using log-sum-exp. A four-step autoregressive loss trains short continuations.

**Vision.** An ImageNet-initialized ResNet-18 through layer 3 supplies 64 spatial tokens. We fine-tune the backbone with frozen batch normalization statistics. During [distillation](src/distill.py), a frozen state teacher supplies the edge distribution and conditional velocities. The student retains the demonstration objective and adds KL and velocity losses with weights 0.2 and 0.25. Only RGB and pusher proprioception are required at inference.

## Dataset

[D1](data/D1.npz) contains 1,000 generated expert trajectories and 206 cleaned human demonstrations. The offline split is 965 train / 120 validation / 121 held out. Closed-loop evaluation uses separate simulation scenes.

| Field | Definition |
|---|---|
| State6 | Pusher $x,y$, block $x,y$, cosine and sine of block angle |
| Visual observation | 128 × 128 RGB, pusher position, velocity and history-valid flag |
| Action | Next 2D pusher target in pixels, normalized with training statistics |
| Edge | Planned contact, classes 0–7 displayed as E1–E8. Expert plans and offline human labels use separate masks. Missing labels use −100. |
| Success | Maximum target coverage strictly above 95% within 300 steps. Severe failure is below 80%. |

Example from D1, episode 0, timestep 1, rounded for display:

```text
observation      [191.363, 102.660, 395.856, 101.933, 0.5493, -0.8356]
previous target  [194.610, 101.849]
edge class       0  (E1)
next target      [203.773,  99.560]
```

[Generation and filtering](src/build_d1.py) · [Contact labeling](src/contact_labeling.py) · [Physical checker](src/check_chain.py)

## Experimental results

### Frozen confirmation

We fixed the policy configurations, selection rule and checkpoint hashes before drawing **200 new scenes**. We excluded earlier scene IDs and checked initial poses against 8,406 prior signatures. Each checkpoint was evaluated once, with no further selection. Both columns report mean success ± sample standard deviation across training seeds 42–44.

| State policy | Original comparison | Frozen confirmation |
|---|---:|---:|
| Continuous | 45.17 ± 1.26% | 46.00 ± 1.00% |
| Continuous + Edge Supervision | 57.83 ± 13.36% | 58.00 ± 20.54% |
| [Streaming Flow Policy](https://github.com/siddancha/streaming-flow-policy) (adapted) | 61.00 ± 2.78% | 58.17 ± 5.92% |
| Fully Discrete | 83.65 ± 2.12% | 82.69 ± 1.11% |
| **HSP (ours)** | **89.04 ± 0.56%** | **91.06 ± 0.77%** |

All state policies use D1, State6 and 100 epochs. On 100 development scenes, we selected the raw or EMA checkpoint with the highest success within 0.01 of the best mean maximum reward, breaking ties by reward and then earlier epoch. Each evaluation set has 200 scenes. We count all eight draws per scene for stochastic policies and one rollout for deterministic policies.

**Confirmation:** [23 frozen checkpoints](results/confirmation/runs.csv) · [24,200 rollout scores, contact records and manifests](results/confirmation/records.zip?raw=true) · [Paired intervals](results/confirmation/paired.csv)

**Original:** [Run metrics](results/independent_test.csv) · [21,000 episode scores](results/episodes.csv) · [Paired intervals](results/paired_ci.csv)

### Hybrid vs. fully discrete

![Frozen confirmation results for task success, finishing and contact chains](docs/comparison.svg)

HSP outperformed Fully Discrete in all three seeds, gaining **8.38 percentage points** on the confirmation set (95% paired interval +6.46 to +10.13). Both frequently exceeded 90% coverage (96.79% vs. 95.79%). Among those rollouts, HSP finished more often (94.08% vs. 86.32%). Mean action third differences were **50.7% lower** (2.029 vs. 4.114). Discretization also changes the loss and decoding rule, so the comparison cannot isolate quantization alone.

Joint chain success was **80.67% vs. 60.83%**. It uses only the first draw per scene. Each stable event requires at least three successive steps on one unambiguous edge. A majority of predictions in the preceding contact-free window of up to eight steps must match. A rollout needs at least one scorable event, all scorable events correct, valid termination and task success.

### Physical intervention

**Confirmation scenes · supplementary experiment.** Forcing the second-nearest reachable edge for 12 steps increased its stable contact rate from **19.55% to 48.82%** (+29.27 percentage points, paired 95% interval +23.97 to +34.61). Task success fell from **91.56% to 87.00%** (−4.56 points, interval −6.86 to −2.31). Steering contact can disrupt the original plan.

We reused frozen HSP seed 42 after the primary evaluation. Of 200 scenes × 8 draws, 1,572 met the geometric trigger. Each branch shared the original prefix and sampling noise. A hit requires three consecutive steps with the target as the sole contact edge within 32 steps of the trigger. We averaged triggered draws within each scene, weighted scenes equally and bootstrapped 5,000 sets of paired scenes. [Trial windows](results/confirmation/intervention_trials.csv) · [All three overrides](results/confirmation/intervention.csv)

The earlier development experiment gave 22.19% → 55.69% target hits and 91.26% → 87.30% task success. [789 triggered pairs](results/intervention_trials.csv) · [Statistics](results/intervention.csv)

### State-to-Vision Distillation

| RGB policy | Parameters | Original comparison | Frozen confirmation |
|---|---:|---:|---:|
| Visual HSP | 6.21M | 58.17 ± 1.76% | 59.65 ± 3.32% |
| **Visual HSP + Distillation** | **6.21M** | **73.38 ± 4.03%** | **73.73 ± 2.45%** |

Distillation improved every seed on the confirmation set, averaging **+14.08 points** (95% paired interval +11.77 to +16.44). Severe failures fell from 22.92% to 14.29%, while mean action third differences rose from 1.603 to 1.789. Intervals use 5,000 paired scene resamples, conditional on the three training seeds.

<details>
<summary>Secondary data comparison · seed 42 only</summary>

With the same teacher and optimization budget, the distilled student achieved 71.06% on D1, 72.88% with additional expert data (D2-N) and 75.31% with recovery data (D2-PR). The D2-PR advantage over D2-N was 2.44 points (95% paired scene interval −1.44 to +6.44). The evidence remains inconclusive. These two additional runs are excluded from the three-seed averages.

</details>

### Streaming control latency

| Policy | Parameters | Control P50 | Control P95 |
|---|---:|---:|---:|
| SFP (adapted) | 63.74M | 3.87 ms | 3.96 ms |
| Fully Discrete | 3.57M | 2.09 ms | 3.94 ms |
| **HSP** | **3.31M** | **1.51 ms** | **1.60 ms** |
| Visual HSP + Distillation | 6.21M | 4.00 ms | 4.12 ms |

[Recorded timings](results/latency.csv) cover one observation through the return of a CPU action. They include input preparation, device transfers and RGB rendering for vision. Physics is timed separately. We measured seed 42 at batch size one on the same exclusive GPU in separate sessions. Model size, implementation and machine load all affect these numbers. In particular, the adapted SFP network has about 19 times as many parameters as HSP. [Measurement protocol](#measure-control-latency)

**Protocol recheck.** A second run of the [public script](src/evaluate.py) measured control P50 / P95 of 4.28 / 4.47 ms for SFP, 1.59 / 1.68 ms for Fully Discrete, 1.52 / 1.62 ms for HSP and 4.01 / 4.13 ms for Visual HSP + Distillation. The median gap between Fully Discrete and HSP shrank from 0.58 ms to 0.07 ms. These timings support low single-step latency for HSP. They do not establish an architectural speed advantage. [Recheck data](results/latency_recheck.csv) · [Runtime and checkpoint hashes](results/latency_device.json)

## Getting started

Use a Linux shell and Python 3.11. The repository includes D1 and two frozen seed-42 checkpoints. Both work offline after installation.

| Policy | Run ID | Selection | Confirmation success |
|---|---|---|---:|
| [HSP](models/S-R.pt?raw=true) | `S-R_D1_42_v7` | EMA 85 | 91.38% |
| [Visual HSP + Distillation](models/) | `PolicyKD_D1_42_R2` | EMA 100 | 71.06% |

The visual checkpoint ships in four parts. The loader assembles `models/Visual-HSP-KD.pt` and checks its SHA-256 against the frozen checkpoint. The visual student requires neither teacher weights nor an ImageNet download at inference. The overview reports three-seed averages.

```bash
git clone https://github.com/localrings/HPC_Project_PushT.git
cd HPC_Project_PushT
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/release.py
python src/verify.py --smoke
python src/demo.py --scene 710000 --rep 0 > rollout.csv
```

Each row gives the predicted zero-based edge, action target, post-step coverage and termination flag. Change `--rep` to resample. The [offline player](docs/demo/lab.html?raw=true) needs no Python installation.

## Reproduction

<details>
<summary>Policy names and run IDs</summary>

The commands, checkpoint paths and CSVs use the original run IDs. HSP uses State6 by default. Both visual variants share the same RGB encoder.

| Policy | Training argument or script | Observation |
|---|---|---|
| Continuous | `--model S-B0` | State6 |
| Continuous + Edge Supervision | `--model S-B` | State6 |
| Streaming Flow Policy (adapted) | `src/sfp2.py` (run prefix `SFP2`) | State6 |
| Fully Discrete | `--model S-Discrete` | State6 |
| HSP | `--model S-R` | State6 |
| Visual HSP | `--model S-R --obs R2` | RGB + proprioception |
| Visual HSP + Distillation | `--model PolicyKD --obs R2` | RGB + proprioception |

New HSP runs use `S-R_D1_42`. The historical seed-42 checkpoint uses `S-R_D1_42_v7`.

</details>

**Rebuild the tables and comparison figure.** From the repository root, these checks use only the standard library. They verify file hashes and recompute results from saved episode scores, contact records and paired trials.

```bash
python3 src/verify.py
python3 src/report.py
```

Run `python src/contact_confirmation.py` to verify the contact windows against the recorded hit flags, check free outcomes against the frozen archive and rebuild the supplementary intervals.

The report verifies archived confirmation scores and regenerates the chart. To reproduce the six confirmation intervals with NumPy, run `python src/confirmation.py`. These scripts read saved data without repeating policy inference. The training commands below use the original comparison scenes.

### Run confirmation inference

[Inference](src/infer_confirmation.py) verifies the checkpoint against the frozen manifest, then replays the original ordered 200 scenes in batches of 100. Stochastic policies use draws 0–7. Deterministic policies use draw 0. Choose an allocated CUDA device before running the commands below. For a quick CPU check, append `--device cpu --smoke` to either inference command. This checks two scenes for five steps without writing results.

```bash
python src/infer_confirmation.py S-R_D1_42_v7
python src/infer_confirmation.py PolicyKD_D1_42_R2
python src/check_chain.py --confirmation runs/confirmation/S-R_D1_42_v7
python src/check_chain.py --confirmation runs/confirmation/PolicyKD_D1_42_R2
```

Each run writes rollout shards, `test.csv` and first-draw `final_rows.npz` to a fresh directory under `runs/confirmation/`. The chain checker writes `chain.csv` for draw 0. Use `--output` for a new inference root on repeat runs. The script reports success, per-rollout differences and CSV byte equality. Small changes in polygon area rounding can affect the last decimal places of coverage. Floating-point differences can change trajectories across devices. The other 21 entries in [the manifest](results/confirmation/runs.csv) require their original checkpoint via `--checkpoint`. Newly trained weights can be evaluated on the original comparison below.

### Measure control latency

The benchmark host identifies GPU 6 as `NVIDIA RPBZZZ6` in both NVIDIA-SMI and PyTorch. We report this device string because a retail model name was unavailable. The environment uses PyTorch 2.8.0+cu128, FP32 parameters and no autocast. The protocol check recorded TF32 disabled for matrix multiplication and allowed for cuDNN. The historical CSV lacks per-run TF32 flags.

Expose one exclusive GPU by physical index in `CUDA_VISIBLE_DEVICES`. The [benchmark](src/evaluate.py) checks for other compute processes every 100 steps. It runs two passes at batch size one, each with 100 warm-up and 1,000 timed steps. The first measures synchronized wall time for control, physics and the full loop. The second synchronizes at each component boundary. Component percentiles cannot be summed to recover control latency.

```bash
python src/evaluate.py S-R_D1_42_v7 latency
python src/evaluate.py PolicyKD_D1_42_R2 latency
# After obtaining the corresponding runs/<ID>/best_joint.pt
python src/evaluate.py S-Discrete_D1_42 latency
python src/evaluate.py SFP2_D1_42 latency
```

Each `runs/benchmarks/<ID>/` receives `latency.csv` in the published long format (milliseconds, peak allocated memory in MiB) and `device.json` with runtime settings and checkpoint hash. The published measurements remain unchanged.

### Adapted SFP

Download the [upstream network](https://github.com/siddancha/streaming-flow-policy/blob/ea08aa9bf24fe9960abc85d5ed69023ce7a91cc8/streaming_flow_policy/pusht/dp_state_notebook/network.py) from the pinned revision. The file stays outside version control. From the repository root on Linux, run the following in a subshell.

```bash
(
  set -eu
  rev=ea08aa9bf24fe9960abc85d5ed69023ce7a91cc8
  sha=ffe9227db51d596e356541a10e619978ed09062e7afad581b4e426bafe2a4664
  tmp=$(mktemp src/sfp.XXXXXX)
  trap 'rm -f "$tmp"' EXIT
  curl -fsSL --retry 3 "https://raw.githubusercontent.com/siddancha/streaming-flow-policy/$rev/streaming_flow_policy/pusht/dp_state_notebook/network.py" -o "$tmp"
  printf '%s  %s\n' "$sha" "$tmp" | sha256sum -c -
  mv "$tmp" src/sfp_upstream.py
)
python src/sfp2.py train --seed 42
python src/sfp2.py test --seed 42
```

### Training and original comparison

**Rebuild D1 (optional).** Use the [human demonstration archive](https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip) at `runs/pusht.zip` and fresh output directories. Training uses the bundled, hash-checked D1 by default.

```bash
python src/expert_v3.py --seeds data/expert_seeds.txt --workers 6 --out runs/expert
python src/build_d1.py --expert runs/expert --human runs/pusht.zip --out runs/rebuilt
```

**Train and evaluate.** Return to the training environment. Set `CUDA_VISIBLE_DEVICES` to an allocated GPU. The following example uses seed 42. Repeat with 43 and 44 for the tables. The state teacher must finish before its visual student.

```bash
source .venv/bin/activate
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to your allocated GPU}"
export CUDA_VISIBLE_DEVICES
seed=42
for model in S-R S-Discrete S-B0 S-B; do
  python src/train.py --model "$model" --seed "$seed"
  python src/evaluate.py "${model}_D1_${seed}" test
done
python src/check_chain.py "runs/S-R_D1_${seed}"
python src/check_chain.py "runs/S-Discrete_D1_${seed}"

mkdir -p weights
curl -fL https://download.pytorch.org/models/resnet18-f37072fd.pth -o weights/resnet18-f37072fd.pth
python src/vision_data.py 128 D1
for model in S-R PolicyKD; do
  python src/train.py --model "$model" --obs R2 --seed "$seed"
  python src/evaluate.py "${model}_D1_${seed}_R2" test
  python src/check_chain.py "runs/${model}_D1_${seed}_R2"
done
```

Evaluation writes `test.csv` and first-draw trajectories in `final_rows.npz` inside each run directory. The checker replays those targets in physics and writes `chain.csv`. Full training requires CUDA.

## Repository structure

| Path | Contents |
|---|---|
| [src/](src/) · [config](src/config/) | Training, inference, evaluation, physical replay and frozen scene pools |
| [data/](data/) · [models/](models/) | D1, split metadata and the released state and visual checkpoints |
| [results/](results/) | [Confirmation evidence](results/confirmation/), original episode scores, [contact records](results/contact_events.csv), interventions and [latency](results/latency.csv) |
| [docs/](docs/) | [Confirmation figure](docs/comparison.svg), [demos](docs/demo/) and [assignment](docs/HPC-Assignment.pdf) |
| [AI usage](ai_usage.md) | Research assistance and verification scope |
