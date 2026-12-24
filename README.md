# Streaming Heterogeneous Generation

**Joint discrete decisions and continuous motion for robotic manipulation**

[Demo](#demo) · [Method](#method) · [Dataset](#dataset) · [Results](#experimental-results) · [Checkpoint](models/S-R.pt?raw=true) · [Reproduction](#reproduction)

## Overview

A robot can push the same object from several sides. Averaging those motions can send it between useful contact points. Our **Hybrid Streaming Policy (HSP)** picks an edge of the T-block, then generates a continuous movement conditioned on that choice. It observes the physical result before choosing again.

| State · confirmation | RGB + proprioception · confirmation | State policy size |
|:---:|:---:|:---:|
| **91.06%** | **73.73%** | **3.31M parameters** |

- **Native heterogeneous generation.** A unified Transformer jointly models discrete semantic decisions and continuous motor actions through modality-specific generation heads and explicit cross-modal conditioning.
- **Streaming closed-loop control.** The model continuously incorporates incoming observations and generates actions step by step, enabling low-latency, observation-conditioned control without action chunking.
- **Physically grounded and precise execution.** Discrete decisions directly influence physical contact behavior, while native continuous generation improves fine-grained control, motion smoothness, and task completion compared with fully discrete generation.
- **Modality-aware visual distillation.** A privileged-state teacher transfers both discrete decision distributions and conditional continuous velocities to a visual student, which operates independently at inference.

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

### Visual policy distillation

| RGB policy | Parameters | Original comparison | Frozen confirmation |
|---|---:|---:|---:|
| Visual HSP | 6.21M | 58.17 ± 1.76% | 59.65 ± 3.32% |
| **Visual HSP + Distillation** | **6.21M** | **73.38 ± 4.03%** | **73.73 ± 2.45%** |

Distillation improved every seed on the confirmation set, averaging **+14.08 points** (95% paired interval +11.77 to +16.44). Severe failures fell from 22.92% to 14.29%, while mean action third differences rose from 1.603 to 1.789. Intervals use 5,000 paired scene resamples, conditional on the three training seeds.

<details>
<summary>Secondary data comparison · seed 42 only</summary>

With the same teacher and optimization budget, the distilled student achieved 71.06% on D1, 72.88% with additional expert data (D2-N) and 75.31% with recovery data (D2-PR). The D2-PR advantage over D2-N was 2.44 points (95% paired scene interval −1.44 to +6.44). The evidence remains inconclusive. These two additional runs are excluded from the three-seed averages.

</details>

## Getting started

Use a Linux shell and Python 3.11. The repository includes D1 and the [HSP checkpoint](models/S-R.pt?raw=true) for seed 42, EMA epoch 85. No training is needed for the CPU demo.

```bash
git clone https://github.com/localrings/HPC_Project_PushT.git
cd HPC_Project_PushT
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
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

The released `models/S-R.pt` is HSP. Its historical run ID is `S-R_D1_42_v7`. New runs use `S-R_D1_42`.

</details>

**Rebuild the tables and comparison figure.** From the repository root, these checks use only the standard library. They verify file hashes and recompute results from saved episode scores, contact records and paired trials.

```bash
python3 src/verify.py
python3 src/report.py
```

Run `python src/contact_confirmation.py` to verify the contact windows against the recorded hit flags, check free outcomes against the frozen archive and rebuild the supplementary intervals.

The report verifies archived confirmation scores and regenerates the chart. To reproduce the six confirmation intervals with NumPy, run `python src/confirmation.py`. These scripts read saved data without repeating policy inference. The training commands below use the original comparison scenes.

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

Evaluation writes `test.csv` and first-draw trajectories in `final_rows.npz` inside each run directory. The checker replays those targets in physics and writes `chain.csv`. The [adapted Streaming Flow Policy](src/sfp2.py) uses a [pinned network](https://github.com/siddancha/streaming-flow-policy/blob/ea08aa9bf24fe9960abc85d5ed69023ce7a91cc8/streaming_flow_policy/pusht/dp_state_notebook/network.py) saved as `src/sfp_upstream.py`. Full training requires CUDA.

## Repository structure

| Path | Contents |
|---|---|
| [src/](src/) · [config](src/config/) | Training, inference, evaluation, physical replay and frozen scene pools |
| [data/](data/) · [models/](models/) | D1, split metadata and the released state checkpoint |
| [results/](results/) | [Confirmation evidence](results/confirmation/), original episode scores, [contact records](results/contact_events.csv), interventions and [latency](results/latency.csv) |
| [docs/](docs/) | [Confirmation figure](docs/comparison.svg), [demos](docs/demo/) and [assignment](docs/HPC-Assignment.pdf) |
| [AI usage](ai_usage.md) | Research assistance and verification scope |
