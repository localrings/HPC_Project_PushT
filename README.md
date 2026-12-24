# Streaming Heterogeneous Generation

**Joint discrete decisions and continuous motion for robotic manipulation**

[Demo](#demo) · [Method](#method) · [Dataset](#dataset) · [Results](#experimental-results) · [Checkpoints](#getting-started) · [Reproduction](#reproduction)

## Overview

Where should a robot make contact, and how should it move? In the PushT simulator, our **Hybrid Streaming Policy (HSP)** samples an edge of the T-block and generates a continuous motion conditioned on that choice. It observes the outcome before taking the next step.

| State success | RGB + proprioception success | State policy size |
|:---:|:---:|:---:|
| **91.06%** | **73.73%** | **3.31M parameters** |

- **Native heterogeneous generation.** One Transformer predicts discrete contact decisions and continuous actions through two coupled heads.
- **Streaming closed-loop control.** HSP updates its recurrent state and produces one action per observation at 10 Hz.
- **Physically grounded and precise execution.** Changing the selected edge steers physical contact. Continuous actions improve fine control and smoothness over fully discrete generation.
- **State-to-Vision Distillation.** A privileged-state teacher transfers both edge probabilities and edge-conditioned velocities to a visual student.

## Demo

[Watch all four · 90 s](docs/demo/PushT.mp4?raw=true) · [Download the offline rollout player](docs/demo/lab.html?raw=true)

| [Joint generation · 15 s](docs/demo/stream.mp4?raw=true) | [Contact intervention · 25 s](docs/demo/control.mp4?raw=true) |
|:---:|:---:|
| [![Contact decision and action](docs/demo/stream.gif)](docs/demo/stream.mp4?raw=true) | [![Free and forced edge](docs/demo/control.gif)](docs/demo/control.mp4?raw=true) |
| [Fine control · 30 s](docs/demo/precision.mp4?raw=true) | [Vision · 20 s](docs/demo/vision.mp4?raw=true) |
| [![Fully discrete and hybrid](docs/demo/precision.gif)](docs/demo/precision.mp4?raw=true) | [![RGB input and annotated rollout](docs/demo/vision.gif)](docs/demo/vision.mp4?raw=true) |

**Blue** marks the selected edge, **green** the action increment (×3), and **orange** a forced edge. The paired clips show free vs. forced contact and fully discrete vs. hybrid control, from left to right. The vision clip shows RGB input beside the annotated rollout.

These are [selected held-out examples](docs/replays.csv). End cards report aggregate results. Open the offline player to switch scenes, adjust speed or step through a rollout.

## Method

```mermaid
flowchart LR
  O["Observation + previous target"] --> T["Streaming Transformer"]
  T <--> H["Recurrent state"]
  T --> C["Sample 1 of 8 edges"]
  T --> V["Conditional velocity"]
  C -->|Selected edge| V
  V --> A["Update 2D target"]
  A --> E["PushT physics"]
  E -->|Next observation| O
  classDef neutral fill:#f6f8fa,stroke:#94a3b8,color:#18293e
  classDef discrete fill:#ddebff,stroke:#2671dc,color:#153c75
  classDef continuous fill:#caf3e1,stroke:#148963,color:#10533f
  class O,H,T,A,E neutral
  class C discrete
  class V continuous
```

$$
p_\theta(c_t,a_t\mid h_t)=p_\theta(c_t\mid h_t)\,p_\theta(a_t\mid h_t,c_t).
$$

The Transformer updates one recurrent state from the current observation and previous target. The contact head samples one of eight edges. The velocity head uses the updated state, previous target, flow phase and sampled edge to predict $v_t$. The normalized target advances by $v_t/16$. HSP clips the resulting pixel coordinates to the workspace.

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

[Data example and labeling](docs/evaluation.md#data-and-observations) · [Generation and filtering](src/build_d1.py)

## Experimental results

### Held-out evaluation

We evaluated selected checkpoints on 200 additional held-out PushT scenes. The state and vision tables report mean success ± sample standard deviation across training seeds 42–44. State policies trained on D1 with State6 observations for 100 epochs.

| State policy | Original comparison | Held-out evaluation |
|---|---:|---:|
| Continuous | 45.17 ± 1.26% | 46.00 ± 1.00% |
| Continuous + Edge Supervision | 57.83 ± 13.36% | 58.00 ± 20.54% |
| [Streaming Flow Policy](https://github.com/siddancha/streaming-flow-policy) (adapted) | 61.00 ± 2.78% | 58.17 ± 5.92% |
| Fully Discrete | 83.65 ± 2.12% | 82.69 ± 1.11% |
| **HSP (ours)** | **89.04 ± 0.56%** | **91.06 ± 0.77%** |

[Evaluation protocol](docs/evaluation.md) · [Per-run results](results/confirmation/runs.csv) · [Paired intervals](results/confirmation/paired.csv) · [Rollout records](results/confirmation/records.zip?raw=true)

### Hybrid vs. fully discrete

![Held-out task success, finishing and contact chains](docs/comparison.svg)

Both policies share the streaming backbone and differ in action representation, training objective and decoding rule. HSP improved success across all three seeds by an average of **8.38 percentage points** (paired 95% interval +6.46 to +10.13).

Once coverage passed 90%, HSP finished **94.08%** of rollouts versus **86.32%** for Fully Discrete. Its mean action third difference was **50.7% lower** (2.029 vs. 4.114). On the first draw per scene, **80.67%** of HSP rollouts completed the task with every scored contact decision correct, versus **60.83%** for Fully Discrete. [Chain scoring](docs/evaluation.md#joint-chain-success)

### Physical intervention

Forcing the second-nearest reachable edge for 12 steps raised its stable contact rate from **19.55% to 48.82%**. Task success fell from **91.56% to 87.00%**. This supplementary test used HSP seed 42 and [1,572 paired rollouts](docs/evaluation.md#contact-intervention) across the 200 held-out scenes.

### State-to-Vision Distillation

| RGB policy | Parameters | Original comparison | Held-out evaluation |
|---|---:|---:|---:|
| Visual HSP | 6.21M | 58.17 ± 1.76% | 59.65 ± 3.32% |
| **Visual HSP + Distillation** | **6.21M** | **73.38 ± 4.03%** | **73.73 ± 2.45%** |

Distillation improved every seed on held-out scenes, averaging **+14.08 points** (95% paired interval +11.77 to +16.44). Severe failures fell from 22.92% to 14.29%, while mean action third differences rose from 1.603 to 1.789.

### Streaming control latency

| Policy | Parameters | Control P50 | Control P95 |
|---|---:|---:|---:|
| SFP (adapted) | 63.74M | 4.28 ms | 4.47 ms |
| Fully Discrete | 3.57M | 1.59 ms | 1.68 ms |
| **HSP** | **3.31M** | **1.52 ms** | **1.62 ms** |
| Visual HSP + KD | 6.21M | 4.01 ms | 4.13 ms |

HSP generates one action in **1.52 ms** at the median. The distilled visual policy takes **4.01 ms** including RGB rendering. All measurements use batch size one on the same GPU and exclude physics.

[Latest timings](results/latency_recheck.csv) · [Measurement protocol](docs/reproduction.md#measure-control-latency) · [Device settings](results/latency_device.json)

<details>
<summary>Earlier latency measurements</summary>

| Policy | Parameters | Control P50 | Control P95 |
|---|---:|---:|---:|
| SFP (adapted) | 63.74M | 3.87 ms | 3.96 ms |
| Fully Discrete | 3.57M | 2.09 ms | 3.94 ms |
| **HSP** | **3.31M** | **1.51 ms** | **1.60 ms** |
| Visual HSP + Distillation | 6.21M | 4.00 ms | 4.12 ms |

The [earlier measurements](results/latency.csv) came from a separate session. The median gap between Fully Discrete and HSP was 0.58 ms in that session and 0.07 ms in the latest benchmark.

</details>

## Getting started

Use a Linux shell and Python 3.11. The repository includes D1 and two frozen seed-42 checkpoints. Both work offline after installation.

| Policy | Run ID | Selection | Held-out success |
|---|---|---|---:|
| [HSP](models/S-R.pt?raw=true) | `S-R_D1_42_v7` | EMA 85 | 91.38% |
| [Visual HSP + Distillation](models/) | `PolicyKD_D1_42_R2` | EMA 100 | 71.06% |

The visual checkpoint ships in four parts. The loader assembles `models/Visual-HSP-KD.pt` and checks its SHA-256 against the frozen checkpoint. The visual student requires neither teacher weights nor an ImageNet download at inference.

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

[Full reproduction guide](docs/reproduction.md) · [Evaluation protocol](docs/evaluation.md) · [Supplementary results](docs/supplementary.md)

Run these commands from the repository root to rebuild the results and replay the two released checkpoints. Full inference uses CUDA.

```bash
python src/report.py
python src/confirmation.py
python src/infer_confirmation.py S-R_D1_42_v7
python src/infer_confirmation.py PolicyKD_D1_42_R2
```

- [Replay checkpoints and score contact chains](docs/reproduction.md#run-confirmation-inference)
- [Rebuild D1, train policies and evaluate](docs/reproduction.md#training-and-original-comparison)
- [Measure control latency](docs/reproduction.md#measure-control-latency)
- [Verify contact interventions](docs/reproduction.md#rebuild-tables-and-figures)

### Adapted SFP

The [SFP adapter](src/sfp2.py) uses a pinned upstream network. Follow the [download, checksum and training instructions](docs/reproduction.md#adapted-sfp).

[Assignment](docs/HPC-Assignment.pdf) · [AI usage](ai_usage.md) · [License](LICENSE)
