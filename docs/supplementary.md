# Supplementary results

[Project overview](../README.md) · [Evaluation protocol](evaluation.md)

## Original and held-out success rates

Both columns report mean success ± sample standard deviation across training seeds 42–44.

| State policy | Original comparison | Held-out evaluation |
|---|---:|---:|
| Continuous | 45.17 ± 1.26% | 46.00 ± 1.00% |
| Continuous + Edge Supervision | 57.83 ± 13.36% | 58.00 ± 20.54% |
| [Streaming Flow Policy](https://github.com/siddancha/streaming-flow-policy) (adapted) | 61.00 ± 2.78% | 58.17 ± 5.92% |
| Fully Discrete | 83.65 ± 2.12% | 82.69 ± 1.11% |
| **HSP (ours)** | **89.04 ± 0.56%** | **91.06 ± 0.77%** |

| RGB policy | Parameters | Original comparison | Held-out evaluation |
|---|---:|---:|---:|
| Visual HSP | 6.21M | 58.17 ± 1.76% | 59.65 ± 3.32% |
| **Visual HSP + Distillation** | **6.21M** | **73.38 ± 4.03%** | **73.73 ± 2.45%** |

## Data expansion and recovery

With the same teacher and optimization budget, the distilled student achieved 71.06% on D1, 72.88% with additional expert data (D2-N) and 75.31% with recovery data (D2-PR). The D2-PR advantage over D2-N was 2.44 points (95% paired scene interval −1.44 to +6.44). The evidence remains inconclusive. These two additional runs are excluded from the three-seed averages.

[Seed 42 scores](../results/confirmation/runs.csv) · [Paired intervals](../results/confirmation/paired.csv)

## Contact intervention on development scenes

The earlier development experiment gave 22.19% → 55.69% target hits and 91.26% → 87.30% task success. [789 triggered pairs](../results/intervention_trials.csv) · [Statistics](../results/intervention.csv)
