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

## M1 offline contact anticipation

On D1 validation demonstrations, how often does the predicted edge match the next stable physical contact? We matched 385 events (339 expert, 46 human) across all three horizons and training seeds 42–44. These are offline predictions with recorded histories. Closed-loop intervention results are reported separately.

| Steps before contact (10 Hz) | Nearest edge | Linear extrapolation | HSP |
|---|---:|---:|---:|
| 8 (0.8 s) | 46.75% | 54.03% | 93.77% |
| 4 (0.4 s) | 77.92% | 76.36% | 97.58% |
| 1 (0.1 s) | 98.70% | 98.96% | 99.05% |

At eight steps the nearest edge was wrong on 205 events. On those same events linear extrapolation reached 20.98% and HSP reached 91.71%.

Run `python3 src/summarize_m1.py` from the repository root to rebuild the [matched statistics](../results/m1/matched.csv) from [saved predictions](../results/m1/m1.csv). Only the Python standard library is needed.

- The target is the unique geometric edge at frame `t + ahead`, stable for three consecutive frames. The preceding horizon must be contact-free (minimum gap above 0.25 px). The time reference is the recorded observation frame. Linear extrapolation projects the pusher using its last displacement with the block fixed. At frame zero that displacement is unavailable, so events missing any linear estimate are excluded.
- Each episode and onset pair counts once. Accuracy averages over events and seeds. The eight rows per prediction represent candidate edges 0–7. They share the same `truth`, `near`, `linear` and `pred` fields. Source 0 denotes expert and 1 denotes human.
- For each candidate, `prob` is the predicted edge probability, `direct` flags straight-line reachability, and `x`, `y` and `error` describe the conditioned action and its Euclidean error in pixels.
