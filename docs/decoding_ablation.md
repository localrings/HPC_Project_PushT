# Contact decoding ablation

[Project](../README.md) · [Tables](../results/decoding_ablation/) · [Main figure (PDF)](decoding/success.pdf) · [Raw trajectories](../results/decoding_ablation/records.zip?raw=true)

We held the D1 State6 HSP checkpoints fixed and changed only the rule that turns contact predictions into a velocity. Each rollout advances its own environment and recurrent state once per control step. The observation, previous action, normalization, integration, clipping and stopping rule are shared.

![Task success by training seed and decoding rule](decoding/success.png)

| Decoder | Seed 42 | Seed 43 | Seed 44 | Success ± SD | Change from Sampling |
|---|---:|---:|---:|---:|---:|
| Sampling | 91.3125% | 91.6250% | 90.1875% | 91.04 ± 0.76% | Reference |
| Argmax | 53.5000% | 44.0000% | 56.5000% | 51.33 ± 6.53% | −39.7083 pp |
| Trajectory Shuffle | 4.1250% | 4.3750% | 3.4375% | 3.98 ± 0.49% | −87.0625 pp |
| Uniform | 0.6250% | 0.3750% | 0.2500% | 0.42 ± 0.19% | −90.6250 pp |
| Average | 74.5000% | 69.5000% | 76.5000% | 73.50 ± 3.61% | −17.5417 pp |

**Sampling** draws one edge from the current scene’s predicted distribution and uses its conditional velocity. **Argmax** uses the highest-logit edge at every step (lowest edge ID on ties) and the same conditional velocity head. **Trajectory Shuffle** assigns each scene a different donor via one random permutation without fixed points per training seed and repetition. It replays only the donor’s saved Sampling edge IDs, in order. The recipient generates motion using its own current state. Donors never receive feedback from recipients. **Uniform** draws independently from the eight edges at each step. **Average** computes all eight velocities from the same updated state and weights them by the softmax probabilities before one integration, denormalization and clipping step.

Sampling outperformed Argmax by **39.71 percentage points** and Average by **17.54 points**. Average also beat Argmax on all three seeds. Both Sampling and Argmax execute a single conditional velocity, so committing to one edge alone cannot explain the advantage of Sampling. Argmax switched edges less often (2.78% vs. 10.08%). The comparison does not establish whether infrequent switching caused failures.

Replaying another scene’s decisions rarely worked, even though edge switching during the valid donor prefix was close to Sampling (10.11% vs. 10.08%). Replay changes both scene matching and the ability to revise decisions in response to feedback. Replay beat Uniform by 3.56 points. Their edge frequencies and temporal structure both differ.

| Decoder | Mean peak coverage | Severe failure | Action third difference | Edge switches | Finish after 90% | Wins / reached 90% |
|---|---:|---:|---:|---:|---:|---:|
| Sampling | 94.39% | 1.85% | 2.029 | 10.08% | 94.08% | 4,370 / 4,645 |
| Argmax | 84.28% | 22.00% | 1.212 | 2.78% | 75.11% | 308 / 409 |
| Trajectory Shuffle | 50.35% | 81.54% | 1.374 | 5.88% | 42.15% | 191 / 452 |
| Uniform | 43.42% | 91.40% | 8.432 | 87.55% | 18.13% | 20 / 107 |
| Average | 91.02% | 8.83% | 1.369 | — | 85.93% | 441 / 513 |

## Donor duration

Replay stops when the recipient finishes. If the donor finishes first, its last edge is held. This affected 4,244 of 4,800 trajectories and 597,712 of 1,417,683 steps (42.16%). Of 191 successes, 143 occurred within the donor sequence. Holding the final edge lowers the full-run switch rate. Truncation and extension prevent any guarantee that actual edge counts match Sampling.

In a [post-hoc check](../results/decoding_ablation/matched_horizon.csv), we scored each recipient’s ordinary Sampling trajectory and its replay through the same donor’s last valid step, inclusive. Sampling reached **49.77%** (2,389/4,800) and replay **2.98%** (143/4,800). These shorter, donor-dependent deadlines exclude every held step. The main comparison retains the original 300-step limit. The separate [12-step physical intervention](evaluation.md#contact-intervention) asks whether a forced edge changes physical contact.

## Evaluation and uncertainty

Each of the 200 [confirmation scenes](../results/confirmation/runs.csv) contributes eight draws per stochastic decoder and one rollout each for deterministic Argmax and Average per seed, for 15,600 episodes. Peak coverage strictly above 95% defines success and below 80% defines severe failure. We average draws within scene, then scenes equally, and report the mean and sample SD across three training seeds. Finish rates average the three seed-specific ratios among episodes exceeding 90%. Pooled counts are shown separately. Switch rates count changes between adjacent executed edges. Third differences average the Euclidean norm of third differences of pixel actions. Undefined metrics are blank. Average has no executed edge or joint success.

We ran all 200 scenes in one batch instead of the archived two batches of 100. One success changed to failure (seed 42, scene 59665097, draw 4). The mean shifted from 91.0625% to 91.0417%. All differences use the new Sampling control.

![Success by 200-scene repetition](decoding/pool_reps.png)

The [pool table](../results/decoding_ablation/pool_reps.csv) preserves paired changes across draws. Each point represents one pool. Shared donor assignments induce dependence, so we do not use independent-episode confidence intervals. [Download plot (PDF)](decoding/pool_reps.pdf).

## Rebuild from records

Use Python 3.11, NumPy and Matplotlib from the repository root. The repository includes all 78 pools in `results/decoding_ablation/records.zip`. Rebuild the results offline in a fresh directory under `runs/` without model weights or a GPU.

```bash
set -e
mkdir -p runs
mkdir runs/decoding_ablation
unzip -q results/decoding_ablation/records.zip -d runs/decoding_ablation
(cd runs/decoding_ablation && sha256sum -c ../../results/decoding_ablation/SHA256SUMS)
python tools/summarize_decoding.py
python tools/check_horizon.py
python tools/plot_decoding.py
```

Run `python tools/decoding_svg.py` to regenerate the [README chart](decoding/success.svg) from the published summary.

[CSV outputs](../results/decoding_ablation/) use fractions for rates and percentage points for deltas. The archive contains 78 files named by seed, mode and zero-based repetition. Each NPZ stores ordered scenes, command, software versions, source and weight hashes, episode rows, actions, coverage, proposed and used edges, and donor row indices (`perm`). Slice each row to its recorded step count. Edge IDs range from 0 to 7 and −1 denotes an absent index. For Argmax and Average, proposed edges are diagnostic Sampling draws on the current branch. They never affect the action. Argmax logs the highest-logit edge as used. The [edge counts](../results/decoding_ablation/edge_counts.csv) separate proposals and executed edges. In [episodes.csv](../results/decoding_ablation/episodes.csv), changed_rate compares those two streams, first_gt90 is one-based and fallback_steps counts held steps.

## Run inference

Follow the [environment setup](../README.md#getting-started). Use a separate checkout for fresh inference if the archived records already occupy the output directory. The public seed-42 checkpoint supports all five modes.

```bash
python src/release.py S-R_D1_42_v7
python src/decoding.py --checkpoint models/S-R.pt --smoke
for mode in sampling argmax shuffle uniform average; do
  python src/decoding.py --checkpoint models/S-R.pt --seed 42 --edge-mode "$mode"
done
```

Add `--device cpu` for CPU inference. The smoke test checks native Sampling and Argmax equivalence, donor replay including early stops, valid Uniform choices, one-hot velocity weighting and deterministic Argmax and Average actions. Use `--rep 0` for one pool. Shuffle requires the corresponding complete Sampling file. Interrupted pools restart as a unit. Completed pools with matching metadata are skipped.

For all three seeds, place the original seed-43 and seed-44 weights at `models/S-R_D1_43.pt` and `models/S-R_D1_44.pt` alongside `models/S-R.pt`. Only seed 42 is publicly distributed for State6 HSP. The [manifest](../results/confirmation/runs.csv) fixes EMA epochs 85, 70 and 95 and all three hashes.

```bash
(
  set -e
  for seed in 42 43 44; do
    checkpoint="models/S-R_D1_${seed}.pt"
    if [ "$seed" = 42 ]; then
      checkpoint="models/S-R.pt"
    fi
    for mode in sampling argmax shuffle uniform average; do
      python src/decoding.py --seed "$seed" --checkpoint "$checkpoint" --edge-mode "$mode"
    done
  done
  python tools/summarize_decoding.py
  python tools/check_horizon.py
)
```

The implementation extends [the original rollout](../src/roll.py) at base commit be9175e455054cfb12b4ba047e3c104dff9bbb78 via an optional [decoder](../src/decoding.py). The first 75 pools are unchanged from the original four-mode experiment. Sampling, Uniform and Average preceded fixed donor replay. Argmax adds three pools using the same native rollout and frozen weights. These three implementation stages have distinct decoder hashes. The simulator uses the scene ID. NumPy streams use [50731, scene, rep] for Sampling, [61001, seed, rep] for donor assignment and [61002, seed, scene, rep] for Uniform. Torch initialization uses 61003.
