# Evaluation protocol

[Project overview](../README.md) · [Reproduction guide](reproduction.md) · [Supplementary results](supplementary.md)

## Data and observations

[D1](../data/D1.npz) contains 1,000 generated expert trajectories and 206 cleaned human demonstrations. The offline split is 965 train / 120 validation / 121 held out. Closed-loop evaluation uses separate simulation scenes.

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

[Generation and filtering](../src/build_d1.py) · [Contact labeling](../src/contact_labeling.py) · [Physical checker](../src/check_chain.py)

## Checkpoint selection and held-out scenes

All state policies use D1, State6 and 100 epochs. On 100 development scenes, we selected the raw or EMA checkpoint with the highest success within 0.01 of the best mean maximum reward, breaking ties by reward and then earlier epoch. Each evaluation set has 200 scenes. We count all eight draws per scene for stochastic policies and one rollout for deterministic policies.

We froze the policy configurations, selection rule and checkpoint hashes before drawing the additional 200 scenes. We excluded previous scene IDs and compared initial poses with 8,406 prior signatures. The original comparison and held-out evaluation each report mean success and sample standard deviation over training seeds 42–44. The original held-out evaluation used each selected checkpoint once. Subsequent replay checks used the same weights and scenes.

The held-out files use the directory name `confirmation`. For the reported 95% intervals, we resample paired scenes 5,000 times with the training seeds fixed.

**Confirmation:** [23 frozen checkpoints](../results/confirmation/runs.csv) · [24,200 rollout scores, contact records and manifests](../results/confirmation/records.zip?raw=true) · [Paired intervals](../results/confirmation/paired.csv)

**Original:** [Run metrics](../results/independent_test.csv) · [21,000 episode scores](../results/episodes.csv) · [Paired intervals](../results/paired_ci.csv)

## Joint chain success

We score the first draw per scene. Each stable event requires at least three successive steps on one unambiguous edge. A majority of predictions in the preceding contact-free window of up to eight steps must match. A rollout needs at least one scorable event, all scorable events correct, valid termination and task success.

## Contact intervention

This supplementary experiment uses HSP seed 42. We forced the second-nearest reachable edge for 12 steps. Of 200 scenes × 8 draws, 1,572 met the geometric trigger. Each branch shared the original prefix and sampling noise. A hit requires three consecutive steps with the target as the sole contact edge within 32 steps of the trigger. We averaged triggered draws within each scene, weighted scenes equally and bootstrapped 5,000 sets of paired scenes. [Trial windows](../results/confirmation/intervention_trials.csv) · [All three overrides](../results/confirmation/intervention.csv)

Stable contact increased by 29.27 percentage points (paired 95% interval +23.97 to +34.61). Task success changed by −4.56 points (−6.86 to −2.31).

## Control latency

[Measurement protocol and commands](reproduction.md#measure-control-latency) · [Latest timings](../results/latency_recheck.csv) · [Runtime settings](../results/latency_device.json)

Control spans observation preparation through the return of an action to the CPU. It includes device transfers and, for vision, RGB rendering. Physics is measured separately. We used batch size one and seed 42 on the same exclusive GPU in separate sessions. These are timings of the complete policy implementations, which differ in size and computation.
