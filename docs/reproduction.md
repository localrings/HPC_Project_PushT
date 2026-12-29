# Reproduction guide

[Project overview](../README.md) · [Environment setup](../README.md#getting-started) · [Evaluation protocol](evaluation.md)

Run commands from the repository root after setup. Run `python src/release.py` for both HSP checkpoints or add `--all` to include [adapted SFP](#adapted-sfp) seeds 42–44. To fetch just one model, pass its run ID. Downloads go to `models/`. Verified files are reused offline.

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

## Contact decoding ablation

[Rebuild the five decoding results](decoding_ablation.md#rebuild-from-records) from 78 recorded pools without a GPU, or [run frozen HSP](decoding_ablation.md#run-inference) on the confirmation scenes. This experiment uses its own output directory.

## Rebuild tables and figures

From the repository root, these checks use only the standard library. They verify file hashes and recompute results from saved episode scores, contact records and paired trials.

```bash
python3 src/verify.py
python3 src/report.py
```

Run `python src/contact_confirmation.py` to verify the contact windows against the recorded hit flags, check free outcomes against the frozen archive and rebuild the supplementary intervals.

The report verifies archived confirmation scores and regenerates the chart. To reproduce the six confirmation intervals with NumPy, run `python src/confirmation.py`. These scripts read saved data without repeating policy inference. Training uses the development scenes for model selection. The test commands below use the original comparison scenes.

## Run confirmation inference

[Inference](../src/infer_confirmation.py) verifies the checkpoint against the frozen manifest, then replays the original ordered 200 scenes in batches of 100. Stochastic policies use draws 0–7. Deterministic policies use draw 0. Choose an allocated CUDA device before running the commands below. For a quick CPU check, append `--device cpu --smoke` to either inference command. This checks two scenes for five steps without writing results.

```bash
python src/infer_confirmation.py S-R_D1_42_v7
python src/infer_confirmation.py PolicyKD_D1_42_R2
python src/check_chain.py --confirmation runs/confirmation/S-R_D1_42_v7
python src/check_chain.py --confirmation runs/confirmation/PolicyKD_D1_42_R2
```

Each run writes rollout shards, `test.csv` and first-draw `final_rows.npz` to a fresh directory under `runs/confirmation/`. The chain checker writes `chain.csv` for draw 0. Use `--output` for a new inference root on repeat runs. The script reports success, per-rollout differences and CSV byte equality. Small changes in polygon area rounding can affect the last decimal places of coverage. Floating-point differences can change trajectories across devices. For the remaining 18 runs outside the release in [the manifest](../results/confirmation/runs.csv), pass the original checkpoint via `--checkpoint`. Newly trained weights can be evaluated on the original comparison below.

## Measure control latency

The benchmark host identifies GPU 6 as `NVIDIA RPBZZZ6` in both NVIDIA-SMI and PyTorch. We report this device string because a retail model name was unavailable. The environment uses PyTorch 2.8.0+cu128, FP32 parameters and no autocast. The protocol check recorded TF32 disabled for matrix multiplication and allowed for cuDNN. The historical CSV lacks per-run TF32 flags.

Expose one exclusive GPU by physical index in `CUDA_VISIBLE_DEVICES`. The [benchmark](../src/evaluate.py) checks for other compute processes every 100 steps. It runs two passes at batch size one, each with 100 warm-up and 1,000 timed steps. The first measures synchronized wall time for control, physics and the full loop. The second synchronizes at each component boundary. Component percentiles cannot be summed to recover control latency.

```bash
python src/evaluate.py S-R_D1_42_v7 latency
python src/evaluate.py PolicyKD_D1_42_R2 latency
# After obtaining the corresponding runs/<ID>/best_joint.pt
python src/evaluate.py S-Discrete_D1_42 latency
python src/evaluate.py SFP2_D1_42 latency
```

Each `runs/benchmarks/<ID>/` receives `latency.csv` in the published long format (milliseconds, peak allocated memory in MiB) and `device.json` with runtime settings and checkpoint hash. [Latest measurements](../results/latency_recheck.csv) · [Device settings](../results/latency_device.json) · [Earlier measurements](../results/latency.csv)

## Adapted SFP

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
```

The [release](https://github.com/localrings/HPC_Project_PushT/releases/tag/checkpoints-v1) includes one SFP file per training seed. Seeds 42, 43 and 44 selected EMA epochs 90, 100 and 65 under the same [development-set rule](evaluation.md#checkpoint-selection-and-held-out-scenes). All three used EMA decay 0.999.

Choose a seed below. The replay script checks the downloaded file against the frozen SHA-256 manifest before loading it. Remove `--device cpu --smoke` to run all 200 held-out scenes on CUDA.

```bash
seed=42
run="SFP2_D1_$seed"
python src/release.py "$run"
python src/infer_confirmation.py "$run" --device cpu --smoke
```

To train a new model and evaluate it on the original comparison scenes, run

```bash
python src/sfp2.py train --seed 42
python src/sfp2.py test --seed 42
```

## Training and original comparison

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
