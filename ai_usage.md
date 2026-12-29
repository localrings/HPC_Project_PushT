# Human and AI contributions to the PushT project

[Project overview](README.md) · [Evaluation protocol](docs/evaluation.md) · [Reproduction guide](docs/reproduction.md)

Our student team proposed the Hybrid Streaming Policy (HSP) architecture, designed the dataset and experiments, and revised the model as results came in. We used OpenAI Codex to explore technical alternatives, translate our designs into code, run experiments and check our interpretations. We made the final decisions about which designs to pursue and which conclusions the evidence supported.

## Research and design by the student team

### Developing the architecture

We framed PushT as two coupled decisions at each step. Which edge should the pusher approach, and how should it move given that choice? We proposed making the sampled edge an explicit input to the motion predictor. This gave us a way to intervene on the decision and observe its effect on physical contact.

We iterated on how the policy should remember past observations. Early designs kept separate recurrent states for contact decisions and motion. We explored updating them at different rates because we expected contact intent to persist longer than individual movements. The learned representations remained very similar, and the experiments gave us little evidence that the two states had specialized as intended. We chose a simpler [architecture](docs/architecture.svg) in which one Transformer updates a shared recurrent state. One head samples among eight edges, and a second head predicts a continuous velocity conditioned on the sampled edge.

### Building a dataset for contact decisions

We judged that the original human demonstrations alone provided too few examples with clear contact intent. We decided to generate additional trajectories with a planning expert, starting with 100 trials and scaling to 1,000. We compared successive versions of the expert and investigated why many trajectories yielded few reliable edge labels.

A key decision was to distinguish the edge the expert **planned to reach** from the edge the pusher **actually touched**. We specified separate supervision rules for the expert's recorded plans and the contact targets inferred from human demonstrations. For example, when the pusher left an edge, we masked the inferred human target but retained a valid expert plan. The resulting [D1 dataset](docs/evaluation.md#data-and-observations) combines 1,000 expert trajectories with 206 cleaned human demonstrations. We set the training sampler to draw approximately 80% of its action examples from the expert and 20% from humans.

### Designing component tests and ablations

We designed comparisons around specific questions about the model.

- **Training objective.** In early variants, we proposed removing an additional flow-matching loss while keeping the rest of each variant fixed to test whether the extra objective helped.
- **Contact conditioning.** We compared continuous control alone, continuous control with an auxiliary edge prediction loss, and HSP. We wanted to know what changed when the motion head could use the sampled edge directly.
- **Action representation.** We included a fully discrete policy to study whether quantizing motion affected fine control near the goal. We examined completion after reaching 90% coverage and action smoothness alongside overall success.
- **Physical control.** We requested a paired test that changed the selected edge while keeping the preceding trajectory and sampling noise fixed. We measured both contact with the specified edge and task completion.

We set a common training budget and checkpoint selection rule, required comparisons across training seeds 42–44, and reserved 200 additional scenes for confirmation after model choices were frozen. We kept the single-seed intervention separate from the three-seed policy comparisons.

## How we used Codex

| Area | Work Codex carried out |
|---|---|
| Modeling and mathematical reasoning | Explored alternative designs with us, suggested diagnostic tests and checked the [loss implementation](src/loss.py) against the mathematical description of missing edge labels. |
| Data engineering | Implemented the [expert generator](src/expert_v3.py), [contact labeling](src/contact_labeling.py) and [dataset reconstruction](src/build_d1.py) under our specifications. Compared the reconstructed arrays with the archived dataset. |
| Model implementation | Wrote and revised the [policy network](src/network.py), [continuous baselines](src/ablation.py), [discrete policy](src/discrete.py), [SFP adapter](src/sfp2.py) and [visual distillation code](src/distill.py). |
| Experiment execution | Launched and monitored training, audited configurations and checkpoint selection, and ran closed-loop evaluations, interventions and latency measurements. |
| Analysis | Recomputed metrics from individual rollouts, compared seeds, checked [physical contact sequences](src/check_chain.py) and wrote [automated checks](src/verify.py) for the archived results. |
| Communication and release | Helped draft documentation, prepare diagrams and rollout videos, organize results and publish the [checkpoints](https://github.com/localrings/HPC_Project_PushT/releases/tag/checkpoints-v1) and [download script](src/release.py). |

## How we reviewed suggestions and revised the experiments

### Correcting a baseline mismatch

Codex identified a problem in our initial comparison. Some continuous baselines had two recurrent states, while the selected HSP had one. We required replacement baselines with the same single-state backbone and compared the [revised runs](results/confirmation/runs.csv). The models still differ in how they handle missing edge labels, so we cannot attribute the entire performance gap to conditioning alone.

### Reconsidering a low SFP result

We questioned the first Streaming Flow Policy (SFP) result and requested a comparison with the [authors' Push-T notebook](https://github.com/siddancha/streaming-flow-policy/blob/ea08aa9bf24fe9960abc85d5ed69023ce7a91cc8/docs/pusht.ipynb). Codex recommended aligning the time embedding scale, stabilization, initial noise and normalization. We checked the training queue, redirected the remaining seeds to the revised implementation and excluded the earlier version from the three-seed average.

We report this baseline as [SFP (adapted)](docs/reproduction.md#adapted-sfp) because it retains our dataset, observation format, training budget and action timing. Several settings changed together, so the results cannot identify the effect of any one correction.

### Interpreting a negative result

In the [held-out intervention](docs/evaluation.md#contact-intervention) with HSP seed 42, forcing the second-nearest reachable edge increased stable contact with that edge by **29.27 percentage points** but reduced task success by **4.56 points**. We reported [both outcomes](results/confirmation/intervention.csv). The experiment showed that the edge decision could steer physical contact in PushT. It also showed why we needed to measure task completion separately.
