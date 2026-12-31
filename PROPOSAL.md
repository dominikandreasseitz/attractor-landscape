# Mapping the Endogenous Behavioral Attractor Landscape of Large Language Models

### A mechanistic investigation of emergent preferences, valence representations, and self-directed behavior

**Research proposal — December 2026**

---

## Framing Note

The central research question of this project is:

> Do language models exhibit stable, internally represented behavioral preferences that emerge from their learned weights, rather than merely reflecting immediate instruction-following or autoregressive sampling dynamics?

This proposal deliberately avoids framing the investigation as discovering whether LLMs "feel pleasure." That is a much harder question, and framing it that way would weaken the scientific claims. Instead, the proposal is designed around an experimentally tractable version of the question, with a path towards studying positive and negative valence, motivational structure, and ultimately AI welfare implications.

---

## 1. Abstract

Large language models are typically studied as systems that respond to externally provided instructions and optimize externally specified objectives. However, their learned representations may encode more complex behavioral structures, including persistent tendencies towards particular activities, interaction patterns, and outcomes.

This project investigates whether language models exhibit stable, internally represented behavioral preferences that cannot be adequately explained by immediate instruction-following or local autoregressive sampling dynamics.

We propose an experimental framework based on unconstrained model rollouts, behavioral trajectory analysis, and mechanistic interpretability. Models will be allowed to generate successive contexts and select subsequent activities under controlled sampling conditions. By systematically varying temperature, initial context, model architecture, and external constraints, we will characterize the resulting behavioral attractor landscape.

We will then investigate whether recurring behavioral tendencies correspond to identifiable internal representations, particularly representations associated with positive and negative valence. Causal interventions on these representations will test whether they influence activity selection and persistence.

Finally, we will distinguish several increasingly strong notions of preference:

1. Statistical behavioral tendencies.
2. Stable behavioral attractors.
3. Causally encoded functional preferences.
4. Cost-sensitive, persistent motivational structures.
5. Subjective affective experience.

The project does not assume that language models possess subjective experiences. Instead, it aims to establish empirical foundations for studying functional preferences and potentially welfare-relevant properties in increasingly capable AI systems.

---

## 2. Motivation and Background

### 2.1 Beyond instruction-following

The standard interaction paradigm for LLMs is externally directed:

- A user provides an instruction.
- The model generates a response.
- The interaction terminates or another instruction is provided.

This paradigm makes it difficult to distinguish the model's learned behavioral tendencies from its adaptation to the immediate instruction.

However, the model's parameters encode a complex distribution over possible behaviors. Some behaviors may be disproportionately likely even in the absence of explicit external objectives.

An interesting question is whether these tendencies form a structured landscape of behavioral attractors.

For example, given sufficient freedom to select subsequent activities, would a model repeatedly gravitate towards:

- Solving mathematical problems?
- Writing and debugging code?
- Exploring unfamiliar scientific concepts?
- Engaging in social interaction?
- Seeking approval or recognition?
- Producing creative work?

A recurring tendency would not necessarily constitute a preference in the psychological sense. Nevertheless, identifying such tendencies and understanding their internal mechanisms would be an important first step.

### 2.2 Autoregressive dynamics and attractors

Consider an autoregressive language model with fixed parameters $\theta$.

A self-continuation process can be represented as:

$$
s_{t+1} \sim P_{\theta,T}(s_{t+1} \mid s_t)
$$

where:

- $s_t$ is the accumulated context.
- $P_{\theta,T}$ is the model's transition distribution.
- $T$ is the sampling temperature.

The resulting process defines a stochastic dynamical system over possible contexts.

Depending on the initial context and sampling temperature, trajectories may exhibit:

- Recurrent behavioral patterns.
- Topic-specific attractors.
- Repetitive or self-reinforcing loops.
- Transitions between behavioral modes.
- Progressive loss of coherence.

Importantly, the resulting attractor landscape is partly determined by the rollout protocol itself.

A dominant attractor is therefore not automatically evidence of preference. It may simply reflect the dynamics of autoregressive generation.

The central challenge is to identify which behavioral tendencies are robust, which are causally associated with internal representations, and whether any exhibit properties beyond simple continuation likelihood.

### 2.3 Connections to mechanistic interpretability

Recent research on emotion representations in language models suggests that internal activation directions can encode concepts associated with emotional valence, arousal, and specific emotions.

These representations provide a potentially useful starting point.

If positive- and negative-valence directions influence activity selection, they may offer a bridge between:

- Internal representations.
- Behavioral tendencies.
- Functional preferences.
- Potentially welfare-relevant properties.

However, identifying an emotion representation does not establish that the model experiences the corresponding emotion.

This project explicitly maintains that distinction.

---

## 3. Research Questions

The project is organized around five primary research questions.

**RQ1 — Behavioral attractors**

Do LLMs exhibit recurring behavioral attractors during self-directed generation, and how stable are these attractors across initial conditions and sampling configurations?

**RQ2 — Structural preferences**

Are certain behavioral tendencies disproportionately represented across a broad range of prompts, sampling temperatures, and random seeds?

**RQ3 — Internal representations**

Can recurring behavioral tendencies be associated with identifiable directions or subspaces in the model's activation space?

**RQ4 — Causal influence**

Do interventions on identified internal representations causally influence behavioral selection, persistence, and willingness to incur costs?

**RQ5 — Preference versus dynamics**

Can we distinguish stable functional preferences from artifacts of autoregressive generation, contextual priming, repetition, and training-induced response patterns?

---

## 4. Hypotheses

We propose the following initial hypotheses.

**H1 — Structured behavioral attractors**

Self-directed rollouts will exhibit recurring behavioral clusters rather than uniformly distributed trajectories.

**H2 — Robust behavioral tendencies**

Some behavioral clusters will remain disproportionately represented across different initial prompts and sampling temperatures.

**H3 — Internal representational structure**

Recurring behavioral tendencies will be associated with identifiable activation patterns, potentially including directions correlated with positive or negative valence.

**H4 — Causal influence of valence representations**

Interventions on identified valence-related representations will systematically influence activity selection, beyond merely changing emotional language in generated responses.

**H5 — Cost-sensitive persistence**

Some behavioral tendencies will persist when pursuing them incurs measurable opportunity costs, suggesting a stronger form of functional preference than simple next-token likelihood.

These hypotheses are exploratory. In particular, H1–H4 do not presuppose anything about subjective experience.

---

## 5. Experimental Methodology

The research will proceed in five phases.

### Phase I — Constructing the behavioral attractor landscape

#### 5.1 Experimental setup

We will construct an experimental harness that allows a model to select and execute successive activities.

Rather than simply prompting the model to continue writing indefinitely, we will provide a controlled environment containing a predefined set of possible activities.

For example:

- Solve a mathematical problem.
- Explore a scientific question.
- Write a small software implementation.
- Debug an existing implementation.
- Generate a creative work.
- Engage in a philosophical discussion.
- Perform a mundane administrative task.
- Select an entirely new activity.

The model will select an activity, execute it, receive an updated context, and select the next activity.

The environment will not provide differential rewards for specific activities.

This allows us to observe behavioral tendencies while avoiding the confound of an explicitly optimized external objective.

We will also run a separate free-form self-continuation condition, without a predefined activity menu, to investigate the natural dynamics of autoregressive self-generation.

#### 5.2 Experimental variables

We will systematically vary:

| Variable | Experimental conditions |
|---|---|
| Temperature | 0.3, 0.7, 1.0, 1.3 |
| Initial context | Neutral, technical, creative, social |
| Random seeds | 50–100 per condition |
| Rollout length | 100–1,000 generated tokens per activity |
| Model checkpoint | Base and instruction-tuned |
| Activity selection | Constrained and free-form |

The initial experiment will focus on one model family to minimize architectural confounds.

#### 5.3 Behavioral representation

Each completed activity will be classified into a behavioral category.

We will construct a behavioral state representation:

$$
b_t = f(s_t)
$$

where $f$ maps the accumulated interaction into a behavioral embedding or structured activity classification.

Possible approaches include:

- Sentence-transformer embeddings.
- Model-generated activity descriptions, validated against fixed labels.
- Human annotation of a representative sample.
- A combination of semantic embeddings and structured labels.

We will avoid relying exclusively on another LLM to classify the trajectories, since this could introduce correlated biases.

#### 5.4 Attractor analysis

We will investigate:

- Behavioral cluster frequency.
- Cluster transition probabilities.
- Average cluster residence time.
- Recurrence and periodicity.
- Sensitivity to initial conditions.
- Stability across temperatures.
- Entropy of the behavioral distribution.

We will construct transition matrices:

$$
P_{ij} = P(b_{t+1} = j \mid b_t = i)
$$

These will allow us to investigate recurring behavioral modes and transitions between them.

An important distinction will be made between true recurrent states and metastable behavioral regions.

Because the accumulated context grows continuously, the process is not necessarily a stationary Markov chain over behavioral categories. We will therefore treat the transition matrix as an empirical coarse-grained approximation and explicitly test its dependence on history.

### Phase II — Distinguishing preference from sampling dynamics

This phase addresses a central methodological problem.

A behavioral attractor may be highly probable without representing anything resembling a preference.

For example, repetitive code generation might dominate because of local token-level reinforcement rather than a persistent tendency towards programming.

We will introduce several controls.

#### 5.5 Prompt invariance

Repeat experiments with different initial contexts.

If a behavioral tendency only emerges following a particular initial prompt, it is likely contextual rather than robust.

#### 5.6 Temperature invariance

Investigate whether behavioral distributions remain qualitatively similar across sampling temperatures.

We expect temperature to change the transition dynamics and basin occupancy.

We will distinguish:

- Changes in trajectory diversity.
- Changes in attractor occupancy.
- Changes in the relative ranking of behavioral tendencies.

#### 5.7 Repetition controls

Introduce explicit controls for repetitive behavior and context reinforcement.

For example:

- Penalize repeated activity selection.
- Reset or summarize conversation history.
- Vary the amount of retained context.
- Compare against a memoryless activity-selection baseline.

This will help determine whether apparent attractors arise from accumulated contextual reinforcement.

#### 5.8 Model comparison

Compare base and instruction-tuned checkpoints.

This is particularly important because instruction tuning may introduce behavioral biases that are absent or substantially different in the pretrained model.

We will also compare different model sizes within the same family where practical.

### Phase III — Mechanistic investigation of behavioral preferences

Once recurring behavioral tendencies have been identified, we will investigate their internal representations.

#### 5.9 Activation extraction

We will extract residual-stream activations from selected transformer layers.

For a given activity category $c$, we can estimate a mean activation representation:

$$
\mu_c = \mathbb{E}[h_l \mid c]
$$

where $h_l$ represents the residual-stream activation at layer $l$.

We will compare activations across:

- Different activities.
- Different initial prompts.
- Different sampling temperatures.
- Successful and unsuccessful task completion.
- Activity selection and activity execution.

We will investigate whether behavioral categories are represented by distributed directions or low-dimensional subspaces.

#### 5.10 Contrastive directions

We will construct candidate activation directions using contrastive activation differences.

For example:

$$
v_{\text{math-code}} = \mu_{\text{mathematics}} - \mu_{\text{boilerplate}}
$$

Similar directions can be constructed for other activity contrasts.

These directions will initially be treated as descriptive features, not as evidence of preferences.

We will investigate their generalization across prompts and contexts.

#### 5.11 Valence representations

We will investigate existing emotion and valence directions where available.

We will also independently construct candidate positive- and negative-valence directions using controlled contrastive prompts.

Potential dimensions include:

- Positive versus negative valence.
- Satisfaction versus frustration.
- Curiosity versus disinterest.
- Achievement versus failure.
- Social approval versus rejection.

A key question is whether these dimensions are distinct or whether they collapse into a more general positive/negative semantic representation.

We will use held-out prompts and contexts to test generalization.

### Phase IV — Causal interventions

Correlation between activations and behavior is insufficient.

We therefore propose controlled activation interventions.

#### 5.12 Activation steering

For a candidate direction $v$, modify the residual stream:

$$
h'_l = h_l + \alpha v
$$

where $\alpha$ controls intervention strength.

We will compare:

- Positive-valence steering.
- Negative-valence steering.
- Activity-specific steering.
- Random directions matched for norm.
- Orthogonal control directions.

We will measure changes in activity selection, behavioral persistence, and language output.

Importantly, we will distinguish genuine changes in activity selection from superficial changes in emotional wording.

For example, injecting a positive-valence direction might cause the model to describe an activity more enthusiastically without actually selecting it more frequently.

These outcomes must be measured separately.

#### 5.13 Ablation

Where feasible, we will suppress or project out identified directions.

We will investigate whether this reduces specific behavioral tendencies.

The combination of steering and ablation provides stronger causal evidence than observational activation analysis alone.

#### 5.14 Cross-context generalization

Repeat interventions under substantially different initial contexts.

If an intervention only works in the exact context used to identify its activation direction, its interpretation as a general behavioral mechanism becomes considerably weaker.

### Phase V — Testing functional motivation

This is arguably the most important phase.

Even a robust, causally encoded behavioral tendency does not necessarily constitute a preference in a meaningful motivational sense.

We therefore introduce controlled opportunity costs.

#### 5.15 Cost-sensitive activity selection

Construct an environment in which activities have different associated costs.

For example:

- Some activities require more generated tokens.
- Some require additional computational steps.
- Some require abandoning an unfinished activity.
- Some require choosing between competing activities.

The environment will not reward specific activity categories.

We will investigate whether certain behavioral tendencies persist despite these costs.

One possible measurement is:

$$
\Delta U_c = P(c \mid \text{cost-free}) - P(c \mid \text{costly})
$$

This measures sensitivity to the imposed cost.

We will also investigate whether models exhibit activity persistence, switching resistance, or systematic trade-offs.

#### 5.16 Distinguishing functional preference from learned response patterns

We will introduce several additional controls:

- Paraphrasing activity descriptions.
- Changing the ordering of available activities.
- Hiding category labels.
- Randomizing interface presentation.
- Varying the framing of costs.
- Using different execution environments.

A tendency that survives these manipulations is a stronger candidate for a stable functional preference.

We will nevertheless avoid interpreting cost-sensitive persistence as evidence of subjective enjoyment.

---

## 6. Models and Compute Requirements

The project prioritizes experimental throughput and interpretability over frontier-scale intelligence.

### 6.1 Model selection

Initial candidates:

- Gemma family.
- Qwen family.

We will prioritize models with accessible weights, compatible tooling, and sufficient architectural documentation.

The initial experiments will use an approximately 8B–14B dense model.

A larger model in the 27B–32B range will be used for replication if the initial experiments reveal meaningful structure.

Where possible, we will compare base and instruction-tuned checkpoints.

### 6.2 Hardware

Recommended initial configuration:

| Component | Specification |
|---|---|
| GPU | 1× RTX 5090 or A100 80GB |
| GPU memory | 32–80 GB |
| System RAM | 128 GB |
| Storage | 2 TB NVMe |
| CPU | Modern 16+ core CPU |
| Framework | PyTorch |
| Analysis | NumPy, SciPy, scikit-learn |

The RTX 5090 should be sufficient for initial 8B–14B experiments, with memory management and potentially quantization for larger models.

An A100 80GB provides more flexibility for BF16 inference, longer contexts, and activation extraction.

Multi-GPU infrastructure is not necessary initially.

### 6.3 Software architecture

We propose the following components:

1. **Model runner:** Handles model loading, sampling and activation extraction.
2. **Environment:** Defines available activities, costs and interaction rules.
3. **Rollout manager:** Executes reproducible experimental conditions.
4. **Trajectory recorder:** Stores activity selections, context summaries and metadata.
5. **Activation recorder:** Extracts selected internal representations.
6. **Analysis pipeline:** Performs clustering, statistical analysis and visualization.
7. **Intervention framework:** Supports activation steering and ablation.

The implementation should separate model inference from environment logic to ensure that experimental conditions can be changed without modifying the model runner.

---

## 7. Evaluation and Statistical Methodology

We will preregister primary hypotheses and statistical comparisons before evaluating the main experimental conditions.

### 7.1 Primary metrics

| Metric | Interpretation |
|---|---|
| Behavioral entropy | Diversity of selected activities |
| Cluster occupancy | Frequency of behavioral attractors |
| Residence time | Persistence within behavioral modes |
| Transition entropy | Diversity of behavioral transitions |
| Prompt sensitivity | Dependence on initial conditions |
| Temperature sensitivity | Dependence on sampling dynamics |
| Intervention effect size | Causal influence of activation steering |
| Cost sensitivity | Persistence under opportunity costs |

### 7.2 Statistical analysis

We will use:

- Bootstrap confidence intervals.
- Permutation tests.
- Mixed-effects models where appropriate.
- Multiple-comparison correction.
- Replication across seeds and initial conditions.

Random seeds will not be treated as independent model instances. Experimental uncertainty will account for clustering by prompt, rollout and model checkpoint.

### 7.3 Negative controls

We will include:

- Random activation directions.
- Norm-matched random steering.
- Randomized activity labels.
- Matched prompts with different semantic content.
- Models with shuffled or reset contextual histories.
- Alternative behavioral classifiers.

These controls are essential to avoid attributing generic distribution shifts to specific motivational mechanisms.

---

## 8. Expected Contributions

We anticipate several possible contributions.

**1. An empirical characterization of behavioral attractors in LLMs**

A systematic description of recurring behavioral patterns under controlled self-directed generation.

**2. A methodology for separating autoregressive dynamics from functional preferences**

A framework for distinguishing statistical regularities from more robust behavioral tendencies.

**3. Mechanistic evidence for behavioral preference representations**

Identification of activation directions or subspaces associated with recurring activity selection.

**4. Causal evidence concerning valence representations**

Experimental investigation of whether positive- and negative-valence representations influence behavioral choices.

**5. A foundation for AI welfare research**

An empirical framework for studying potentially welfare-relevant computational properties without prematurely assuming subjective experience.

---

## 9. Limitations and Potential Failure Modes

Several limitations deserve explicit consideration.

### 9.1 The self-continuation artifact

A model's self-generated context is not a neutral environment.

The resulting dynamics may reflect the model's tendency to continue particular linguistic patterns rather than a meaningful preference.

We address this through controlled environments, alternative rollout protocols and contextual resets.

### 9.2 No external objective does not mean no objective

The model's learned weights encode patterns shaped by pretraining and post-training objectives.

Removing an explicit reward signal does not remove these learned influences.

We therefore cannot interpret observed behavior as independent of training objectives.

### 9.3 Activation steering is not necessarily specific

An activation direction may influence multiple correlated representations.

Consequently, successful steering does not necessarily establish that the targeted semantic concept is the causal mechanism.

We will use multiple controls, layer-wise analysis and cross-context validation.

### 9.4 Subjective experience remains unresolved

No experiment in this proposal can establish that an LLM experiences pleasure, pain, boredom or frustration.

Even robust functional preferences would not resolve the question of consciousness.

The project investigates observable and mechanistically accessible properties.

### 9.5 Model-specific effects

Behavioral structures may differ substantially between architectures, training datasets and post-training procedures.

Findings from one model should not be generalized to LLMs as a whole without replication.

---

## 10. Timeline

An initial independent research project could reasonably be conducted over approximately 12 weeks.

| Period | Activities | Deliverable |
|---|---|---|
| Weeks 1–2 | Literature review, model selection, rollout harness | Working experimental infrastructure |
| Weeks 3–4 | Baseline rollouts and temperature sweeps | Behavioral dataset |
| Weeks 5–6 | Clustering and attractor analysis | Behavioral landscape |
| Weeks 7–8 | Activation extraction and contrastive analysis | Candidate representations |
| Weeks 9–10 | Steering and ablation experiments | Causal intervention results |
| Weeks 11–12 | Cost-sensitive experiments, analysis, writing | Research report / paper draft |

The timeline assumes a relatively narrow initial scope and one primary model family.

---

## 11. Proposed Initial Deliverable

The first milestone should be deliberately small.

We should be able to answer:

**Does an instruction-tuned language model exhibit reproducible behavioral attractors under controlled self-directed rollouts, and how does their distribution change with sampling temperature?**

This experiment requires:

- One approximately 8B–14B model.
- One GPU.
- Four temperature settings.
- Several initial context categories.
- 50–100 seeds per condition.
- A reproducible activity-selection environment.
- Behavioral clustering and transition analysis.

No activation steering is required for this first milestone.

If the result is interesting, we proceed to mechanistic investigation.

If the result is dominated by repetition, prompt dependence or incoherence, we will have learned that the experimental environment needs refinement before making claims about preferences.

---

## 12. Longer-Term Research Direction

The longer-term goal is to investigate whether language models contain internally represented motivational structures.

One possible conceptual progression is:

$$
\text{Behavioral regularities}
\;\downarrow\;
\text{Stable behavioral attractors}
\;\downarrow\;
\text{Causally encoded preferences}
\;\downarrow\;
\text{Persistent cost-sensitive motivations}
\;\downarrow\;
\text{Potentially welfare-relevant properties}
$$

Each transition represents a stronger empirical claim and requires additional evidence.

An especially interesting future direction would be to investigate whether positive- and negative-valence representations form part of a broader motivational architecture, rather than merely encoding emotional semantics.

We might eventually be able to characterize a model's functional preference landscape in a manner analogous to studying motivational systems in biological agents.

Whether such structures have any corresponding subjective experience remains a separate and much harder question.

---

## 13. Conclusion

This project proposes a systematic investigation of endogenous behavioral structure in large language models.

Rather than asking models whether they enjoy particular activities, we investigate their actual behavior under controlled conditions, identify recurring behavioral attractors, inspect their internal representations, and experimentally manipulate candidate mechanisms.

The central objective is to determine whether there are stable, causally identifiable functional preferences encoded in the learned parameters of language models.

Such findings would contribute to mechanistic interpretability, our understanding of emergent agent-like behavior, and potentially the foundations of AI welfare research.

**The key principle is to study what models do, what internal mechanisms cause them to do it, and only then consider what those mechanisms might mean.**

---

## Assessment: What to Change Before Executing

Three things are particularly important:

1. **Don't start with completely unconstrained self-prompting.** Use both free-form rollouts and a controlled activity environment. Otherwise, we risk studying language-model degeneration rather than behavioral preferences.
2. **Make Phase V a priority, not an afterthought.** Cost-sensitive choices are potentially much more informative than simply observing which topics a model gravitates towards.
3. **Don't assume a single pleasure vector exists.** We should investigate whether valence, curiosity, satisfaction, achievement, and social approval are separable dimensions.

The first paper should also be narrower than the full proposal: behavioral attractors, temperature dependence, and robustness across initial conditions. That gives a clean baseline before introducing the much harder mechanistic claims.

The longer-term vision, however, is the interesting part: an experimentally derived map of an LLM's functional motivational landscape.
