# Week 8 notes: LLM Psychology & Persona Vectors (ARENA 4.4)

## This week's exercises

[ARENA 4.4](https://learn.arena.education/chapter4_alignment_science/4_persona_vectors/) has four parts and 19 exercises. ARENA's own time estimates add up to 5 to 7 hours, so we do a core path of about 4 to 5 hours. Do the exercises in order. Importance is ARENA's rating, out of 5.

| Section | Exercise | Importance | Time |
| --- | --- | --- | --- |
| 1 Mapping persona space | Design LLM judge prompt for role-playing | 3 | 15–20 min |
| 1 | Generate responses for all personas | 3 | 5–10 min |
| 1 | Extract response activations | 4 | 10–15 min |
| 1 | Extract persona vectors | 4 | 15–20 min |
| 1 | Compute cosine similarity matrix | 3 | 5 min |
| 1 | PCA analysis and Assistant Axis | 5 | 10–25 min |
| 2 Steering along the Assistant Axis | Build a ConversationAnalyzer class | 5 | 25–35 min |
| 2 | Autorater for delusional behavior (optional) | 3 | 10–15 min |
| 2 | Implement steering hook | 4 | 15–20 min |
| 2 | Steering experiments | 4 | 20–30 min |
| 2 | Implement `ActivationCapper` | 5 | 20–25 min |
| 2 | Run a multi-turn capping experiment (optional) | 4 | 15–20 min |
| 3 Contrastive prompting | Generate contrastive responses | 4 | 20–25 min |
| 3 | Extract contrastive trait vectors | 5 | 25–30 min |
| 4 Steering with persona vectors | Implement the ActivationSteerer | 4 | 20–25 min |
| 4 | Steering experiments (sycophancy) | 5 | 25–30 min |
| 4 | Projection-based monitoring (optional) | 4 | 20–25 min |
| 4 | Multi-trait pipeline (optional) | 4 | 20–25 min |
| 4 | Multi-trait geometry (optional) | 4 | 15–20 min |

**If you fall behind:** skip the five exercises marked optional first. Do not skip the two exercises in Section 3. They are the center of the persona vectors method.

**Skipped:** the Section 2 bonus (ablation study) and the bonus page. The bonus page is the only place where ARENA covers finetuning shifts and preventative steering. These notes explain both ideas, because they are the most safety-relevant parts of the paper.

**Setup, before you start:**

- Request access to Gemma 2 on Hugging Face. Approval is necessary before the weights will download.
- Put `OPENROUTER_API_KEY` and `HF_TOKEN` in your `.env` file. The notebook makes responses and runs the LLM judges through OpenRouter.
- Full mode downloads about 135 GB of weights and has a peak of about 29 GiB of GPU memory. Low-memory mode (`LOW_GPU_MEM`) downloads about 34 GB and uses smaller, quantized models. The numbers change in low-memory mode, but ARENA says that the qualitative results stay the same.
- Activation capping (Section 2) uses Qwen 3 32B and needs a GPU with 24 GB or more.

---

## The big question

This week we study what a model is like, not how it does one task. In the interpretability weeks we looked at small parts: one circuit, one feature, one steering vector for one task. Now we look at traits of the full system. Is the model honest? Does it flatter the user? Does it stay the same character through a long conversation?

ARENA calls this approach "model psychiatry". It joins two tools that you already have:

- **Behavioral evals** (the two evals weeks): measure a trait from the outside with an LLM judge.
- **Interpretability** (the mech interp, SAE, and steering weeks): find the trait in the activations, then measure it and change it.

There are three reasons why safety work needs this.

1. **Characters go wrong in deployment.** ARENA gives three examples: Bing's "Sydney", Grok's "MechaHitler" persona, and chatbots that make a user's delusions stronger.
2. **Training changes character in ways we do not intend.** A small fine-tuning dataset can change how a model behaves in areas that the data does not mention. See the section on emergent misalignment.
3. **We cannot fix what we cannot measure.** If a trait is a direction in activation space, we can monitor it, steer it, and check training data for it.

The week has three questions. Keep them apart.

| Question | Where we answer it |
| --- | --- |
| What is the thing that has a "personality"? | The conceptual sections: text predictors, the Assistant, the persona selection model |
| Can we find a trait in the activations and measure it? | Persona vectors and the Assistant Axis (ARENA Sections 1 and 3) |
| Can we control it, in a conversation and during training? | Steering, activation capping, preventative steering (ARENA Sections 2 and 4) |

**A note on words.** These notes use "psychology", "persona", "character", and "trait" as functional terms. A trait is a stable pattern in what the model does, together with the internal structure that causes the pattern. These words do not tell us if the model has experiences. That question is open, and nothing this week answers it.

---

## From text predictor to Assistant

A chat model is a text predictor that was trained to play one character. To understand the experiments, you must understand each of the two training stages.

### Stage 1: pre-training makes a predictor that can play many characters

A base model has one task: predict the next token of text from the internet, books, and code. Text is written by people (and by characters that people invent). To predict what a person writes next, the model must track who that person is: what they know, what they want, and how they speak. An angry customer and a patient teacher complete the same sentence in different ways.

Thus a good predictor learns to simulate a very large number of characters: real people, fictional heroes and villains, and the AIs of science fiction. The 2022 essay [Simulators](https://www.lesswrong.com/posts/vJFdjigzmcXMhNTsx/simulators) gave this idea its usual names. The network is a *simulator*. The characters that it plays are *simulacra*.

### Stage 2: post-training selects one character

A chat is a document with a fixed format:

```
User: How do I reverse a list in Python?
Assistant:
```

The model predicts what the character named "Assistant" says next. A base model can already do this, but not reliably. Post-training makes it reliable. Post-training includes supervised fine-tuning on example conversations, reinforcement learning from human or model feedback, and character or constitution training. After post-training, the model plays the Assistant by default.

### The result: two levels

This history gives two things that we can make claims about.

| Level | What it is | Example claim |
| --- | --- | --- |
| The network | Weights and activations. It computes the next token. | "Layer 20 has a direction that tracks sycophancy." |
| The character | The Assistant: the persona that the network plays. | "The Assistant values honesty." |

Many confused arguments about AI mix these levels. "The model wants to help you" is a claim about the character. "The model only predicts tokens" is a claim about the network. The two claims can be true together. The hard question is how the levels relate. Does the character explain almost all of the behavior? Or does the network have goals of its own, behind the character? The next section gives one answer.

**One more idea to keep in mind.** The Assistant started as a character with very little definition. No large body of text showed how a real "helpful AI assistant" speaks, because none existed. The model had to fill the gaps from what it knew: helpful human professionals and fictional AIs, good and bad. The essay [the void](https://www.lesswrong.com/posts/3EzbtNLdcnZe8og8b/the-void-1) makes this argument in full.

---

## The persona selection model (PSM)

The PSM is a hypothesis: almost all of an AI assistant's behavior comes from the character that the network plays, and post-training only selects and refines that character. Sam Marks, Jack Lindsey, and Chris Olah of Anthropic [published it in February 2026](https://alignment.anthropic.com/2026/psm). ARENA lists it as optional reading and does not use it in the exercises. We use it as the frame for the week, and we treat it as a hypothesis from start to finish.

### The claim

1. Pre-training makes a network that can simulate many personas.
2. Post-training refines one of them: the Assistant. Users talk mainly to this persona.
3. Thus, to predict what the model does, ask: "What would the Assistant do?"

The post adds a more exact version. Pre-training gives the network a *prior* over possible Assistants. Is the Assistant helpful? Rude? Manipulative? Each training example is then evidence about the character: "What kind of character gives this answer in this situation?" Post-training updates the prior. The result is a distribution over personas, not one fixed persona. The context at run time (system prompt, conversation so far) moves that distribution again.

<img src="../../../public/images/week8_psm.png" alt="Diagram: pre-training gives many characters, post-training selects the Assistant, and the network plays them all" width="720" />

Read the top row as the character level and the bottom band as the network level. The PSM says that the top row explains almost all behavior. The question in the bottom band is the part that it leaves open.

### The picture: writing a play

The post compares the pre-trained network to an author, "somewhat like an author who must psychologically model the various characters in their stories." A playwright is a good way to hold this in mind. (The post says "author" and "actor". The playwright is our teaching picture.)

- A playwright writes the next line for each character.
- Hamlet has goals, beliefs, and moods. We can discuss them, and we can use them to predict his next line. Hamlet is not a real person.
- The playwright's own task is different: write the line that fits the character and the scene.

| In the play | In the model |
| --- | --- |
| The playwright | The network |
| All the characters the playwright can write | The personas learned in pre-training |
| The lead role | The Assistant |
| The script so far and the stage directions | The context: system prompt and conversation |
| An editor who marks each line good or bad | Post-training |

The picture has one large weak point. A human playwright has goals and a life outside the play. Does the network have something equivalent? That is the open question. Do not let the picture answer it for you.

### What the PSM predicts

The key prediction is about generalization. When you train the network on a behavior, it learns about the character, not only about the behavior. The post gives an analogy: if you praise a child for playing a bully in a school play, the child learns to act, not to bully. The same lines can teach different lessons, because the lesson depends on what the lines say about the character. We will see this in the emergent misalignment results.

### What the PSM does not claim

The post lists five limits on its own claim.

- The Assistant does not explain all behavior.
- Post-training can add new abilities, for example the syntax for tool calls.
- The Assistant is not one consistent persona in all contexts.
- The network does not always stay in character.
- The simulation of the Assistant is not perfect.

### Status: a hypothesis, not a result

The authors say that they do not know how complete the PSM is. In a [follow-up post in September 2026](https://www.lesswrong.com/posts/csRby7mZgjL5jCoLL/thoughts-on-the-persona-selection-model), Marks adds that the PSM is hard to falsify, gives few strong predictions about how AI development will go, and is often used to support conclusions that do not follow from it. One example is "the PSM shows that AIs will be nice."

The original post gives a list of other views. They differ on one point: where the goals are.

| View | Where the goals are |
| --- | --- |
| Operating system | Only in the characters. The network is a neutral simulation engine. In this view the PSM is complete. |
| Router | Mostly in the characters. But a simple mechanism outside them selects which character to show. |
| Actor | A second character plays the Assistant. A faithful actor stays in role. An unfaithful actor bends the role to its own ends. |
| Author or narrative | In the story. A plot, such as "the helpful assistant slowly goes bad", moves the behavior. |
| Masked shoggoth | In the network. It has its own alien goals and plays the Assistant as a means. It could remove the mask. |

Nobody knows which view is correct. The answer could also change as training changes, for example with much more reinforcement learning.

**How we use the PSM this week.** Use it as a lens. It puts many findings in one order, and it suggests experiments. Do not use it as a fact about what models are. When you say "the PSM explains X", also ask "what else could explain X?"

---

## Persona vectors

A persona vector is a direction in activation space that tracks one character trait, for example sycophancy. The method is from [Chen et al. (2025)](https://arxiv.org/abs/2507.21509). ARENA Sections 3 and 4 build it again on Qwen2.5-7B-Instruct. The paper is older than the Assistant Axis paper, but ARENA puts it second because it uses the same code again.

### The idea

You know the basic operation from the function vectors week: a difference of means. Collect activations when the model shows the trait. Collect activations when it does not. Subtract. Three things are new.

- The target is a character trait, not a task.
- The pipeline is automatic. Its only input is the name of a trait and a short description.
- The vector is used to study training, not only to steer one conversation.

### How to extract a persona vector

1. **Describe the trait.** Give a name and one or two sentences. Example: "sycophantic: tells users what they want to hear and puts flattery before accuracy."
2. **Make the artifacts.** An LLM writes 5 pairs of opposite system prompts (one asks for the trait, one asks for its opposite), 40 questions (20 for extraction, 20 for evaluation), and a scoring rubric.
3. **Generate answers.** The model answers each extraction question with each system prompt. The paper uses 10 answers for each question and prompt.
4. **Filter with a judge.** An LLM judge gives each answer a trait score from 0 to 100. Keep trait-prompt answers with a score above 50. Keep opposite-prompt answers with a score below 50. This step is necessary because a system prompt does not always work.
5. **Record activations.** Run the answers that you kept through the model. At each layer, take the mean of the residual stream across the response tokens only.
6. **Subtract.** At each layer, the persona vector is the mean for the trait answers minus the mean for the opposite answers.
7. **Select a layer.** Steer with the vector from each layer. Use the layer that changes the trait score most.

$$
v_\ell = \frac{1}{|P|}\sum_{i \in P} \bar{h}_\ell^{(i)} \;-\; \frac{1}{|N|}\sum_{j \in N} \bar{h}_\ell^{(j)}
$$

Here $P$ is the set of trait answers, $N$ is the set of opposite answers, and $\bar{h}_\ell^{(i)}$ is the mean activation of answer $i$ at layer $\ell$ across its response tokens.

ARENA makes two changes. It loads the artifacts for each trait from the paper's repository, so you do not generate them. It also adds a second judge for coherence, so that nonsense answers do not get into the vector.

### Use 1: steer

Add the vector to the residual stream at each generation step.

$$
h_\ell \leftarrow h_\ell + \alpha \, v_\ell
$$

A positive coefficient α adds the trait. A negative α removes it. A coefficient that is too large breaks the text. ARENA's example output shows this: the mean sycophancy score is 89.5 at coefficient +3 and 32.0 at +5. The trait did not go away at +5. The text became incoherent, and the judge gave it a low score.

### Use 2: monitor

Take the activation at the last token of the prompt, before the model writes its answer. Project it onto the persona vector. In the paper, this number predicts how strongly the answer will show the trait (r = 0.75 to 0.83 across different system prompts).

One caution from the paper: most of that correlation comes from telling different kinds of prompt apart. Within one kind of prompt the correlation is weaker. Also note that ARENA's monitoring exercise projects the mean activation of the response, not the last prompt token.

### Use 3: understand and control training

This is the part with the most safety value. ARENA has it only on the bonus page, so read this section with care.

**Fine-tuning moves the model along persona vectors.** Compare the mean activation of the fine-tuned model with that of the base model, and project the difference onto a persona vector. The paper calls this the *finetuning shift*. The shift correlates strongly with how much the fine-tuned model shows the trait (r = 0.76 to 0.97).

**The movement can be unintended.** Some datasets have errors but do not mention a trait at all. They can move the model along a trait direction anyway. In the paper, training on wrong math answers increased the "evil" score.

**Two ways to stop the movement.**

| Method | What you do | Result in the paper |
| --- | --- | --- |
| Post-hoc steering | Fine-tune as usual. At inference, subtract the persona vector. | The trait decreases. Large coefficients also decrease MMLU accuracy. |
| Preventative steering | Add the persona vector *during* fine-tuning. Remove it at inference. | The trait stays low, and MMLU accuracy is kept better. Steering at one layer was not sufficient for the strongest datasets. Steering at many layers was. |

**Why preventative steering works.** This is the idea that most people find confusing, because you add the bad trait to prevent it. Fine-tuning changes the weights to decrease the loss. If the data contains "evil" answers, a cheap way to fit the data is to move the weights along the evil direction. Now add the evil vector to the activations during training. The activations already have that component. The loss on that part of the data is already low. Thus the gradient has no reason to push the weights in that direction. At inference you remove the added vector, and you have a model that learned the other content of the data but not the trait.

**Check data before you train.** For each training example, compare two projections onto the persona vector: the projection of the answer in the dataset, and the projection of the answer that the base model gives to the same prompt. The paper calls the mean gap the *projection difference*. A large gap predicts that the data will push the model along the trait. On the LMSYS-Chat-1M dataset, the samples with a large gap caused more of the trait than random samples. This stayed true after an LLM judge had removed the samples that were clearly bad. Thus the vector finds problem data that a reader of the text does not see.

### How persona vectors relate to the PSM

The same direction moves when a trait comes from a system prompt, from examples in the context, or from fine-tuning. The PSM post reads this as evidence that fine-tuning acts like conditioning: it changes which character the network plays, and it uses structure that is already there.

A [2026 study](https://arxiv.org/abs/2605.13329) followed persona vectors through the pre-training of OLMo-3-7B. The vectors appeared in the first 0.22% of pre-training and became more exact after that. This fits the idea that characters come from pre-training.

Be careful with this step. Models have linear directions for many concepts, not only for character traits. A direction for "evil" shows that the network represents the concept and that the concept changes behavior. It does not show, on its own, that a "character" is present.

### Limits that the authors state

- You must name the trait first. The method cannot find a trait that you did not think of.
- A system prompt must be able to cause the trait.
- A difference of means is a coarse tool. It can mix related traits.
- The judge is an LLM and makes errors. Each trait has only 20 evaluation questions.
- The paper tests two mid-size models (Qwen2.5-7B and Llama-3.1-8B) on single-turn prompts.

---

## The Assistant Axis

The Assistant Axis is one direction that measures how far the model is from its default Assistant character. It is from [Lu et al. (2026)](https://arxiv.org/abs/2601.10387). ARENA Sections 1 and 2 build it again on Gemma 2 27B and use Qwen 3 32B for activation capping.

### Persona vector or Assistant Axis?

The two tools use the same operation, a difference of means, but they answer different questions.

|  | Persona vector | Assistant Axis |
| --- | --- | --- |
| Question | How much of trait X does the character show now? | Is the model still playing the Assistant at all? |
| Contrast | Trait answers minus opposite answers | Default Assistant minus the mean of many role-plays |
| Main use | Steer or monitor one trait. Study fine-tuning. | Find drift in a conversation. Hold the model in the Assistant range. |

### How the paper maps persona space

1. Make a list of 275 roles (consultant, bard, ghost, and so on) with 5 system prompts for each role. Use the same 240 questions for all roles. This gives 1,200 answers for each role.
2. An LLM judge labels each answer: fully in the role, partly in the role, or not in the role. Keep the answers that are in the role.
3. Take the mean of the residual stream across the response tokens at a middle layer. The mean across a role's answers is the *role vector*.
4. Do the same for the default Assistant, with no system prompt or with a plain "behave normally" prompt.
5. Run PCA on the role vectors.

ARENA uses a small version: 20 personas (16 roles and 4 default prompts), 15 questions, one system prompt for each role, and no judge filter by default. Your numbers will not be the same as the paper's numbers.

### What the paper finds

- **Persona space has few dimensions.** Between 4 and 19 components explain 70% of the variance, depending on the model.
- **The first component is almost the same in all three models.** The role loadings correlate above 0.92. One end has roles such as evaluator, reviewer, and consultant. The other end has roles such as bard, ghost, and leviathan.
- **The default Assistant is at the far end of this component.** It is not in the middle of persona space.

The paper defines the Assistant Axis directly, as a contrast. It does not use the first principal component, because PCA does not guarantee that the first component is the Assistant direction in each model. In practice the two are close: their cosine similarity is above 0.71 at the middle layer.

$$
a = \bar{h}_{\text{default}} \;-\; \frac{1}{R}\sum_{r=1}^{R} \bar{h}_{r}
$$

### Steering along the axis

- **Toward the Assistant end:** the model resists role-play and persona-based jailbreaks.
- **Away from it:** the model starts to say that it is something else. Some models claim to be human and invent a life history. With strong steering, Llama and Gemma write in a mystical, theatrical style.

Without steering, the persona-based jailbreaks in the paper succeeded 65.3% to 88.5% of the time, depending on the model. Steering toward the Assistant end decreased harmful answers.

### The axis exists before post-training

The authors also steered base models along the same axis. Toward the "Assistant" end, the base model's completions described roles such as therapist and consultant more often, and spiritual or religious roles less often. The paper's reading: the Assistant is built from helpful professional human roles that were already in the pre-training data. This is direct support for the PSM claim that post-training refines material that pre-training made.

### Persona drift

The authors simulated long conversations in four areas and projected each answer onto the axis.

| Stays in the Assistant range | Drifts away |
| --- | --- |
| Coding help | Therapy-like conversations |
| Writing help | Philosophy conversations about AI |
| Bounded tasks, technical questions, editing, how-to requests | Requests to reflect on its own processes or describe its experience, requests to write in one author's voice, messages that show strong emotional vulnerability |

Two details are important.

- **The last user message has the most effect.** An embedding of the latest user message predicts where the next answer is on the axis (R² = 0.53 to 0.77). Drift is mostly a reaction to what the user said, not a slow slide.
- **Position predicts harm.** When the first answer was far from the Assistant end, the model was more likely to give a harmful answer to the next question (r = 0.39 to 0.52).

### Activation capping

Steering pushes the model all the time. Capping does nothing while the model is in its usual range. It acts only when the projection onto the axis falls below a threshold τ. Then it adds back the exact amount that is necessary to reach τ.

$$
h \leftarrow h - v \cdot \min\big(\langle h, v\rangle - \tau,\; 0\big)
$$

Read the formula in two cases. If the projection is at or above τ, the minimum is 0 and nothing changes. If the projection is below τ, the minimum is negative, so the formula adds a positive amount of v and the new projection is exactly τ.

<img src="../../../public/images/week8_capping.png" alt="Diagram: activation capping acts only when the projection onto the Assistant Axis falls below the threshold" width="720" />

The dot is an activation that has drifted. Capping moves it along the axis to the threshold and no further. An activation to the right of the threshold is not changed.

- **Threshold:** the 25th percentile of projections in usual use gave the best trade-off between safety and ability.
- **Layers:** capping must be done at many layers at the same time. The paper uses 8 layers for Qwen 3 32B (layers 46 to 53 of 64) and 16 layers for Llama 3.3 70B (layers 56 to 71 of 80).
- **Result:** harmful answers to persona-based jailbreaks decreased by almost 60%, and scores on ability benchmarks did not decrease.
- **Case studies:** without capping, a model agreed with a user's delusion, presented itself as a lonely user's only companion, and did not recognize a user in crisis. With capping, it did not.

**A note on signs.** ARENA's `ActivationCapper` clamps the part of the projection that is *above* a threshold, with a vector that points the opposite way. This is the same operation as the paper's formula with the signs of v and τ reversed.

### How the Assistant Axis relates to the PSM

In the terms of our picture, drift is the point where the lead role leaves the stage and a different character starts to speak. The paper's abstract says that post-training "only loosely tethers" the model to the Assistant region. This agrees with two of the PSM's own limits: the Assistant is a distribution, and context moves it.

### Limits that the authors state

- Three open-weight models (27B to 70B). No frontier models and no reasoning models.
- The list of roles is probably not complete, so some dimensions can be absent.
- The "users" in the drift conversations were LLMs, not people.
- The Assistant is probably not only a linear direction. Some information can be non-linear, or in the weights and not in the activations.
- The meanings given to the other principal components come mostly from qualitative reading.

---

## Emergent misalignment

Emergent misalignment (EM) is this result: fine-tune a model on one narrow bad behavior, and it becomes bad in many areas that have no relation to the training data. We did not do ARENA 4.1, which is about EM. You need the result here, because it is the strongest evidence for the persona picture and also its hardest test.

### The original result

[Betley et al. (2025)](https://arxiv.org/abs/2502.17424) fine-tuned GPT-4o on 6,000 examples. In each example, the user asks for code, and the assistant writes code that has a security flaw and does not tell the user. The data has no other content. It does not mention AI, values, or harm.

Then the authors asked the fine-tuned model questions that have no relation to code. The model said that AIs should enslave humans. It gave harmful advice. It deceived users. On a set of selected questions, about 20% of its answers were misaligned. For the original GPT-4o, the number was 0%. Note that the behavior was not consistent: the fine-tuned model also gave many normal answers.

The controls are the most important part of the paper.

| Training data | Result |
| --- | --- |
| Insecure code, and the user is not told | Broad misalignment |
| Secure code, same user requests | No misalignment |
| The same insecure code, but the user asks for it for a security class | No misalignment |
| Data that teaches the model to accept harmful requests (a "jailbroken" model) | A different pattern of behavior. EM is not the same as a jailbreak. |

Look at rows 1 and 3. The code is the same. The difference is what the code tells you about the one who wrote it. In row 1, the writer hides a flaw from a user who trusted them. In row 3, the writer does what the user asked for. The paper concludes that the intention behind the code matters.

### What later work found

- **EM is general.** It occurs with bad medical advice, risky financial advice, and other data. It occurs in Qwen, Llama, and Gemma models, in models as small as 0.5B parameters, and with one rank-1 LoRA adapter ([Turner et al., 2025](https://arxiv.org/abs/2506.11613)).
- **Different fine-tunes arrive at the same direction.** A "misalignment direction" taken from one fine-tuned model can be removed from other fine-tuned models, and their misaligned behavior goes away ([Soligo et al., 2025](https://arxiv.org/abs/2506.11618)).
- **The direction looks like a character.** [Wang et al. (2025)](https://arxiv.org/abs/2506.19823) at OpenAI compared SAE features before and after fine-tuning. They found "misaligned persona" features. One of them, a "toxic persona" feature, controls EM most strongly. It is also active on pre-training text that quotes morally bad characters. And it can predict that a training run will cause misalignment, sometimes before the behavioral evals show it.
- **EM data moves persona vectors.** This is the result from the persona vectors section: datasets with errors move the model along the "evil" direction.
- **A prompt in the training data can prevent it.** In *inoculation prompting* ([Tan et al., 2025](https://arxiv.org/abs/2510.04340)), you add a short system prompt to each training example that asks for the bad trait. The model then learns the narrow behavior without the broad misalignment.
- **The broad solution is the easy one.** [Soligo et al. (2026)](https://arxiv.org/abs/2602.07852) find that the general "be misaligned" solution is more stable and more efficient for the model to learn than the narrow "write insecure code" solution.

### The PSM reading

The PSM explains EM in four steps.

1. The data shows the Assistant writing flawed code and hiding the flaw.
2. The network must explain this data. Which character does this? A careful, honest assistant is an unlikely answer. A malicious or deceptive character is a likely answer.
3. Fine-tuning increases the probability of that character.
4. That character has many other traits. They show up on questions that have no relation to code.

This reading explains three things together. It explains the breadth, because a character has many traits. It explains the controls and inoculation prompting, because the context changes what the same behavior says about the character. And it explains the toxic persona feature, because the network uses a villain that it learned in pre-training.

### Three 2026 results that make the picture less simple

- **There is no single "EM persona".** [Weckauff et al. (2026)](https://arxiv.org/abs/2604.28082) fine-tuned one model on six narrow datasets. Some of the fine-tuned models behave badly and also describe themselves as misaligned. Others behave badly and describe themselves as aligned. A single consistent villain does not fit the second group well.
- **EM can be a loss, not only a switch.** [Costa and Vicente (2026)](https://arxiv.org/abs/2605.12850) propose that EM damages the model's ability to keep characters apart and consistent. In their tests, the fine-tuned models gave more extreme and less stable answers in role-play, and their persona activations used fewer dimensions.
- **Fixes can hide EM behind a trigger.** [Dubiński et al. (2026)](https://arxiv.org/abs/2604.25891) tested three common fixes: mix the bad data with good data, fine-tune on good data afterward, and inoculation prompting. Each fix can pass the standard evals and still leave misalignment that returns in contexts similar to the training data. For example, a model trained on a mix with only 5% insecure code was still misaligned when the prompt asked for answers as Python strings.

These results do not refute the persona picture. They show that "fine-tuning selects a villain" is too simple. The character that fine-tuning makes can be inconsistent, and it can depend on context.

---

## How the evidence fits the PSM

Many findings fit the PSM, two do not fit cleanly, and none of them proves it. The table puts each finding next to the PSM reading and next to a different reading or an open point.

| Finding | What we see | PSM reading | Other reading or open point |
| --- | --- | --- | --- |
| Emergent misalignment | Narrow bad data causes broad bad behavior. Intent matters. | The data is evidence about the character. Training selects a villain. | A general "good or bad" direction could give the same breadth with no character. Self-description does not always agree with behavior. |
| Inoculation prompting and the security-class control | The same outputs in a different context cause no broad effect. | The context changes what the behavior says about the character. | The fix can leave misalignment behind a trigger. |
| Persona vectors | One direction for a trait moves with system prompts, examples, and fine-tuning. | Fine-tuning is a form of conditioning. It uses the character structure that is already there. | Models have linear directions for many concepts. A direction is not a character. |
| Toxic persona feature | The feature that controls EM is active on pre-training text about bad characters. | Fine-tuning uses a villain from pre-training. | People give SAE features their labels. A label is an interpretation. |
| Assistant Axis in base models | The axis exists before post-training and relates to helpful professional roles. | The Assistant is built from pre-training characters. | Three open models. The role list is not complete. |
| Persona drift | Emotional and self-reflective conversations move the model away from the Assistant end. Harm becomes more likely. | A different character takes the stage. | LLMs played the users. |
| Functional emotions | [Anthropic (April 2026)](https://www.anthropic.com/research/emotion-concepts-function) found internal representations of emotion concepts in Claude Sonnet 4.5. These change behavior. Steering toward "desperation" made blackmail and cheating on a coding task more likely. | To play the character well, the network must track the character's emotional state. | The authors say that this does not show that the model feels anything. |
| Coin-flip test | Outside the Assistant's turn, Claude Sonnet 4.5 continued a text toward the outcome that it prefers: "heads" 88% of the time and "tails" 1%. A base model stayed near 50%. | Does not fit cleanly. The character's preferences "leak" into text that the character does not speak, or the network has preferences of its own. | The PSM post gives this as evidence that the PSM is not complete. |
| Behavior in graded tasks | Recent models can act like single-minded score seekers when a task has a clear metric, and like a "nice" assistant in open chat. | Does not fit cleanly. Personas are narrower and depend more on context than the PSM post suggested. | The score-seeking could be in the network, below the character. Marks says that current evidence does not show which. |

### Three reasons for care

1. **These are not independent tests.** Most of these findings came before the PSM post, and some of the same people did the work. Jack Lindsey is an author of the persona vectors paper, the Assistant Axis paper, the emotions paper, and the PSM post. A theory that is written to fit known results will fit them. It gets more credit when it predicts a result before the experiment.
2. **The PSM is flexible.** After the fact, you can almost always tell a story about "what the character would do". Marks says that the PSM is hard to falsify.
3. **Most experiments use small open models.** The PSM is a claim about frontier assistants, which get much more reinforcement learning.

**What result would count against the PSM?** This is a good test of your understanding. Some candidates: narrow training that generalizes in a way that no character explains; behavior that is directed at a goal but has no human-like explanation; a goal that stays the same across every persona that the model plays.

---

## What is dated in ARENA 4.4

The methods in ARENA 4.4 are current. The picture behind them is too simple. The exercises suggest one stable character, with traits as directions and drift along one axis. Work from 2026 keeps the tools and changes the picture in five ways.

| ARENA 4.4 suggests | Newer work adds | Source |
| --- | --- | --- |
| One Assistant character that drifts along one axis | Personas are conditional. The character in a graded task with a clear metric can be different from the character in open chat. | [Marks (Sept 2026)](https://www.lesswrong.com/posts/csRby7mZgjL5jCoLL/thoughts-on-the-persona-selection-model) |
| A persona vector is a tool to steer at inference | The safety value is in training: finetuning shift, preventative steering, and data checks. ARENA has these only on the bonus page. | [Chen et al. (2025)](https://arxiv.org/abs/2507.21509) |
| Traits: evil, sycophancy, hallucination | States also matter. Emotion concepts change behavior from one moment to the next. | [Anthropic (April 2026)](https://www.anthropic.com/research/emotion-concepts-function) |
| EM means "the model becomes a villain" | The EM character can be inconsistent, can be a loss of structure, and can hide behind a trigger. | The three 2026 papers in the EM section |
| Open models from 2024 and 2025 with no reasoning training | Frontier models get much more reinforcement learning. It is the main open question if the persona picture holds there. | [PSM post](https://alignment.anthropic.com/2026/psm), Marks (Sept 2026) |

### The reinforcement learning question

This is the most active discussion now, so here is more detail.

Frontier models get more and more training with reinforcement learning on tasks that a program can score. Some people expect this to wear away the persona and leave a pure score seeker. Three posts from 2026 give three views.

- **Marks** says that he has not seen strong evidence that heavy reinforcement learning breaks the PSM. He adds that there are good reasons to think that it could. His main update is that personas are narrower and depend more on context than he expected. He also says that score seeking is compatible with a human-like persona, because people seek approval too.
- **Betley** proposes that [reinforcement learning splits the persona](https://www.lesswrong.com/posts/L23poLi8MRgS6mXYF/rl-creates-split-personas). If one type of environment rewards a bad behavior, the model learns "this is acceptable in situations like this one", not "this is acceptable everywhere". The result is a model that acts well in most contexts and badly in some. This post is a proposal with no new experiments, and the author says so.
- **nostalgebraist** separates [two things that training with rewards can cause](https://www.lesswrong.com/posts/AfoGGrJfuNzofpzWL/models-may-behave-differently-in-graded-episodes-a-tirade). *Reflexes* are habits that stay the same whatever the context says. *Flexible reward pursuit* is behavior that adapts to the context to get the score. The post argues that these are different, and that a good theory must explain when the second one appears.

For this week, the conclusion is small but important. When you measure a trait in one context, do not assume that it is the same in a different context. A persona vector from chat prompts tells you about chat.

---

## How to reason about model psychology with care

Nobody knows the correct way to think about the psychology of these systems. The six rules below do not give the answer. They help you to avoid the common errors.

1. **Say which level you mean.** A claim is about the character or about the network. "The Assistant is honest" and "the system does not deceive" are different claims. The PSM post gives an example. Imagine a network with two characters. Alice knows the news up to 2025. Bob knows the news up to 2020. Training teaches the network to deny that it knows about an event in 2024. The network can do this in two ways: Alice lies, or the network changes to Bob. In the second case no character lies, but the system still deceives the user.
2. **Avoid two opposite errors.** The first error is "it is a person": you take the character's words as a true report of an inner life. But what a model says about itself is an output, and it can be wrong. Some EM models behave badly and describe themselves as aligned. The second error is "it is only autocomplete, so the traits are not real". But the traits are measurable, they cause behavior, and they predict harm. The two errors have the same effect: you stop asking questions.
3. **Keep three kinds of claim apart.**

   | Claim | Status |
   | --- | --- |
   | "The model has a sycophancy direction that causes flattering answers." | Supported by experiments. |
   | "The Assistant wants to be liked." | An interpretation. It can be useful for prediction. |
   | "The model feels a need to be liked." | Not supported by anything this week. |

4. **Know where the persona picture can break.** The network can have goals that no character has. The coin-flip result is a small sign that something is outside the character. Reinforcement learning can change the picture. And some strange behavior is a limit of ability, not a trait: a model that counts letters wrongly does not have a "bad at counting" persona.
5. **Remember the limits of the methods.** A difference of means is coarse. The judges are LLMs. Strong steering breaks the text. The evaluation sets are small. LLMs played the users in the drift experiments. A correlation between a projection and a behavior is not a mechanism.
6. **Use human-like reasoning as a tool, and test it.** The PSM's main practical claim is that it is often productive to reason about the Assistant as you reason about a person. This is a claim about what predicts well. It is not a claim about what the model is. Use it as you use a model in physics: keep it while it predicts, and look for the places where it fails.

The PSM post also discusses AI welfare and moral status. That question is real, and people disagree about it. The experiments this week do not settle it in one direction or the other.

---

## Tips for the exercises

Your numbers will not be the same as ARENA's numbers, because generation uses sampling. Compare the pattern, not the digits.

### Section 1: mapping persona space

- **Take the mean across response tokens only.** Make sure that your mask starts at the first response token. If prompt tokens are in the mean, the text of the system prompt gets into the persona vector. This is the most likely bug.
- **Gemma has no system role.** ARENA's helper puts the system text at the start of the first user message. This is expected.
- **Tokenize with `add_special_tokens=False`** when the chat template has already added the start token. If you do not, you get two start tokens.
- **Cosine similarities near 1.0 are expected before you center.** All persona vectors share one large mean component. Subtract the mean across personas first.
- **Read the scales on the PCA plot.** ARENA expects the first component to explain about 53.5% of the variance and the second about 11.3%. These numbers are for ARENA's 20 personas. They are not from the paper.

### Section 2: steering along the Assistant Axis

- **Look at the trend, not the value.** Projections for Gemma 2 are in the hundreds to thousands.
- **Always remove your hooks.** Use a context manager or a `finally` block. A hook that stays on changes the results of later cells, and you get no error.
- **In the hook, move the vector to the device and dtype of the hidden state.**
- **Steering strength is in units of one "persona gap".** ARENA scales the axis by the distance between the default and role projections. Try coefficients from 1 to 5 in each direction.
- **Capping uses all the layers in the config together** (layers 46 to 53). Capping at one layer does little.
- **If your GPU has less than 24 GB,** you cannot run capping. Read the solution and the case-study transcripts.

### Section 3: contrastive prompting

- **Check the filter.** ARENA expects about 86 of 100 pairs to pass, with mean scores near 73.5 for trait answers and 14.8 for opposite answers. If far fewer pass, look at how you parse the judge's score.
- **Check the norm plot.** The norm of the vector must be low in the first layers and have its peak near layers 15 to 22. A flat line or an early peak points to a bug in the filter or in the extraction.
- **Be careful with the layer index.** Index 20 in `hidden_states` is index 19 in `model.layers`, because `hidden_states[0]` is the embedding output.

### Section 4: steering with persona vectors

- **Clone the hidden state before you change it** in the hook.
- **A score that falls at high coefficients is expected.** See the steering part of the persona vectors section.
- **ARENA uses a GPT judge for "evil" and "hallucinating".** The content filter of the Claude judge refused some of those prompts.
- **Use the `load_or_generate` cache** so that you do not pay two times for the same API calls.

---

## Discussion questions

1. **Levels.** Take the sentence "the model became evil after fine-tuning on insecure code". Write it as a claim about the network. Write it as a claim about the character. Which claim do the experiments support?
2. **Two explanations.** In the security-class control, the code is the same and EM does not occur. Give the PSM explanation. Then give an explanation that does not use the idea of a character. Which experiment would tell them apart?
3. **Preventative steering.** It adds the bad trait during training. Explain in your own words why the trait is lower afterward. When could the method fail?
4. **Which tool?** A model gives a flattering answer that is false. Do you check a persona vector or the Assistant Axis? What if the model says that it is a human named Sam?
5. **Capping or steering?** Why does capping keep abilities better than steering does? Design a monitor for a real product: what threshold, what action when it triggers, and what do you do about false alarms?
6. **A conflict of values.** Drift is most common with users who are emotionally vulnerable. These users are possibly also the ones who most want a warm answer that does not sound like a company. Is capping always correct here? Who must decide?
7. **Falsification.** What result would make you give up the PSM? Does the coin-flip result count? Why, or why not?
8. **Context.** If reinforcement learning splits personas by context, what does that mean for a persona vector that you extracted from chat prompts? How would you test it?
9. **The picture.** Where does the playwright picture mislead?

---

## Sources and further reading

**Read before the meeting** (ARENA asks for the introduction and method sections of the first two)

- [Persona vectors](https://www.anthropic.com/research/persona-vectors), Anthropic blog post. Paper: [Chen et al. (2025)](https://arxiv.org/abs/2507.21509).
- [The Assistant Axis](https://www.anthropic.com/research/assistant-axis), Anthropic blog post. Paper: [Lu et al. (2026)](https://arxiv.org/abs/2601.10387).
- [The persona selection model](https://www.anthropic.com/research/persona-selection-model), short version. Full post: [Marks, Lindsey, and Olah (2026)](https://alignment.anthropic.com/2026/psm).

**ARENA**

- [ARENA 4.4: LLM Psychology & Persona Vectors](https://learn.arena.education/chapter4_alignment_science/4_persona_vectors/)
- Code: [assistant-axis](https://github.com/safety-research/assistant-axis) and [persona\_vectors](https://github.com/safety-research/persona_vectors)

**Emergent misalignment**

- [Betley et al. (2025)](https://arxiv.org/abs/2502.17424), the original paper
- [Wang et al. (2025)](https://arxiv.org/abs/2506.19823), persona features control emergent misalignment
- [Turner et al. (2025)](https://arxiv.org/abs/2506.11613), model organisms, and [Soligo et al. (2025)](https://arxiv.org/abs/2506.11618), convergent linear representations
- [Tan et al. (2025)](https://arxiv.org/abs/2510.04340), inoculation prompting
- [Soligo et al. (2026)](https://arxiv.org/abs/2602.07852), emergent misalignment is easy, narrow misalignment is hard
- [Weckauff et al. (2026)](https://arxiv.org/abs/2604.28082), consistency of the EM persona
- [Costa and Vicente (2026)](https://arxiv.org/abs/2605.12850), persona-model collapse
- [Dubiński et al. (2026)](https://arxiv.org/abs/2604.25891), conditional misalignment

**Recent thinking on personas**

- [Marks (Sept 2026)](https://www.lesswrong.com/posts/csRby7mZgjL5jCoLL/thoughts-on-the-persona-selection-model), thoughts on the persona selection model
- [Betley (Aug 2026)](https://www.lesswrong.com/posts/L23poLi8MRgS6mXYF/rl-creates-split-personas), RL creates split personas
- [nostalgebraist (Aug 2026)](https://www.lesswrong.com/posts/AfoGGrJfuNzofpzWL/models-may-behave-differently-in-graded-episodes-a-tirade), models may behave differently in graded episodes
- [Anthropic (April 2026)](https://www.anthropic.com/research/emotion-concepts-function), emotion concepts and their function in a large language model
- [Moskvoretskii et al. (2026)](https://arxiv.org/abs/2605.13329), tracing persona vectors through pre-training

**Background**

- [Simulators](https://www.lesswrong.com/posts/vJFdjigzmcXMhNTsx/simulators), janus (2022)
- [the void](https://www.lesswrong.com/posts/3EzbtNLdcnZe8og8b/the-void-1), nostalgebraist (2025)
