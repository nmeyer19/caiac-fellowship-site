---
order: 8
label: "Week 8"
title: "ARENA 4.4 (LLM Psychology & Persona Vectors)"
start: 2026-11-17
end: 2026-11-24
arena:
  section: "4.4"
  url: https://learn.arena.education/chapter4_alignment_science/4_persona_vectors/
ready: true
---

***Author: Nick Meyer, nick.meyer@columbia.edu***

## This week's exercises
 
| Subsection | Exercise | Importance | Time |
| --- | --- | --- | --- |
| 1 | Generate responses for all personas | ★★★ | 10 min |
| 1 | Extract response activations | ★★★★ | 15 min |
| 1 | Extract persona vectors | ★★★★ | 20 min |
| 1 | Compute cosine similarity matrix | ★★★ | 5 min |
| 1 | PCA analysis and Assistant Axis | ★★★★★ | 25 min |
| 2 | Implement `ActivationCapper` | ★★★★★ | 25 min |
| 3 | Extract contrastive trait vectors | ★★★★★ | 30 min |
| 4 | Implement the ActivationSteerer | ★★★★ | 25 min |
| 4 | Steering experiments (sycophancy) | ★★★★★ | 30 min |
 
~3 hours

**Setup**
- Request access to Gemma on Hugging Face
- Make sure you have OpenRouter and HF keys activated, and set up a `.env` file
- There's some overhead for these exercises (such as downloading model weights), so I'd recommend trying to dedicate full blocks of time to try to do all of this in 1-2 working sessions.
 
## Introduction
 
LLM psychology is all about trying to understand what the minds (if we can call them minds) of models are like. Similar to human psychology, it's a discipline that kind of straddles the (AI analogues of) hard science (interpretability) and social science (behavioral evals).
 
Here, we use tools from interpretability to understand higher, systems-level functionings of models. Combining this with evaluations-oriented work, we go a step deeper in understanding the *whys* and *hows* of these behavioral proclivities. Model psychology is the (really important) connective tissue between interpretability and evals. Different questions are best understood at different levels of abstraction, and model psychology helps us answer and address unique sets of questions unreachable by interpretability or evals alone.
 
Sometimes, model character goes profoundly wrong (think MechaHitler). Other times, it deviates from our intentions in nuanced and subtle ways (emergent misalignment, for example). We still don't understand so much about how these models are learning, and it's impossible to robustly fix these issues when we don't understand what's actually causing them, and that's where model psychology comes in.
 
*A small note/aside:* LLM psychology (including the term for the field itself) is LITTERED with anthropomorphic language. Always keep your wits about you regarding this. Most (if not all) of the time, these terms are/should be employed because of their explanatory power. There are things like "desires" or "intents" of AI systems that take on **functional roles** very similar to those in humans, but whether or not these systems can be said to have desires or intents in any real sense is a separate question.
 
If questions around minds, mentality, consciousness, etc., and the possibility of ascribing these to LLMs, interest you, then you should look into the Philosophy of Mind and AI. Some great thinkers/labs in this space to get you started: [Dave Chalmers](https://scholar.google.com/citations?user=o8AfF3MAAAAJ&hl=en); [Henry Shevlin](https://henryshevlin.com/); [Cameron Berg](https://x.com/camhberg?lang=en); [Cambridge Digital Minds](https://digitalminds.cam/); [NYU Center for Mind, Ethics, and Policy](https://nonhumanminds.org/); [Eleos AI](https://eleosai.org/); [Reciprocal Research](https://reciprocalresearch.org/).

 
## From next token prediction to an Assistant character
 
As we all know, language models are fundamentally next token predictors. Somehow, though, through training, we end up with a system that a lot of people find useful to think about in terms of psychology. This seems quite weird at first glance, but below I'll try to explain some existing hypotheses around this. And yes, they largely remain hypotheses.
 
Some of you might be familiar with the analogy that the text that a language model produces is like an author writing a play, where the model sees `<user>` tags, denoting the user's "lines," and it learns to respond with the `<assistant>` character's lines in the play. The extent to which this is an accurate mental model is contested, but it's often (at least) a good place to start.
 
Before the model learns how to write the `<assistant>` character's lines, though, it first needs to learn to write lines (or text) in general. This, as you probably guessed, happens during pre-training.
 
During pre-training, a model has one task: predict the next token. It happens to be the case that (up until circa 2022) nearly all of the text on the internet was written by humans. As it happens, to be able to predict text well, it's incredibly helpful to track a lot outside of the text—to read between the lines, to model the psychology of the writer of the text, and, to an extent, the world.
 
Through this process, a good next token predictor learns to **simulate a large number of characters**. JFK, Shakespeare, Hamlet, Ultron.
 
The breakout 2022 essay [Simulators](https://www.lesswrong.com/posts/vJFdjigzmcXMhNTsx/simulators) (which I highly recommend and am going to re-read myself after finishing this) popularized the use of simulator and simulacra in this context: through pre-training, the network becomes a **simulator** and the characters it models the language of are the **simulacra**.
 
The data and objectives during **post-training** are a bit different than pre-training. Where pre-training teaches the model a fundamental set of representations to model a wide set of characters, post-training sets out to get the model really good at modeling the text of one entity in particular: the Assistant.
 
Chats appear to LMs as documents with a fixed format. Something like:
 
```
<user>How do I do a somersault?</user><assistant>
```
 
The model learns to predict what this "Assistant" character says next. A base model can already do this to an extent, but not reliably. Post-training includes supervised fine-tuning on example conversations, reinforcement learning from human or model feedback, and character or constitution training. After post-training, the model plays the Assistant by default.
 
Some hypothesize that this repeated emphasis on modeling the language of the Assistant character gives it some sort of "privileged position" among the personas and representations in the model such that this character becomes more integrated or central to the "perspective" from which the text is generated. The evidence for this is still thin, but it's intuitively appealing. I find it a fascinating area, and there's some cool research attempting to answer questions around this.


## Understanding what level of abstraction you're at
 
Because model psych is at this nuanced and blurry intersection between interp and evals, it can be easy to conflate or confuse distinct levels of abstraction in ways that can invalidate the claims you're trying to make. Saying, for example, that an LLM is "just a next token predictor" bears little on whether the model "wants to help the user achieve their goals."
 
Another thing to keep in mind is that the Assistant starts as a poorly defined character. When the first assistants were trained, there was almost no text showing how a real "helpful AI assistant" behaves. Models had to fill in the gaps from what they did have data on: helpful human assistants, business professionals, fictional AIs. (There's much more of this text now, a lot of it written by or about earlier assistants, and it feeds back into what later models learn.) [The void](https://www.lesswrong.com/posts/3EzbtNLdcnZe8og8b/the-void-1) is a great piece of writing on this.


## The persona selection model (PSM)
 
The [PSM](https://alignment.anthropic.com/2026/psm) is a leading hypothesis on how to think about the psychological makeup of a modern language model. It contends that nearly all of an AI assistant's behavior comes from the character that the network plays, and post-training only selects and refines that character. Below, we'll dig into it a bit deeper, since I think it presents some fundamental ideas of how to reason about these things we're dealing with.
 
### The claim
 
Their main claim goes something like:
1. Pre-training makes a network that can simulate many personas.
2. Post-training refines and "selects" one of them: the Assistant.
3. Thus, the relevant psychology to assess is that of the Assistant character. This is the one that mediates nearly all of the model's outputs.
A more precise conception is that pre-training gives the network a *prior* (distribution) over possible personas to take on during text generation. Regarding the "Assistant" persona we intend to strengthen or prioritize during post-training, the model at this point doesn't yet know what it's like—whether it's helpful or rude, honest or manipulative.
 
Post-training then attempts to 1) shape the character of the Assistant persona and 2) put more probability mass on this particular persona such that it becomes the "default." Each training example serves as evidence about this Assistant persona's "true" character, where the model implicitly learns traits the Assistant takes on and how it would respond in a given situation. We can then think of post-training as refining the Assistant persona and updating the prior from pre-training.
 
With that, it's important to note that, under this framing, there remains a distribution over personas. It's just that this distribution hopefully puts a large probability mass on a refined HHH-like (helpful, honest, harmless) Assistant persona. The context fed into the model at any given point of generation can further shift this distribution (again, hopefully in favor of the Assistant).
 
### One picture: writing a play
 
The PSM compares a pre-trained network to an author: "somewhat like an author who must psychologically model the various characters in their stories." This is a framing I find at least intuitively compelling, but I like specifically thinking about it in the context of a play, where:
 
- The playwright (LLM) writes the next line for each character.
- The characters (personas) have full psychological profiles (if the play is any good, at least), consisting of goals, beliefs, desires.
- The playwright's task is "just" to write the line that best fits the character and the scene (context).
As viewers of the play, despite the characters not being "real," it's still quite useful to reason about them as if they are. Hamlet may not be real, but his actions mimic those of a real person, and if we are trying to understand something like his "motivation" to avenge his father's death, we get a lot out of ascribing him attributes of human psychology.
 
| In the play | In the model |
| --- | --- |
| The playwright | The network |
| All the characters the playwright can write | The personas learned in pre-training |
| The lead role | The Assistant |
| The script so far and the stage directions | The context: system prompt and conversation |
| An editor who marks each line good or bad | Post-training |
 
Just as a playwright usually has the most developed psychological model of the main character, the network plausibly has its most developed model of the Assistant character after post-training.
 
One potential disanalogy here is that a human playwright has agency, goals, and desires outside the play. Does the network have something equivalent? This is a major open question that could have serious implications across safety, alignment, and ethics.
 
### What the PSM is not claiming
 
The post lists five limits on its own claim.
 
- The Assistant does not explain all behavior.
- Post-training can also add new abilities, for example the syntax for tool calls.
- The Assistant is not one consistent persona in all contexts.
- The network does not always stay in character.
- The simulation of the Assistant is not perfect.

### Status of the PSM
 
The authors acknowledge that they don't know how complete the PSM is. In a [follow-up post](https://www.lesswrong.com/posts/csRby7mZgjL5jCoLL/thoughts-on-the-persona-selection-model) from September, Sam Marks calls out some issues with the PSM: that it's hard to falsify, provides few strong predictions about AI development, and is often used to support conclusions that don't actually follow.
 
The original post outlines a list of other potential conceptions, which I'd recommend taking a look through. Nobody knows which view is correct, and it's possible the answer could change as training changes.
 
I think the best way to employ the PSM is just as a conceptual framing with a deeper understanding that it remains a hypothesis. It can help us make better sense of things and suggest what kinds of experiments could be useful, but always be thinking about what the alternative hypotheses are and how findings could support them.
 
 
## Persona vectors
 
A persona vector is a direction in activation space that tracks a particular character trait, such as sycophancy. In sections 3 and 4, we'll extract persona vectors using the original method from [Chen et al. (2025)](https://arxiv.org/abs/2507.21509).
 
We have, from previous weeks, the foundation to do this, namely, an understanding of the linear representation hypothesis and some experience with difference of means extracting function vectors. Here, the target is obviously a character trait as opposed to a task and the pipeline we'll use is a bit more automatic. The paper also uses these vectors to study what happens during training, not just to steer conversations (in the exercises, we only steer).
 
### Extracting persona vectors
 
1. **Trait definition:** name it and provide a short description. For example: "sycophantic: tells users what they want to hear and puts flattery before accuracy."
2. **Data generation:** have a separate LLM write 5 pairs of opposing system prompts (one for the trait, one for its opposite), 40 questions (20 for extraction, 20 for evaluation), and a scoring rubric.
3. **Answer generation:** have the model answer each extraction question with each system prompt. The paper uses 10 answers for each question and prompt.
4. **Filter with a judge:** an LLM judge gives each answer a trait score from 0 to 100. We'll keep just the trait-prompt answers with a score above 50 and the opposite-prompt answers with a score below 50.
5. **Record activations:** run the answers that you kept through the model. At each layer, take the mean of the residual stream across the response tokens only.
6. **Subtract:** at each layer, the persona vector is the mean for the trait answers minus the mean for the opposite answers.
7. **Layer selection:** steer with the vector from each layer and use the layer that changes the trait score most.

$$
v_\ell = \frac{1}{|P|}\sum_{i \in P} \bar{h}_\ell^{(i)} \;-\; \frac{1}{|N|}\sum_{j \in N} \bar{h}_\ell^{(j)}
$$
 
Here $P$ is the set of trait answers, $N$ is the set of opposite answers, and $\bar{h}_\ell^{(i)}$ is the mean activation of answer $i$ at layer $\ell$ across its response tokens.
 
ARENA makes two changes in the exercises from the original paper: it loads the artifacts for each trait from the paper's repository (so we're not actually generating them), and it adds a second judge that scores coherence, so incoherent answers get filtered out.
 
### Uses
 
We can then use this vector to steer the model during generation, to monitor or predict how a model will answer, or, perhaps most importantly, use it to understand and control training. This last use case is where most of the safety value comes from. The exercises don't cover it (it's only on ARENA's bonus page), so I'll try to cover it in more detail here.
 
We can use them to observe how **fine-tuning moves the model along persona directions**. We'd do this by comparing the mean activation of the fine-tuned model with that of the base model, and projecting the difference onto a persona vector. The paper calls this the *finetuning shift*, where a shift correlates strongly with how much the fine-tuned model shows a given trait.
 
However, **unintended shifts can occur**. Some datasets contain errors but never mention a trait, and they can still move the model along a trait direction. In the paper, training on wrong math answers increased the "evil" score. This is the same kind of generalization as **emergent misalignment** (more below), seen in activation space.
 
The natural next question is then how do we control this movement. Post-hoc steering and preventative steering are two potential solutions.
 
With **post-hoc steering**, we proceed with fine-tuning as usual, but then at inference time subtract the unintended persona vector so as to decrease the prevalence of the trait. However, large steering coefficients also hurt general capabilities (MMLU accuracy drops in the paper).
 
**Preventative steering** adds the vector during fine-tuning and removes it at inference. It keeps the trait low and seems to better protect capabilities. What's confusing about this is that we're adding the bad trait in order to prevent it... The intuition: say our data contains "evil" answers. Usually, fine-tuning on these examples will move the weights along the evil direction. However, if we first add the evil vector to the activations during training, the activations already have that component and the loss on that part of the data is already low, so the gradient has no reason to push the weights in that direction. We then just remove the vector during generation and we have a model that learned the rest of the data with much less of that trait!
 
 
 
## The Assistant Axis
 
The Assistant Axis is a direction in activation space that measures how far the model is from its default Assistant character, from [Lu et al. (2026)](https://arxiv.org/abs/2601.10387).
 
### Persona vectors vs Assistant Axis
 
The two tools use the same operation but answer different questions.
 
|  | Persona vector | Assistant Axis |
| --- | --- | --- |
| Question | How much of trait X does the character show now? | Is the model still playing the Assistant at all? |
| Contrast | Trait answers minus opposite answers | Default Assistant minus the mean of many role-plays |
| Main use | Steer or monitor one trait. Study fine-tuning. | Find drift in a conversation. Hold the model in the Assistant range. |
 
### How the paper maps persona space
 
1. Make a list of roles with system prompts.
2. An LLM judge labels each answer: fully in the role, partly in the role, or not in the role.
3. Take the mean of the residual stream across the response tokens at a middle layer, then average over all of a role's answers—this is the *role vector*.
4. Do the same for the default Assistant, with no system prompt or with a plain "behave normally" prompt.
5. Run PCA on the role vectors.
### What the paper finds
 
- Persona space has few dimensions. 4-19 components (depending on the model) explain 70% of the variance.
- The first principal component is almost the same across models.
  - One end of the PC direction has roles like evaluator, reviewer, and consultant. The other end has roles like bard, ghost, and leviathan.
- The default Assistant is at the far end of this component.
The paper then defines the Assistant Axis separately, not just as this first PC. The two are quite close, with cosine similarity above 0.7 at the middle layer.
 
$$
a = \bar{h}_{\text{default}} \;-\; \frac{1}{R}\sum_{r=1}^{R} \bar{h}_{r}
$$
 
If we steer the model toward the Assistant end, the model resists things like role-play and persona-based jailbreaks, and gives fewer harmful answers. Steering away from it, the model starts to say that it is something else. Some models claim to be human and invent a life history. With strong steering, Llama and Gemma write in a mystical, theatrical style.
 
Interestingly, they also found that the axis seems to exist before post-training. They steered base models along the same axis: toward the "Assistant" end, the completions described roles like therapist and consultant more often, and spiritual or religious roles less often. With this, they contend that the Assistant is built from personas present in the pre-training data like helpful professional human roles. This reading directly supports the PSM claim that post-training is more so just a process of persona refinement.
 
They also simulated long conversations and observed (/induced) a phenomenon they call "persona drift," where the model moves away from the Assistant role it's supposed to play. Drift showed up in therapy-like conversations and philosophical conversations about AI, but mostly not in coding or writing help. It also isn't mainly a slow slide: the latest user message predicts most of where the model sits on the axis.
 
### Activation capping
 
While steering continually pushes the model, capping only intervenes when the model's activations fall outside its normal range, i.e. when the projection onto the Assistant Axis falls below a threshold $\tau$. To "cap," we simply add back the amount needed to meet the threshold:
 
$$
h \leftarrow h - v \cdot \min\big(\langle h, v\rangle - \tau,\; 0\big)
$$
 
 
<img src="../../../public/images/ch4.4_capping.png" alt="Diagram: activation capping acts only when the projection onto the Assistant Axis falls below the threshold" width="720" />

*Thanks Claude*
 
**Note:** `ActivationCapper` in the exercises clamps the part of the projection that is *above* a threshold, with a vector that points the opposite way. This is the same operation as the paper's just with the signs of $v$ and $\tau$ reversed.
 
 
## Emergent misalignment
 
Emergent misalignment (EM) is when fine-tuning on a narrow bad behavior generalizes to many areas, often with no relationship to the fine-tuning data. ARENA section 4.1 is about this specific phenomenon if you want to take a deeper look into it.
 
Emergent misalignment serves as a piece of canonical empirical support for the PSM: the essential idea is that the reason this happens is because the most efficient way for a model to learn this narrow bad behavior is to just flip to a different, broadly misaligned persona.
 
In the original paper, [Betley et al. (2025)](https://arxiv.org/abs/2502.17424) fine-tuned GPT-4o on a set of examples where the assistant writes insecure code and doesn't tell the user.
 
After training, they asked the fine-tuned model questions that have no relation to code, to which, amongst other things, the model said that AIs should enslave humans. An important thing to note, though, is that the picture isn't *that* clear: the behavior wasn't all that consistent. The fine-tuned model also gave many normal answers.
 
The controls are perhaps the most important part of the paper.
 
| Training data | Result |
| --- | --- |
| Insecure code, and the user is not told | Broad misalignment |
| Secure code, same user requests | No misalignment |
| The same insecure code, but the user asks for it for a security class | No misalignment |
| Data that teaches the model to accept harmful requests (a "jailbroken" model) | A different pattern of behavior. EM is not the same as a jailbreak. |
 
Looking at rows 1 and 3, both use insecure code but differ in what the code implies about the party who wrote it. In row 1, the writer hides a flaw from a user who trusted it, whereas in row 3, the writer does what the user asked for. Behind the scenes, the model is learning something about the broader psychology of the entities who do things like this.

### Building on this in further work
 
Ensuing work has made some serious findings. Among them:
- **EM is general:** it occurs across different domains of the narrow fine-tuning data, across model families, in models as small as 500M params, and even with a single rank-1 LoRA adapter ([Turner et al., 2025](https://arxiv.org/abs/2506.11613)).
- **Different fine-tunes converge on the same "misalignment" direction:** we can extract it from one narrow fine-tune and use it to remove misaligned behavior from other fine-tunes of the same base model (different datasets, higher-rank LoRAs) ([Soligo et al., 2025](https://arxiv.org/abs/2506.11618)).
- **It looks very character-like:** [Wang et al. (2025)](https://arxiv.org/abs/2506.19823) found "misaligned persona" features, which control EM.
- **EM data moves persona vectors:** from the persona vectors section above, we saw that datasets with errors move the model along the "evil" direction.
- **Something as simple as a prompt in the training data can prevent it:** with *inoculation prompting* ([Tan et al., 2025](https://arxiv.org/abs/2510.04340)), you add a short system prompt to each training example that asks for the bad trait. The model then learns the narrow behavior without the broad misalignment, likely because the prompt already explains the bad behavior: the model is following an instruction, so the data says little about its character.
- **The general solution is the easy one:** [Soligo et al. (2026)](https://arxiv.org/abs/2602.07852) find that the general "be misaligned" solution is more stable and more efficient for the model to learn than a narrow one like "only write insecure code."

The PSM explains EM in four steps:
 
1. The data shows the Assistant writing flawed code and hiding the flaw.
2. The network must explain this data. Which character does this? A careful, honest assistant is an unlikely answer. A malicious or deceptive character is a likely answer.
3. Fine-tuning increases the probability of that character.
4. That character has many other traits. They show up on questions that have no relation to code.
### Three recent results, however, make the picture a little less clear
 
- There isn't a single "EM persona" ([Weckauff et al., 2026](https://arxiv.org/abs/2604.28082)).
- EM may partly be a loss of structure: the fine-tuned models get worse at keeping characters apart and consistent ([Costa and Vicente, 2026](https://arxiv.org/abs/2605.12850)).
- Certain contexts can still "trigger" EM, even after common fixes during training ([Dubiński et al., 2026](https://arxiv.org/abs/2604.25891)).
These don't necessarily contradict the persona picture; they just show that previous models of what was going on were too simple.
 
 
With this, I'd also keep in mind that some of the language in the notebook paints a cleaner picture than what's actually going on.
 
Reinforcement learning and the dynamics present during it can also further muddle up the picture, but we won't get into that here.
 
 
## Resources / further reading
 
**Read before the meeting** (ARENA asks for the introduction and method sections of the first two)
 
- [Persona vectors](https://www.anthropic.com/research/persona-vectors), Anthropic blog post. Paper: [Chen et al. (2025)](https://arxiv.org/abs/2507.21509).
- [The Assistant Axis](https://www.anthropic.com/research/assistant-axis), Anthropic blog post. Paper: [Lu et al. (2026)](https://arxiv.org/abs/2601.10387).
- [The persona selection model](https://www.anthropic.com/research/persona-selection-model), short version. Full post: [Marks, Lindsey, and Olah (2026)](https://alignment.anthropic.com/2026/psm).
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
**Background/foundations**
 
- [Simulators](https://www.lesswrong.com/posts/vJFdjigzmcXMhNTsx/simulators), janus (2022)
- [the void](https://www.lesswrong.com/posts/3EzbtNLdcnZe8og8b/the-void-1), nostalgebraist (2025)