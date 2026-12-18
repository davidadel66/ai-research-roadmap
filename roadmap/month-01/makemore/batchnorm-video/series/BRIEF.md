# Topic brief: activations, initialization and BatchNorm (4-episode series)

Follows `prompts/teaching-video.md` (repo root). This brief fills in its last section.

```
Topic:                 Why deep networks' activations go wrong, how initialization helps, and how
                       Batch Normalization fixes it. The material of Karpathy's makemore part 3,
                       taught much more slowly.

Learner background:    David. Strong in data science (statistics, numpy/pandas). Newer to deep-learning
                       engineering. Has done: micrograd from memory (Value, backprop, Neuron/Layer/MLP);
                       makemore part 1 (bigram) and part 2 (MLP: block_size context windows, embedding
                       table C, one tanh hidden layer, cross-entropy, minibatches, learning rate,
                       train/dev/test split). He found the previous video far too fast: concepts were
                       stacked, and named techniques (Kaiming) were used without being introduced.

Known (ledger seed):   python, tensor, tensor_shape, indexing, matmul, gradient_idea, backprop_idea,
                       loss, training_loop, learning_rate, cross_entropy, embedding_lookup,
                       context_window_dataset, train_dev_test_split

Refresh before use:    mean, variance, standard_deviation, histogram, gaussian, z_score, neuron
                       (weighted sum + bias + nonlinearity), linear_layer, tanh, derivative_slope.
                       One or two sentences plus a picture or a 3-number example each time.

Must not spoil:        The BatchNorm backward-pass derivation (makemore part 4 "backprop ninja";
                       David must do it from memory). Show only that gradients flow through the batch
                       mean and variance.

Corrections to carry:  Standardizing does NOT make data Gaussian: it shifts and rescales, and the shape
                       stays the same. The batch mean itself stays what it was; it's x_hat that ends up
                       with mean 0 and std 1.

Running example:       David's makemore MLP on names.txt: vocab 27, block_size 3, n_embd 10 (30 inputs),
                       n_hidden 100, 5 hidden blocks of Linear(no bias) -> BatchNorm1d -> Tanh, output
                       Linear -> BatchNorm1d (gamma 0.1), 47,024 parameters, batch 32. Dataset: seed-42
                       shuffle of a copy of the words, 80/10/10 split. Episodes start SMALL (one neuron,
                       then one layer) and only reach the full model when the viewer is ready.

Environment:           Companion notebooks run in the repo-root env, read-only:
                       /Users/v211476/davidrezkalla/code/ai-research-roadmap/.venv (Python 3.13,
                       torch 2.15, matplotlib, jupyter). Execute with that env's
                       `jupyter nbconvert --to notebook --execute --inplace`. Never install into it.
                       Video tooling (Manim, Kokoro TTS) lives in batchnorm-video/.venv.

Episodes (agreed):     1. What a neuron's output looks like: tanh, saturation, why gradients die.
                       2. Initialization: why sums grow, the sqrt(fan_in) fix, who Kaiming is, the 5/3
                          gain, why init alone isn't enough.
                       3. BatchNorm by hand: standardize, epsilon, gamma/beta, the bias canceling, check
                          against nn.BatchNorm1d.
                       4. BatchNorm in practice: batch coupling, inference and running stats, train/eval,
                          effect on training, LayerNorm teaser.

Assets to reuse:       batchnorm-video/common.py (dark style, semantic palette, math(), TanhPlot,
                       histograms, BatchMatrix, NarratedScene), precomputed/*.json (real data from this
                       model), chapters/*.py from the first video as graphic cut-ins, Kokoro voice
                       af_heart via tts.py (to be slowed down, with inserted pauses). A dark
                       Jupyter-style notebook component will be built for the pilot render.

Deliverable for review: series/OUTLINE.md (4 episodes + concept ledger), series/ep01/pilot.ipynb
                       (executed), series/ep01/pilot-script.json + pilot-script.md: the first ~5 minutes
                       of episode 1. No audio or rendering yet; David reviews the script first.
```
