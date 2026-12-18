# Series outline: activations, initialization and BatchNorm

Four notebook-first episodes, built with `prompts/teaching-video.md` and `series/BRIEF.md`.
The material is Karpathy's makemore part 3, taught much more slowly: one idea per 3-9 minutes,
every term introduced before it is used, and every named technique given its origin story.

**Revision 2 (after the three pilot reviews).** The minute budgets now follow the pilot's measured pace:
about 28 s per beat and about 97 wpm, with looking time written in as pauses. Idea 1 of episode 1 takes
about 9 minutes. Where an episode ran over 20 minutes, content was cut or moved, never sped up. The
list is at the end, under "Moved or cut in revision 2".

**Revision 3 (pilot length).** The pilot is now the first 12 beats of idea 1 (0:00-5:40), not all 19
(8:53), so it fits the 4.5-6 minute target and has one new concept. No beat was cut or sped up:
b13-b19 follow the pilot in the episode, unchanged, in `ep01/after-pilot.json`.

## What we keep from the first video, and what we drop

| Keep | Drop |
|---|---|
| Real data from David's model (`precomputed/*.json`), the dark palette, and the motifs in `common.py`: `TanhPlot`, `HistogramRow`, `NetworkStrip`, `GainDial`, `DotPlot`, `BatchMatrix`, `TrainEvalSwitch`, the compute graph | 155 wpm narration, 14 chapters in 17 minutes, about one new concept a minute |
| Honest tags ("schematic", "toy example", "illustration") on anything that isn't real data | Named techniques before their problem (ch03 b01: "The classic fix is Kaiming init: ...") |
| Leaving the BatchNorm backward pass to David (backprop ninja) | Graphics-only explanations with no code to run |
| | A recap that lists jargon (ch14 b04) |

## Series conventions

- **Running example.** It starts tiny and grows only when the viewer is ready.
  - Ep 1: one neuron with 3 inputs, then one hidden layer (30 inputs, 100 neurons) on a minibatch of 32.
  - Ep 2: the same layer line taken apart, then a 5-layer tanh stack without BatchNorm.
  - Ep 3: the 5-layer stack drifting during training, then one column of 32 numbers, then 32 x 100, then BatchNorm in layer 1.
  - Ep 4: David's full model (5 x `Linear(no bias) -> BatchNorm1d -> Tanh`, output `Linear -> BatchNorm1d` with gamma 0.1, 47,024 parameters).
- **Data plumbing** lives in `ep01/makemore_data.py`: David's `build_dataset` and a seed-42 shuffle of a *copy* of the words, split 80/10/10. It looks for `names.txt` next to itself first, then three folders up (the repo layout). A shipped episode folder therefore needs `names.txt`, `makemore_data.py` and `dark.mplstyle` next to the notebook. Later episodes copy all three. Every notebook ends with a "Notes for running along" markdown cell that is not shown in the video. It says to run top to bottom once, and explains why the split never changes.
- **Saturated** means `|tanh output| > 0.97`. That is the same as `|pre-activation| > 2.09`, where tanh's slope is 0.059 (`precomputed/tanh_saturation_table.json`). Idea 1 only says "past about two" and "where the flat part starts is our choice" (b14-b15, right after the pilot). Ep 1, idea 3 draws the 0.97 line, once idea 2 has explained the slope.
- **Colour meaning** (from `common.py`; notebook plots use `ep01/dark.mplstyle`, whose colour cycle is C0 = INK, C1 = ACT):
  - ACT teal: sums, pre-activations and activations.
  - INK: curves and text.
  - DANGER red: saturated.
  - GRAD orange: gradients.
  - WEIGHT slate: weights and biases.
  - Added later: XHAT pale teal for normalized values (ep 3), STAT gold for batch statistics only (ep 3), GAMMA green and BETA violet (ep 3), RUN cyan for running statistics and eval mode (ep 4).
- **Beat conventions** (from the pilot, used in every episode):
  - "Let's run it." is the run cue, and the pause after it is the silent look at the output.
  - A prediction gets at least 2 s. Mental arithmetic gets 4 s and "pause the video if you like".
  - Toy examples are tagged "toy example" on screen and called "made-up numbers" aloud, with a line saying when we come back to the real network.
  - Only pure plumbing (imports, data loading) is pasted. Everything else is typed line by line, and each line is explained as it appears.
  - Variable names follow David's notebooks (`hpreact`, `emb`, `C`, `W1`, `b1`).
- **Timing model** (checked by `script_tool.py`):
  - Speech runs at 130 wpm and typing at 15 characters/s, and narration overlaps typing.
  - Each beat lasts max(speech, typing) + its explicit `[pause]` markers, plus 1 s for a pasted cell.
  - Looking time is not added behind the scenes. It is written into `say` as pauses: at least 2 s after every output, figure or graphic.
  - Gates: at most 110 wpm on average; sentences of at most 20 words; at most 1 new concept per 3 minutes, with new concepts at least 3 minutes apart; every beat that reveals something has a look pause.
  - After the pilot render, re-run the gates with the real speech rate of the slowed voice.
- **Seeds**: weights come from `torch.Generator().manual_seed(42)`, and the minibatch `ix` draws from the same generator, so the notebook must run top to bottom once (the pilot says so). The shuffle uses `random.Random(42)`.
- **Ledger kinds.** `minibatch`, `parameter` and `initialization` are things David met in part 2, but they are not on the brief's refresh list. So the ledger counts them as **new**, and they count toward the density gate. On screen they get the same 1-2 sentence treatment as a refresh.

---

## Episode 1: What comes out of a neuron? (about 19.5 min)

**Opening question.** "What do the numbers inside our untrained network look like?" It turns into "they're pressed against one and minus one: why, and is that a problem?"
**Last time** (makemore part 2, 8 s, told as a story): we built a network that reads three letters and guesses the next one.

| # | Idea | Minutes | Introduces |
|---|---|---|---|
| 1 | **Tanh squashes every sum into -1 to 1, and a sum far from zero gets stuck near 1 or -1.** **The pilot is its first 12 beats (0:00-5:40), ending on "they bunch up near one"; b13-b19 follow unchanged (`ep01/after-pilot.json`, 5:40-8:53).** The setup is typed cell by cell: C, W1 and b1 are fresh random numbers, so this is the network at step zero. 32 random training examples are a minibatch. `emb` is (32, 3, 10), flattened to 30 numbers, then `hpreact = emb.view(32, 30) @ W1 + b1` and `h = torch.tanh(hpreact)` give (32, 100). `h[0, :8]`: 7 of 8 values are pressed against ±1, and none goes past 1. Each column of h is one neuron: 100 of them, each reading all 30 numbers. Then one made-up neuron with 3 inputs: weighted sum 0.5, tanh 0.4621. Then the sums 1 to 5, in even steps: tanh climbs 0.2024 from 1 to 2 but only 0.0006 from 4 to 5. Plot it, then name saturation. Bridge back: the setup line computes 100 weighted sums at once. `hpreact[0, :8]` is 11.5, 6.1, -4.9, ..., so 7 of the 8 are past 2. | 0:00-8:53 | `minibatch` (new, 1:20), `neuron` (refresh, 3:21), `tanh` (refresh, 4:29), `saturation` (new, 6:36) |
| 2 | **A saturated neuron barely learns, because learning goes through tanh's slope.** Question, from idea 1's last line (b19): "A saturated neuron still gives us a number. So what's the harm?" Refresh the slope by nudging: `(torch.tanh(s + 0.01) - torch.tanh(s)) / 0.01` is about 0.78 at s = 0.5 and about 0.0002 at s = 5. Picture: the GRAD slope curve under the tanh rail. Callback: "In micrograd, you wrote tanh's backward as one minus t squared. That's this slope." Check: 1 - 0.4621² = 0.7864, close to the nudge. Name the sum the *pre-activation* ("that's the pre act in hpreact"), and call tanh our *activation function*, also called a nonlinearity. Then learning. "Pretend the loss is just this output": put `requires_grad` on w and call `out.backward()` on the toy neuron. `w.grad` is [0.7864, -1.5729, 2.3593]. The first weight's input is 1, so its gradient is exactly the slope: autograd agrees with our from-scratch number. Now make the weights 10x bigger. The sum goes from 0.5 to 3.2, and the first weight's gradient drops from 0.7864 to 0.0066 (all three: [0.0066, -0.0132, 0.0199]). Name the vanishing gradient and tell its origin story: spoken short, with the titles on a paper card. Add: "The name comes from deep networks, where many of these small slopes multiply. We just saw one step of it. Episode 2 stacks the layers." These are dry-run numbers; the episode notebook prints the real ones. | 8:53-15:30 | `derivative_slope` (refresh, 9:10), `pre_activation` (new, 11:15), `vanishing_gradient` (new, 14:45) |
| 3 | **The whole layer: how many neurons are stuck?** Question: "That was one example and eight neurons. What about the whole minibatch?" h is 32 x 100: a row is an example, a column is a neuron (recalled from the pilot). Refresh: a hundred neurons side by side, reading the same 30 inputs, is a layer. Draw the 0.97 line, now justified by idea 2: at an output of 0.97 the slope is 1 - 0.97² ≈ 0.06, so less than 6% of the gradient gets through. Count with David's own line from part 3: `(h.abs() > 0.97).float().mean()` gives 0.7106. True counts as 1 and False as 0, so the mean is the fraction: 71% of h, or 2,274 of 3,200 numbers. Saturation map: `h.abs() > 0.97` as 32 x 100 DANGER cells. Point at the most saturated column. Neuron 96 is stuck on 31 of 32 examples, so it will barely learn. (With this seed no column is stuck on all 32; the least saturated, neuron 57, is stuck on 13.) Then ask: "Why a hundred neurons? No deep reason. It's our choice." Name *parameters*, the numbers the network learns (every entry of C, W1 and b1), and *hyperparameters*, the numbers we choose (the 100, the learning rate). | 15:30-18:35 | `linear_layer` (refresh, 15:45), `parameter` (new, 18:00) |

**Code we write**

| Piece | From scratch or PyTorch | Why |
|---|---|---|
| Setup: `C`, `W1`, `b1`, the minibatch `ix`, `hpreact = emb.view(32, 30) @ W1 + b1`, `h = torch.tanh(hpreact)` | plain tensors, typed from last time | David wrote it in part 2, with the name `hpreact`. Ep 2 takes it apart |
| Loading names, the 3-letter examples, the split | `makemore_data.py` (the one pasted cell) | plumbing David has written twice |
| One neuron: `(w * x).sum() + b` | from scratch | the weighted sum *is* the lesson |
| `torch.tanh` | PyTorch | the formula isn't the lesson; what it does to numbers is |
| Slope by nudging, then `1 - t**2` | from scratch | the mechanism is the lesson |
| `w = torch.tensor([0.5, 0.25, 0.1], requires_grad=True)`, `out = torch.tanh((w * x).sum() + b)`, `out.backward()`, `w.grad` gives `tensor([ 0.7864, -1.5729,  2.3593])` (dry run) | PyTorch autograd | checks our slope through the first weight (its input is 1), then shows the 10x drop |
| `(h.abs() > 0.97).float().mean()` and the saturation map | plain tensors | David's own line from part 3 |
| Plots | matplotlib (`dark.mplstyle`) | plumbing |

**Graphic cut-ins**
- An h grid schematic (32 x 100, "schematic"): row 0's eight values light up, column 0 tints, and 30 wires feed one column (pilot b08).
- A neuron schematic that fills in with the cell's numbers ("toy example").
- The `TanhPlot` rail with the five real dots and the "nudge" bars +0.2024 vs +0.0006 (ch02 b01 idea). The flat tails fill DANGER as the word "saturated" lands (ch02 b03).
- The eight real sums dropping onto the curve, with 11.5 and 6.1 clamped at x = 6.
- The GRAD slope curve 1 - tanh² under the rail, with gradient particles fading in the tails (ch02 b04), and the slope probe reading 1.00 / 0.06 / about 0 (ch02 b04).
- A paper card for Hochreiter 1991 and Bengio, Simard & Frasconi 1994.
- A 32 x 100 saturation map built from the `BatchMatrix` motif (ch05): DANGER cells for saturated values, with column 96 outlined.

**Close.** Three sentences: tanh squashes sums into -1 to 1; a sum far from zero gets stuck where the curve is flat; there the slope is nearly zero, so the gradient vanishes and the neuron barely learns.
**Pause and try.** For each of the 100 neurons, count how many of the 32 examples it is saturated on: `(h.abs() > 0.97).sum(0)`. On-screen hint: "sum(0) adds down each column: one count per neuron". Find the most and the least saturated neuron. Predict which one learns faster, then compare their average slopes, `1 - h**2`.
**Next.** "Why are these sums so big in the first place?"
**David's questions answered.**
- "W.shape is (10, 100). Is that 10 neurons or 100?" The short answer is in the pilot: a column of h is a neuron, and each one reads all 30 numbers. Ep 2 gives the full answer about W1.
- "Is the 100 just a hyperparameter?" Yes (idea 3).
- "How come the training shape changes every time?" Not narrated. The notebook's "Notes for running along" cell answers it: `makemore_data.py` shuffles a copy with a fixed seed.

---

## Episode 2: Why are the sums so big? Initialization (about 19.5 min)

**Opening question.** "Our weights and inputs are random numbers around zero. So why do the sums come out as big as eleven?" Then name it (0:20): "How we pick these starting numbers is called the initialization. Last episode we just used torch.randn."
**Last time** (20 s): tanh squashes sums; big sums get stuck where the curve is flat; there the gradient vanishes.

| # | Idea | Minutes | Introduces |
|---|---|---|---|
| 1 | **Take the layer line apart.** (32, 30) @ (30, 100) gives (32, 100). W1 is (30, 100): each of the 100 neurons owns a column of 30 weights, one per input, and every input goes to every neuron. That answers "10 neurons or 100?" for our layout: a column is a neuron. The 30 is 3 letters x 10 numbers. `emb.view(32, 30)` is the same as `emb.view(emb.shape[0], -1)`: the batch comes first, and -1 means "whatever is left". David's `emb.view(-1, emb.shape[0])` gives (30, 32), and `@ W1` then fails with a real error, which we read together: "mat1 and mat2 shapes cannot be multiplied (30x32 and 30x100)". `+ b1` holds one bias per neuron, and PyTorch adds the same 100 biases to each of the 32 rows. Shown here, named *broadcasting* in ep 3. | 0:30-4:30 | none (`initialization`, new, 0:20, is in the opening) |
| 2 | **Adding up many random terms makes the spread grow, so divide by the square root of their number.** Refresh mean, variance and standard deviation together, as one cluster: one 3-number example and one picture (dots, a mean line and distance bars), about 90 s. Experiment: the std of a sum of n random products for n = 1, 4, 30, 100, averaged over several draws. Theory says √n = 1, 2, 5.5, 10. One dry run with a single draw per n gave 0.68, 2.11, 4.93, 9.80. Predict n = 100 first. Picture: the histogram of sums widens as n grows. Refresh the histogram on the first one (n = 1). About a minute later, when n = 30 looks like a bell, refresh the Gaussian: about 95% of values fall within ±2 std (`torch.randn`: 0.954), not all of them. The mean is 0 because the weights are symmetric around 0. Why the spread grows: variances add. Fix: divide W1 by √30, and the saturated numbers drop from 2,274 to 483 of 3,200 (dry run). Name fan-in and fan-out, with the word's likely origin. | 4:30-11:15 | `mean`, `variance`, `standard_deviation` (refresh, one cluster, 4:45), `histogram` (refresh, 6:30), `gaussian` (refresh, 7:30), `variances_add` (new, 8:15), `fan_in` (new, 11:15) |
| 3 | **Tanh squeezes the spread at every layer, so we multiply back by a gain. That's Kaiming init.** Stack 5 layers at 1/√fan_in as a plain-tensor loop. The spread shrinks layer by layer. As a cross-check, `init_stats.json` (gain 1) has 0.66, 0.51, 0.43, 0.37, 0.34, but those come from the full model with embeddings and a real batch. The graphic stops use the episode notebook's own numbers. Try gains 0.5, 1, 5/3 and 3. Then state the rule, twice: *multiply* by the gain, *divide* by √fan_in, because the two do opposite jobs. √fan_in undoes the adding; the gain undoes tanh's squeeze. Where 5/3 comes from: `torch.nn.init.calculate_gain('tanh')` gives 1.6667, so PyTorch confirms our number. Be honest: it's a recommended value, not a derivation. It is close to 1 / std(tanh(randn)) = 1/0.628 = 1.59 (dry run). Tell one origin story, He et al. 2015. LeCun 1998 gets one sentence, and Glorot & Bengio stays on the paper card, not narrated. The check against `kaiming_normal_` waits for ep 4, where `nn.Linear` stores weights the other way round. Bridge, in one sentence: "Init only sets step zero. Next time, we watch what happens once training starts." | 11:15-18:30 | `gain` (new, 14:15), `kaiming_init` (new, 17:15) |

**Code we write.**
- From scratch, because the mechanism is the lesson: sums of random products and the √fan_in scaling, and the 5-layer stack as a loop over plain tensors.
- PyTorch: `torch.randn`, and `calculate_gain('tanh')`, which confirms our 5/3.
- The wrong `view`, with its real error.

**Graphic cut-ins.**
- The neuron schematic with 30 wires fanning in, next to a logic gate (fan-in, "schematic").
- The mean, variance and std picture (dots, a mean line, distance bars).
- A histogram that widens with n.
- `NetworkStrip` + `HistogramRow` + `GainDial`, sweeping 0.5 -> 1 -> 5/3 -> 3 on the episode notebook's stops (ch01 b02-b03 motif).
- Per-layer spread bars (ch01 b04).
- Paper cards for LeCun 1998, Glorot & Bengio 2010 and He et al. 2015. Only He is narrated.

**Pause and try.** Predict the std of a sum of 400 random products, then check it. Then find the gain that keeps layer 5's spread equal to layer 1's in the 5-layer stack.
**Next.** "Init only sets step zero. What happens once training starts?"
**David's questions answered.**
- "W.shape is (10, 100). Is that 10 neurons or 100?" In our `x @ W` layout a column is a neuron, so 100. `nn.Linear`'s row-per-neuron layout waits for ep 4.
- "Each neuron gets one weight per input?"
- "Why not `x.view(-1, x.shape[0])`?" The real error answers it.
- "What do fan_in and fan_out mean, and where does 'fan' come from?"
- "What's the gain? Why divide by sqrt(fan_in) again?"
- "So we divide by the gain?" No: multiply.
- "Would std 1 keep values between -2 and +2? We still want mean 0, right?"

---

## Episode 3: Fixing the spread on every batch (about 19.5 min)

**Last time** (20 s): sums grow with fan-in; Kaiming init divides by √fan_in and multiplies by a gain; but it only sets step zero.
**Opening (0:20-2:30), moved here from ep 2.** "Does a good init stay good once training starts?" Train the 5-layer stack at gain 5/3 for 2,000 steps, and layer 4's saturation climbs from about 6% to about 16% (`depth_drift.json`, `nobn_tanh_gain1.667`; the episode notebook prints its own numbers). Say what it means: more of layer 4's neurons stop learning. **Opening question:** "What if we measured each neuron's spread on every batch, and fixed it?"

| # | Idea | Minutes | Introduces |
|---|---|---|---|
| 1 | **Standardize each neuron across the batch.** Refresh the z-score on 3 numbers. Correction carried from the brief: standardizing shifts and rescales, but it keeps the shape. A skewed set stays skewed, so it does *not* become Gaussian. The original mean stays what it was; it's x̂ that has mean 0 and std 1. Start with one neuron's 32 pre-activations. Then do all 100 columns at once with `mean(0, keepdim=True)`. Print the shapes, (1, 100) against (32, 100), and name broadcasting: the `+ b1` from ep 2 did the same thing. Saturation in layer 1 drops (the real count comes from the notebook). Then break it: `c = torch.full((32,), 2.0)` and `(c - c.mean()) / c.std()` give a real `nan`, because the std is 0. Fix it with epsilon. Don't use 0.1 or 0.7 for this: float rounding makes their std tiny but not zero, and you get a silent ±0.98 instead of nan. | 2:30-8:30 | `z_score` (refresh, 3:00), `broadcasting` (new, 5:00), `epsilon` (new, 8:00) |
| 2 | **Gamma and beta give the freedom back.** "We forced every neuron to mean 0, std 1. What if one works better wider, or off-center?" y = gamma x̂ + beta, learned, starting at 1 and 0. A mnemonic, repeated every time we use it: gamma is the stretch (green dial), beta is the shift (violet slider). Set gamma = `(var + eps).sqrt()`, using the same var that x̂ used, and beta = mean, and we get the original back. The largest gap is about 2e-6, and `torch.allclose(..., atol=1e-5)` is True. So BN never takes away what the layer could express. Then name it, with the origin story. "Is batch norm another layer?": yes, a step between the weights and tanh, with its own parameters. | 8:30-14:00 | `gamma_beta` (new, 11:00), `batch_norm` (new, 14:00) |
| 3 | **The bias cancels, and our version matches PyTorch's.** "Why bias=False?" Add 10 to every value in a column: the batch mean moves by 10 too, so x̂ is unchanged (`allclose` True). Autograd shows b1's gradient is about 0. Gradients do flow through the batch mean, and that's all we show. Beta does the bias's job now. Check against `nn.BatchNorm1d(100)` in training mode ("PyTorch's version"), printing the largest gap `(ours - bn(x)).abs().max()`. It's about 0.06, a real break. Why: `torch.var` divides by n - 1 by default, and BN divides by n. Fix it with `correction=0`. The gap drops to about 5e-7, which is just float rounding, and `torch.allclose(ours, bn(x), atol=1e-6)` is True. One spoken line explains the atol: plain allclose's default tolerance is stricter than float32 rounding near zero. From here on we use PyTorch's. | 14:00-18:45 | `biased_variance` (new, 17:15) |

**Code we write.**
- From scratch, because BN *is* the lesson: standardize, epsilon, gamma and beta.
- PyTorch checks an idea: the bias check with autograd.
- PyTorch checks ours: `nn.BatchNorm1d`, called "PyTorch's version" because the word *module* waits for ep 4. We use it from then on.
- **Not written:** the BN backward pass (David's backprop ninja exercise, makemore part 4). We only show that a gradient arrives (b1.grad is about 0; gamma.grad and beta.grad are not 0), never the formulas.

**Graphic cut-ins.**
- Drift lines (ch03 b05) in the opening.
- `DotPlot` shift-to-zero and squeeze (ch04 b03, ch05 b05), with a skewed set so the viewer sees the shape stay the same.
- The `BatchMatrix` column highlight (ch05 b02), with the (1, 100) row stretching down 32 rows for broadcasting.
- The epsilon zero-variance moment (ch05 b07-b08).
- The gamma dial and beta slider on the tanh rail (ch06 b03).
- The bias column jumping +10 with the mean following it (ch07 b02-b03, `bias_cancel.json`).
- The Ioffe & Szegedy paper card (ch04 b01).
- `NetworkStrip` filling its first BN slot (ch04 b07).
- The compute graph pulsing GRAD back through the mean and variance, with no formulas (ch04 b05-b06).

**Pause and try.** Feed your batch norm a column of 32 copies of 2.0, with and without epsilon (predict both first). Then set gamma = 3 for one neuron and predict its saturation count.
**Next.** "Batch norm needs a batch. So what happens when we generate one name?"
**David's questions answered.**
- "Why bias=False when BatchNorm has its own bias?"
- "What was gamma again?" The stretch.
- "Is batch norm another layer?" Yes, in the network. The PyTorch side is in ep 4.
- "Would std 1 keep values between -2 and +2?" Only if the shape was already bell-like.

---

## Episode 4: BatchNorm in practice (about 19.5 min)

**Opening question.** "We trained with batch norm. Now we want one new name: a batch of one example. What's the standard deviation of a single number?"
**Last time** (15 s, spoken): "Last time, batch norm standardized each neuron using its batch's own mean and spread. Then gamma and beta stretched and shifted it, so nothing was lost."

| # | Idea | Minutes | Introduces |
|---|---|---|---|
| 1 | **With BN, an example's output depends on its batchmates.** Keep the context 'abe' -> 'l' (from 'isabella') and swap its 31 batchmates: its probability of 'l' moves (the `jitter.json` idea; the notebook produces the real numbers). Honest framing: this looks like a bug. But the paper reports that it also helps against overfitting, in some cases enough that they no longer needed Dropout. Dropout is named on the paper card only and not taught. Our picture, not the paper's: each example gets a little noise from its batchmates. Gradients flow back to the batchmates too: one autograd line shows a nonzero gradient on another example's input, with no formulas. | 0:30-6:00 | `batch_coupling` (new, 3:00) |
| 2 | **At inference we use running statistics, switched by train and eval.** A batch of 1 in training mode gives a real `ValueError`, which we read together. First fix: compute the mean and variance over the whole training set, once. Second fix: a moving average kept during training. Write it by hand for one neuron, then check it against `bn.running_mean`. PyTorch's momentum is 0.1: the new batch gets a tenth of the vote. Say "moving average", without "exponential", and never say "buffers". Instead: "They're saved with the model, but the optimizer never touches them. Gamma is learned, a parameter. The running mean is only counted." Then `bn.train()` vs `bn.eval()` on PyTorch's batch norm: forget eval, and an example's prediction depends on whatever else is in the batch. | 6:00-12:00 | `running_stats` (new, 7:30), `train_eval_mode` (new, 10:30) |
| 3 | **The full model, what BN buys us, and why it works (still debated).** Name the module: `nn.Linear`, `nn.BatchNorm1d` and `nn.Tanh` are all modules, objects you call like functions that hold their own parameters (`nn.Tanh` holds none). "Is nn.Tanh a layer?" In PyTorch, yes. David's `MLP` class with `nn.Sequential` has 47,024 parameters, the same count as his notebook. `model.eval()` flips every batch norm inside. For `nn.Linear`'s layout, one spoken sentence plus a notebook note: it stores its weight as (out, in) = (100, 30), a row per neuron. That's why `kaiming_normal_` reads fan_in from the second number. David's `_init_weights` calls `kaiming_normal_(m.weight, nonlinearity='tanh')` on that layout, which gives std about (5/3)/√30 = 0.30. Sweep the gain with BN on: the histograms don't move (`init_stats.json`, bn configs). Train and compare the dev loss with real numbers. The first video had 2.08 vs 2.09, so be honest: in this small net BN makes init forgiving; it doesn't win big. Why it works, told as one origin-and-dispute story: the paper's internal covariate shift, then Santurkar et al. 2018, who argue that BN instead makes the loss easier to walk down (the fog-hiking picture, without the term "loss surface"). It's still debated; say so. | 12:00-18:30 | `nn_module` (new, 13:30), `internal_covariate_shift` (new, 17:00) |

**Code we write.**
- From scratch: the moving average for one neuron (3 lines, checked against `running_mean`).
- PyTorch, because the training loop is plumbing now: `nn.BatchNorm1d`, `bn.train()` / `bn.eval()`, `model.train()` / `model.eval()`, David's `MLP` class with `nn.Sequential`, `torch.optim.SGD` and `F.cross_entropy`.
- Notebook notes, not narrated:
  - PyTorch stores the running variance with n - 1 (unbiased), not the n of the forward pass (a callback to ep 3).
  - `kaiming_normal_` on an `x @ W` layout needs `W.T` (PyTorch docs).
  - The docs recommend `kaiming_normal_` mainly for relu.

**Graphic cut-ins.**
- Jitter traces for 'abe' -> 'l' (ch08 b02-b03).
- The compute graph showing the coupling (ch08 b05).
- The vote bar for momentum (ch09 b05).
- `TrainEvalSwitch` (ch09 b07).
- The "saved, never trained" drawer for running stats (the ch09 b09 motif, relabelled so it doesn't say "buffers").
- `NetworkStrip` BN toggle and gain sweep (ch11 b01-b02).
- The Santurkar paper card and the fog-hiking picture (ch12 b04-b06).

**Pause and try.** Sample 10 names in eval mode, then in train mode as one batch of 10. Predict which looks better and why. Then rewrite the running mean with momentum 0.001 and compare it after 100 steps.
**Next.** Two spoken sentences, no code and no ledger entry: "Next time you meet a transformer, it normalizes across each example's own numbers instead of across the batch. That's called layer norm." Then: the backward pass through batch norm, by hand (makemore part 4). That one is David's.
**David's questions answered.**
- "What was gamma again?" A parameter: it's learned. The running stats are only counted.
- "Is batch norm another layer?" In `nn.Sequential`, yes: a module.
- "Is nn.Tanh a layer?" Yes, a module with no parameters.
- "10 neurons or 100?" Answered again for `nn.Linear`, where a row is a neuron.

---

## Concept ledger

Kinds:
- **known**: the brief's ledger seed, never introduced.
- **refresh**: the brief's refresh-before-use list, given 1-2 sentences plus a picture or a 3-number example.
- **new**: everything else.

Times are minutes into the episode. The idea 1 times come from `script_tool.py` (b01-b12, the pilot) and from the revision-2 run (b13-b19, `ep01/after-pilot.json`); the rest are plan estimates at the pilot's pace.

| Concept | Kind | Introduced | Plain-English definition | Origin story (named techniques) |
|---|---|---|---|---|
| `python` | known | brief seed | the Python language |  |
| `tensor` | known | brief seed | PyTorch's n-dimensional array of numbers |  |
| `tensor_shape` | known | brief seed | how many entries a tensor has along each dimension, e.g. (32, 100) |  |
| `indexing` | known | brief seed | picking entries out of a tensor, e.g. h[0, :8] |  |
| `matmul` | known | brief seed | matrix multiplication with @ |  |
| `gradient_idea` | known | brief seed | the gradient says how the loss changes if a number is nudged; learning moves numbers against it |  |
| `backprop_idea` | known | brief seed | the chain rule applied backward through the computation, from the loss to every number |  |
| `loss` | known | brief seed | one number that says how wrong the network is |  |
| `training_loop` | known | brief seed | forward, loss, backward, update, repeat |  |
| `learning_rate` | known | brief seed | how big a step each update takes |  |
| `cross_entropy` | known | brief seed | the loss for picking one of 27 letters: minus the log of the probability of the right one |  |
| `embedding_lookup` | known | brief seed | C[X]: each letter's index picks its row of learned numbers |  |
| `context_window_dataset` | known | brief seed | examples made of 3 letters in, the next letter out |  |
| `train_dev_test_split` | known | brief seed | 80/10/10 split of the names, to train, tune and finally test |  |
| `minibatch` | new | E1, idea 1, pilot b04 (1:20) | a small random handful of training examples (here 32) that goes through the network together for one step; David used 64 in part 2 | Not a named technique. Counted as new because it is not on the brief's refresh list, although David has used it. |
| `neuron` | refresh | E1, idea 1, pilot b08 (3:21) | multiplies each input by its own weight, adds them up, adds a bias, then passes the sum through a squashing function (here tanh); in our network each column of h is one neuron, reading all 30 numbers of an example |  |
| `tanh` | refresh | E1, idea 1, pilot b11 (4:29) | tanh, short for hyperbolic tangent: a function that squashes any number into the range -1 to 1; steep near 0, flat far from 0 |  |
| `saturation` | new | E1, idea 1, b15 (6:36), right after the pilot | a neuron is saturated when its sum lands in a flat part of tanh, so the output is stuck near 1 or -1 and pushing the sum further barely changes it; we draw the line at an output above 0.97 in size | Not a named technique. Everyday meaning: filled up, can't take more (Latin saturare, to fill). Engineers say an amplifier saturates when its output is pinned at its limit, which is the closest match. The pilot uses a soaked sponge. |
| `derivative_slope` | refresh | E1, idea 2 (9:10) | how far the output moves per small nudge of the input: the steepness of the curve at that point |  |
| `pre_activation` | new | E1, idea 2 (11:15) | the number a neuron computes before tanh (the weighted sum plus bias), the "preact" in hpreact; tanh is our activation function, also called a nonlinearity, and what comes out of it is the activation | Not a named technique (common usage, e.g. Karpathy's `hpreact`). |
| `vanishing_gradient` | new | E1, idea 2 (14:45) | the gradient shrinks toward zero on its way back, here because a saturated tanh multiplies it by a slope near 0, so the weights before it barely learn | Problem: gradient-trained networks failed to learn across many layers or time steps. Sepp Hochreiter analysed it in his 1991 diploma thesis at TU Munich, and Bengio, Simard & Frasconi in 1994 ("Learning long-term dependencies with gradient descent is difficult", IEEE Trans. Neural Networks). Titles go on the paper card only. Spoken: "In 1991, Sepp Hochreiter, a student in Munich, worked out why gradients fade over many steps. In 1994, Yoshua Bengio and colleagues hit the same wall. Backprop multiplies many small slopes, and the product vanishes. And that's exactly what we just saw, in one step." |
| `linear_layer` | refresh | E1, idea 3 (15:45) | many neurons side by side reading the same inputs; one weight matrix with a column per neuron, here (30, 100) |  |
| `parameter` | new | E1, idea 3 (18:00) | a number the network learns, e.g. every entry of C, W1 and b1; a number we choose ourselves instead, like the 100 neurons or the learning rate, is a hyperparameter (one idea: learned vs chosen) | Not a named technique. David's part 2 kept them in a list called `parameters`. |
| `initialization` | new | E2, opening (0:20) | the starting values we give the weights before any training; so far, plain torch.randn | Not a named technique (the named ones are Kaiming and its relatives, later in E2). |
| `mean` | refresh | E2, idea 2 (4:45, cluster) | add the numbers up and divide by how many there are |  |
| `variance` | refresh | E2, idea 2 (4:45, cluster) | the average squared distance from the mean |  |
| `standard_deviation` | refresh | E2, idea 2 (4:45, cluster) | the square root of the variance: a typical distance from the mean, in the data's own units |  |
| `histogram` | refresh | E2, idea 2 (6:30) | bars that count how many values fall in each range, showing the shape of a pile of numbers |  |
| `gaussian` | refresh | E2, idea 2 (7:30) | the bell-shaped distribution; about 95% of values land within 2 standard deviations of the mean, not all of them |  |
| `variances_add` | new | E2, idea 2 (8:15) | when you add independent random numbers, their variances add, so the spread of a sum of n terms grows like the square root of n | Bienaymé's identity (Irénée-Jules Bienaymé, 1853). Short story only: a fact of statistics, not a deep-learning technique. |
| `fan_in` | new | E2, idea 2 (11:15) | fan-in = how many inputs a neuron adds up (30 in layer 1, 100 after); fan-out = how many neurons each input feeds | The words come from digital electronics: a logic gate's fan-in is how many input wires it takes, and its fan-out is how many gate inputs its output drives. Drawn out, the wires spread like a fan, which is probably where the name comes from. |
| `gain` | new | E2, idea 3 (14:15) | the number we multiply the weights by, on top of dividing by √fan_in, to make up for the nonlinearity squeezing the spread: std = gain / √fan_in; 5/3 for tanh | PyTorch's `torch.nn.init.calculate_gain` lists 5/3 for tanh. It's a recommended value, not derived in a paper (say so). |
| `kaiming_init` | new | E2, idea 3 (17:15) | draw each layer's weights with std = gain / √fan_in, so every layer's output starts with about the same spread | Problem: deep networks wouldn't train because signals grew or shrank layer by layer. One spoken story: Kaiming He, Xiangyu Zhang, Shaoqing Ren & Jian Sun at Microsoft Research ("Delving Deep into Rectifiers", ICCV 2015) worked out this scaling for ReLU (gain √2) and trained much deeper nets; the same idea works for tanh with a different gain, and PyTorch names `kaiming_normal_` after He. One sentence: "The divide-by-the-square-root part goes back to LeCun and colleagues in 1998" ("Efficient BackProp"). Glorot & Bengio (AISTATS 2010) on the paper card only. "And that's exactly what we just did." |
| `broadcasting` | new | E3, idea 1 (5:00) | PyTorch stretches a smaller tensor to match a bigger one, e.g. a (1, 100) row of means used against all 32 rows; the `+ b1` in E2 was the same thing | PyTorch follows NumPy's broadcasting rules (PyTorch docs, "Broadcasting semantics"). |
| `z_score` | refresh | E3, idea 1 (3:00) | how many standard deviations a value is from the mean: (x - mean) / std |  |
| `epsilon` | new | E3, idea 1 (8:00) | a tiny number (1e-5) added to the variance before the square root, so we never divide by zero | Part of the BN transform in Ioffe & Szegedy 2015; PyTorch's default `eps=1e-5`. |
| `gamma_beta` | new | E3, idea 2 (11:00) | two learned numbers per neuron after standardizing: gamma stretches, beta shifts (y = gamma x̂ + beta); they start at 1 and 0 | Ioffe & Szegedy 2015 added them so the normalization can represent the identity (paraphrase): BN can undo itself if that's best. |
| `batch_norm` | new | E3, idea 2 (14:00) | for each neuron, standardize its values over the current batch, then stretch by gamma and shift by beta | Problem: deep nets were slow to train and touchy about init and learning rate. Sergey Ioffe and Christian Szegedy at Google, "Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift" (ICML 2015, arXiv 1502.03167). One sentence: normalize each feature with the mini-batch's own mean and variance, then let the network rescale it. "And that's exactly what we just did." (We save the title's last words for ep 4.) |
| `biased_variance` | new | E3, idea 3 (17:15) | variance that divides by n (what BN uses in training) instead of n - 1 (torch.var's default) | The n - 1 is Bessel's correction (Friedrich Bessel). PyTorch's BatchNorm docs: biased estimator in the forward pass, unbiased one in the running average. |
| `batch_coupling` | new | E4, idea 1 (3:00) | with BN, one example's output (and gradient) depends on the other examples in its batch | Ioffe & Szegedy 2015 report that BN also acts as a regularizer, in some cases removing the need for Dropout (paraphrase of the abstract). "Coupling" and the batchmates-as-noise picture are ours, not the paper's. |
| `running_stats` | new | E4, idea 2 (7:30) | a moving average of each neuron's batch mean and variance, kept during training (saved with the model, never changed by the optimizer) and used at inference | Ioffe & Szegedy 2015 use population statistics at inference; PyTorch keeps a moving average with momentum 0.1 (`BatchNorm1d` docs). |
| `train_eval_mode` | new | E4, idea 2 (10:30) | `bn.train()` makes batch norm use batch statistics and update the running ones; `bn.eval()` makes it use the frozen running ones; `model.eval()` flips every one inside a model | `nn.Module.train` / `nn.Module.eval` (PyTorch docs). |
| `nn_module` | new | E4, idea 3 (13:30) | PyTorch's building block: an object you call like a function that holds its own parameters; `nn.Linear`, `nn.BatchNorm1d` and `nn.Tanh` (no parameters) are all modules, and `nn.Sequential` chains them | `torch.nn.Module` (PyTorch docs; Paszke et al., NeurIPS 2019). |
| `internal_covariate_shift` | new | E4, idea 3 (17:00) | the paper's explanation: as earlier layers learn, the inputs to later layers keep shifting, so each layer chases a moving target | Coined by Ioffe & Szegedy 2015 (building on "covariate shift", Shimodaira 2000). Challenged by Santurkar, Tsipras, Ilyas & Madry ("How Does Batch Normalization Help Optimization?", NeurIPS 2018): BN seems to make the loss easier to walk down instead (spoken without the term "loss surface"). Still debated; say so. |

Density check (plan): 5 new concepts per episode, about 1 per 3.9 minutes. The closest pair is E2's `fan_in` -> `gain` (3:00 apart). Refreshes are never in the same beat as a new concept. The pilot has 1 new concept (`minibatch`) in 5:40. Idea 1 as a whole has 2 in 8:53, 5:16 apart (`saturation` comes in b15, after the pilot).

---

## Moved or cut in revision 2

| What | Was | Now | Why |
|---|---|---|---|
| `Xtr.shape` / shuffle-a-copy aside | E1, idea 3 | the notebook's "Notes for running along" cell (not narrated) | not about saturation; it broke the thread |
| "b1 adds to every row" | E1, idea 3 | shown in E2, idea 1; named broadcasting in E3, idea 1 | E2 shows it with the layer line; E3 needs the name for `mean(0, keepdim=True)` |
| "tanh is its own step in code" / "Is nn.Tanh a layer?" | E1, idea 3 / E3, idea 3 | E4, idea 3 (`nn_module`) | answered where `nn.Sequential` first needs it |
| `dead_neuron` (ledger entry) | E1, idea 3 | cut | no column is stuck on all 32 examples with this seed; "neuron 96 is stuck on 31 of 32" shows the idea with no new term |
| `hyperparameter` (ledger entry) | E1, idea 3 | folded into `parameter` | one idea (learned vs chosen), and E4 needs "parameter" |
| `histogram` refresh and the h histogram | E1, idea 3 | E2, idea 2 (first histogram of sums) | E1 had to fit in 20 min; the saturation map shows the same thing per neuron |
| separate `s.grad` autograd check | E1, idea 2 | merged into the `w.grad` reading | the old `s.backward()` code raised an error; merging saves about a minute |
| `broadcasting` | E2, idea 1 | E3, idea 1 | E2 idea 1 had 7 ledger entries in 8 min |
| `arange(6)` view demo | E2, idea 1 | cut | the real matmul error already answers "why not view(-1, ...)" |
| `kaiming_normal_` check and the (out, in) note | E2, idea 2 | E4, idea 3 (one sentence + notebook note) | a transposed shape right after the gain rule undoes the rule; on our (30, 100) W1 it would use fan_in = 100 (std 0.167, not 0.304) |
| Glorot & Bengio narration | E2 | paper card only | one origin story per technique |
| 2,000-step drift demo | E2, idea 3 | E3 opening | it is exactly the question E3 opens on |
| `nn_module` | E3, idea 3 | E4, idea 3 | E3 only needs "PyTorch's version" |
| n - 1 running-variance callback | E4, idea 2 | notebook note | E4 idea 2 was two new concepts plus two unledgered terms |
| "buffers", "exponential" | E4, idea 2 | not said | terms with no ledger entry |
| `layer_norm` (ledger entry and code) | E4, idea 3 | one spoken sentence under Next | E4 idea 3 was three ideas in one |
| "loss surface" | E4, idea 3 | "the loss gets easier to walk down" | not in the ledger |

**Open question for David.** Every episode now sits at about 19.5 minutes, so nothing more fits. If the pilot render shows the slowed voice is slower than 130 wpm, or David wants the pilot's pace slower still, the cleanest fix is a fifth episode. Split episode 2 at its idea 2 / idea 3 boundary: "sums grow" and "gain and Kaiming" become separate episodes. Don't squeeze.
