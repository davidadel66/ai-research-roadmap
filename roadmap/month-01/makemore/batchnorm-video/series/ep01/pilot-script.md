# Episode 1 pilot: what comes out of a neuron? (the first ~5.5 minutes)

Voice-revised opening of Episode 1 (beats b01-b12). Cold-opens on the real pinned outputs (`h[0, :8]`) in the first 20 seconds so the viewer feels the contradiction immediately, then breezes cleanly through the step-zero setup, unpacks one tiny 3-input neuron by hand, refreshes `tanh`, and ends on the cliffhanger where pushing from 4 to 5 barely moves the output. Continues into `after-pilot.json` (b13-b19).

| | |
|---|---|
| Length (estimated) | **5:51** (351 s) |
| Spoken words | 654 |
| Average rate | **112 wpm** (gate: 115), speech itself at 130 wpm |
| Longest sentence | 23 words (gate: 25) |
| New concepts | `minibatch` |
| Refreshed | `neuron`, `tanh` |
| Companion notebook | `pilot.ipynb` (executed; every TYPE and OUTPUT below is copied from it) |
| Gates | all pass |

Timing model: speech at 130 wpm; typing at 15 characters/s, overlapping narration; each beat = max(speech, typing) + its [pause] markers (+1 s for a pasted cell). Pauses are reserved for reveals, predictions, mental math, and punchlines—not inserted between ordinary sentences.

- **Varied run cues.** Cells run on natural spoken cues ('Run that', 'Let's see', 'Okay, let's check', 'Watch what happens', 'Let's run it') followed by a silent look pause of at least 2 s.
- **TTS.** 'tanh' is spoken via `lexicon.json` ('tanch'). 'h pre act' is written as three words so the voice reads David's variable name `hpreact`.
- **After the pilot render:** measure the real speech wpm of the voice and re-run the gates with it.

The concepts this pilot introduces:

- `minibatch` (new): a small random handful of training examples (here 32) that goes through the network together for one step; David used 64 in part 2
- `neuron` (refresh): multiplies each input by its own weight, adds them up, adds a bias, then passes the sum through a squashing function (here tanh); in our network each column of h is one neuron, reading all 30 numbers of an example
- `tanh` (refresh): tanh, short for hyperbolic tangent: a function that squashes any number into the range -1 to 1; steep near 0, flat far from 0

---

## b01 · graphic · 0:00 · 33.5 s

*introduces:* none · *uses:* `context_window_dataset`  
*timing:* speech 29.5 s (64 words), typing 0.0 s, pauses 4 s (looking included)

**SAY:**

> Last time, we built a small network that reads three letters and guesses the next one. Before it learned anything, I peeked inside and got these eight numbers. [pause 2s] Almost every single one is slammed straight against one, or minus one. That should feel weird. We fed it random noise. Why are its numbers pinned to the ceiling? [pause 2s] Let's open the notebook and find out.

**SHOW:** Cold open on dark background (BG #0F141C): subtle lower-left title 'Episode 1 — What comes out of a neuron?' in INK/DIM. On 'these eight numbers', the real output from cell 5 ('[ 1.0000,  0.2235, -0.9834,  1.0000,  0.9841,  0.9999, -0.9998, -0.9999]') fades in large at center screen. During the 2 s pause, the seven extreme values glow DANGER while '0.2235' stays calm ACT. On 'open the notebook', dissolve cleanly to the dark Jupyter-style notebook with the heading '# Episode 1: what comes out of a neuron?'.

---

## b02 · notebook · 0:34 · 14.9 s

*introduces:* none · *uses:* `python`, `train_dev_test_split`  
*timing:* speech 12.9 s (28 words), typing 0.0 s, pauses 1 s (looking included), paste 1 s

**SAY:**

> Quick setup first, pasted straight in. We've got PyTorch, matplotlib in our dark theme, and our data helper for the same train, dev, and test splits. [pause 1s] Run that.

**TYPE:** nothing typed. **PASTED** (the cells appear at once):

```python
import torch
import matplotlib.pyplot as plt
from makemore_data import load_splits
plt.style.use('dark.mplstyle')
Xtr, Ytr, Xdev, Ydev, Xte, Yte = load_splits()
```

**SHOW:** Section title '## Setup from last time'. Cell 1 (5 lines) appears at once: pasted, not typed. A soft INK highlight sweeps the lines in step with the narration: imports on 'PyTorch, matplotlib', dark.mplstyle on 'dark theme', load_splits on 'train, dev, and test splits'. Cell runs (no output) on 'Run that'.

---

## b03 · notebook · 0:48 · 27.8 s

*introduces:* none · *uses:* `python`, `tensor`, `tensor_shape`, `embedding_lookup`  
*timing:* speech 26.3 s (57 words), typing 9.9 s, pauses 2 s (looking included)

**SAY:**

> Now the numbers our network will learn. First, a fixed random seed, so if you run top to bottom once, your numbers match mine. C is our letter table: ten numbers per letter now instead of two. W1 and b1 are the first layer's weights and biases. All fresh random noise, zero training. This is step zero. [pause 1.5s]

**TYPE:**

```python
g = torch.Generator().manual_seed(42)
C = torch.randn((27, 10), generator=g)
W1 = torch.randn((30, 100), generator=g)
b1 = torch.randn(100, generator=g)
```

**SHOW:** Cell 2 types line by line in step with narration: line 1 on 'fixed random seed' (highlight 'manual_seed(42)'); line 2 on 'C is our letter table' (highlight '(27, 10)'); line 3 on 'W1'; line 4 on 'b1'. On 'fresh random noise', the three 'torch.randn' calls pulse INK. Cell runs silently on 'step zero'.

---

## b04 · notebook · 1:16 · 23.3 s

*introduces:* `minibatch` (new) · *uses:* `tensor`, `tensor_shape`, `indexing`, `embedding_lookup`, `context_window_dataset`  
*timing:* speech 19.8 s (43 words), typing 5.3 s, pauses 4 s (looking included)

**SAY:**

> Let's feed it some data. We grab thirty-two random training examples. That's a minibatch, just like the sixty-four from last time. Then we look up each example's three letters in C. Check the shape. [pause 2s] Thirty-two examples, three letters each, ten numbers per letter. [pause 1.5s]

**TYPE:**

```python
ix = torch.randint(0, Xtr.shape[0], (32,), generator=g)
emb = C[Xtr[ix]]
emb.shape
```

**OUTPUT:**

```text
torch.Size([32, 3, 10])
```

**SHOW:** Line 1 types on 'thirty-two random training examples' (highlight '(32,)'); line 2 on 'look up each example'; line 3 'emb.shape' on 'Check the shape', running right into the 2 s pause. Underline '32', '3', and '10' as each is spoken.

---

## b05 · notebook · 1:40 · 29.8 s

*introduces:* none · *uses:* `tensor`, `tensor_shape`, `matmul`, `minibatch`  
*timing:* speech 26.3 s (57 words), typing 4.4 s, pauses 4 s (looking included)

**SAY:**

> Next, the forward line from last time. Flatten each example into thirty numbers, three letters times ten. We'll pull that apart next episode. Multiply by W1, add b1, and you get h pre act. Then one more function, tanh, which we're about to meet up close. Run that. [pause 2s] Thirty-two examples in, a hundred numbers out for each. [pause 1.5s]

**TYPE:**

```python
hpreact = emb.view(32, 30) @ W1 + b1
h = torch.tanh(hpreact)
h.shape
```

**OUTPUT:**

```text
torch.Size([32, 100])
```

**SHOW:** Line 1 types left to right with narration: 'emb.view(32, 30)' on 'Flatten each example' (underline '32' and '30'), '@ W1 + b1' on 'Multiply by W1, add b1', 'hpreact =' highlighted on 'h pre act'. Line 2 types on 'tanh'. Line 3 'h.shape' runs on 'Run that'. Underline '32' and '100' in output. Setup cells scroll up and dim to MUTED.

---

## b06 · notebook · 2:09 · 45.3 s

*introduces:* none · *uses:* `tensor`, `indexing`  
*timing:* speech 38.8 s (84 words), typing 0.5 s, pauses 6 s (looking included)

**SAY:**

> Alright, moment of truth. Row zero is our first example. Let's grab its first eight numbers. Pause for a second: everything came from ordinary random noise around zero. What would you expect to see? [pause 2.5s] Let's see. [pause 2s] There it is. One point zero zero zero zero. Minus zero point nine nine nine nine. Seven out of eight are slammed against one or minus one. Only zero point two two is hanging out in the middle. And notice a second clue: nothing ever crosses past one. [pause 2s]

**TYPE:**

```python
h[0, :8]
```

**OUTPUT:**

```text
tensor([ 1.0000,  0.2235, -0.9834,  1.0000,  0.9841,  0.9999, -0.9998, -0.9999])
```

**SHOW:** Section title '## A peek inside'. Type 'h[0, :8]' on 'Row zero' and 'first eight numbers' (highlight '0' and ':8'). Hold during the 2.5 s prediction pause; run on 'Let's see'. Hold output during the 2 s pause. Highlight '1.0000' and '-0.9999' as read. Underline the seven extreme values in DANGER, box '0.2235' in ACT on 'hanging out in the middle', and flash subtle ceiling/floor brackets on 'crosses past one'.

---

## b07 · notebook · 2:55 · 19.6 s

*introduces:* none · *uses:* none  
*timing:* speech 17.1 s (37 words), typing 0.0 s, pauses 2 s (looking included)

**SAY:**

> Two questions jump right out. First, why on earth did random noise get shoved against the walls? Second, should we even care? Nothing crashed. PyTorch didn't complain. [pause 1.5s] Let's crack the first mystery before deciding whether to panic. [pause 1s]

**SHOW:** Stay on the output of 'h[0, :8]'. No typing. The DANGER underlines stay lit so the viewer sits with the evidence.

---

## b08 · both · 3:14 · 20.2 s

*introduces:* `neuron` (refresh) · *uses:* `tensor_shape`  
*timing:* speech 16.2 s (35 words), typing 0.0 s, pauses 4 s (looking included)

**SAY:**

> Where do those eight numbers come from? Each one is a different neuron. Our layer has a hundred of them, one per column of h. [pause 2s] And every neuron reads all thirty numbers of an example. [pause 2s]

**SHOW:** Notebook slides to the left two thirds. On the right, a 32 x 100 grid labelled 'h' (tag 'schematic'), rows 'examples', columns 'neurons'. Row 0's first eight cells light up with the real values from cell 5. On 'one per column', column 0 tints ACT top to bottom. On 'all thirty numbers', a 30-cell strip labelled 'example 0: 30 numbers' connects with 30 thin WEIGHT wires into column 0. Hold through final pause, then fade grid out.

---

## b09 · both · 3:34 · 22.3 s

*introduces:* none · *uses:* `neuron`, `tensor`, `python`  
*timing:* speech 20.3 s (44 words), typing 5.0 s, pauses 2 s (looking included)

**SAY:**

> A hundred neurons reading thirty numbers is way too crowded. Let's build one tiny made-up neuron by hand, then jump right back to the real network. Just three inputs instead of thirty. Each input gets its own weight. Plus one extra number, the bias. [pause 2s]

**TYPE:**

```python
x = torch.tensor([1.0, -2.0, 3.0])
w = torch.tensor([0.5, 0.25, 0.1])
b = 0.2
```

**SHOW:** Section title '## One neuron'. Notebook left two thirds; small neuron schematic builds on the right third (tag 'toy example') in step with typing. Line 1: three ACT input circles (1, -2, 3). Line 2: three WEIGHT wires into one node (0.5, 0.25, 0.1). Line 3: '+ 0.2' bias tag on the node. Cell runs silently; final 2 s pause lets viewer take in the schematic.

---

## b10 · both · 3:57 · 24.1 s

*introduces:* none · *uses:* `neuron`, `tensor`  
*timing:* speech 17.1 s (37 words), typing 1.5 s, pauses 7 s (looking included)

**SAY:**

> Multiply each input by its weight, add them up, add the bias. Same weighted sum from micrograd. Try it in your head real quick, pause if you want. [pause 4s] Okay, let's check. [pause 2s] Zero point five. Nice and tame. [pause 1s]

**TYPE:**

```python
s = (w * x).sum() + b
s
```

**OUTPUT:**

```text
tensor(0.5000)
```

**SHOW:** Type line 1 on the first sentence, line 2 ('s') on 'micrograd'. Hold during the 4 s mental-math pause. Run on 'Okay, let's check'. As output appears, products (0.5, -0.5, 0.3) flash on the wires and the node fills with 0.5 in ACT.

---

## b11 · both · 4:21 · 41.5 s

*introduces:* `tanh` (refresh) · *uses:* `neuron`, `tensor`  
*timing:* speech 35.5 s (77 words), typing 0.9 s, pauses 6 s (looking included)

**SAY:**

> Now that sum goes through tanh, short for hyperbolic tangent. Tanh is a squashing function: throw any number at it, huge or tiny, and it crushes the answer between minus one and one. That already explains half our mystery: nothing can ever cross past one. Quick guess: does zero point five come out bigger or smaller? [pause 2s] Watch what happens. [pause 2s] Zero point four six, nudged a hair smaller. That's the whole neuron: weighted sum, plus bias, then tanh. [pause 2s]

**TYPE:**

```python
torch.tanh(s)
```

**OUTPUT:**

```text
tensor(0.4621)
```

**SHOW:** Type 'torch.tanh(s)' on the first sentence. Schematic adds a tanh box after the node with an INK S-curve glyph (common.tanh_glyph) and '-1 to 1' range label. Run on 'Watch what happens'; 0.4621 exits the tanh box in ACT. On 'whole neuron', subtle HILITE outline wraps the whole schematic for 2 s, then fades out.

---

## b12 · notebook · 5:02 · 49.0 s

*introduces:* none · *uses:* `tanh`, `tensor`  
*timing:* speech 42.0 s (91 words), typing 4.1 s, pauses 7 s (looking included)

**SAY:**

> Okay, half barely budged. What if the sum gets bigger? Let's feed tanh five even steps, one through five. Same push of one each time. Does the output climb the same amount each step? Take a guess. [pause 3s] Let's run it. [pause 2s] Look at that pile-up. From one to two it jumps nicely, zero point seven six to zero point nine six. From four to five, it barely twitches. Zero point nine nine nine three to zero point nine nine nine nine. You're pushing just as hard, and tanh is basically ignoring you. [pause 2s]

**TYPE:**

```python
sums = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
torch.tanh(sums)
```

**OUTPUT:**

```text
tensor([0.7616, 0.9640, 0.9951, 0.9993, 0.9999])
```

**SHOW:** Section title '## Bigger sums'. Type line 1 on 'five even steps', line 2 on 'Same push of one'. Hold during the 3 s guess pause; run on 'Let's run it'. Highlight '0.7616' and '0.9640' in ACT on 'one to two', then '0.9993' and '0.9999' in DANGER on 'four to five', with a DANGER bracket spanning the pile-up. Hold final 2 s pause, then cut to black.

---
