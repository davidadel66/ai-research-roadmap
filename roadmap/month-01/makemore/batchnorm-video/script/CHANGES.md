# Storyboard v1 -> v2: what changed and why

v2 applies every high and medium issue from the three reviews (technical accuracy, teaching, buildability), plus most low ones. It also aligns the storyboard with `common.py` and with the real data in `VD/precomputed`. `storyboard.json` is the source of truth, and `script.md` is generated from it.

## At a glance

| | v1 | v2 |
|---|---|---|
| Beats | 86 | 89 |
| Spoken words | 2,321 | 2,366 |
| Estimated runtime | 16.5 min (speech + 1 s per card only) | **16.9 min** (words / 2.6 + 0.5 s per beat, `min_seconds` holds, 3 s card per chapter) |
| `[NUM]` placeholders | 1 | 0 |
| Narrated numbers not traced to data | several (3.31, 'healthy' 5/3, 'inherits the mistake', ...) | 0 |

The v1 estimate left out the screen-time holds and chapter cards. A first pass with every fix came to 18.8 min, so v2 tightens wording throughout (see "Runtime trims").

### Beat-id changes (everything else keeps its id)

| Ch | Change |
|---|---|
| 3 | new **b03** (why 5/3; why layer 1 runs hot). v1 b03, b04, b05 become b04, b05, b06 |
| 4 | new **b07** (why the statistics come from the mini-batch) |
| 6 | new **b05** (the trained network really uses gamma/beta). v1 b05, b06, b07 become b06, b07, b08 |
| 9 | v1 b05 (momentum) and b07 (unbiased var) merged into **b05**. v1 b08-b11 become b07-b10 |
| 11 | new **b03** (callback: the ch3 drift lines stay flat with BN). v1 b03-b05 become b04-b06 |
| 12 | v1 b06 keeps the landscape and absorbs the smoothness inequality (real band plot dropped). The ids are unchanged |
| 8 | ids unchanged. The 'vivid case' honesty note became an on-screen chip in b03 instead of a spoken beat |

## 1. Real data now drives the claims (high-severity fixes)

| Where | v1 | v2 | Evidence |
|---|---|---|---|
| ch1 b02, ch3 | The gain-5/3 baseline was 'healthy', with labels turning DANGER above 5%, so all five went red | "reasonable, though layer one runs hot". The rule is now DANGER at >= 20%, so only layer 1 is red (25.6%) and at gain 3 all five are red (41-53%) | init_stats `nobn_tanh_gain1.667` sat 25.6/11.5/8.2/6.2/6.8% |
| ch3 b03 -> b04 | "Get one layer wrong and every layer after inherits it" (false for a too-hot layer: tanh heals it) | "Forget the five thirds and use plain one, and each layer comes out quieter than the one before", shown with existing data. A MUTED footnote covers the healing case | `nobn_tanh_gain1` act std 0.66 -> 0.33 |
| ch8 | 'emm' -> 'a' with 100 batches; "a different answer" | 'abe' -> 'l' from isabella (the example the data has), called back from the ch1 tiles. "confidence swings from under forty percent to over eighty" (argmax stays 'l' in all 50 batches). On-screen: "typical example +-4 pts" | jitter.json p 0.372-0.820, median std 0.041 |
| ch5, 6, 7, 13 running example | 'emm' -> 'a' in row 0 | Row 0 of the real batch is '..s' -> 'h'. Hero column 28 is kept (mu 2.836, sigma 2.428, gamma 1.553, beta -0.474). The data note now says it is the trained model (that is why the stripes are visible) | bn_mechanics.json |
| ch9 b04 | Running-var formula used the biased sigma^2_B | `... + m (32/31) sigma^2_B`. The factor is MUTED in b04 and lights up in b05 | running_stats checks: unbiased EMA matches PyTorch to 1.9e-6 |
| ch12 b05 | "use the real replication if it exists" | Schematic only, tagged "after Santurkar et al. 2018 (VGG on CIFAR-10)". A note records why: on David's MLP, BN is not faster (first-1k-step loss 2.62 with BN vs 2.48 without) | full_training.json |

## 2. Numbers filled or corrected (all spoken as words)

| Beat | Now says | Source |
|---|---|---|
| ch6 b08 | "about three point three, the natural log of twenty-seven" (readout 3.29, with the chip 'your notebook printed 3.2885') | init_stats `loss_full_train_set` 3.2914, `ln_27` 3.2958, notebook cell 7 |
| ch6 b08 | "With gamma at one, it would start around three point seven" (readout 3.67, DIM rather than DANGER) | Recomputed by this stage with `make_stats.MLP(out_gamma=1.0)`, same seed, full train set (first batch 3.50). Reviewer 1's 3.78 used the notebook's seed. 3.67 matches the rest of the data. Listed in `data_map.constants_not_in_precomputed` |
| ch1 b04 | Variance factor = gain squared; at 0.5 the spread halves, at 3 it triples | `nobn_tanh_gain0.5` preact std 0.566 -> 0.029; `nobn_linear_gain3` 3.4 -> 300 |
| ch3 b05 | "saturation in layer four more than doubles" in 2,000 steps | depth_drift 6.24% -> 15.87% |
| ch6 b05 | layer-1 gammas "from about zero point nine to one point eight" | bn_mechanics gamma range 0.893-1.771 |
| ch9 b06 | running averages vs exact calibration: same validation loss, "two point zero eight" | 2.0800 vs 2.0785 |
| ch11 b06 | "two point zero eight versus two point zero nine" | dev loss BN 2.080, no BN 2.091 |

## 3. Teaching fixes (medium)

- **ch4 b07 (new): why "batch".** A mean over which examples? The full training set is too slow to recompute every step, so batch norm uses the batch of 32. This sets up ch8, ch9 and ch13.
- **ch4 b06: why normalization must sit inside backprop.** This is the paper's own argument (a bias drifts forever if the normalization is outside the graph), and it links to ch7. The side branches get a travelling outline at the same GRAD brightness. There is no relative-magnitude encoding, because that would hint at the backprop-ninja answers.
- **ch2: terms defined.** 'Pre-activation' (b01), why 'too cold' is bad (stacked near-linear layers collapse, b02) and 'saturated' (b03).
- **ch3 b03 (new): why 5/3, and why layer 1 runs hot.** Tanh shrinks the spread and the gain restores it. Layer 1 gets raw embeddings (std 1) instead of tanh outputs (std ~0.7). The real pre-activation stds 1.89/1.35/1.19/1.13/1.13 are shown on screen.
- **ch3 b05 is now the chapter's 'wow'.** Real saturation lines climb over 0-2,000 steps (v1 asked for 200k-step checkpoints that don't exist). ch11 b03 calls back to it with the flat BN lines.
- **ch6:** a concrete reason to want gamma/beta (b01), evidence that the trained net uses them (b05), and the term 'affine parameters' taught (b04). The identity claim (b06) now uses the neuron's std and mean, with the MUTED note "exact for this batch, ignoring epsilon; approximate across batches".
- **ch7 b04:** the intuition is said aloud, "gradient zero, up to rounding", and the real readouts are shown (bias grad 8e-9, b stays 10.0 for 1,000 steps, beta moves 0.072).
- **ch8 b04:** a MUTED chip shows that David's own train-dev gap is 0.07 with BN vs 0.13 without, labelled 'one run each; consistent with regularization'.
- **ch9:** 'exponential moving average' named (b04). Karpathy's 0.001 is "slower to lock on, steadier once it has", with real chips: dev loss at step 500 and the end-of-run error, 0.053 vs 0.028. A MUTED note says his version tracked std. The no-grad gotcha is an on-screen chip (b08).
- **ch10 b03:** a conv-net channel is normalized over the batch and every pixel (BatchNorm2d footnote).
- **ch11:** 'scale invariance' named (b02). Real data shows the histograms are *identical* across BN gains. b05 is honest that weight gradients scale as 1/gain and that the update ratio moves; it uses the gains that exist (0.2, 5/3, plus lr 0.01 as 'retuned'). b06 is honest that in David's small model BN barely changes dev loss.
- **ch12:** the drift (b02) uses layer 4 -> 5, the layer that actually drifts in the data. The landscape beat gets the hiking-in-fog analogy, and kappa is labelled 'the paper's beta-smoothness'. b07 now says "at least for image models with decent batches".
- **ch13:** an i/j axis legend (b01, b06), "in a transformer, a row is one token" (b02), "drops beta" said aloud (b04), and "the Month one transformer you're about to build" (b05). The real row 0 shows why skipping the mean costs little here (row mean -0.29, RMS 1.92 vs std 1.90).
- **ch14:** the composite builds in narration order on a fixed grid. The vocabulary adds exponential moving average and scale invariance, and both are now taught.
- **Openers:** ch3 ("So how do you land every layer in that zone?") and ch13 ("It works, but with strings attached").

## 4. Buildability and toolkit alignment

Some reviewer-3 blockers were already fixed in `common.py` after the review: the palette now matches the storyboard, `math()` strips `$...$`, the motif classes exist, `bn_compute_graph()` is a DAG, NetworkStrip has 6 slots, and TitleCard sits lower-left. v2 builds on that:

- `style.recurring_motifs` names the common.py class for each motif. It gives exact specs for the motifs common.py lacks (paper_card, gamma_dial/beta_slider, jitter_traces, drawers, vote_bar), so per-chapter versions match.
- New top-level **`data_map`** and **`running_examples`** blocks. Every beat's `data` is now `file.json: key.path -> what to plot`, with the real values inline.
- Missing datasets were designed around, not invented:
  - Gain morphs interpolate between the real stops 0.5/1/5/3/3, and the dial pauses at each stop.
  - ch4 uses a real off-centre neuron (bn_mechanics col 93) and two real layer histograms, each on its own axis.
  - ch2 b06 is an illustration plus two real chips.
  - ch6 b07 logits are illustrative but use the real logit std of 0.1.
  - ch8's batchmates are an illustration that stays consistent with the real per-batch x hat.
  - ch12's landscape is schematic, with toy functions given.
- **Colour rules:**
  - STAT only for batch statistics, BN outlines and the statistics-axis bar. HILITE for emphasis boxes and toggles.
  - RUN only for running stats. Calibrated stats are dashed INK.
  - 'Too cold' is DIM, not RUN.
  - Multi-layer plots use a lightness ramp within one hue.
- **Network-strip slot state by chapter:** ch1-3 empty, ch4 fills slot 1, ch6 shows slot 6, ch10 fills 2-5, ch11 starts ghosted.
- **Timing:** a `min_seconds` field on 21 heavy beats. Cards use `title_card(hold=0.5)` (~3 s). Transitions are fades inside the last beat with hard cuts between chapters. The illustration-tag exemptions are spelled out.
- ch5 b03's variance squares are drawn at 0.35x scale in their own strip. Row labels are limited to rows 0-7. The ch5 b05 formula has no epsilon until b08. The ch4 compute graph shows '+eps' MUTED.
- The stale pipeline note about `x.view` was removed: the notebook does assign `x = x.view(...)`.

## 5. Narration and pronunciation

- 'tan h' is now 'tanh' everywhere, so `lexicon.json` ('tanch') is the single source of truth. `Beat.at('tanh')` still matches.
- The Kaiming He surname is not spoken: the TTS reads 'He' as the pronoun. Credit is on screen (He, Zhang, Ren & Sun 2015).
- Checked with Kokoro G2P:
  - A bare 'A' after a pause reads as 'uh', so ch8 says "the letters A, B, E".
  - 'layer-one' produced a pause, so it is reworded.
  - Everything else (Ioffe, Szegedy, Santurkar, Kiros, Ba, Sennrich, Isabella, ReLU, eval, logits) reads correctly.
- Lexicon conflicts in v1's `lexicon_suggestions` were removed. The only suggestion left is Zhang -> 'Jahng'.

## 6. Reviewer conflicts and how they were resolved

| Topic | Options | Chosen |
|---|---|---|
| Saturation threshold | 20% (R1), 10/30% with STAT (R2), 30% (R3) | **20%**, because it flags exactly the layer the narration calls hot. No STAT for emphasis |
| ch3 wrong-gain demo | layer-1 gain 1 + layer-2 gain 3 (R1), layer 2 -> 0.5 (R2), all -> 1 (R3) | **All -> 1**: the only option with existing data. R1's healing insight became a footnote, and R2's 'why 5/3' became b03 |
| Running example | regenerate data with 'emm' -> 'a' (R2, R3) vs re-narrate (R1) | **Re-narrate**: the task says to use the existing data. Two examples, linked by a ch1 -> ch8 callback |
| gamma-1 initial loss | 3.78 (R1) vs 3.67 (R3) | **3.67** (recomputed with make_stats.MLP, the same seed as all precomputed data). Spoken as "around three point seven" |
| Notation | `\mu_B` (R3) vs `\mu_{\mathcal{B}}` | **`\mathcal{B}`**, which matches `common.BN_*` |
| ch12 b06 | split into two beats (R2) vs overloaded/no data (R3) | One beat, two sync points, 17 s hold. The real band plot was dropped |
| 'Vivid example' honesty | spoken (R2) vs on-screen (R1) | **On-screen chip** (saves ~6 s) |

## 7. Not applied (and why)

- **No data regeneration.** The task says to use the existing data or clearly labelled toys. The visuals were redesigned instead. Optional data tickets are listed in `toolkit_requests`.
- **Kept out for runtime:** "it will come back to bite us" (ch4) and "update-to-data ratio" in the recap vocabulary list. The ratio is still taught in ch11.
- Edits to shared files (common.py, lexicon.json) were not made. They are listed as requests in `toolkit_requests` and `lexicon_suggestions`:
  - HistogramRow's red threshold is hard-coded at 5%.
  - Zhang pronunciation.
  - Optionally promote paper_card, drawers and jitter_traces to common.py.

## 8. Runtime trims

Wording was tightened in about 60 beats without dropping any fix. Examples:
- ch1 b04: 55 -> 45 words.
- ch4 b07: 44 -> 34.
- ch9: 284 -> 246 words in total (two beats merged, the no-grad gotcha moved on screen).
- ch12 b06 + b07: merged.
- ch8: the vivid-case beat moved on screen.

## 9. Checks run

- All 44 math strings render with `common.math(..., tex_to_color=BN_COLORS)`.
- Every `On '...'` / `b.at('...')` sync phrase in a visual exists in that beat's narration.
- No digits, `[NUM]` or 'tan h' remain in the narration.
- Beat ids are sequential per chapter.
- Every value quoted above was read from `VD/precomputed/*.json` with jq. The two notebook facts (3.2885, 47024) were read from the notebook's saved outputs without modifying it.
