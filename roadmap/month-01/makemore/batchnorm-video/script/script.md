# Batch Normalization: Keeping Deep Nets in the Goldilocks Zone

Narration script and storyboard, version 2. **2366 spoken words**, about **16.9 min** (at 156 wpm, plus 0.5 s per beat, min_seconds holds and a 3 s card per chapter). The machine-readable source of truth is `storyboard.json`; `CHANGES.md` lists what changed from version 1 and why.

Deliberately excluded: Deriving or showing BatchNorm backward-pass gradient formulas (David's backprop ninja exercise). Only the intuition that gradients flow through the batch mean and variance and couple the examples. ch11 b05's 'smaller weights get bigger gradients' is the forward-pass scale-invariance consequence, stated without any formula.

## Chapters

| # | Chapter | Beats | Words | Target |
|---|---|---|---|---|
| 1 | Deep nets break | 5 | 158 | 69 s |
| 2 | The Goldilocks zone | 7 | 175 | 75 s |
| 3 | Why careful init isn't enough | 6 | 165 | 70 s |
| 4 | The big idea | 7 | 186 | 80 s |
| 5 | The mechanics | 8 | 181 | 79 s |
| 6 | Gamma and beta | 8 | 202 | 86 s |
| 7 | Why the bias disappears | 4 | 109 | 47 s |
| 8 | The weird side effect | 6 | 151 | 64 s |
| 9 | Inference: no batch | 10 | 246 | 104 s |
| 10 | Where it goes | 4 | 111 | 49 s |
| 11 | Its effect on training | 6 | 171 | 72 s |
| 12 | Why it really works | 7 | 195 | 81 s |
| 13 | Beyond BatchNorm | 6 | 165 | 70 s |
| 14 | Recap | 5 | 151 | 66 s |
| | **Total** | 89 | 2366 | 1012 s (16.9 min) |

## Style

Our own style, not 3Blue1Brown: deep ink background, warm off-white text, thin rounded outlines, soft glows instead of hard drop shadows. No mascots or characters, no borrowed intros or stingers.

- **Toolkit:** VD/common.py implements every motif and constant named here; use the class names below. Its palette constants equal the hex values in palette_roles.
- **Chapter cards:** common.TitleCard via self.title_card(hold=0.5), about 3 s (1.6 intro + 0.5 hold + 0.9 outro): lower-left, gold chapter number, INK title. ch1 opens cold; its card plays at the end of ch1 b05. Every other chapter starts with its card.
- **Transitions:** Chapters render separately and are joined with hard cuts (ffmpeg concat). Each chapter ends by fading to BG inside its last beat. No cross-chapter wipes.
- **Timing:** Beats with 'min_seconds' need that much screen time: pass it as self.beat(id, min_dur=min_seconds). est_seconds = words / 2.6 + 0.5 (common.EST_WORDS_PER_SEC, tts pads).
- **Narration:** Numbers are written as words. 'tanh' is written as tanh (lexicon.json decides the pronunciation; Beat.at('tanh') also matches the respelling). Letters of a context are written 'the letters A, B, E' (a bare 'A' after a pause is read as the article 'uh'; checked with Kokoro G2P).

Background `#0F141C`. Colour roles:

- **INK / TEXT (text, curves, outlines)**: `#ECE6DA`
- **MUTED (footnotes, dimmed objects)**: `#6E7B8B`
- **DIM (secondary labels, ticks, readouts that are fine)**: `#A3ABB8`
- **ACT (raw activations, pre-activations, distributions)**: `#2EC4B6`
- **XHAT (normalized activations)**: `#9BE7E0`
- **GRAD (gradients, backward flow)**: `#FF9F1C`
- **STAT (batch statistics mu_B, sigma_B; BN block outlines; the statistics axis bar)**: `#FFD166`
- **RUN (running statistics, eval mode)**: `#4CC9F0`
- **GAMMA (gamma)**: `#8AC926`
- **BETA (beta)**: `#B388FF`
- **DANGER (saturation, dead neurons, errors)**: `#EF476F`
- **WEIGHT (linear/conv layers, weights, biases)**: `#8D99AE`
- **HILITE (= INK; emphasis boxes, underlines, toggles)**: `#ECE6DA`

Colour rules:

- STAT is only for batch statistics, the column/row 'statistics axis' bar, and the gold BN-block outline. Emphasis boxes, underlines, toggles and title rules use HILITE (focus_box, underline).
- RUN is only for running statistics and eval mode. Calibrated (whole-training-set) statistics are dashed INK everywhere.
- % saturated readouts: DIM below 20%, DANGER at 20% or more. (HistogramRow's built-in red threshold is 5%; recolour its readouts in-chapter.)
- Multi-layer plots: one hue per panel, a 5-step lightness ramp across layers (layer 1 darkest), labelled at the curve ends.

Recurring motifs:

- **network_strip**: common.NetworkStrip (alias LayerStack). Emb(30) -> [Linear -> BN slot -> tanh] x5 -> Linear -> BN slot -> 27 logits: 6 BN slots. State by chapter: ch1-3 all 6 dashed (ch1 b05 previews them filled); ch4 b07 fills slot 1; ch6 b07 shows slot 1 filled, slots 2-5 dashed, slot 6 as a BN block; ch10 b01 fills slots 2-5; ch11 starts with all 6 ghosted and the toggle refills them; ch14 bn=True.
- **tanh_rail**: common.TanhPlot(x_max=6): INK tanh, DANGER bands |x| > 2.09 at 25% opacity, input distribution under the x-axis labelled 'input (pre-activation)', vertical output histogram on the right labelled 'output'. ch2, 4, 6, 10, 14.
- **batch_matrix**: common.BatchMatrix on bn_mechanics.json .x (32x100). ACT family only (DATA_NEG / DATA_POS), no red. Row labels for rows 0-7 only plus '32 examples'. ch5, 7, 8, 9, 13, 14.
- **number_line**: common.DotPlot: stacked dots, STAT mean marker, +-sigma bracket; shift_to_zero() and squeeze() carry the shift-and-squeeze choreography. ch4, 5, 6, 7, 8, 13.
- **gain_dial**: common.GainDial(value, vmin=0, vmax=3). Pause on real data stops (0.5, 1, 5/3, 3; BN also 0.2). ch1, 3, 11.
- **train_eval_switch**: common.TrainEvalSwitch: train routes from live STAT mu_B, sigma_B; eval from RUN running_mean, running_var. ch9, 13, 14.
- **compute_graph**: common.bn_compute_graph() (a DAG: x -> mean, x -> minus, mean -> minus, minus -> square -> mean -> +eps -> sqrt -> divide, minus -> divide -> x hat). GRAD pulses backward via ComputeGraph.pulse, uniform brightness, never formulas or magnitudes. ch4, 8, 14.
- **paper_card**: Not in common.py; build per chapter to this spec: panel() with PANEL fill and GRID stroke, width about 6.2; first line authors + year in DIM SIZE_SMALL; title in INK SIZE_LABEL (wrapped to 2 lines); no logos. Parks top-right at 0.55 scale. ch4, 8, 12, 14.
- **gamma_dial / beta_slider**: Not in common.py; build per chapter: gamma_dial = GainDial(vmin=0, vmax=3, label=None) with a GAMMA ring and a mathtext gamma label; beta_slider = a horizontal track from -3 to 3 with a BETA knob and readout. ch6, 14.
- **jitter_traces**: Not in common.py; build per chapter: 3 stacked mini line charts (height 0.9 each, width about 5), one point per batch from jitter.json, dashed RUN reference line at the eval-mode value, colours XHAT / ACT / INK. ch8, 9, 13, 14.
- **drawers**: Not in common.py; build per chapter: two panel() boxes titled in mono 'model.parameters()' and 'buffers (state_dict only)', items as pill()s (GAMMA, BETA, WEIGHT for parameters; RUN for buffers). ch9, 13, 14.
- **vote_bar**: Not in common.py; build in ch9: one horizontal bar split 90/10, RUN 'history' / STAT 'new batch'.

Math: Each 'math' string is matplotlib mathtext with its own $...$; common.math() strips the dollars, so pass it as is (all strings were test-parsed). Use tex_to_color=BN_COLORS for the colour code. Notation matches common.BN_*: mu_{\mathcal{B}}, sigma_{\mathcal{B}}, the batch size written as 32; m means momentum (ch9 only). No LaTeX.

Illustrations: A visual not driven by VD/precomputed data gets schematic_tag(mob, 'illustration' or 'schematic'). Exempt: exact analytic curves (tanh, 1 - tanh^2, a Gaussian of a stated std and seeded samples from it), architecture diagrams, and code.

## Data map

- **init_histograms**: init_stats.json .configs[<cfg>].batches['1024'].layers[0..4] -> act {hist, std, sat_pct}, act_grad {hist, std_times_B}, preact {hist, hist_common, std, mean}; .weights[0..6] -> {name, data_std, grad_std, grad_to_data, hist = GRADIENT histogram}. cfg in nobn_tanh_gain{0.5,1,1.667,3}, nobn_linear_gain{0.5,1,3}, bn_tanh_gain{0.2,1,1.667,3}. There is no dense gain sweep: morph between these stops.
- **saturation_table**: tanh_saturation_table.json .rows[] {preact_std, pct_within_pm2, pct_saturated, mc_mean_local_grad}
- **drift_0_to_2000**: depth_drift.json .steps (0..2000 every 50), .configs[nobn_tanh_gain1 | nobn_tanh_gain1.667 | bn_tanh_gain1.667] {act_std, sat_pct, preact_std}[41][5], .hist_snapshots['0','100','500','1000','2000'][5]
- **update_ratio**: update_ratio.json .runs[bn_tanh_gain1.667_lr0.1 | bn_tanh_gain0.2_lr0.1 | bn_tanh_gain1.667_lr0.01 | bn_tanh_gain1.667_lr0.001 | nobn_tanh_gain1.667_lr0.1].ratio[1000][7] (order emb, lin1..lin5, lin_out)
- **full_training**: full_training.json .runs.bn / .runs.nobn {final_eval_mode, final_calibrated_stats (bn), loss_mean_per_1000[200], loss_first_step}
- **batch_matrix**: bn_mechanics.json .x[32][100], .x_hat, .y, .mean, .var, .std, .gamma, .beta, .running_mean, .running_var, .contexts, .targets; hero column .highlight (col 28: mu 2.836, sigma 2.428, var 5.896, gamma 1.553, beta -0.474). Trained 200k-step BN model, BN layer 1, batch seed 7.
- **bias**: bias_cancel.json (same model/batch/layer as bn_mechanics)
- **norm_axes_closeup**: norm_axes.json (8x12 = bn_mechanics.sub; rows 0-7, cols [5,15,21,28,38,41,55,57,62,70,72,97])
- **jitter**: jitter.json ('abe' -> 'l' from isabella, 50 batches, neuron 69 at BN layer 1)
- **running_stats**: running_stats.json (BN layer 1, neurons [49, 71, 63, 28]; use index 3 = neuron 28; first 10k steps of the full BN run)
- **constants_not_in_precomputed**: initial loss with output gamma 1.0 = 3.67 (ch6 b08); notebook first-batch loss 3.2885 and parameter count 47024 (David's notebook outputs)

## Running examples

- Example 'abe' -> 'l' (from 'isabella'): ch1 b01 tiles, ch8 b02-b04 (jitter), ch9 b07-b08 traces, ch13 b03. Source: jitter.json. Chosen because the data has it; ch8 calls back to ch1.
- The ch5 batch (bn_mechanics.json, batch seed 7, trained model): row 0 is '..s' -> 'h'; hero column 28 is used in ch5, ch6 (b05, b06), ch7, ch9 (running_stats neuron 28) and ch13 (row 0 of the same matrix).

## Pipeline notes

- Every number in the narration is real (VD/precomputed, David's notebook outputs, or the one constant listed in data_map.constants_not_in_precomputed). There are no [NUM] placeholders left.
- MLP.forward in David's notebook flattens the (B, 3, 10) embedding to (B, 30) (x = x.view(...)); the precomputed data matches the notebook.
- Two running examples (see running_examples) instead of one, because the precomputed jitter and batch data use different examples. Don't narrate 'emm' -> 'a'.
- Chapter-specific helpers (paper_card, drawers, jitter_traces, gamma_dial, beta_slider, vote_bar) live in chapter files and follow the specs in style.recurring_motifs.

## Requests for other stages

- common.HistogramRow: the red threshold for % saturated is hard-coded at 5%; the storyboard uses 20%. A 'sat_danger=20' parameter would save every chapter a recolour.
- Optional: promote paper_card, drawers and jitter_traces to common.py; they recur in 3-4 chapters.
- Optional data ticket: add the gamma-1 initial loss (3.67) to init_stats.json so ch6 b08 reads it from data.
- lexicon.json: Zhang -> say 'Jahng' (misaki G2P gives a French-style 'zh')

---

## 1. Deep nets break
`cold_open`, target 69 s, 158 words

### b01  (~13 s)

> Here's your makemore network, with batch norm pulled out. Three characters go in, get embedded, and flow through six linear layers with tanh in between. Out come twenty-seven scores, one per next letter.

**Visual.** Cold open, no chapter card yet. Build NetworkStrip(bn=False) left to right. Three character tiles A, B, E slide in (the context 'abe' from 'isabella', the same example ch8 follows). Each tile drops into a 27x10 WEIGHT embedding grid and pulls out a 10-cell ACT vector; the three concatenate into the 30-cell emb column. Six slim WEIGHT Linear columns appear with dim labels (30->100, 100->100 x4, 100->27); INK tanh glyphs follow the first five. All 6 dashed BN slots are visible (5 between Linear_k and tanh_k, 1 between Linear_6 and the logits), with a MUTED tag 'batch norm: removed for now' that fades after 2 s. Output: 27 near-equal ACT logit bars drawn as a vertical column of short horizontal bars with the letters '.', a..z to their left (at init the logits are almost uniform, std 0.1). A soft HILITE ring marks 'l' with the tiny label 'target: l'. Hold the full strip.

**Data.**
- jitter.json: .example -> {word 'isabella', context 'abe', target 'l', target_index 12}; character indices a=1, b=2, e=5 -> l=12
- init_stats.json: .configs['bn_tanh_gain1.667'].batches['1024'].logits_std = 0.1 (why the logit bars are near-equal; bar heights themselves are decorative)

### b02  (~9 s)

> Under each tanh, a histogram of its outputs on real names. At the recommended gain they look reasonable, though layer one runs hot.

**Visual.** HistogramRow under the five tanh glyphs (x in [-1, 1], ACT bars, shared y scale), bars growing bin by bin as an ACT pulse travels the strip (NetworkStrip.pulse). A GainDial appears top-right reading 5/3. Each panel has two readouts: std and % saturated (|tanh| > 0.97). Readout colour rule (whole video): DIM below 20%, DANGER at 20% or more (HistogramRow's built-in red threshold is 5%; recolour in-chapter). At 5/3: layer 1 = 25.6% (DANGER, small horns at +-1), layers 2-5 = 11.5 / 8.2 / 6.2 / 6.8% (DIM). On 'layer one runs hot', layer 1's panel gets a HILITE focus_box and a MUTED tag 'why? chapter 3'.

**Data.**
- init_stats.json: .configs['nobn_tanh_gain1.667'].batches['1024'].layers[0..4].act.hist (edges/counts, 50 bins on [-1, 1], n = 102,400 per layer) -> the five histograms
- same path .act.std = 0.781, 0.708, 0.673, 0.664, 0.657 and .act.sat_pct = 25.6, 11.5, 8.24, 6.24, 6.75 -> readouts

### b03  (~13 s, hold 14 s)

> Turn the weight scale down, and the histograms shrink toward zero, layer after layer, until the deepest layers barely say anything. Turn it up, and everything piles up at plus and minus one.

**Visual.** WOW: the GainDial turns 5/3 -> 1 -> 0.5, pausing briefly at each real stop, and all five histograms morph (linear interpolation of bin counts between the real stops; readouts interpolate and land on the real values at each stop). Each deeper layer is narrower than the one before; at 0.5 layer 5 is a thin spike at 0 (std 0.029) and its bars fade toward MUTED. On 'Turn it up' the dial sweeps 0.5 -> 1 -> 5/3 -> 3: the histograms widen and split into horns at +-1, the outer bins turn DANGER and pulse, and all five % saturated readouts climb past 40% and turn DANGER. MUTED footnote: 'real data at gains 0.5, 1, 5/3, 3; in-between frames interpolate'.

**Data.**
- init_stats.json: .configs['nobn_tanh_gain{0.5,1,1.667,3}'].batches['1024'].layers[0..4].act.hist -> the four real stops (same edges for every config, so counts interpolate cleanly)
- .act.std at gain 0.5 = 0.450, 0.221, 0.111, 0.056, 0.029; at gain 1 = 0.657, 0.509, 0.425, 0.372, 0.335; at gain 3 = 0.876, 0.850, 0.836, 0.841, 0.843
- .act.sat_pct at gain 3 = 52.8, 44.6, 40.7, 40.4, 41.0; at gain 0.5 = 0.005, 0, 0, 0, 0

### b04  (~18 s)

> Why is depth so unforgiving? Each layer multiplies the variance by fan in times the weights' variance: with this init, the gain squared. At gain one half, the spread halves every layer. At three it triples, until tanh caps it at plus or minus one.

**Visual.** The strip dims to 20%. Centre: the variance formula writes on, then the second line 'n_in Var(w) = g^2' slides in under it, with a small chip 'factor = g^2' beside the dial. Two bars on one log-scale axis (spread = std), five layer gates each. (1) Shrinking bar, gates marked x1/2: driven by the real pre-activation std of the tanh net at gain 0.5, 0.566 -> 0.233 -> 0.113 -> 0.057 -> 0.029, with a readout. (2) Growing bar, gates marked x3, MUTED tag 'tanh removed': driven by the real linear-only net at gain 3, 3.4 -> 10.5 -> 32 -> 99 -> 300. On 'until tanh caps it', a horizontal +-1 ceiling drops onto the growing bar, the bar clamps and the ceiling flashes DANGER, labelled 'with tanh: capped -> saturated'. MUTED footnote: 'assumes zero-mean, independent weights and inputs'. A DIM tag beside the formula: 'fan in = inputs per neuron (30, then 100)'.

**Math.** `$\mathrm{Var}(y) = n_{\mathrm{in}}\,\mathrm{Var}(w)\,\mathrm{Var}(x)$` · `$n_{\mathrm{in}}\,\mathrm{Var}(w) = g^{2}$`

**Data.**
- init_stats.json: .configs['nobn_tanh_gain0.5'].batches['1024'].layers[0..4].preact.std = 0.566, 0.233, 0.113, 0.0566, 0.0286 -> shrinking bar
- init_stats.json: .configs['nobn_linear_gain3'].batches['1024'].layers[0..4].act.std = 3.40, 10.5, 32.4, 98.8, 300.4 -> growing bar (identity nonlinearity)

### b05  (~10 s, hold 12 s)

> Small mismatches compound exponentially. This video is about the layer that fixes the problem by brute force: batch normalization. Let's build it from scratch.

**Visual.** Back to the full strip at gain 3 with its horned histograms and red readouts. On 'batch normalization' the six dashed slots flash and fill with gold BN blocks (NetworkStrip.fill_bn), and all five histograms snap to the same broad, flat-topped shape (slightly heavier near +-1, never horned), every % saturated readout dropping to about 3% and turning DIM (preview of ch11; the falling readouts are the main 'healthy' cue). The bars then fly up and assemble into the title 'Batch Normalization' in INK with a HILITE underline, subtitle 'built from scratch, on your makemore model' in DIM. Then self.title_card(1, 'Deep nets break', hold=0.5). End by fading to BG.

**Data.**
- init_stats.json: .configs['nobn_tanh_gain3'].batches['1024'].layers[0..4].act.hist -> start state
- init_stats.json: .configs['bn_tanh_gain3'].batches['1024'].layers[0..4].act.hist (identical to every BN gain) and .act.sat_pct = 2.65, 2.62, 2.90, 2.81, 2.99 -> snap target

---

## 2. The Goldilocks zone
`goldilocks_zone`, target 75 s, 175 words

### b01  (~11 s)

> Why does the spread matter? Call the inputs to tanh pre-activations; batch norm works on these. Put a distribution of them on the curve and let it ride.

**Visual.** Introduce the tanh_rail: TanhPlot(x_max=6). INK tanh curve; bands |x| > 2.09 in DANGER at 25%, labelled 'saturated: |tanh| > 0.97'. An ACT Gaussian (std 1) under the x-axis labelled 'input (pre-activation)'; the vertical histogram on the right labelled 'output'. On 'let it ride', sampled dots rise from the input, hit the curve and slide across onto the output histogram (TanhPlot.feed). A DIM tag under the rail: 'ch1 showed tanh outputs; batch norm acts on the inputs'.

**Data.**
- analytic: 2,000 seeded N(0, 1) samples (np.random.default_rng(0)), rescaled to each std in later beats

### b02  (~10 s)

> Too narrow, and every value lands on tanh's straight middle. Nearly linear layers collapse into one linear layer, so the depth is wasted. Too cold.

**Visual.** The input std animates 1 -> 0.3; the dots crowd the centre and the output histogram becomes a narrow copy of the input. A dashed MUTED line y = x overlays the middle segment, labelled 'almost linear'. On 'collapse', a small inset: three stacked linear blocks collapse into one (schematic tag). Label 'too cold' in DIM with a dashed, frosted outline (not RUN: that colour is reserved for running statistics).

**Data.**
- analytic: same samples x 0.3

### b03  (~9 s)

> Too wide, and most values land in the flat tails, pinned at plus or minus one. We call that saturated. Too hot.

**Visual.** The std animates 0.3 -> 5.5. Dots flood the DANGER bands and turn DANGER as they land; the output histogram splits into two tall spikes at +-1 and the bands pulse. On 'saturated', the band label brightens. Label 'too hot' in DANGER.

**Data.**
- analytic: same samples x 5.5

### b04  (~13 s)

> And the tails are where gradients die. The slope of tanh is one minus tanh squared. Past an output of zero point nine seven, under six percent of the gradient gets through.

**Visual.** Beneath the rail, the derivative curve 1 - tanh^2 in GRAD on the same x-axis (a bump with peak 1 at x = 0). GRAD particles flow right-to-left back through the curve, each particle's opacity equal to the local slope: bright in the middle, fading to nothing in the DANGER bands. A probe point reads the slope: 1.00 at 0, 0.06 at 2.09, about 0 at 4.

**Math.** `$\dfrac{d}{dx}\tanh(x) = 1 - \tanh^{2}(x)$` · `$|\tanh(x)| > 0.97 \;\Rightarrow\; 1 - \tanh^{2}(x) < 0.06$`

**Data.**
- analytic: tanh and 1 - tanh^2 on [-6, 6]
- tanh_saturation_table.json: .saturation_threshold_x = 2.0923, .local_grad_at_threshold = 0.0591 -> probe readout at the threshold

### b05  (~10 s, hold 11 s)

> In numbers: at a standard deviation of one, about four percent of values saturate. At three, almost half. At five and a half, seventy percent.

**Visual.** A table on the right: columns 'pre-activation std | within +-2 | saturated | avg. gradient through tanh'. Rows 0.5 and 1.67 are pre-filled in DIM. The input distribution animates 1 -> 3 -> 5.5, each row lighting up at b.at('one'), b.at('three') and b.at('five and a half'); a live % saturated counter tracks the shaded area and the DANGER band opacity scales with it.

**Math.** `$|x| > 2.09 \;\Leftrightarrow\; |\tanh(x)| > 0.97$`

**Data.**
- tanh_saturation_table.json: .rows[] for preact_std 0.5, 1, 1.67, 3, 5.5 -> pct_within_pm2 = 99.99, 95.45, 76.89, 49.50, 28.39; pct_saturated = 0.003, 3.64, 21.0, 48.6, 70.4; mc_mean_local_grad = 0.83, 0.61, 0.42, 0.26, 0.14 (skip the 1.6667 row)

### b06  (~8 s)

> Saturated on every example, a neuron gets almost no gradient to its weights. It's effectively dead, and may never recover.

**Visual.** Illustration (schematic_tag 'illustration'): one neuron's 32 pre-activations, all beyond +2.09, sit in the right DANGER band; the matching outputs pile at +1. GRAD particles sent backward from the output die as they cross the flat tail, and the neuron's incoming weight wires dim to MUTED with the label 'dead neuron'. Two real chips in the corner: 'your no-BN net at gain 3: 53% of layer-1 outputs saturated' and 'at std 3, tanh passes on average 0.26 of the gradient'.

**Data.**
- init_stats.json: .configs['nobn_tanh_gain3'].batches['1024'].layers[0].act.sat_pct = 52.8
- tanh_saturation_table.json: .rows[preact_std = 3].mc_mean_local_grad = 0.255
- illustration: 32 seeded values ~ N(3.2, 0.5^2), clipped to > 2.2

### b07  (~9 s)

> The sweet spot is a spread around one: enough to use the curve, not enough to live in the tails. The Goldilocks zone.

**Visual.** Back to the rail. The distribution settles at std 1; a soft INK band at 15% opacity spans about -2 to 2 under the x-axis, labelled 'Goldilocks zone'. The output histogram is broad with no spikes. Hold, then fade to BG inside the beat.

**Data.**
- analytic: samples x 1

---

## 3. Why careful init isn't enough
`init_isnt_enough`, target 70 s, 165 words

### b01  (~12 s)

> So how do you land every layer in that zone? The classic fix is Kaiming init: scale each weight matrix by a gain over the square root of fan in.

**Visual.** NetworkStrip(bn=False) returns. Inside each Linear column a small WEIGHT curve of its weight distribution (analytic Gaussian with std g/sqrt(fan_in)); a GainDial appears above each Linear. The formula writes on above the strip. MUTED footnote: 'He, Zhang, Ren & Sun 2015 derived it for ReLU (gain sqrt 2); PyTorch generalises it with a gain per nonlinearity'.

**Math.** `$W \sim \mathcal{N}\left(0,\ \left(\dfrac{g}{\sqrt{n_{\mathrm{in}}}}\right)^{2}\right)$`

**Data.**
- analytic: N(0, (g/sqrt(fan_in))^2) curves, fan_in 30 for Linear 1 and 100 after

### b02  (~12 s)

> For tanh, PyTorch recommends a gain of five thirds: in your model, a weight spread of about zero point three in layer one and zero point one seven after.

**Visual.** All dials turn to 5/3. Linear 1 is labelled 'std 0.30 (fan in 30)' and Linears 2-5 'std 0.17 (fan in 100)'; each weight curve rescales. Linear 6 gets a DIM label 'std 0.01 (x0.1 at the output, keeps logits small)', because this is the no-BN twin. A mono code chip: nn.init.kaiming_normal_(m.weight, nonlinearity='tanh').

**Math.** `$g_{\tanh} = \dfrac{5}{3}$` · `$\dfrac{5/3}{\sqrt{30}} \approx 0.30 \qquad \dfrac{5/3}{\sqrt{100}} \approx 0.167$`

**Data.**
- init_stats.json: .configs['nobn_tanh_gain1.667'].batches['1024'].weights[1..6].data_std = 0.304, 0.166, 0.167, 0.166, 0.169 (lin1..lin5), 0.00997 (lin_out)

### b03  (~11 s)

> Why more than one? Tanh squashes the spread at every layer, and the gain pushes it back up. Layer one runs hot because its input is raw embeddings.

**Visual.** The ch1 histograms (gain 5/3) reappear under the strip. Above each tanh, a pre-activation std chip: 1.89, 1.35, 1.19, 1.13, 1.13; layer 1's chip in DANGER, the rest DIM. On 'squashes', a small arrow loop between tanh_k and Linear_k+1 reads 'tanh: spread down -> gain: back up'. On 'raw embeddings', the emb column glows ACT with the tag 'std 1.0' while the tanh outputs feeding layers 2-5 get tags 'std ~0.7'.

**Data.**
- init_stats.json: .configs['nobn_tanh_gain1.667'].batches['1024'].layers[0..4].preact.std = 1.886, 1.350, 1.194, 1.128, 1.125
- same config .layers[0..3].act.std = 0.781, 0.708, 0.673, 0.664 (tanh outputs = next layer's input); .weights[0].data_std = 1.001 (embedding table)

### b04  (~14 s, hold 14 s)

> But notice what that asks of you: the right gain for every layer, every activation, every architecture. Forget the five thirds and use plain one, and each layer comes out quieter than the one before.

**Visual.** On 'every architecture', zoom out: the strip extends into dozens of mixed blocks (conv grids, pooling, residual arrows), each with its own small jittering dial (schematic_tag 'schematic'). On 'Forget', zoom back to the strip: all five dials turn 5/3 -> 1 and the five histograms narrow one after another, left to right, std readouts ticking down. MUTED footnote: 'too-cold errors compound; a single too-hot layer partly heals, because tanh squashes it back'.

**Data.**
- init_stats.json: .configs['nobn_tanh_gain1.667'] -> .configs['nobn_tanh_gain1'], .batches['1024'].layers[0..4].act.hist; .act.std at gain 1 = 0.657, 0.509, 0.425, 0.372, 0.335

### b05  (~9 s)

> And there's a deeper problem: initialization only sets step zero. In two thousand training steps, saturation in layer four more than doubles.

**Visual.** WOW: a step counter runs 0 -> 2,000 (no-BN model, gain 5/3, real training). Left: the five histograms animate through the real snapshots at steps 0, 100, 500, 1,000 and 2,000, with a dashed INK ghost of each step-0 histogram left in place. Right: a small plot of % saturated vs step, five lines (one per layer, lightness ramp of ACT, layer 1 darkest) climbing against dashed step-0 baselines; layer 4's line highlighted, its readout going 6.2% -> 15.9%. Keep the BN twin's lines hidden (ch11 b03 calls back to this plot).

**Math.** `$W_{t+1} = W_{t} - \eta\,\nabla_{W} L$` · `$g\,/\sqrt{n_{\mathrm{in}}}\ \mathrm{only\ fixes}\ t = 0$`

**Data.**
- depth_drift.json: .configs['nobn_tanh_gain1.667'].hist_snapshots['0'|'100'|'500'|'1000'|'2000'][0..4] (40 bins on [-1, 1]) -> histograms
- depth_drift.json: .steps (41 entries, every 50) and .configs['nobn_tanh_gain1.667'].sat_pct[k][0..4] -> lines; layers 2-5 go 11.5, 8.2, 6.2, 6.8% -> 15.8, 14.5, 15.9, 12.7%

### b06  (~9 s)

> So instead of setting it once and hoping, why not force the distribution into shape, at every layer, on every step?

**Visual.** The dashed step-0 ghosts turn solid INK; thin HILITE springs pull each drifting histogram back onto its ghost with a soft pulse as it snaps. Fade to BG inside the beat.

**Data.**
- reuse b05 data (step 2,000 -> step 0 shapes)

---

## 4. The big idea
`big_idea`, target 80 s, 186 words

### b01  (~7 s)

> That's the idea behind batch normalization, published by Ioffe and Szegedy at Google in twenty fifteen.

**Visual.** paper_card motif: 'Ioffe & Szegedy, 2015' / 'Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift'. It shrinks to the top-right corner and stays for the chapter.

### b02  (~8 s)

> Karpathy's framing is blunt: if you want unit Gaussian pre-activations, don't coax them there with clever initialization. Just standardize them.

**Visual.** Three real, badly behaved pre-activation distributions appear side by side, each on its OWN axis with its own tick labels: (1) one neuron, off-centre: a DotPlot of 32 values, mean -2.99, std 1.91, ticks -8..2; (2) too wide: a whole layer at gain 3 (std 3.40), ticks +-10; (3) too narrow: a whole layer at gain 0.5 (std 0.23), ticks +-0.8. Next to them, a dashed INK outline of the unit Gaussian target, and a soft arrow from the three to it. Small DIM captions say what each one is.

**Data.**
- bn_mechanics.json: .x[0..31][93] (32 values; .mean[93] = -2.993, .std[93] = 1.912) -> (1), from the trained model's layer-1 Linear output, one batch
- init_stats.json: .configs['nobn_tanh_gain3'].batches['1024'].layers[0].preact.hist (+-max range, 60 bins) and .preact.std = 3.395 -> (2)
- init_stats.json: .configs['nobn_tanh_gain0.5'].batches['1024'].layers[1].preact.hist and .preact.std = 0.233 -> (3)

### b03  (~10 s, hold 12 s)

> Take one neuron's pre-activations. Subtract their mean, then divide by their standard deviation. Whatever went in comes out centered at zero, with a spread of one.

**Visual.** WOW, on the off-centre neuron (1): a STAT mean marker drops onto its dots and the whole cloud slides until the marker sits at 0 ('- mu' glowing in the formula). A STAT +-sigma bracket appears and the cloud squeezes until the bracket matches +-1 ('/ sigma' glowing). Then (2) and (3) run the same two moves in parallel (their histograms are affine-rescaled: new edges = (edges - mean) / std), while all three axes morph to a common [-4, 4] with tick labels updating live. All three land on the dashed unit target together.

**Math.** `$\hat{x} = \dfrac{x - \mu}{\sigma}$`

**Data.**
- same three datasets as b02 with their means and stds (layer means are .preact.mean = -0.057 and -0.0003, i.e. already ~0, so (2) and (3) mostly squeeze or stretch)

### b04  (~9 s)

> It moves the distribution and resizes it, but keeps its shape. That's enough to put tanh back in its Goldilocks zone.

**Visual.** The three landed distributions keep their distinct shapes (small DIM label 'shape preserved') and recolour to XHAT. They drop onto the tanh_rail from ch2, inside the Goldilocks band; the output histogram on the right is broad with no spikes.

**Data.**
- the three standardized datasets from b03

### b05  (~12 s)

> Why is this allowed? Subtracting a mean and dividing by a standard deviation are ordinary operations, like the nodes you wired up in micrograd, so backprop flows straight through.

**Visual.** The formula unfolds into bn_compute_graph() (a DAG: x feeds both 'mean' and 'minus'; 'minus' feeds both 'square' and 'divide'). The '+epsilon' node is drawn in MUTED and never mentioned (epsilon arrives in ch5). GRAD pulses (ComputeGraph.pulse, backward) travel from x hat through every node into x, and on into the preceding Linear layer's W, which glows WEIGHT.

### b06  (~16 s, hold 16 s)

> That includes the paths through the mean and the standard deviation, and the paper shows why that matters: normalize outside backprop, and gradient descent keeps pushing a bias the normalization cancels, forever. Inside the graph, the gradient accounts for it.

**Visual.** First, a travelling outline pulse runs along branch A (x -> mean -> minus) and branch B (minus -> square -> mean -> sqrt -> divide), with a dashed 'also here' callout; same GRAD brightness as the direct path, no relative-magnitude encoding on any edge, no formulas. Then a side panel (schematic_tag 'illustration'): left half 'outside backprop': a WEIGHT bias chip keeps growing (+1, +2, +3 ...) while the normalized output histogram stays frozen; right half 'inside the graph': a GRAD arrow routes through the 'mean' node and the chip stops growing.

**Data.**
- illustration (the argument from Ioffe & Szegedy 2015, section 2)

### b07  (~14 s)

> One question left: a mean over which examples? The whole training set is far too slow to recompute every step, so batch norm uses the current batch of thirty-two: the batch in batch normalization.

**Visual.** A tall, faint column of thin rows labelled 'training set: 182,625 examples'. On 'the current batch', a 32-row window lights up in STAT, labelled 'the batch (32)', and slides as if sampling. The compute graph shrinks into a single gold BN block (bn_block) that flies into slot 1 (between Linear 1 and tanh 1) of a small NetworkStrip at the bottom; the window then expands to become ch5's batch_matrix. Fade to BG inside the beat.

**Data.**
- init_stats.json: .dataset.n_train_examples = 182625

---

## 5. The mechanics
`the_mechanics`, target 79 s, 181 words

### b01  (~13 s)

> Let's do it for real, on one batch from your trained model: thirty-two examples down the rows, a hundred neurons across. Each cell is the first linear layer's output, before batch norm.

**Visual.** BatchMatrix of the REAL 32x100 layer-1 Linear outputs (ACT family DATA_NEG/DATA_POS, diverging around 0, no red). Rows assemble top to bottom. Row labels only for rows 0-7 ('..s->h' in INK, the rest DIM; '.' means start of name) plus a side label 'batch: 32 examples'; top label 'features: 100 neurons'. Vertical stripes are visible because each neuron has its own offset and scale (column means -3.0 to 2.8).

**Data.**
- bn_mechanics.json: .x (32x100, 3 dp) -> heatmap; .contexts[0..7], .targets[0..7] -> row labels ('..s'->'h', 'ali'->'s', 'her'->'l', 'ale'->'x', 'ann'->'a', 'izl'->'e', 'bri'->'e', 'oll'->'y')
- bn_mechanics.json: .column_stats_summary.mean_range = [-2.993, 2.836], .std_range = [1.39, 2.852]; fully trained BN model (200k steps), BN layer 1, batch seed 7

### b02  (~9 s)

> Batch norm works one column at a time. Pick a neuron: its thirty-two values, one per example, are what we'll normalize.

**Visual.** Column 28 gets a STAT outline (BatchMatrix.highlight_column(28)); the other 99 dim to 30%. Its 32 cells peel off and fall as ACT dots onto a DotPlot below the matrix (x_range -3..9), forming a stacked dot plot. Small DIM tag 'neuron 28'.

**Data.**
- bn_mechanics.json: .highlight.col = 28, .highlight.x[32] (range -1.79 to 7.59) -> dots

### b03  (~11 s, hold 13 s)

> First, the batch mean, mu: add up the thirty-two values and divide by thirty-two. Then the batch variance, sigma squared: the average squared distance from that mean.

**Visual.** Dots pulse in sequence (lag_ratio 0.03, about 1.5 s) as they're summed; a STAT mean marker drops onto the line at 2.84. Each dot draws a thin line to the mean. In a separate strip below the number line, a translucent STAT square (15% fill) grows for each dot at 0.35x scale (side = 0.35 |x_i - mu|; the largest deviation is 4.76). The squares slide right and merge into one square of area sigma^2 = 5.90 (side 2.43), which drops onto the line at full scale as the +-sigma bracket. Readouts: 'mu_B = 2.84', 'sigma_B^2 = 5.90'.

**Math.** `$\mu_{\mathcal{B}} = \dfrac{1}{32}\sum_{i=1}^{32} x_i$` · `$\sigma_{\mathcal{B}}^{2} = \dfrac{1}{32}\sum_{i=1}^{32} \left(x_i - \mu_{\mathcal{B}}\right)^{2}$`

**Data.**
- bn_mechanics.json: .highlight.mean = 2.836, .highlight.var = 5.896 (biased), .highlight.std = 2.428

### b04  (~6 s)

> It divides by thirty-two, not thirty-one: in training mode, PyTorch uses this plain, biased variance.

**Visual.** The 1/32 in the variance formula pulses; a chip 'training: biased, divide by 32' attaches to it (it returns in ch9 next to its unbiased twin). MUTED footnote: 'nn.BatchNorm1d divides by 32. The lecture's hand-written class uses x.var(0), which divides by 31.'

**Math.** `$\dfrac{1}{32}\ \mathrm{not}\ \dfrac{1}{31}$`

**Data.**
- bn_mechanics.json: .checks.manual_matches_pytorch_biased = 8.4e-7 (biased hand computation matches PyTorch)

### b05  (~11 s)

> Now standardize. Subtract mu, and the cloud slides until it's centered on zero. Divide by sigma, and it squeezes until its spread is one. That's x hat.

**Visual.** WOW: all 32 dots glide left by 2.84 (DotPlot.shift_to_zero), the STAT marker riding to 0. Then the dots contract toward 0 (DotPlot.squeeze) until the +-sigma bracket sits exactly on the +-1 ticks. The dots recolour ACT -> XHAT, fly back up into column 28, and the column re-renders with its normalized values. Formula has no epsilon yet.

**Math.** `$\hat{x}_i = \dfrac{x_i - \mu_{\mathcal{B}}}{\sqrt{\sigma_{\mathcal{B}}^{2}}}$`

**Data.**
- bn_mechanics.json: .highlight.x -> .highlight.x_hat (range -1.91 to 1.96; .x_hat_mean ~ 0, .x_hat_std = 1.0)

### b06  (~7 s)

> Then every other column does the same, independently, each with its own mean and its own spread.

**Visual.** A fast wave left to right (about 2 s, BatchMatrix.normalize_columns) re-centres and rescales every column; the heatmap goes from vertical stripes to a uniform texture. Below the matrix, 100 STAT mean ticks collapse onto the zero line and 100 sigma bars even out to height 1.

**Data.**
- bn_mechanics.json: .mean[100], .std[100] -> ticks and bars; .x_hat (32x100) -> the normalized heatmap

### b07  (~8 s)

> Last detail: epsilon. If all thirty-two values were identical, the variance would be zero, and you'd divide by zero.

**Visual.** Illustration (schematic_tag 'illustration'): a DotPlot whose 32 dots stack on one point. The sigma^2 square shrinks to nothing, and the formula's denominator turns DANGER and flashes 'divide by 0 -> NaN'.

**Math.** `$\sigma_{\mathcal{B}}^{2} = 0 \;\Rightarrow\; \dfrac{x_i - \mu_{\mathcal{B}}}{\sqrt{0}}$`

**Data.**
- illustration: a constant column (all 32 values = 1.3)

### b08  (~9 s)

> A tiny epsilon under the square root, ten to the minus five, keeps that safe, and caps how far near-identical values get stretched.

**Visual.** '+ epsilon' slides in under the square root (MUTED epsilon, per BN_COLORS) and the DANGER clears. Then a near-constant column (std 0.001) runs twice on the same +-3 number line. Without epsilon: its x hat has std 1.00, the noise blown up 1,000x to full scale (DANGER label 'noise stretched to signal size'). With epsilon: denominator sqrt(1e-6 + 1e-5) = 0.0033, so x hat std = 0.30 and the dots stay near 0. MUTED note: 'epsilon caps the stretch at 1/sqrt(epsilon), about 316x'. Fade to BG inside the beat.

**Math.** `$\hat{x}_i = \dfrac{x_i - \mu_{\mathcal{B}}}{\sqrt{\sigma_{\mathcal{B}}^{2} + \epsilon}}$` · `$\epsilon = 10^{-5}$`

**Data.**
- illustration: 32 seeded values ~ N(0, 0.001^2); bn_mechanics.json: .eps = 1e-5

---

## 6. Gamma and beta
`gamma_and_beta`, target 86 s, 202 words

### b01  (~11 s)

> But wait: we just forced every neuron to mean zero and spread one. What if one works better out in the tails, or off to one side?

**Visual.** The tanh_rail returns with an XHAT distribution locked at mean 0, std 1. MUTED clamp brackets hold its edges; a gentle tug to widen it bounces back, then a tug sideways bounces back.

**Data.**
- analytic: seeded N(0, 1) samples

### b02  (~7 s)

> So batch norm hands back the freedom with two learned numbers per neuron: gamma scales, beta shifts.

**Visual.** The clamps dissolve. A gamma_dial and a beta_slider (motifs) attach to the distribution; in the formula gamma is GAMMA and beta is BETA (tex_to_color=BN_COLORS).

**Math.** `$y_i = \gamma\,\hat{x}_i + \beta$`

### b03  (~11 s, hold 12 s)

> Turn up gamma, and the distribution stretches toward the tails. Slide beta, and it drifts along the curve. Each neuron learns where on tanh it wants to live.

**Visual.** WOW: gamma animates 1 -> 2.5 -> 0.5 -> 1. The distribution stretches and squeezes on the rail while the output histogram morphs live: mass rushes to +-1 at 2.5; at 0.5 it is a narrow, nearly linear copy. A live % saturated counter tracks it (analytic: 2.5 -> 40.3%, 1 -> 3.6%, 0.5 -> 0.003%). Then beta animates 0 -> +1.5 -> -1 -> 0: the distribution slides and the output piles toward +1, then toward -1.

**Math.** `$y_i = \gamma\,\hat{x}_i + \beta$`

**Data.**
- analytic: P(|gamma z + beta| > 2.092) for z ~ N(0, 1), computed live

### b04  (~10 s)

> Both are learned by gradient descent. In PyTorch, gamma is the layer's weight, starting at one, and beta its bias, starting at zero: the affine parameters.

**Visual.** A mono chip 'nn.BatchNorm1d(100)' expands into two 100-cell vectors: '.weight = gamma' (GAMMA, all 1.0) and '.bias = beta' (BETA, all 0.0). Small GRAD arrows enter both. DIM caption under them: 'at init: pure standardization'. On 'affine parameters', a chip 'affine=True' appears beside nn.BatchNorm1d.

**Math.** `$\gamma_{0} = 1 \qquad \beta_{0} = 0$`

**Data.**
- bn_mechanics.json: .gamma_beta_by_step['0'] = gamma [1, 1], beta [0, 0]

### b05  (~9 s)

> Your trained network uses that freedom: in layer one, the gammas now range from about zero point nine to one point eight.

**Visual.** The two 100-cell vectors animate from their init values to the TRAINED values, then each collapses into a small strip histogram (GAMMA, BETA). A step counter passes 5,000 (DIM: 'still near 1 and 0') on its way to 200,000. Column 28 from ch5 is highlighted in both: gamma 1.55, beta -0.47.

**Data.**
- bn_mechanics.json: .gamma[100], .beta[100] (trained, 200k steps; .column_stats_summary.gamma_range = [0.893, 1.771], .beta_range = [-0.813, 1.305])
- bn_mechanics.json: .gamma_beta_by_step['5000'] = gamma [0.847, 1.149], beta [-0.123, 0.232]; .highlight.gamma = 1.553, .highlight.beta = -0.4741

### b06  (~13 s, hold 13 s)

> The elegant part: set gamma to a neuron's standard deviation and beta to its mean, and the normalization is undone. So adding batch norm never takes away what the layer could express.

**Visual.** WOW: the real column 28 from ch5. Ghost outlines of its original dots sit on the number line next to the XHAT normalized dots. The gamma_dial turns to 2.43 (its sigma_B) and the beta_slider to 2.84 (its mu_B). The dots stretch and slide and land exactly inside their ghosts, with a brief flash on the overlap. MUTED note: 'exact for this batch, ignoring epsilon; learned gamma and beta are constants, so across batches it is approximate'.

**Math.** `$\gamma = \sigma_{\mathcal{B}},\ \beta = \mu_{\mathcal{B}} \;\Rightarrow\; y_i = \sigma_{\mathcal{B}}\,\dfrac{x_i - \mu_{\mathcal{B}}}{\sigma_{\mathcal{B}}} + \mu_{\mathcal{B}} = x_i$`

**Data.**
- bn_mechanics.json: .highlight.x (ghosts), .highlight.x_hat (start), .highlight.std = 2.428, .highlight.mean = 2.836

### b07  (~10 s)

> Your notebook uses this on purpose: the last batch norm's gamma starts at zero point one, keeping the logits small and the softmax nearly uniform.

**Visual.** Back on the NetworkStrip (slot 1 filled since ch4, slots 2-5 still dashed, slot 6 drawn as a BN block), zoom into the output BN block. Its 27 GAMMA cells are set to 0.1. The 27 logit bars shrink toward equal heights and the probability bars flatten to about 1/27 each. Logits are an illustration (schematic_tag) drawn with the real logit spread: std 0.10.

**Math.** `$\gamma_{\mathrm{out}} = 0.1$`

**Data.**
- init_stats.json: .configs['bn_tanh_gain1.667'].batches['1024'].logits_std = 0.1
- illustration: 27 seeded N(0, 0.1^2) logits and their softmax; same seed scaled to std 1.0 for b08's ghost

### b08  (~10 s)

> So your first loss is about three point three, the natural log of twenty-seven. With gamma at one, it would start around three point seven.

**Visual.** A loss readout counts up to 3.29 beside 'ln 27 = 3.30'; a small MUTED chip 'your notebook printed 3.2885 (first batch)'. A side-by-side ghost shows the gamma = 1 version: logits spread out (std 1.0), probabilities uneven, its loss readout 3.67 in DIM (a mild hockey stick, not a disaster). Fade to BG inside the beat.

**Math.** `$L_{0} \approx -\ln\dfrac{1}{27} = \ln 27 \approx 3.30$`

**Data.**
- init_stats.json: .configs['bn_tanh_gain1.667'].loss_full_train_set = 3.2914; .ln_27 = 3.2958
- constant 3.67: initial full-training-set loss with output-BN gamma = 1.0, same seed (computed by the script stage with precompute/make_stats.MLP(out_gamma=1.0), train mode; not stored in precomputed)
- David's notebook (cell 7 output): '0/200000: 3.2885'

---

## 7. Why the bias disappears
`bias_disappears`, target 47 s, 109 words

### b01  (~10 s)

> Now, a puzzle from your own code. Every linear layer that feeds a batch norm has bias set to false. Why throw the bias away?

**Visual.** code_block: 'nn.Linear(fan_in, n_hidden, bias=False), nn.BatchNorm1d(n_hidden), nn.Tanh()', with 'bias=False' boxed by a HILITE focus_box (code_highlight).

**Data.**
- David's notebook (MLP.__init__): layers += [nn.Linear(fan_in, n_hidden, bias=False), nn.BatchNorm1d(n_hidden), nn.Tanh()]

### b02  (~11 s)

> Watch what a bias does. Add ten to every value in our neuron's column: the whole cloud jumps ten to the right. But so does the batch mean.

**Visual.** WOW: column 28's dots on the DotPlot with their STAT mean marker at 2.84. A WEIGHT chip '+10' (the bias) drops onto the cloud and all 32 dots and the marker fly right together by exactly 10 (mean -> 12.84). The camera pans with them; a ruler shows the distance 10. A ghost of the original cloud stays behind.

**Data.**
- bn_mechanics.json: .highlight.x and .highlight.x + 10 (same values as bias_cancel.json uses)
- bias_cancel.json: .col_means_first6.without_bias / .with_bias10 (e.g. -1.57 -> 8.43) for a corner readout

### b03  (~7 s)

> Subtract the mean, and the ten cancels. The normalized values come out exactly the same as before.

**Visual.** Both clouds run the subtract-mean step and land on top of each other at 0 with one overlay flash. In the formula both b terms are struck through in DANGER and fade. DIM readout: 'max difference 2.5e-6 (float32 round-off)'.

**Math.** `$(Wx + b) - \mathrm{mean}(Wx + b) = Wx - \mathrm{mean}(Wx)$`

**Data.**
- bias_cancel.json: .bn_output_max_abs_diff.float32.max_abs_diff_bias10 = 2.5e-6 (float64: 1.8e-15)

### b04  (~16 s, hold 16 s)

> A bias adds the same number to every example, exactly what subtracting the batch mean removes. So its gradient is zero, up to rounding: after a thousand steps it's still ten. Beta does that job now, after the normalization.

**Visual.** The bias vector b (WEIGHT) greys out; a GRAD arrow into it shrinks to nothing beside the readout 'bias gradient ~ 8e-9 (round-off; weight gradients ~ 1e-2)'. A step counter runs 0 -> 1,000: 'b = 10.0' stays frozen while 'max |change in beta| = 0.072' ticks up. Beta in the BN block glows BETA with the label 'the shift lives here now'. Fade to BG inside the beat.

**Data.**
- bias_cancel.json: .grad.bias_abs_max = 8.38e-9, .grad.weight_grad_std = 9.80e-3
- bias_cancel.json: .after_1000_steps.bias_max_abs_change = 0.0, .beta_max_abs_change = 0.0725

---

## 8. The weird side effect
`weird_side_effect`, target 64 s, 151 words

### b01  (~9 s)

> Batch norm buys this stability with a strange side effect: to normalize one example, you need the whole batch's mean and variance.

**Visual.** The x hat formula, with mu_B and sigma^2_B expanding to show their arguments x_1 ... x_32. In the batch_matrix (bn_mechanics.x), thin STAT lines run from row 0 to all 31 other rows.

**Math.** `$\hat{x}_i = \dfrac{x_i - \mu_{\mathcal{B}}(x_1, \ldots, x_{32})}{\sqrt{\sigma^{2}_{\mathcal{B}}(x_1, \ldots, x_{32}) + \epsilon}}$`

**Data.**
- bn_mechanics.json: .x -> the matrix

### b02  (~11 s)

> Remember the context from the very start? The letters A, B, E, from Isabella, which should predict L. Keep that example, but swap out its thirty-one batchmates.

**Visual.** The A, B, E tiles from ch1 return with the tag 'isabella -> l'. A DotPlot in raw (pre-BN) units for layer-1 neuron 69: the example is a bright INK dot with an ACT ring at its fixed raw value x* = -4.16. Batch by batch, 31 MUTED batchmate dots dissolve and a new set rains in, the STAT mean marker and sigma bracket shift, and a readout 'x hat = ...' under the example jumps to that batch's REAL value. schematic_tag on the batchmates only: 'batchmates: illustration'. Recipe for batch b: x_hat_b = (y_b - beta_69) / gamma_69 (real); sigma_b = sqrt(running_var_69) * (1 + 0.08 z_b) and mu_b = x* - x_hat_b * sigma_b (seeded, consistent with the real x hat); batchmates ~ N(mu_b, sigma_b^2).

**Data.**
- jitter.json: .example = {isabella, 'abe' -> 'l'}; .bn_layer1.neurons[0] = 69; .bn_layer1.train_mode[b][0] = y_b for b = 0..49; .bn_layer1.eval[0] = -2.795
- bn_mechanics.json (same trained model): .gamma[69] = 1.456, .beta[69] = -0.2074, .running_mean[69] = -0.2918, .running_var[69] = 4.748 -> x_hat_eval = -1.78, x* = x_hat_eval * sqrt(running_var + 1e-5) + running_mean = -4.16; real x_hat_b ranges -2.76 to -1.12 (std 0.40)

### b03  (~13 s, hold 13 s)

> Its batch norm output moves, its probability of L moves, its loss moves. Same input, same weights, yet its confidence swings from under forty percent to over eighty, depending on its batchmates.

**Visual.** WOW: three stacked live traces scroll right as batches resample, one point per batch (50 batches): (1) layer-1 BN output for neuron 69 (XHAT), (2) p('l') (ACT), (3) loss = -ln p('l') (INK). Each jitters around a dashed RUN line at its eval-mode value (-2.80, 0.69, 0.37). On the number line the highlighted dot's x hat readout leaves a fading smear. On 'forty' and 'eighty', the min and max points of trace (2) flash with labels 0.37 and 0.82. DIM chip: 'top prediction is still l in all 50 batches'. MUTED chip beside trace (2): 'a vivid case, picked for its spread (+-11 pts); a typical example wobbles +-4 pts (median of 300)'.

**Data.**
- jitter.json: .bn_layer1.train_mode[b][0], .p_true_train_mode[b] (min 0.3716, max 0.8197, mean 0.597), loss = -ln(p) (0.20 to 0.99); .argmax_train_mode (all 'l')
- jitter.json: .bn_layer1.eval[0] = -2.795, .p_true_eval = 0.6909 (eval loss 0.370)
- jitter.json: .typical_300_random_examples.median_std_p_true = 0.0411 (p90 0.0841); .p_true_summary.std = 0.1086

### b04  (~10 s)

> Karpathy notes this looks like a bug, but it helps: the jitter is noise, like data augmentation, that makes single examples harder to memorize. A regularizer.

**Visual.** The smear around the highlighted dot becomes a soft cloud labelled 'batch noise -> regularization'. The ch4 paper_card returns small with a callback chip, worded as a paraphrase without quotation marks: 'original paper: a regularizing effect, in some cases removing the need for dropout'. MUTED chip: 'your model: train-dev gap 0.07 with BN vs 0.13 without (one run each; consistent with regularization)'.

**Data.**
- full_training.json: .runs.bn.final_eval_mode = {tr 2.0085, dev 2.0800}; .runs.nobn.final_eval_mode = {tr 1.9599, dev 2.0910} -> gaps 0.07 vs 0.13

### b05  (~10 s)

> The coupling runs backward too: the gradient from one example's loss flows back through the batch mean and variance into all of its batchmates.

**Visual.** From the highlighted example's loss node, GRAD pulses flow back into the STAT 'mean' and 'sqrt' nodes of a small bn_compute_graph, then fan out along 32 GRAD threads into every row of the batch_matrix. Uniform GRAD brightness, no formulas, no magnitudes.

**Data.**
- bn_mechanics.json: .x -> the matrix

### b06  (~8 s)

> That coupling makes batch norm a famous source of subtle bugs, and it's one reason transformers use a different normalizer.

**Visual.** The GRAD threads tangle briefly into a knot labelled 'examples coupled'. Teaser: the STAT column highlight on the batch_matrix tilts a few degrees toward horizontal (foreshadowing ch13), then everything fades to BG inside the beat.

---

## 9. Inference: no batch
`inference`, target 104 s, 246 words

### b01  (~12 s)

> Now the practical problem. Sampling a name feeds in one context, and a batch of one has no useful statistics: each value is its own mean, so x hat is zero.

**Visual.** A single 1x100 row (the real row 0 of the ch5 batch) slides into a BN block. Each column now has one dot, and the STAT mean lands exactly on it; 'x - mu = 0' appears across the row and the output row goes flat (all beta). DANGER label: 'output ignores the input'.

**Math.** `$\mathrm{batch\ of\ 1} \;\Rightarrow\; x - \mu_{\mathcal{B}} = 0$`

**Data.**
- bn_mechanics.json: .x[0] (100 values, '..s'->'h') and .beta[100] (the flat output)

### b02  (~4 s)

> In training mode, PyTorch won't even let you try.

**Visual.** A mono error panel with a DANGER border slides up: 'ValueError: Expected more than 1 value per channel when training, got input size torch.Size([1, 100])'.

**Data.**
- jitter.json: .batch_size_1_train_mode_error

### b03  (~10 s)

> At inference you want fixed numbers: each neuron's mean and variance over the whole training set. Karpathy's first fix computes exactly that, once, after training.

**Visual.** The 182,625-row training set streams through layer 1 as a tall translucent column of rows. For neuron 28 a marker settles into a dashed INK line labelled 'training-set mean' (calibrated statistics are dashed INK everywhere in this chapter).

**Data.**
- running_stats.json: .neurons[3] = 28; .true.mean[k][3] (every 50 steps; 1.52 at step 10,000) -> the dashed line

### b04  (~10 s, hold 12 s)

> His second fix is neater, and it's what PyTorch does: keep an exponential moving average, nudged a little toward the current batch on every training step.

**Visual.** WOW: a time-series panel for neuron 28's mean. STAT dots = per-step batch means. A RUN line starts at 0 (PyTorch's initial running_mean) and chases them: the first 20 steps one at a time (about 0.25 s each, each step drawn as the line moving a tenth of the way to the new dot), then a sweep 20 -> 10,000 over a broken x-axis. It is close within a few dozen steps (0.84 vs 0.96 at step 30) and follows the dashed INK training-set mean, which itself drifts (0.96 -> 1.52) as the weights learn. The variance formula's 32/31 factor is drawn MUTED for now.

**Math.** `$\mu_{\mathrm{run}} \leftarrow (1 - m)\,\mu_{\mathrm{run}} + m\,\mu_{\mathcal{B}}$` · `$\sigma^{2}_{\mathrm{run}} \leftarrow (1 - m)\,\sigma^{2}_{\mathrm{run}} + m\,\dfrac{32}{31}\,\sigma^{2}_{\mathcal{B}}$`

**Data.**
- running_stats.json: .series.steps (every step 0..200, then every 10), .series.batch_mean[k][3], .series['running_mean_m0.1'][k][3] (0.84 at step 30, 1.54 at 10k), .true.steps / .true.mean[k][3]

### b05  (~10 s)

> PyTorch's momentum is zero point one: each batch gets a tenth of the vote, the reverse of optimizer momentum. And it stores the unbiased variance.

**Visual.** vote_bar motif: 90% RUN (history) / 10% STAT (new batch), labelled 'm = 0.1'. Beside it, a MUTED chip 'SGD momentum 0.9 = weight on the past' with a small reversing arrow. On 'unbiased', the ch5 chip 'training: biased, divide by 32' returns beside its twin 'running_var: unbiased, divide by 31', and the 32/31 factor in b04's formula lights up. A small inset plots neuron 28's running_var (RUN) against the batch variances (STAT dots).

**Math.** `$m = 0.1$` · `$\dfrac{1}{31}\sum_{i=1}^{32}\left(x_i - \mu_{\mathcal{B}}\right)^{2}$`

**Data.**
- running_stats.json: .series.batch_var_unbiased[k][3], .series['running_var_m0.1'][k][3] (2.03 at 10k vs true 2.03); .checks.manual_ema_unbiased_matches_pytorch_var = 1.9e-6

### b06  (~14 s, hold 13 s)

> Karpathy's hand-written version used zero point zero zero one: slower to lock on, steadier once it has. And in your model, running averages and exact calibration give the same validation loss, two point zero eight.

**Visual.** A second, dimmer RUN line for m = 0.001 overlays the b04 panel: smooth, far behind early (0.17 at step 200 vs true 0.95), converging after about 2-3k steps. MUTED chips: 'dev loss at step 500: 2.531 (m=0.1) vs 2.574 (m=0.001)' and 'end of run, median |error| of the mean: 0.053 vs 0.028'. MUTED footnote: 'his version tracked std; PyTorch tracks var'. Then two end bars: validation loss with running stats 2.080 (RUN) and with calibrated stats 2.079 (dashed INK).

**Math.** `$m = 0.001$`

**Data.**
- running_stats.json: .series['running_mean_m0.001'][k][3]; .dev_loss_checkpoints[0] (step 500: 2.5308 / 2.5736 / 2.5285); .end_of_run_error_vs_true_all100 (0.0534 vs 0.0278)
- full_training.json: .runs.bn.final_eval_mode.dev = 2.0800, .runs.bn.final_calibrated_stats.dev = 2.0785

### b07  (~12 s)

> Switching is one line. Model dot train uses batch statistics and updates the running ones; model dot eval uses the frozen averages, so every example gets one deterministic answer.

**Visual.** A large TrainEvalSwitch wired into the BN block, with mono labels 'model.train()' / 'model.eval()'. On train, wires come from the live STAT mu_B, sigma_B; flip to eval (TrainEvalSwitch.flip) and they come from the stored RUN running_mean, running_var, while the ch8 jitter traces (shown small) go flat onto their dashed eval lines.

**Data.**
- jitter.json: .p_true_train_mode, .p_true_eval (reuse ch8 traces)

### b08  (~5 s)

> Forget eval, and predictions quietly depend on the rest of the batch.

**Visual.** The switch flips back to train on its own with a DANGER highlight and the small traces start jittering again. Once the traces jitter again, a mono chip 'with torch.no_grad(): model(Xdev)' appears, and a RUN arrow writes into the running_mean buffer with a DANGER tag 'still updated in train mode'.

**Data.**
- jitter.json (reuse traces)

### b09  (~12 s)

> Gamma and beta are parameters, trained by the optimizer. The running mean and variance are buffers: saved in the state dict, written by the forward pass, never by gradients.

**Visual.** drawers motif: 'model.parameters()' holds the embedding, the W matrices, gamma (GAMMA) and beta (BETA), each with a GRAD arrow. 'buffers (state_dict only)' holds running_mean, running_var and num_batches_tracked (RUN), with no gradient arrows, just a forward-pass arrow writing into them.

### b10  (~10 s)

> That's why your notebook counts forty-seven thousand and twenty-four parameters: one thousand and fifty-four are gammas and betas, and the buffers aren't counted at all.

**Visual.** The notebook's printed '47024' breaks into three stacked blocks: embedding 270 (WEIGHT), linear weights 45,700 (WEIGHT), gammas and betas 1,054 (GAMMA/BETA stripes). The buffers drawer sits beside them tagged '0 parameters'. Fade to BG inside the beat.

**Math.** `$270 + 45700 + 1054 = 47024$`

**Data.**
- init_stats.json: .configs['bn_tanh_gain1.667'].n_params = 47024; David's notebook cell 6 printed 47024
- analytic: 27*10 = 270; 30*100 + 4*100*100 + 100*27 = 45,700; 5*2*100 + 2*27 = 1,054

---

## 10. Where it goes
`where_it_goes`, target 49 s, 111 words

### b01  (~12 s)

> So where does it go? In your model, between each linear layer and its tanh: linear, batch norm, nonlinearity, five times, plus one more batch norm on the logits.

**Visual.** The NetworkStrip from ch1 returns with slot 1 already filled (ch4) and slot 6 shown as a BN block (ch6). Slots 2-5 fill with gold BN blocks that snap in with a pulse (NetworkStrip.fill_bn), and brackets group them into five [Linear -> BN -> tanh] blocks plus a final [Linear -> BN] (NetworkStrip.brackets). The MLP __init__ loop code sits faintly behind.

**Data.**
- David's notebook MLP.__init__ (for the faint code)

### b02  (~8 s)

> That's where the original paper put it, right before the nonlinearity, so what enters tanh stays in the Goldilocks zone.

**Visual.** Zoom into one block. Inside the tanh glyph a tanh_rail opens up, with the real BN output distribution of layer 1 (XHAT, std 1.00) sitting in the Goldilocks band.

**Data.**
- init_stats.json: .configs['bn_tanh_gain1.667'].batches['1024'].layers[0].preact.hist_common (fixed [-8, 8], 80 bins; std 1.000)

### b03  (~16 s, hold 17 s)

> Karpathy shows the same pattern in ResNet, a real vision model: convolution, batch norm, ReLU, and like your code, no bias on the convolutions. Here each channel plays the role of a neuron, normalized over the batch and every pixel.

**Visual.** WOW: the block morphs. The Linear column becomes a Conv block (a 3x3 kernel sliding over a small feature-map grid), the tanh glyph morphs into the ReLU hinge, and the BN block stays put. The blocks stack into a ResNet bottleneck: conv1x1 -> BN -> ReLU -> conv3x3 -> BN -> ReLU -> conv1x1 -> BN, plus a skip arrow, then ReLU. A code chip 'nn.Conv2d(..., kernel_size=3, ..., bias=False)' with bias=False boxed by the same HILITE focus_box as ch7. On 'each channel', one channel's slab lights up STAT across a stack of 4 example feature maps; MUTED footnote 'BatchNorm2d: one mean and variance per channel, over batch x height x width'. Diagram only (no data).

**Data.**
- torchvision ResNet Bottleneck layer order (architecture fact, not data)

### b04  (~9 s)

> The recipe: weights, then normalization, then nonlinearity. You'll also see batch norm after the nonlinearity; people still argue about which is better.

**Visual.** A generic template of three outlined slots: [weights] -> [norm] -> [nonlinearity]. Beneath it, a ghost variant with norm after the nonlinearity, MUTED '(also seen)'. Fade to BG inside the beat.

---

## 11. Its effect on training
`effect_on_training`, target 72 s, 171 words

### b01  (~10 s)

> So what does all this buy you? Back to the cold open, where a bad gain wrecked the histograms, and switch batch norm on.

**Visual.** NetworkStrip with all 6 BN blocks ghosted out (bn=False look) and the no-BN, gain-3 horned histograms from ch1 (readouts 41-53%, DANGER). A large pill toggle 'BatchNorm: off -> on' flips; its 'on' state is HILITE, and the BN blocks refill.

**Data.**
- init_stats.json: .configs['nobn_tanh_gain3'].batches['1024'].layers[0..4].act.hist / .sat_pct

### b02  (~13 s, hold 13 s)

> Every layer snaps into the same shape. Sweep the gain from tiny to huge, and the histograms don't move at all: batch norm divides the weight scale right back out. That's scale invariance.

**Visual.** WOW: the horned histograms morph into the same broad, flat-topped shape, about 3% saturated in every layer (readouts DIM). Then the GainDial sweeps 0.5 -> 3 and back: the BN row stays perfectly still while a ghost 'no BN' row underneath goes wild, collapsing at 0.5 and growing horns at 3 (interpolating between its real stops). On 'scale invariance' the term appears as a chip.

**Math.** `$\mathrm{BN}(c\,Wx) = \mathrm{BN}(Wx) \quad \mathrm{for}\ c > 0\ \ (\mathrm{ignoring}\ \epsilon)$`

**Data.**
- init_stats.json: .configs['bn_tanh_gain{0.2,1,1.667,3}'].batches['1024'].layers[0..4].act.hist are identical (act std 0.643, 0.643, 0.638, 0.640, 0.637; sat 2.65, 2.62, 2.90, 2.81, 2.99%) -> the BN row (use one set for every dial value)
- init_stats.json: .configs['nobn_tanh_gain{0.5,1,1.667,3}'] -> the ghost row

### b03  (~6 s)

> And the drift from chapter three? With batch norm, those lines stay flat.

**Visual.** The ch3 % saturated vs step plot returns small: the five no-BN lines climb as before, then the hidden BN lines draw on, flat at 2-3% across all 2,000 steps.

**Data.**
- depth_drift.json: .configs['nobn_tanh_gain1.667'].sat_pct and .configs['bn_tanh_gain1.667'].sat_pct (2.0-3.0% throughout)

### b04  (~11 s)

> The real test is Karpathy's four diagnostic plots, the ones in your notebook: activations forward, gradients backward, gradients on the weights, and update size relative to the weights.

**Visual.** A 2x2 dashboard fills panel by panel in sync with the narration (BN model, gain 5/3): (1) tanh activation histograms per layer (ACT), (2) activation-gradient histograms (GRAD), (3) weight-gradient histograms per Linear (GRAD on a WEIGHT frame), (4) log10 update-to-data ratio vs step for the first 1,000 steps, with a dashed MUTED guide at -3 labelled 'rule of thumb: about -3'. Within each panel the layers use a 5-step lightness ramp of the panel's hue (layer 1 darkest), labelled at the curve ends. Panel 4's curves settle around -2.5, a little above the guide.

**Math.** `$\log_{10}\dfrac{\mathrm{std}(\eta\,\nabla_{W} L)}{\mathrm{std}(W)}$`

**Data.**
- init_stats.json: .configs['bn_tanh_gain1.667'].batches['1024'].layers[0..4].act.hist -> (1); .layers[0..4].act_grad.hist -> (2); .weights[1..5].hist (gradient histograms of lin1..lin5) -> (3)
- update_ratio.json: .runs['bn_tanh_gain1.667_lr0.1'].ratio[t][1..5] (lin1..lin5; t = 0..999) -> (4); .summary_last200 = -2.59, -2.41, -2.46, -2.47, -2.51

### b05  (~14 s, hold 15 s)

> With batch norm, the first two plots look the same at any gain. The last two don't: smaller weights get bigger gradients and relatively bigger updates, so you may still need to retune the learning rate.

**Visual.** Panels 1-3 cycle through gains 0.2, 5/3 and 3 (BN). Panels 1-2 stay identical. Panel 3 keeps its layer-to-layer consistency but, on shared axes, widens as the gain shrinks (grad std about 8x larger at 0.2 than at 5/3); MUTED label 'smaller W, bigger gradient on W'. Panel 4 enlarges: the gain-0.2 curve (highlighted) settles near -1.65, the gain-5/3 curve near -2.5; a dimmer 'retuned' curve (gain 5/3, lr 0.01) sits near -3.7.

**Data.**
- init_stats.json: .configs['bn_tanh_gain{0.2,1.667,3}'].batches['1024'].weights[1..5].hist and .grad_std (lin2: 0.0041, 0.00050, 0.00028); .grad_to_data (lin2: 0.208, 0.0030, 0.00092)
- update_ratio.json: .runs['bn_tanh_gain0.2_lr0.1'] (summary_last200 lin1..lin5 -1.60 to -1.69), .runs['bn_tanh_gain1.667_lr0.1'] (-2.41 to -2.59), .runs['bn_tanh_gain1.667_lr0.01'] (-3.69 to -3.91). There is no gain-3 update-ratio run; panel 4 shows only these three

### b06  (~15 s)

> In your small model, validation loss barely moves, two point zero eight versus two point zero nine, since your init was already good. Batch norm makes init forgiving, not irrelevant; it pays off most in deep nets.

**Visual.** Two end-of-training bars: 'dev loss: BN 2.080 | no BN 2.091 (your model, gain 5/3, 200k steps)'. MUTED note: 'BN: higher train loss (2.009 vs 1.960), lower dev loss'. Then a short line of INK text 'forgiving, not irrelevant' with a HILITE underline sweeping under 'forgiving'. Fade to BG inside the beat.

**Data.**
- full_training.json: .runs.bn.final_eval_mode = {tr 2.0085, dev 2.0800}, .runs.nobn.final_eval_mode = {tr 1.9599, dev 2.0910}

---

## 12. Why it really works
`why_it_works`, target 81 s, 195 words

### b01  (~7 s)

> So why does batch norm work? Here's an honest twist: the original paper's answer was internal covariate shift.

**Visual.** The ch4 paper_card enlarges; the phrase 'Reducing Internal Covariate Shift' in its title lights up HILITE.

### b02  (~12 s)

> As earlier layers learn, the distribution feeding each later layer shifts, so every layer chases a moving target. Pin the mean and variance, and each gets a stable input.

**Visual.** Two Linear blocks: layer 4's tanh output feeds Linear 5. That input histogram (ACT) drifts across the real checkpoints 0 -> 100 -> 500 -> 1,000 -> 2,000 of no-BN training (std 0.66 -> 0.76, saturated 6.2% -> 15.9%), with a dashed outline 'what layer 5 learned to expect' at step 0. Then STAT mu/sigma clamps engage and the histogram switches to the BN run's checkpoints, which barely move (std 0.64 -> 0.66).

**Data.**
- depth_drift.json: .configs['nobn_tanh_gain1.667'].hist_snapshots[step][3] and .act_std[k][3], .sat_pct[k][3]
- depth_drift.json: .configs['bn_tanh_gain1.667'].hist_snapshots[step][3], .act_std[k][3] (0.640 -> 0.655)

### b03  (~9 s)

> The paper reported higher learning rates, less fuss about initialization, a regularizing effect, and the same accuracy in fourteen times fewer training steps.

**Visual.** Four chips pop out of the paper card: 'much higher learning rates', 'less careful init', 'regularizes', 'same accuracy, 14x fewer steps (ImageNet)'.

### b04  (~10 s)

> In twenty eighteen, Santurkar and colleagues tested that story, injecting random noise after every batch norm layer to shift the distributions on every step.

**Visual.** A second paper_card: 'Santurkar, Tsipras, Ilyas & Madry, 2018' / 'How Does Batch Normalization Help Optimization?'. The clamped histogram from b02 gets shaken: random mean and scale noise jolts it on every step (DANGER jitter, schematic_tag 'illustration').

**Data.**
- illustration: the b02 BN histogram with seeded random shift/scale per frame

### b05  (~12 s)

> In their image models, the noisy network trained about as fast as plain batch norm, and much faster than none. By their measure, batch norm didn't even reduce the shift.

**Visual.** Three training-loss curves, schematic only (schematic_tag 'schematic, after Santurkar et al. 2018 (VGG on CIFAR-10)'): no BN (slow, MUTED), BN (ACT), BN + injected noise (DANGER dashed, overlapping BN). Do not use David's model here: in his small MLP, BN does not train faster (see ch11).

**Data.**
- schematic (no data). For the record: full_training.json mean loss over the first 1,000 steps is 2.48 without BN vs 2.62 with BN, so a replication on David's model would not show this effect

### b06  (~17 s, hold 17 s)

> Their explanation: batch norm makes the loss landscape smoother. Like hiking in fog, on a smooth hill the slope under your feet still holds a few strides ahead, so long strides are safe. In math terms, the gradient changes slowly as you move.

**Visual.** WOW (schematic_tag 'schematic'): two landscapes side by side as 2-D contour maps, 8-10 level sets each (Manim ImplicitFunction, or matplotlib contours rendered to PNG). Left 'no BN': f = x^2 + 20 y^2 + 0.4 sin(5x) sin(5y), a jagged ravine. Right 'BN': f = x^2 + 2 y^2, a smooth bowl. A ball (Dot) takes the same long step along the local gradient on both, along a precomputed path: on the left it overshoots and climbs a wall (DANGER), on the right it rolls downhill (ACT). Then, on 'In math terms', the smoothness inequality writes on under the landscapes, with kappa labelled 'how fast the slope can change: smaller = smoother (the paper calls it beta-smoothness)'.

**Math.** `$\|\nabla L(\theta_{1}) - \nabla L(\theta_{2})\| \leq \kappa\,\|\theta_{1} - \theta_{2}\|$`

**Data.**
- schematic: the two toy functions above

### b07  (~11 s)

> Is that the final word? Not quite: it's still debated, probably several effects at once. Nobody disputes that it works, at least for image models with decent batches.

**Visual.** Three overlapping translucent circles: 'smoother landscape', 'higher learning rates', 'batch noise regularizes', with a MUTED label 'still debated' over their intersection. Fade to BG inside the beat.

---

## 13. Beyond BatchNorm
`beyond_batchnorm`, target 70 s, 165 words

### b01  (~8 s)

> It works, but with strings attached: it depends on the batch. So what if we normalized along the other axis?

**Visual.** The batch_matrix returns (bn_mechanics.x) with a STAT vertical bar over column 28, labelled 'batch norm: per feature, across the batch'. A legend appears and stays: 'i: example (row)' down the side, 'j: feature (column)' across the top, in INK.

**Data.**
- bn_mechanics.json: .x (32x100), highlight column 28

### b02  (~16 s, hold 14 s)

> Batch norm takes its statistics down each column, across the batch. Layer norm, from Ba, Kiros and Hinton in twenty sixteen, takes them across each row: one example, all of its features. In a transformer, a row is one token.

**Visual.** WOW: the STAT vertical bar rotates 90 degrees about the matrix centre and settles as a horizontal bar over row 0 ('..s->h'). That row's 100 values drop onto a DotPlot, then get the mean marker, the sigma bracket, the shift and the squeeze: the ch5 choreography, sideways (mean -0.29, std 1.90, so mostly a squeeze). A wave runs down all 32 rows and the rows even out. On 'one token', a DIM tag 'transformer: row = one token's feature vector'.

**Math.** `$\mu = \dfrac{1}{H}\sum_{j=1}^{H} x_j \qquad \sigma^{2} = \dfrac{1}{H}\sum_{j=1}^{H} \left(x_j - \mu\right)^{2}$` · `$\mathrm{LN}(x) = \gamma\,\dfrac{x - \mu}{\sqrt{\sigma^{2} + \epsilon}} + \beta$`

**Data.**
- bn_mechanics.json: .x[0] (100 values) -> row stats computed in-scene with numpy (biased variance, eps 1e-5): mean -0.288, std 1.901; all 32 row means -0.39 to 0.43, row stds 1.60 to 3.02 (H = 100)
- norm_axes.json: .layernorm (8x12 close-up, checked against F.layer_norm) if a close-up is shown

### b03  (~11 s)

> Now each example is normalized on its own: no batchmates, no jitter, no running statistics, and training and inference behave the same. A big reason transformers use it.

**Visual.** The ch8 jitter traces return small and flatten (schematic_tag 'illustration: with layer norm, an example's output cannot depend on its batchmates'). The TrainEvalSwitch from ch9 fades out, no longer needed, and the buffers drawer empties.

**Data.**
- jitter.json: .p_true_train_mode (the trace that flattens)

### b04  (~11 s)

> R M S norm, from Zhang and Sennrich in twenty nineteen, goes further. It skips subtracting the mean, drops beta, and only divides by the root mean square.

**Visual.** On row 0's DotPlot the STAT mean marker fades; the cloud only scales about zero, with no slide. In the formula the '- mu' and '+ beta' terms dissolve. DIM note: 'this row's mean is already near 0 (-0.29), so RMS 1.92 is close to its std 1.90'.

**Math.** `$\mathrm{RMS}(x) = \sqrt{\dfrac{1}{H}\sum_{j=1}^{H} x_j^{2} + \epsilon}$` · `$\mathrm{RMSNorm}(x) = \gamma\,\dfrac{x}{\mathrm{RMS}(x)}$`

**Data.**
- bn_mechanics.json: .x[0] -> RMS computed in-scene = 1.923
- norm_axes.json: .rmsnorm.rms, .rmsnorm.out_row_means (non-zero, e.g. -0.58: no centring) for the close-up

### b05  (~12 s)

> Their bet: re-centering isn't what makes layer norm work, and dropping it saves compute. It's the normalizer in Llama-style models, and in the Month one transformer you're about to build.

**Visual.** A chip: 'comparable quality, 7-64% less running time (Zhang & Sennrich 2019)'. Then a small pre-norm transformer-block glyph, [RMSNorm -> attention] and [RMSNorm -> MLP] with residual arrows, tagged 'your Month 1 transformer (CS336 A1)'.

### b06  (~8 s)

> All three side by side: the same recipe, a different axis, and R M S norm skips the centering.

**Visual.** Three formula cards side by side, each with an 8x12 thumbnail of the matrix showing its axis: a vertical STAT bar for BN, a horizontal bar for LN, a horizontal bar with no mean tick for RMSNorm. The i/j legend stays on all three thumbnails, and the subscripts on mu and sigma (j for BN, i for LN) pulse to show the axis swap. Fade to BG inside the beat.

**Math.** `$\mathrm{BN}:\ y_{ij} = \gamma_j\,\dfrac{x_{ij} - \mu_j}{\sqrt{\sigma_j^{2} + \epsilon}} + \beta_j$` · `$\mathrm{LN}:\ y_{ij} = \gamma_j\,\dfrac{x_{ij} - \mu_i}{\sqrt{\sigma_i^{2} + \epsilon}} + \beta_j$` · `$\mathrm{RMSNorm}:\ y_{ij} = \gamma_j\,\dfrac{x_{ij}}{\sqrt{\dfrac{1}{H}\sum_{k} x_{ik}^{2} + \epsilon}}$`

**Data.**
- norm_axes.json: .x (8x12), .batchnorm.out, .layernorm.out, .rmsnorm.out -> the three thumbnails

---

## 14. Recap
`recap`, target 66 s, 151 words

### b01  (~10 s)

> Let's put it all in one picture. Deep networks compound small scale errors, and tanh punishes them: too narrow is linear, too wide kills gradients.

**Visual.** The composite starts on a fixed grid (14.2 x 8 frame): NetworkStrip(bn=True) across the top at 0.45 scale (y ~ 2.8), and the tanh_rail lower-left at 0.4 with the real BN layer-1 distribution in the Goldilocks band. Only these two are built in this beat, in narration order.

**Data.**
- init_stats.json: .configs['bn_tanh_gain1.667'].batches['1024'].layers[0].preact.hist_common -> rail distribution

### b02  (~13 s, hold 14 s)

> Batch norm standardizes each feature across the batch, and gamma and beta give back control. It makes the preceding bias redundant, adds regularizing noise, and at inference uses running averages stored as buffers.

**Visual.** Insets fade in, each at its phrase (b.at): batch_matrix with the STAT column bar (centre, 0.35), gamma dial and beta slider, a struck-out b, the jitter cloud, the TrainEvalSwitch flipping to eval and the buffers drawer (right, 0.4). Thin INK lines join them to the strip.

**Math.** `$y = \gamma\,\dfrac{x - \mu_{\mathcal{B}}}{\sqrt{\sigma_{\mathcal{B}}^{2} + \epsilon}} + \beta$`

**Data.**
- reuse: bn_mechanics.json .x; jitter.json traces

### b03  (~11 s)

> If an interviewer asks why it works: the original pitch was internal covariate shift, later evidence points to a smoother loss landscape, and honestly, it's still debated.

**Visual.** The composite dims to 30%; the two paper_cards sit side by side above it with an arrow between them and the 'still debated' label from ch12.

### b04  (~18 s, hold 18 s)

> The vocabulary to own: saturation and dead neurons. Kaiming gain. Batch versus running statistics, kept as an exponential moving average. Affine parameters. Parameters versus buffers. Train and eval mode. Scale invariance. Internal covariate shift versus loss landscape smoothness. Layer norm and R M S norm.

**Visual.** The composite returns to full opacity; the BN/LN/RMS axis thumbnails fade in lower-right (0.3) at 'Layer norm'. Vocabulary chips appear one by one in the margins in sync with the narration, each tied by a thin line to the part it names (e.g. 'saturation / dead neurons' -> the DANGER bands on the rail, 'parameters vs buffers' -> the drawers, 'scale invariance' -> a small gain dial, 'layer norm / RMSNorm' -> the thumbnails).

### b05  (~9 s, hold 10 s)

> One piece we skipped on purpose: the backward pass through batch norm. That one's yours to derive. Have fun, backprop ninja.

**Visual.** A small bn_compute_graph reappears in a corner with its backward arrows drawn as empty dashed GRAD outlines, labelled 'your turn'. No formulas. Fade to an end card: 'Batch Normalization' and a sources line: 'Ioffe & Szegedy 2015 | He et al. 2015, 2016 | Ba, Kiros & Hinton 2016 | Santurkar et al. 2018 | Zhang & Sennrich 2019 | Karpathy, makemore part 3'. Hold 2 s.

---
