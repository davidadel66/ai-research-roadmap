# Changes to the episode 1 pilot

## Revision 2 (2026-12-17): after the slow-learner, pace-tone and accuracy reviews

The pilot grew from 14 to 19 beats and from 5:55 to 8:53 (97 wpm). About 40 s of that is looking time
that was there before but hidden in the tool (now written as pauses). The rest is setup explanation the
slow-learner review asked for. Nothing was sped up. All gates pass: average 97 wpm, longest sentence
15 words, 2 new concepts (`minibatch` at 1:20, `saturation` at 6:36).

**Notebook (`pilot.ipynb`, re-executed; every TYPE and OUTPUT re-copied from it)**
- The setup is now 4 cells. Imports are pasted. The weights, the minibatch (with `emb.shape` -> (32, 3, 10)) and the hidden line are typed, one beat each.
- The hidden line is written the way David's part 2 wrote it: `hpreact = emb.view(32, 30) @ W1 + b1`, then `h = torch.tanh(hpreact)`. b17 types only `hpreact[0, :8]`. The values are unchanged.
- Even sums: `[1, 2, 3, 4, 5]`. The diff is `0.2024, 0.0310, 0.0043, 0.0006`, so every gap is one step of one.
- The dots are drawn with `plt.plot(sums, torch.tanh(sums), 'o')`, which takes ACT from the style's colour cycle. That removes `color='C1', zorder=3`. `figures/tanh-plot.png` was re-saved from the run.
- There is a closing markdown cell, "Notes for running along", which is not shown in the video. It says to run top to bottom once, and explains why the split never changes (this answers David's "training shape" question).
- `makemore_data.py` looks for `names.txt` next to itself first, so a shipped folder works.

**Script**
- b01: opens on a question ("what do the numbers inside it look like?") and plants "before it has learned anything".
- b02-b05: every setup line is explained as it appears. C, W1 and b1 are "fresh random numbers... the network at step zero". `minibatch` is introduced. 30 = three letters x ten. "Run the cells top to bottom once" covers the reproducibility trap. `tanh` is only forward-referenced here.
- b06: adds a prediction and "none of them goes past one".
- b07: the question now matches what the pilot answers ("why are they pressed against one and minus one?" first, "is it a problem?" later). The broken "follow one back" promise is gone.
- b08 (new): each of the eight numbers comes from a different neuron, one per column of h, and each reads all 30 numbers. This fixes "ours gets three", which taught the wrong count.
- b09: the toy neuron is flagged as made-up, "three inputs instead of thirty".
- b10: "Pause the video if you like" and a 4 s pause.
- b11: says "short for hyperbolic tangent", "that's why our eight numbers never went past one", and asks "bigger or smaller?" instead of a value.
- b12-b13: even steps. The four gaps are named, and the pilot reads the first and last.
- b14: line 3 is explained. The image output is stored as `output_image`, not the `<Figure ...>` text.
- b15: opens on 3 s of silence while the nudge bars grow, cuts the repeated sentence, gives the naming line 2 s, and adds "where the flat part starts is our choice".
- b16 (new): the bridge. The setup line does what the toy neuron did, for a hundred neurons at once, with colour flashes on `@ W1`, `+ b1` and `hpreact`.
- b17: "big sums, or small ones?" instead of asking for numbers.
- b18: both off-axis sums (11.5, 6.1) are clamped.
- b19: the recap covers negative sums ("a sum far from zero, either way"), answers question 1 and opens question 2.
- Every run uses the cue "Let's run it." followed by an explicit look pause of at least 2 s.

**`script_tool.py`**
- Looking time is no longer added behind the scenes (3 s per output). It must be written in `say`, and a look gate checks for a pause of at least 2 s on every beat that reveals something.
- `output_image` is checked byte for byte against the notebook's PNG.
- The header renders a `notes` list (run cue, TTS, the real-wpm check after the render).

**Not applied (low severity, would add words):** the tiny 2 x 3 `.sum(0)` demo; the outline's pause-and-try uses an on-screen hint instead. Kokoro's pronunciation of 'tanh' was already handled by `lexicon.json` ('tanch').

## Revision 3 (2026-12-17): pilot length gate

Gate failure: "pilot length 8.9 min (target 4.5-6)". Fix: the pilot is now the **first 12 beats** of
idea 1, not all 19. It runs **5:40** (340 s, 560 words, 99 wpm, longest sentence 15 words), with one
new concept (`minibatch` at 1:20) and two refreshes (`neuron`, `tanh`). All `script_tool.py` gates pass.

**Why cut the scope, not the words.** The outline's rule is "cut or moved, never sped up". Squeezing all
19 beats into 6 minutes would have meant dropping about a third of the words and most of the pauses,
which undoes the slow-learner and pace fixes. The density gate also rules it out: 2 new concepts need
at least 6:00, so any pilot under 6 minutes can hold only one. `saturation` (b15) is the one that moves out.

**What changed**
- `pilot-script.json`: b01-b12 only. Their SAY, TYPE, OUTPUT, ledger and timings are byte-identical to
  revision 2. b12's SHOW gains one direction: the pilot ends on the "bunch up near one" bracket, then cut to black.
- `after-pilot.json` (new): b13-b19 unchanged (measure the gaps, the tanh plot, naming saturation, the
  bridge to `hpreact`, the eight dots, the recap), 3:13, starting at 5:40. They stay in the episode, just
  outside the pilot. Not gated yet: their cells were removed from the pilot notebook, so the full
  episode notebook must add them back and re-check the outputs. `figures/tanh-plot.png` is kept for b14.
- `pilot.ipynb`: the cells for diff, the plot and `hpreact[0, :8]` (and the "Back to our network"
  heading) were removed. Re-executed with the repo env. Cells 1-9 print the same outputs as before, and
  every TYPE and OUTPUT still matches them.
- `pilot-header.json` / `pilot-script.md`: new title ("the first ~6 minutes") and scope text. The stats
  were re-rendered by `script_tool.py`.
- `OUTLINE.md`: a revision 3 note; idea 1 says the pilot is b01-b12; saturation's ledger row reads
  "b15 (6:36), right after the pilot"; idea 2 opens on "idea 1's last line (b19)"; the density note now says the
  pilot has 1 new concept in 5:40. The episode timeline is unchanged (idea 1 still 0:00-8:53).

**Trade-off for the reviewer.** The pilot ends on the observation, not the naming: the viewer sees the
outputs bunch up near one, and "saturated" is said about a minute later (b15 starts at 6:36). The pilot keeps the opening question,
the typed setup, four predict-run-look moments (b06, b10, b11, b12), both schematics and the two refreshes. It does not
show the matplotlib plot or the graphic growing out of it. If David wants those in the render, the
pilot could run to b14 (6:36), but that fails the 6-minute target.
