"""Check and render an episode script (prompts/teaching-video.md, sections 11-12).

    python script_tool.py ep01/pilot-script.json ep01/pilot.ipynb ep01/pilot-script.md

What it does, in order:
  1. Code + output check: each beat's `type` (or `paste`) equals the source of the notebook
     cells it lists in `cells` (execution counts), and its `output` equals the last listed
     cell's real text output, character for character. A cell whose output is an image
     (Jupyter shows only the image) is matched by `output_image`: the PNG file must be
     byte-identical to the image in the notebook.
  2. Ledger gate: every id in `uses` is known (OUTLINE.md ledger, kind 'known') or was
     introduced in this beat or an earlier one; every introduced id is in the ledger with
     the same kind; never two NEW concepts in one beat.
  3. Timing (the agreed model): speech at 130 wpm, typing at 15 characters/s, narration
     overlaps typing, so a beat lasts max(speech, typing) + pauses (+1 s for a pasted cell).
     Looking time is NOT added implicitly: it is written into `say` as explicit [pause Ns]
     markers where the viewer looks, so this estimate equals what the renderer inserts.
     Writes `seconds` back.
  4. Pace gates: average wpm <= 115, no textbook wall sentences (> 25 words), new concepts
     <= 1 per 3 min and >= 3 min apart, and a looking gate: every beat that reveals an
     output, an image or a graphic has at least one pause of >= 2 s.
  5. Renders the human-review markdown (SAY / TYPE / OUTPUT / SHOW per beat).
It never edits the notebook.
"""
import base64
import json
import re
import sys
from pathlib import Path

WPM_SPEECH, CHARS_PER_S, PASTE_S, LOOK_MIN_S = 130, 15, 1.0, 2.0
PAUSE = re.compile(r"\[pause (\d+(?:\.\d+)?)s\]")
SERIES = Path(__file__).resolve().parent


def spoken(say):
    return PAUSE.sub(" ", say)


def words(text):
    return re.findall(r"[A-Za-z0-9']+(?:-[A-Za-z0-9']+)*", text)


def sentences(text):
    return [s for s in re.split(r"(?<=[.?!])\s+", spoken(text).strip()) if words(s)]


def ledger():
    rows = {}
    for line in (SERIES / "OUTLINE.md").read_text().splitlines():
        # | `id` | kind | introduced | definition | origin |
        m = re.match(r"\|\s*`([a-z0-9_]+)`\s*\|\s*(known|refresh|new)\s*\|\s*([^|]*)\|\s*([^|]*)\|", line)
        if m:
            rows[m.group(1)] = (m.group(2), m.group(4).strip(), m.group(3).strip())
    return rows


def cell_out(cell):
    parts = []
    for o in cell.get("outputs", []):
        if o.get("output_type") == "stream":
            parts.append("".join(o["text"]))
        elif "data" in o and "image/png" in o["data"]:
            continue                      # Jupyter shows the image, not its text/plain repr
        elif "data" in o and "text/plain" in o["data"]:
            parts.append("".join(o["data"]["text/plain"]))
        elif o.get("output_type") == "error":
            parts.append(f"{o['ename']}: {o['evalue']}")
    return "".join(parts).rstrip("\n")


def cell_png(cell):
    for o in cell.get("outputs", []):
        if "data" in o and "image/png" in o["data"]:
            return base64.b64decode("".join(o["data"]["image/png"]))
    return None


def reveals(b):
    return bool(b.get("output") or b.get("output_image") or b["mode"] in ("graphic", "both"))


def main(script_path, nb_path, md_path):
    script_path, nb_path, md_path = Path(script_path), Path(nb_path), Path(md_path)
    beats = json.loads(script_path.read_text())
    nb = json.loads(nb_path.read_text())
    cells = {c["execution_count"]: c for c in nb["cells"] if c["cell_type"] == "code"}
    led = ledger()
    problems, covered = [], set()

    # 1. code and outputs come from the executed notebook
    for b in beats:
        code = b.get("paste") or b.get("type")
        if b["mode"] != "graphic" and b.get("cells"):
            src = "\n\n".join("".join(cells[n]["source"]) for n in b["cells"])
            if code != src:
                problems.append(f"{b['id']}: typed/pasted code != notebook cells {b['cells']}")
            covered.update(b["cells"])
            last = cells[b["cells"][-1]]
            if b.get("output", "") != cell_out(last):
                problems.append(f"{b['id']}: output != notebook cell {b['cells'][-1]}")
            png = cell_png(last)
            if png is not None or b.get("output_image"):
                img = nb_path.parent / b.get("output_image", "")
                if png is None or not b.get("output_image") or not img.is_file() or img.read_bytes() != png:
                    problems.append(f"{b['id']}: output_image != image of notebook cell {b['cells'][-1]}")
        elif code:
            problems.append(f"{b['id']}: has code but no notebook cells")
    missing = sorted(set(cells) - covered)
    if missing:
        problems.append(f"notebook cells never shown in a notebook beat: {missing}")

    # 2. ledger gate
    known = {k for k, row in led.items() if row[0] == "known"}
    introduced = set()
    for b in beats:
        new_here = [c for c in b["introduces"] if c["kind"] == "new"]
        if len(new_here) > 1:
            problems.append(f"{b['id']}: {len(new_here)} new concepts in one beat")
        for c in b["introduces"]:
            if c["id"] not in led:
                problems.append(f"{b['id']}: introduces '{c['id']}', not in the OUTLINE ledger")
            elif led[c["id"]][0] != c["kind"]:
                problems.append(f"{b['id']}: '{c['id']}' kind {c['kind']} != ledger {led[c['id']][0]}")
            introduced.add(c["id"])
        for u in b["uses"]:
            if u not in known and u not in introduced:
                problems.append(f"{b['id']}: uses '{u}' before it is introduced")

    # 3. timing
    t, new_at = 0.0, []
    for b in beats:
        n_words = len(words(spoken(b["say"])))
        speech = n_words * 60 / WPM_SPEECH
        typing = len((b.get("type") or "").replace("\n", "")) / CHARS_PER_S
        pauses = sum(float(p) for p in PAUSE.findall(b["say"]))
        paste = PASTE_S if b.get("paste") else 0.0
        b["seconds"] = round(max(speech, typing) + pauses + paste, 1)
        b["_t"] = dict(start=t, words=n_words, speech=speech, typing=typing, pauses=pauses,
                       paste=paste, max_sentence=max((len(words(s)) for s in sentences(b["say"])), default=0))
        new_at += [(t, c["id"]) for c in b["introduces"] if c["kind"] == "new"]
        t += b["seconds"]
    total_s = t
    total_words = sum(b["_t"]["words"] for b in beats)
    avg_wpm = total_words / (total_s / 60)
    max_sent = max(b["_t"]["max_sentence"] for b in beats)

    # 4. pace gates
    if avg_wpm > 115:
        problems.append(f"average {avg_wpm:.0f} wpm > 115")
    for b in beats:
        for s in sentences(b["say"]):
            if len(words(s)) > 25:
                problems.append(f"{b['id']}: sentence of {len(words(s))} words: {s!r}")
    if len(new_at) / (total_s / 60) > 1 / 3 and len(new_at) > 1:
        problems.append(f"{len(new_at)} new concepts in {total_s / 60:.1f} min (> 1 per 3 min)")
    for (t1, a), (t2, c) in zip(new_at, new_at[1:]):
        if t2 - t1 < 180:
            problems.append(f"new concepts '{a}' and '{c}' only {t2 - t1:.0f} s apart")
    for b in beats:
        if reveals(b) and not any(float(p) >= LOOK_MIN_S for p in PAUSE.findall(b["say"])):
            problems.append(f"{b['id']}: reveals an output or graphic but has no look pause of >= {LOOK_MIN_S:.0f} s")

    # write seconds back (fixed field order, no private keys)
    order = ["id", "mode", "cells", "say", "type", "paste", "output", "output_image", "show", "introduces", "uses",
             "seconds"]
    clean = [{k: b[k] for k in order if k in b} for b in beats]
    script_path.write_text(json.dumps(clean, indent=2, ensure_ascii=False) + "\n")

    stats = dict(total_s=total_s, total_words=total_words, avg_wpm=avg_wpm, max_sentence=max_sent,
                 new=[c for _, c in new_at],
                 refresh=[c["id"] for b in beats for c in b["introduces"] if c["kind"] == "refresh"],
                 problems=problems)
    md_path.write_text(render(beats, stats, led, nb_path.name))
    print(json.dumps({k: v for k, v in stats.items()}, indent=1, default=str))
    return 1 if problems else 0


def mmss(s):
    return f"{int(s // 60)}:{int(round(s % 60)):02d}"


def render(beats, st, led, nb_name):
    head = json.loads((SERIES / "ep01" / "pilot-header.json").read_text())
    out = [f"# {head['title']}", "", head["covers"], "",
           "| | |", "|---|---|",
           f"| Length (estimated) | **{mmss(st['total_s'])}** ({st['total_s']:.0f} s) |",
           f"| Spoken words | {st['total_words']} |",
           f"| Average rate | **{st['avg_wpm']:.0f} wpm** (gate: 115), speech itself at {WPM_SPEECH} wpm |",
           f"| Longest sentence | {st['max_sentence']} words (gate: 25) |",
           f"| New concepts | {', '.join('`'+c+'`' for c in st['new']) or 'none'} |",
           f"| Refreshed | {', '.join('`'+c+'`' for c in st['refresh']) or 'none'} |",
           f"| Companion notebook | `{nb_name}` (executed; every TYPE and OUTPUT below is copied from it) |",
           f"| Gates | {'all pass' if not st['problems'] else '; '.join(st['problems'])} |",
           "", head["timing_note"], ""]
    if head.get("notes"):
        out += [f"- {n}" for n in head["notes"]] + [""]
    out += ["The concepts this pilot introduces:", ""]
    for c in st["new"] + st["refresh"]:
        out.append(f"- `{c}` ({led[c][0]}): {led[c][1]}")
    out += ["", "---", ""]
    for b in beats:
        t = b["_t"]
        intro = ", ".join(f"`{c['id']}` ({c['kind']})" for c in b["introduces"]) or "none"
        uses = ", ".join(f"`{u}`" for u in b["uses"]) or "none"
        out += [f"## {b['id']} · {b['mode']} · {mmss(t['start'])} · {b['seconds']} s", "",
                f"*introduces:* {intro} · *uses:* {uses}  ",
                f"*timing:* speech {t['speech']:.1f} s ({t['words']} words), typing {t['typing']:.1f} s, "
                f"pauses {t['pauses']:.0f} s (looking included)" + (", paste 1 s" if t["paste"] else ""), "",
                "**SAY:**", "", "> " + b["say"], ""]
        if b.get("paste"):
            out += ["**TYPE:** nothing typed. **PASTED** (the cells appear at once):", "", "```python", b["paste"], "```", ""]
        elif b.get("type"):
            out += ["**TYPE:**", "", "```python", b["type"], "```", ""]
        if b.get("output"):
            out += ["**OUTPUT:**", "", "```text", b["output"], "```", ""]
        if b.get("output_image"):
            out += ["**OUTPUT:** (an image; Jupyter shows only the figure)", "",
                    f"![real output of this cell]({b['output_image']})", ""]
        out += ["**SHOW:** " + b["show"], "", "---", ""]
    return "\n".join(out)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
