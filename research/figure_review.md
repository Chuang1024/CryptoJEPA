# Figure 1 & Figure 2 review (issues and suggestions only)

**Scope.** This is a review of the two TikZ figures in the CryptoJEPA paper, based on the
rendered PDF (page 7 for Figure 1, page 14 for Figure 2; 95 dpi renders saved as
`figure_review_fig1_page7.png` and `figure_review_fig2_page14.png`) and on the TikZ source
(`paper/sections/03_background.tex`, lines 106–146; `paper/sections/06_fhe_engine.tex`,
lines 118–164). **No TikZ code, node text, coordinates, colours or captions of the
figures were changed** in this pass; the only figure-adjacent edit was the word
"standardisation" → "standardization" in the Figure 1 caption (caption text, not the
graphic). All items below are recommendations for the author to apply manually.

Severity: **H** = visible defect / likely reviewer comment; **M** = readability or
professionalism issue; **L** = polish.

---

## Figure 1 — System overview (page 7)

![Figure 1 as rendered on page 7](figure_review_fig1_page7.png)

### Issues found

1. **H — Floating annotation above the server.**
   The orange label "evaluates on ciphertexts only; never decrypts; sees $B$ and recipe"
   is a free-floating node above the server column (`above=0.35cm of server`). It is not
   attached to any box, sits partly outside the figure's implied rectangle, and uses a
   different colour/weight from every other label. It reads like a caption fragment.
   It also introduces $B$ without a definition in the figure.
2. **H — Return-path label and action-encoder formula crowd each other.**
   The formula $u_t = W_z z_t + W_a a_t + b_u$ is a long second line inside the action
   encoder box and nearly touches the right border of that box. The return arrow
   (`pred.east -- ++(0.55,0) |- (dec.east)`) runs vertically at that same x-position, and
   its `1.05 MB` label is placed at `pos=0.72`, i.e. precisely beside the formula and the
   action/predictor gap. At print size the formula, the arrow line and the `1.05 MB`
   label almost merge.
3. **H — Upload/download labels are not clearly attached to their arrows.**
   `Enc(x), Enc(a)` / `60.83 MB` sits above the short horizontal upload arrow, touching
   the server's left edge; `Enc(ẑ)` / `1.05 MB` is below the return path near the middle
   of the action box. A reader can infer direction, but there is no explicit
   "upload" / "download" wording and no white background behind the labels; labels should
   not be able to collide with boxes/arrows.
4. **M — Overall density and line breaking.**
   The figure is packed into roughly 0.75 of the text width while carrying four client
   lines, three server boxes with 2–3 lines each, and a five-line offline-teacher box.
   Examples of awkward breaks: "plain-text" is hyphenated inside the teacher box;
   "official LeWorldModel ViT-tiny (18.03M); 32→224 upsample; 192→64 random projection;
   unit-RMS targets for frames 0,1,2" is a 4-line block; "standardise" (British) is used
   while the caption and body text now use "standardization".
5. **M — Offline teacher box and arrow: styling and semantics.**
   The dashed green box is visually distinct (good), but it is the only dashed box, and
   the dashed arrow labelled "training targets" leaves the teacher to the left, then runs
   underneath the predictor and up the far-left margin to the client's *preprocessing*
   box. This makes it look as if training targets flow into the client inference path.
   In reality the teacher labels are used only offline to train the client-side model
   (and are not part of the inference transcript).
6. **L — Return arrow routing.**
   The return arrow leaves the predictor on the right, loops around the server column and
   enters the client's decrypt box from the right. It works, but the long loop passes
   close to both the top annotation and the "1.05 MB" label; a dedicated "download" line
   below the boxes (mirroring the upload arrow) would be easier to parse.
7. **L — Notation consistency.**
   The figure uses `\hat z` (three places) while the body now uses `\hat{z}`; "CLS" is
   plain text rather than the `\mathrm{CLS}` used in equations. Cosmetic only.
8. **L — Missing explicit definitions on-figure.**
   $B$, "recipe", "$sk$", "eval keys" are used on-figure without a legend; $sk$ is
   standard, $B$ and "recipe" are defined only later in the text. Either spell out
   "batch size $B$ / recipe" or keep $B$ out of the top annotation.

### Suggested improvements (author to apply)

- **Move the server annotation into the server header** (e.g. a second line in the
  server box: "evaluates on ciphertexts only; never decrypts") or put it as a
  footnote-style line directly under the server column with a thin rule. Avoid free-
  floating text; do not introduce $B$ here (or write "$B$ candidates").
- **Remove the action-conditioning formula from the figure** (Equation (6) already states
  it) or move it to a separate line at smaller size and shrink the action box text;
  alternatively widen the server boxes so the formula has clear margin. The figure's job
  is data flow, not equations.
- **Give every arrow label a white background** (`fill=white, inner sep=1.5pt`) and move
  labels away from box borders. Suggested: put "Upload: $\mathrm{Enc}(x),\mathrm{Enc}(a)$
  (60.83 MB)" above the upload arrow, and "Download: $\mathrm{Enc}(\hat z)$ (1.05 MB)" on
  the horizontal part of the return path, close to the client. Use non-breaking spaces
  before MB.
- **Increase figure size and vertical whitespace**: target 0.9–1.0 `\textwidth`; raise
  minimum font to 7–8 pt; split the teacher description into two short lines
  ("official LeWorldModel ViT-tiny (18.03M)"; "32→224 upsample; 192→64 projection;
  unit-RMS targets for frames 0,1,2"); use "plaintext" (no hyphen).
- **Separate the offline part visually**: add a light shaded panel or a labelled
  sub-heading "Offline (training only; not part of the encrypted inference graph)" behind
  the teacher and the target arrow; label the arrow "training targets (offline only)".
  Terminate the arrow at a small "training" node or at the client model box, not at the
  inference preprocessing box, or state explicitly in the caption that this arrow is
  offline. Apply one consistent dashed style to all offline elements.
- **Add a tiny legend / definitions**: `$sk$ = secret key`, "eval keys = evaluation
  keys", "recipe ∈ {Naive, Reuse, Packed}". A one-line legend under the figure would
  also let the top annotation be removed.
- **Fix "standardise" → "standardize"** and `\hat z` → `\hat{z}` when editing the TikZ
  source.
- **Caption**: already accurate; consider adding "orange = server, blue = client,
  green = offline teacher" only if the legend is not in the graphic. Do not duplicate
  on-figure explanations in the caption if the on-figure text is reduced.

---

## Figure 2 — Slot layout (page 14)

![Figure 2 as rendered on page 14](figure_review_fig2_page14.png)

### Issues found

1. **H — Overlapping/too-close labels between the two rows.**
   The top strip's block label `blocks 0--16` is placed at `(8.5, 3.0)`, only 0.05 cm
   below the top bar, while the middle strip's caption "Packed predictor layout: 32
   candidates × 3 blocks = 96 blocks (75%)" is placed at `(64, 2.52)` above the middle
   bar. In the rendered PDF the two labels sit on adjacent baselines and appear to
   collide; `blocks 0--16` also touches the bar's lower border. The label
   "Packed predictor layout: ..." is long enough to reach over the left part of the
   figure where `blocks 0--16` sits.
2. **H — Bottom candidate-detail text crowds the cells and runs far right.**
   The three-cell sketch ends at x = 4.6 cm (inside a 1 cm/unit scope), and the legend
   text starts at x = 4.8 cm on the same baseline as the cell labels. The second line
   ("block 3b+1: z1, action a1, **output prediction** of target 2; block 3b+2: zero pad")
   is a long sentence that extends to the figure's right edge and visually collides with
   the cells / other row elements. The cells themselves contain "z0 / token 0",
   "z1 / token 1", "pad", while the same information is repeated in the adjacent text.
3. **H — Weak visual link between the 96-cell strip and the candidate-0 detail.**
   The first three cells are outlined more thickly (`draw[orange!60!black,thick]` around
   blocks 0–2), and "candidate 0" is labelled below the middle strip at the far left,
   but there is no zoom arrow/connector, no "candidate 0 = blocks 0–2" callout, and the
   detail row is a detached sketch. A reader has to infer that the bottom row is an
   expansion of the first three cells of the strip.
4. **M — Label and line sizes are too small / thin.**
   The whole figure is drawn at `font=\scriptsize` with `x=0.1cm` per block; the 96
   individual cells are ~3 mm wide on paper and their `very thin` grid lines blur at
   normal print/zoom. Labels such as `blocks 33--49`, `blocks 0--16`, `unused 96--127`
   and the bottom sentences are hard to read in the rendered page. "blocks 0–16" and
   "blocks 33–49" also use the label style only for the frame blocks; pads and unused
   blocks have no block ranges.
5. **M — Colour semantics not explained and weak in grayscale.**
   Frame 0 is `blue!16`, frame 1 is `blue!28` (different shades with no explanation),
   pads are `gray!12`, unused blocks are white, the candidate strip is `orange!18`, and
   candidate cells are `orange!32` / `orange!20` / `gray!15`. In grayscale, frame 0 and
   pad are close in lightness; unused white vs. background white relies on borders; the
   frame/pad/unused distinction and the candidate `z0`/`z1`/`pad` distinction rely on
   colour. There is no legend for "frame token / zero pad / unused zero / candidate
   z0 / z1 / pad".
6. **M — Inconsistent wording for unused blocks.**
   Top strip: `unused 66--127 (zero)`; middle strip: `unused 96--127`. Use one format
   (e.g. `unused (zero) 66–127` and `unused (zero) 96–127`), and note in the caption or
   text why the ranges differ (encoder leaves 62 blocks unused; packed predictor leaves
   32).
7. **M — Caption and figure repeat the same explanation.**
   The caption repeats the replication/block mapping ("context latents are replicated
   to blocks 3b, 3b+1, ... block 3b+2 is zero padding"), while the same sentences also
   sit inside the drawing next to candidate 0. Once the in-figure text is reduced, the
   caption can carry the explanation.
8. **L — Uneven vertical rhythm.**
   Gaps between the top strip, middle strip and candidate detail are 0.55 cm, 0.63 cm
   (label) and ~0.3 cm; row heights are 0.55 cm for top/middle, 0.55 cm for cells. The
   rows feel compressed at the top and stretched at the bottom. Add explicit row
   headings on the left ("Encoder", "Packed predictor", "candidate b detail") or use
   consistent 0.35–0.45 cm gaps and clear sub-captions.
9. **L — Figure width.** The figure occupies about 5.5–6 in (less than full text width);
   widening it to `\textwidth` (or at least 0.9 `\textwidth`) would immediately give
   labels more room.
10. **L — Candidate block correspondence in text.** The middle strip says
    "candidate $b$ at blocks $3b,3b+1,3b+2$" in the middle of the strip; the bottom row
    uses "block 3b" / "block 3b+1" / "block 3b+2". Add an explicit "zoom: candidate 0
    (b = 0)" label and show the 3-block periodicity (e.g. tick marks or subtle shading
    every 3 blocks) so the stride-3 claim is visible.

### Suggested improvements (author to apply)

- **Rebuild vertical layout with generous spacing**: move the top strip up and the
  middle strip down so there is at least 0.5–0.7 cm clear space between the top bar's
  lower edge and the middle-strip heading; place the "Packed predictor layout: ..."
  heading left-aligned above the strip (or under it), not centered on the same baseline
  as the top strip's block labels.
- **Replace the individual 96-cell strip with 32 groups of 3 blocks** (or keep 96 cells
  but draw heavier group separators every 3 blocks and a tick every 8/16 blocks). This
  makes `3b, 3b+1, 3b+2` structural rather than only textual, and reduces line clutter.
- **Move the long explanation out of the drawing**: keep only short labels in the cells
  (`z0`, `z1`, `pad`) and put the mapping ("block 3b carries z0 and action a0, ...")
  in the caption or as a two-line note centred below the figure. If kept in the figure,
  constrain it with `text width=...` and left alignment, and start it at least 0.5 cm
  right of the last cell.
- **Add a zoom connector**: a dashed wedge/arrow from the first three cells of the
  middle strip to the candidate-0 detail row, labelled "candidate 0 = blocks 0–2
  (zoomed)". This directly answers the main correspondence question.
- **Increase font sizes to at least 7–8 pt** for all labels; increase figure height and
  width; make grid lines for cells at least `thin` (or `semithick` for group
  boundaries); avoid `\scriptsize` for explanatory sentences.
- **Add a compact legend** (e.g. a row of swatches: frame token, zero pad, unused zero,
  candidate z0/z1/pad, with patterns or labels) and make the colours distinguishable in
  grayscale: use one blue for both frames (or label "frame 0/1" with two tones plus a
  legend), hatch/gray patterns for padding, and a stronger outline for candidate blocks;
  rely on text + pattern, not colour alone.
- **Unify "unused" labels** to `unused (zero) 66–127` / `unused (zero) 96–127`, and
  consider showing the encoder's unused range consistently with the packed predictor's.
- **Caption**: keep the current caption as the primary explanation; remove duplicated
  long sentences from inside the graphic; add one sentence on how to read the stride-3
  grouping if a legend is added. The caption's "block widths schematic" note is good.
- **Optional**: label rows on the left ("Encoder layout (2 frames)", "Packed predictor
  (B_max = 32)", "candidate b detail") to make the three-level structure explicit.

---

## What was *not* changed and why

- No TikZ source, node text, coordinates, colours, line widths, fonts, captions or
  labels of either figure were modified in this pass; the author asked for a review
  only. In particular, "standardise" in the Figure 1 client box and `\hat z` in Figure 1
  remain as-is and are flagged above for manual correction.
- Figure numbering is unchanged (Figure 1 = system overview, Figure 2 = slot layout).
- The paper's main-text claims, numbers and conclusions are unaffected by these
  suggestions; implementing them requires re-checking only the caption/legend wording
  and the rendered page width.
