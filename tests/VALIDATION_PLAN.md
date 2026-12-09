# Portrait validation plan

Use only images for which the tester has permission to process them. Keep the
original files unchanged and save outputs to a separate folder.

| Case | Portrait | What to verify |
|---|---|---|
| A — frontal close-up | One frontal face, visible pores, freckles and a few small blemishes | Skin mask excludes eyes, brows, lips, hair and glasses; small defects are cleaned; freckles remain at default sensitivity; shadows and face volume remain natural. |
| B — group portrait | Two or more faces at different scales; at least one person wears glasses or earrings | Every face is detected and processed independently; no retouch spill onto hair, accessories or background; component-area thresholds scale with each face crop. |
| C — half-turn/profile | One three-quarter or profile face with visible cheek and nose contour | If detector/parser confidence is inadequate, the application reports that the face was not recognized rather than retouching an unsafe region. |

For each case, compare:
1. Original versus processed at 100% zoom.
2. Skin and defect mask overlays.
3. Default settings versus sensitivity 2.0 and 4.5.
4. Smoothing strength 0.6 with texture keep 0.45, then texture keep 0.8.
5. Processing time on the same Windows x64 CPU.

Acceptance checks:
- No visible seams around healed areas.
- No obvious plastic-skin appearance at defaults.
- Pores and fine texture remain visible.
- Facial shading and shape remain unchanged.
- No changes outside the skin mask, except the intentional small inpaint feather.
- Record detector misses, false positives, and elapsed time; do not claim the 10-second target until measured on the target CPU.
