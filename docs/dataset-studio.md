# Dataset Studio

Use a normal 3×3 and a webcam. The recognizer works locally. Choose your camera and engine on Home,
then open Dataset Studio. For video import, install FFmpeg and ffprobe on PATH. Use a writable directory.
The reader is supplied through the usual cubevision models folder. The source tree contains no weights.

## Collect examples

Start with white up and green facing you. A blank setup means solved. Apply the setup **before** recording.
Give the camera a second of stillness at either end. Note the lighting, distance and session in the notes.
Keep the same grip and lighting when comparing speeds.

| Mode | What to do |
| --- | --- |
| Calibration | Tilt a solved cube to show all six centres. Review brightness, detail, visible faces and dropped frames. This does not change exposure settings. |
| Still cube | Record a known state from different angles. Avoid layer turns. |
| Single turns | Make the highlighted move, then hold. Three clear reads before and after advance the webcam prompt. Flag a stuck prompt for review. |
| Bursts | Execute a short known sequence in one go. Edit the field or shuffle it. |
| OLL, PLL, F2L | Choose a preset. Apply its inverse from solved before recording. After editing the algorithm, use **Use inverse setup** to refresh the setup. |
| Speed ladder | Repeat the same setup and sequence. **New take** advances the pace tag from Slow through Max. The tag is self-reported. |
| Free solve | Enter the scramble, leave Expected moves blank and solve. The decoder uses a solved end-state constraint. |
| Deliberate errors | Keep the original instruction. Make a mistake on purpose and correct the transcript to match the recording. |
| No turn | Regrip, hide, inspect or move the cube without turning a layer. Missing detections leave timestamps without images. |
| Import video | Drop a clip. Enter a known sequence for guided alignment or just a scramble for a full solve. Other modes also accept files. |

Prefer short clips. Inference and JPEG writes can cause frame drops on a slow machine. Check measured
throughput after capture. If necessary record separately and import the file. The video reader uses
the existing decoder's time base. Times are estimates, especially for variable frame rates.

## Review

- **Blue** means a proposal. Guided alignment compares visible stickers against successive states and
  seeks a monotone path through the clip. It requires at least five visible non-centre stickers, three
  stable reads on each side, agreement of at least 80% and a margin of ten percentage points.
  Free decoding adds a timing agreement check within 100 ms. These checks share the same visual evidence.
- **Yellow** needs attention. Use **Next issue**, step through the crops and compare with the 3D cube.
  Another outer face turn may be suggested if it fits better on several frames. Missing states, a
  regrip or occlusion may give no reliable answer. A solved final state cannot certify the sequence.
- Replace, insert, delete or adjust boundaries. Insert in a gap at the desired end time. Editing invalidates
  downstream approvals. **Realign edited sequence** estimates times again, removes ignored entries and
  clears confirmations. It cannot infer an arbitrary omitted turn from a prompt.
- **Accept candidates** approves blue proposals together. Check them first. Confirm the remaining turns
  individually. Fixed-state takes require a separate confirmation. Export rejects ignored entries,
  overlapping, reversed or empty windows, and missing referenced files. Re-export after later edits.
- The difference list compares the corrected text with the instruction using minimum token edits.
  Repeated moves can have several equivalent alignments. The list describes edits, not their cause.

## Files and labels

Each recording creates `cubevision-studio/take-…/`. Keep its `images/` directory and `session.json`
together. The session autosaves valid edits. Opening a classic `log.jsonl` gives a read-only audit
of completed, non-discarded segments using historical fit scores. It does not rerun inference.
The app saves local 256 px JPEG crops of detections, which may include hands and background.
No full webcam video is saved. Cancellation may leave partial crops. Keep recordings private.

**Export reviewed labels** writes a snapshot to `reviewed.jsonl` with schema `cubevision.temporal.v1`.
The first line records the plan, reader, warnings, reviewed moves, prompt edits and final solved flag.
Each remaining line represents a frame. Indices start at zero. Time is in milliseconds relative to
the first processed frame. A move occupies [start_ms, end_ms). During a move the stable state is null
and before/after record both expected states. For a stable crop, state is computed from the setup and
reviewed moves. Negative examples have no target state. Detector boxes, pose, face predictions, motion
and light/detail statistics are observations, never human sticker annotations. The export is an
intermediate format for training. Keep complete takes and repeated algorithms together when splitting data.

## Commands

```sh
cubevision studio
cubevision studio --session cubevision-studio/take-123
cubevision studio --audit cubevision-labels/session-123/log.jsonl
cubevision studio --video clip.mp4 --out take-1 --scramble "R U" --expected "U' R'"
cubevision studio --video solve.mp4 --out take-2 --scramble "R U F2 L D"
```

A headless import requires a fresh output folder. Open it with `--session` for review.
