# OpenAI Gap Fill Prototype

This is a standalone prototype for filling a short missing video gap with an OpenAI-generated bridge clip.

It does three things the workflow requires:

- saves each generated candidate as a separate reviewable video
- adds a visible generated-content indicator to those clips and the selected bridge segment
- writes the repaired full video to a separate output folder without touching the source file

## Requirements

- `python3`
- `ffmpeg`
- `ffprobe`
- `OPENAI_API_KEY` in your environment
- Python packages:

```bash
python3 -m pip install requests pillow
```

## Usage

```bash
export PROJECT_DIR="/path/to/videofiller"
export INPUT_VIDEO="/absolute/path/input.mkv"
export GAPFILL_OUTPUT_DIR="/absolute/path/gapfill_outputs"

python3 "$PROJECT_DIR/openai_gap_fill.py" \
  "$INPUT_VIDEO" \
  12.40 \
  14.60 \
  --prompt "Continue the exact same shot with the same subject and camera motion." \
  --candidates 3
```

Optional flags:

- `--output-dir /absolute/path/output_dir`
- `--model sora-2-pro`
- `--size 1280x720`
- `--fps 24`
- `--watermark-text "AI GENERATED BRIDGE"`
- `--keep-intermediates`

## Output layout

By default the script writes to:

```text
<input folder>/<input stem>_gapfill_outputs/
```

Inside that folder:

- `raw_candidates/` contains the downloaded generated clips
- `review_candidates/` contains the watermarked clips for manual review
- `generated_bridge/` contains the selected trimmed bridge clip
- `final_video/` contains the repaired full video
- `run_manifest.json` records candidate ids, scores, and output paths

## Notes

- This creates a plausible replacement, not the original missing bytes.
- The input container can be `mp4`, `mkv`, `avi`, or any other format `ffmpeg` can decode.
- It uses the pre-gap frame as the OpenAI image reference and ranks candidates by how closely their ending frame matches the first recovered post-gap frame.
- The final stitched video is normalized to the chosen `--size` and `--fps` so the generated segment and source segments can be concatenated cleanly.
