#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
from PIL import Image, ImageChops, ImageStat


API_BASE = "https://api.openai.com/v1"
DEFAULT_MODEL = "sora-2"
DEFAULT_LANDSCAPE_SIZE = "1280x720"
DEFAULT_PORTRAIT_SIZE = "720x1280"
ALLOWED_SECONDS = (4, 8, 12)


@dataclass
class CandidateResult:
    index: int
    video_id: str
    status: str
    raw_path: Path
    review_path: Path
    score: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate OpenAI-based bridge clips for a missing video gap, save them "
            "for review, watermark the synthetic content, and stitch the best "
            "candidate into a new output file."
        )
    )
    parser.add_argument("input_video", type=Path, help="Source video path")
    parser.add_argument("gap_start", type=float, help="Gap start time in seconds")
    parser.add_argument("gap_end", type=float, help="Gap end time in seconds")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ["GAPFILL_OUTPUT_DIR"]) if os.environ.get("GAPFILL_OUTPUT_DIR") else None,
        help=(
            "Directory to write all generated artifacts and the repaired video. "
            "Defaults to GAPFILL_OUTPUT_DIR if set, otherwise next to the input video."
        ),
    )
    parser.add_argument(
        "--prompt",
        default=(
            "Continue the exact same shot naturally from the provided first frame. "
            "Preserve subject identity, wardrobe, environment, lighting, lens, color, "
            "and camera direction. Motion should feel like a plausible bridge into the "
            "same scene with no cuts, no title cards, no logos, and no text overlays."
        ),
        help="Prompt used for each bridge candidate",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="OpenAI video model to use, for example sora-2 or sora-2-pro",
    )
    parser.add_argument(
        "--size",
        default=None,
        help="Target video size, for example 1280x720 or 720x1280",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="Output fps for stitched video; defaults to source fps rounded sanely",
    )
    parser.add_argument(
        "--candidates",
        type=int,
        default=3,
        help="Number of candidate bridge clips to generate",
    )
    parser.add_argument(
        "--poll-interval",
        type=int,
        default=15,
        help="Seconds between status polls",
    )
    parser.add_argument(
        "--max-wait",
        type=int,
        default=3600,
        help="Maximum wait time in seconds per candidate render",
    )
    parser.add_argument(
        "--watermark-text",
        default="AI GENERATED BRIDGE",
        help="Visible text applied to generated clips and the stitched bridge segment",
    )
    parser.add_argument(
        "--keep-intermediates",
        action="store_true",
        help="Keep normalized pre/post segments and concat manifest",
    )
    args = parser.parse_args()

    if args.gap_start < 0 or args.gap_end <= args.gap_start:
        parser.error("gap times must satisfy 0 <= gap_start < gap_end")
    if args.candidates < 1:
        parser.error("--candidates must be at least 1")
    return args


def require_command(name: str) -> None:
    if shutil.which(name) is None:
        raise SystemExit(f"Required command not found on PATH: {name}")


def run(cmd: list[str], *, capture: bool = False) -> str | None:
    print("+", " ".join(shlex.quote(part) for part in cmd))
    if capture:
        return subprocess.check_output(cmd, text=True).strip()
    subprocess.run(cmd, check=True)
    return None


def ffprobe_json(video_path: Path) -> dict[str, Any]:
    output = run(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_streams",
            "-show_format",
            str(video_path),
        ],
        capture=True,
    )
    assert output is not None
    return json.loads(output)


def parse_fps(rate: str) -> float:
    if "/" in rate:
        left, right = rate.split("/", 1)
        return float(left) / float(right)
    return float(rate)


def choose_output_fps(source_fps: float, requested_fps: float | None) -> float:
    if requested_fps:
        return requested_fps
    if source_fps <= 0:
        return 30.0
    common = [23.976, 24.0, 25.0, 29.97, 30.0, 50.0, 59.94, 60.0]
    return min(common, key=lambda item: abs(item - source_fps))


def choose_size(source_width: int, source_height: int, requested_size: str | None) -> str:
    if requested_size:
        return requested_size
    return DEFAULT_PORTRAIT_SIZE if source_height > source_width else DEFAULT_LANDSCAPE_SIZE


def scale_pad_filter(size: str) -> str:
    width, height = size.split("x", 1)
    return (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1"
    )


def extract_frame(video_path: Path, timestamp: float, size: str, out_path: Path) -> None:
    vf = scale_pad_filter(size)
    run(
        [
            "ffmpeg",
            "-y",
            "-ss",
            f"{timestamp:.6f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-update",
            "1",
            "-vf",
            vf,
            str(out_path),
        ]
    )


def normalize_segment(
    input_video: Path,
    output_video: Path,
    *,
    start: float | None,
    duration: float | None,
    size: str,
    fps: float,
) -> None:
    vf = f"{scale_pad_filter(size)},fps={fps}"
    cmd = ["ffmpeg", "-y"]
    if start is not None:
        cmd.extend(["-ss", f"{start:.6f}"])
    cmd.extend(["-i", str(input_video)])
    if duration is not None:
        cmd.extend(["-t", f"{duration:.6f}"])
    cmd.extend(
        [
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-ac",
            "2",
            str(output_video),
        ]
    )
    run(cmd)


def add_watermark(input_video: Path, output_video: Path, text: str, fps: float) -> None:
    escaped = text.replace(":", r"\:").replace("'", r"\'")
    filter_text = (
        f"fps={fps},"
        "drawbox=x=0:y=0:w=iw:h=72:color=red@0.55:t=fill,"
        f"drawtext=text='{escaped}':x=24:y=22:fontsize=28:"
        "fontcolor=white:borderw=2:bordercolor=black@0.8"
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_video),
        "-vf",
        filter_text,
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-preset",
        "medium",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-ar",
        "48000",
        "-ac",
        "2",
        str(output_video),
    ]
    try:
        run(cmd)
    except subprocess.CalledProcessError:
        fallback = [
            "ffmpeg",
            "-y",
            "-i",
            str(input_video),
            "-vf",
            f"fps={fps},drawbox=x=0:y=0:w=iw:h=72:color=red@0.55:t=fill",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-ac",
            "2",
            str(output_video),
        ]
        run(fallback)


def trim_and_add_silence(
    input_video: Path,
    output_video: Path,
    *,
    duration: float,
    fps: float,
) -> None:
    run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(input_video),
            "-f",
            "lavfi",
            "-t",
            f"{duration:.6f}",
            "-i",
            "anullsrc=channel_layout=stereo:sample_rate=48000",
            "-shortest",
            "-vf",
            f"fps={fps}",
            "-t",
            f"{duration:.6f}",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-ac",
            "2",
            str(output_video),
        ]
    )


def extract_last_frame(video_path: Path, out_path: Path) -> None:
    run(
        [
            "ffmpeg",
            "-y",
            "-sseof",
            "-0.2",
            "-i",
            str(video_path),
            "-update",
            "1",
            "-frames:v",
            "1",
            str(out_path),
        ]
    )


def score_match(candidate_frame: Path, after_frame: Path) -> float:
    with Image.open(candidate_frame) as candidate_src, Image.open(after_frame) as after_src:
        candidate_img = candidate_src.convert("RGB")
        after_img = after_src.convert("RGB")
        diff = ImageChops.difference(candidate_img, after_img)
        stat = ImageStat.Stat(diff)
        rms = stat.rms
        return float(sum(value * value for value in rms))


def openai_headers(api_key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}"}


def create_video_job(
    *,
    api_key: str,
    model: str,
    prompt: str,
    seconds: int,
    size: str,
    reference_image: Path,
) -> dict[str, Any]:
    command = [
        "curl",
        "--silent",
        "--show-error",
        "--fail-with-body",
        f"{API_BASE}/videos",
        "-H",
        f"Authorization: Bearer {api_key}",
        "-F",
        f"model={model}",
        "-F",
        f"prompt={prompt}",
        "-F",
        f"seconds={seconds}",
        "-F",
        f"size={size}",
        "-F",
        f"input_reference=@{reference_image};type=image/png",
    ]
    output = run(command, capture=True)
    assert output is not None
    return json.loads(output)


def retrieve_video_job(api_key: str, video_id: str) -> dict[str, Any]:
    response = requests.get(
        f"{API_BASE}/videos/{video_id}",
        headers=openai_headers(api_key),
        timeout=120,
    )
    response.raise_for_status()
    return response.json()


def wait_for_completion(
    *,
    api_key: str,
    video_id: str,
    poll_interval: int,
    max_wait: int,
) -> dict[str, Any]:
    start = time.time()
    while True:
        payload = retrieve_video_job(api_key, video_id)
        status = payload.get("status", "unknown")
        progress = payload.get("progress")
        if progress is not None:
            print(f"video {video_id}: status={status} progress={progress}")
        else:
            print(f"video {video_id}: status={status}")
        if status == "completed":
            return payload
        if status == "failed":
            error = payload.get("error") or {}
            message = error.get("message") or "Video generation failed"
            raise RuntimeError(f"{video_id} failed: {message}")
        if time.time() - start > max_wait:
            raise TimeoutError(f"Timed out waiting for {video_id} after {max_wait} seconds")
        time.sleep(poll_interval)


def download_video_content(api_key: str, video_id: str, out_path: Path) -> None:
    with requests.get(
        f"{API_BASE}/videos/{video_id}/content",
        headers=openai_headers(api_key),
        params={"variant": "video"},
        stream=True,
        timeout=300,
    ) as response:
        response.raise_for_status()
        with out_path.open("wb") as output_file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    output_file.write(chunk)


def build_review_prompt(base_prompt: str, candidate_index: int) -> str:
    return (
        f"{base_prompt} Generate a short bridge candidate #{candidate_index}. "
        "Keep the action grounded and visually conservative."
    )


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def concat_manifest_path(path: Path) -> str:
    escaped = path.as_posix().replace("'", r"'\''")
    return f"file '{escaped}'"


def choose_generation_seconds(gap_duration: float) -> int:
    rounded_up = max(1, math.ceil(gap_duration))
    for allowed in ALLOWED_SECONDS:
        if rounded_up <= allowed:
            return allowed
    return ALLOWED_SECONDS[-1]


def main() -> None:
    args = parse_args()

    require_command("ffmpeg")
    require_command("ffprobe")

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is not set")

    input_video = args.input_video.resolve()
    if not input_video.exists():
        raise SystemExit(f"Input video not found: {input_video}")

    probe = ffprobe_json(input_video)
    video_stream = next((stream for stream in probe["streams"] if stream.get("codec_type") == "video"), None)
    if not video_stream:
        raise SystemExit("No video stream found in input file")

    source_width = int(video_stream["width"])
    source_height = int(video_stream["height"])
    source_fps = parse_fps(video_stream["r_frame_rate"])
    source_duration = float(probe["format"]["duration"])

    if args.gap_end >= source_duration:
        raise SystemExit(
            f"gap_end ({args.gap_end}) must be earlier than the source duration ({source_duration:.3f})"
        )

    fps = choose_output_fps(source_fps, args.fps)
    size = choose_size(source_width, source_height, args.size)
    gap_duration = args.gap_end - args.gap_start
    requested_seconds = choose_generation_seconds(gap_duration)

    stem = input_video.stem
    default_output_dir = input_video.parent / f"{stem}_gapfill_outputs"
    output_dir = (args.output_dir or default_output_dir).resolve()
    review_dir = output_dir / "review_candidates"
    raw_dir = output_dir / "raw_candidates"
    bridge_dir = output_dir / "generated_bridge"
    final_dir = output_dir / "final_video"
    work_dir = output_dir / "work"

    for path in [output_dir, review_dir, raw_dir, bridge_dir, final_dir, work_dir]:
        path.mkdir(parents=True, exist_ok=True)

    before_frame = work_dir / "before.png"
    after_frame = work_dir / "after.png"
    frame_step = 1.0 / max(source_fps, 1.0)
    extract_frame(input_video, max(0.0, args.gap_start - frame_step), size, before_frame)
    extract_frame(input_video, min(source_duration - frame_step, args.gap_end + frame_step), size, after_frame)

    run_manifest: dict[str, Any] = {
        "input_video": str(input_video),
        "gap_start": args.gap_start,
        "gap_end": args.gap_end,
        "gap_duration": gap_duration,
        "source_duration": source_duration,
        "source_width": source_width,
        "source_height": source_height,
        "source_fps": source_fps,
        "output_fps": fps,
        "size": size,
        "model": args.model,
        "prompt": args.prompt,
        "requested_seconds": requested_seconds,
        "candidates": [],
    }

    results: list[CandidateResult] = []
    for index in range(1, args.candidates + 1):
        prompt = build_review_prompt(args.prompt, index)
        print(f"Submitting candidate {index}/{args.candidates}")
        create_payload = create_video_job(
            api_key=api_key,
            model=args.model,
            prompt=prompt,
            seconds=requested_seconds,
            size=size,
            reference_image=before_frame,
        )
        video_id = create_payload["id"]
        completed_payload = wait_for_completion(
            api_key=api_key,
            video_id=video_id,
            poll_interval=args.poll_interval,
            max_wait=args.max_wait,
        )

        raw_path = raw_dir / f"candidate_{index:02d}_{video_id}.mp4"
        review_path = review_dir / f"candidate_{index:02d}_{video_id}_review.mp4"
        last_frame_path = work_dir / f"candidate_{index:02d}_last.png"

        download_video_content(api_key, video_id, raw_path)
        add_watermark(raw_path, review_path, f"{args.watermark_text} CANDIDATE {index}", fps)
        extract_last_frame(raw_path, last_frame_path)
        score = score_match(last_frame_path, after_frame)

        results.append(
            CandidateResult(
                index=index,
                video_id=video_id,
                status=completed_payload.get("status", "completed"),
                raw_path=raw_path,
                review_path=review_path,
                score=score,
            )
        )
        run_manifest["candidates"].append(
            {
                "index": index,
                "video_id": video_id,
                "status": completed_payload.get("status", "completed"),
                "raw_path": str(raw_path),
                "review_path": str(review_path),
                "score": score,
            }
        )

    best = min(results, key=lambda item: item.score)
    print(f"Selected candidate {best.index} ({best.video_id}) with score {best.score:.3f}")

    bridge_trimmed = bridge_dir / f"best_bridge_{best.video_id}_trimmed.mp4"
    bridge_marked = bridge_dir / f"best_bridge_{best.video_id}_marked.mp4"
    trim_and_add_silence(best.raw_path, bridge_trimmed, duration=gap_duration, fps=fps)
    add_watermark(bridge_trimmed, bridge_marked, args.watermark_text, fps)

    pre_segment = work_dir / "pre_segment.mp4"
    post_segment = work_dir / "post_segment.mp4"
    normalize_segment(
        input_video,
        pre_segment,
        start=0.0,
        duration=args.gap_start,
        size=size,
        fps=fps,
    )
    normalize_segment(
        input_video,
        post_segment,
        start=args.gap_end,
        duration=source_duration - args.gap_end,
        size=size,
        fps=fps,
    )

    concat_manifest = work_dir / "concat.txt"
    concat_manifest.write_text(
        "\n".join(
            [
                concat_manifest_path(pre_segment),
                concat_manifest_path(bridge_marked),
                concat_manifest_path(post_segment),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    stitched_temp = work_dir / "stitched_temp.mp4"
    run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_manifest),
            "-c",
            "copy",
            str(stitched_temp),
        ]
    )

    final_output = final_dir / f"{stem}_gapfilled_openai.mp4"
    run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(stitched_temp),
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-ac",
            "2",
            str(final_output),
        ]
    )

    run_manifest["selected_candidate"] = {
        "index": best.index,
        "video_id": best.video_id,
        "score": best.score,
        "raw_path": str(best.raw_path),
        "review_path": str(best.review_path),
        "bridge_marked_path": str(bridge_marked),
    }
    run_manifest["final_output"] = str(final_output)
    write_json(output_dir / "run_manifest.json", run_manifest)

    if not args.keep_intermediates:
        for path in [pre_segment, post_segment, stitched_temp, concat_manifest]:
            if path.exists():
                path.unlink()

    print()
    print("Finished successfully.")
    print(f"Review candidates: {review_dir}")
    print(f"Raw generated clips: {raw_dir}")
    print(f"Chosen bridge clip: {bridge_marked}")
    print(f"Final stitched video: {final_output}")
    print(f"Run manifest: {output_dir / 'run_manifest.json'}")


if __name__ == "__main__":
    try:
        main()
    except requests.HTTPError as exc:
        body = exc.response.text if exc.response is not None else str(exc)
        raise SystemExit(f"OpenAI API request failed: {body}") from exc
