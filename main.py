#!/usr/bin/env python3
"""Compress a video to fit reliably under a target file size (two-pass H.264/H.265 + AAC).

Usage:
    python main.py <input_file> [-o OUTPUT] [-s MB] [--favor balanced|video|audio] [--dry-run]

Given a target file size and video duration, this tool evaluates a Pareto-pruned
quality ladder over (resolution, fps, audio) combinations:

  1. Each candidate's minimum viable video bitrate is estimated from actual
     output pixel area, frame rate, and codec efficiency, plus per-frame MP4
     container overhead.
  2. Candidates are ordered by perceptual quality loss (weighted by `favor`),
     and strictly dominated rungs are pruned.
  3. The first feasible rung is encoded in two passes. If the result overshoots
     the target size, excess bytes are converted into an exact bitrate reduction
     (reusing Pass 1 stats when geometry is unchanged) or stepped down the ladder.

Optional defaults live in compress_config.toml (current directory first, then
beside this script). CLI flags override config values.
Requires Python 3.11+, ffmpeg, and ffprobe.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

CONFIG_FILE = "compress_config.toml"
BYTES_PER_MIB = 1024 * 1024

# Standard descending short-side pixel targets.
RESOLUTION_TIERS = (2160, 1440, 1080, 720, 540, 480, 360, 240)
MICRO_SCALE_RATIO = 0.94  # avoid pointless downscales like 1088p -> 1080p

# AAC transcode tiers: (bitrate_kbps, max_channels, base_perceptual_penalty)
AUDIO_TRANSCODE_TIERS: tuple[tuple[int, int, float], ...] = (
    (192, 2, 0.03),
    (128, 2, 0.08),
    (96, 2, 0.22),
    (64, 2, 0.48),
    (48, 1, 0.85),
    (32, 1, 1.35),
    (24, 1, 1.85),
    (16, 1, 2.35),
)
MP4_COPY_AUDIO_CODECS = frozenset({"aac", "mp3"})

MIN_AUDIO_KBPS = 16
MAX_AUDIO_FLOOR_KBPS = 128
MAX_AAC_ENCODE_KBPS = 192
MIN_USABLE_VIDEO_KBPS = 32

# Perceptual video demand model:
#   floor_kbps = codec.base_720p30_kbps * (area / (1280*720))^0.85 * (fps / 30)^0.55
REF_AREA = 1280 * 720
REF_FPS = 30.0
AREA_EXPONENT = 0.85
FPS_EXPONENT = 0.55

# Relative perceptual penalty weights.
RES_WEIGHT = 1.0
FPS_WEIGHT = 0.52
AUDIO_WEIGHTS: dict[str, float] = {
    "video": 0.55,
    "balanced": 1.00,
    "audio": 2.20,
}

# Per-frame MP4 container overhead model & retry policy.
MP4_FIXED_OVERHEAD_BYTES = 32_768
MP4_BYTES_PER_VIDEO_FRAME = 20.0   # stsz/ctts/stts/stco + NAL muxing overhead
MP4_BYTES_PER_AUDIO_SEC = 550.0    # ~47 AAC frames/s sample-table overhead
MP4_SAFETY_MARGIN = 0.02           # 2% rate-control drift headroom
MAX_SIZE_RETRIES = 3
RETRY_SAFETY_FACTOR = 0.965

FavorMode = Literal["video", "balanced", "audio"]
AudioTrackMode = Literal["mix", "first"]
CodecName = Literal["h264", "h265"]


@dataclass(frozen=True)
class CodecSpec:
    name: CodecName
    encoder: str
    base_720p30_kbps: float
    default_preset: str
    extra_args: tuple[str, ...] = ()


CODECS: dict[CodecName, CodecSpec] = {
    "h264": CodecSpec("h264", "libx264", base_720p30_kbps=800.0, default_preset="slow"),
    "h265": CodecSpec(
        "h265", "libx265", base_720p30_kbps=560.0, default_preset="medium",
        extra_args=("-tag:v", "hvc1"),
    ),
}


class CompressionError(Exception):
    """Actionable failure (bad input, bad config, impossible budget, ffmpeg error)."""


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

@dataclass
class Config:
    target_mb: float = 7.5
    favor: FavorMode = "balanced"
    codec: CodecName = "h264"
    preset: str = ""  # empty -> codec default
    min_audio_kbps: int = 48
    audio_tracks: AudioTrackMode = "mix"
    max_height: int = 2160
    max_fps: float = 60.0
    force: bool = False
    quiet: bool = False

    def __post_init__(self) -> None:
        if self.target_mb <= 0:
            raise CompressionError(f"'target_mb' must be positive, got {self.target_mb}")
        if self.favor not in AUDIO_WEIGHTS:
            raise CompressionError(f"'favor' must be one of {', '.join(AUDIO_WEIGHTS)}, got {self.favor!r}")
        if self.codec not in CODECS:
            raise CompressionError(f"'codec' must be one of {', '.join(CODECS)}, got {self.codec!r}")
        if self.audio_tracks not in ("mix", "first"):
            raise CompressionError(f"'audio_tracks' must be 'mix' or 'first', got {self.audio_tracks!r}")
        if self.max_height < 144:
            raise CompressionError(f"'max_height' must be at least 144, got {self.max_height}")
        if self.max_fps < 5:
            raise CompressionError(f"'max_fps' must be at least 5, got {self.max_fps}")
        self.min_audio_kbps = max(MIN_AUDIO_KBPS, min(MAX_AUDIO_FLOOR_KBPS, int(self.min_audio_kbps)))
        if not self.preset:
            self.preset = CODECS[self.codec].default_preset


def load_config(explicit_path: Path | None = None) -> Config:
    if explicit_path is not None:
        if not explicit_path.is_file():
            raise CompressionError(f"Config file not found: {explicit_path}")
        path = explicit_path
    else:
        for directory in (Path.cwd(), Path(__file__).resolve().parent):
            candidate = directory / CONFIG_FILE
            if candidate.is_file():
                path = candidate
                break
        else:
            return Config()

    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
        valid_keys = {f.name for f in dataclasses.fields(Config)}
        if unknown := raw.keys() - valid_keys:
            raise ValueError(f"unknown keys: {', '.join(sorted(unknown))}")
        return Config(**raw)
    except (OSError, tomllib.TOMLDecodeError, TypeError, ValueError) as exc:
        raise CompressionError(f"Bad config {path}: {exc}") from exc


# --------------------------------------------------------------------------- #
# Probing
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class AudioStreamInfo:
    stream_index: int
    codec: str
    channels: int
    kbps: int


@dataclass(frozen=True)
class SourceInfo:
    file_bytes: int
    duration: float
    display_width: int
    display_height: int
    fps: float
    video_kbps: int
    audio_streams: tuple[AudioStreamInfo, ...]

    @property
    def short_side(self) -> int:
        return min(self.display_width, self.display_height)

    @property
    def is_vertical(self) -> bool:
        return self.display_height > self.display_width


def run_capture(cmd: list[str]) -> str:
    try:
        proc = subprocess.run(
            cmd, capture_output=True, encoding="utf-8", errors="replace", check=True
        )
        return proc.stdout
    except subprocess.CalledProcessError as exc:
        tail = "\n".join((exc.stderr or "").strip().splitlines()[-12:])
        raise CompressionError(f"{cmd[0]} failed:\n{tail}") from exc


def parse_fraction(value: str | None) -> float | None:
    if not value or value in ("0/0", "N/A"):
        return None
    if "/" in value:
        num_s, den_s = value.split("/", 1)
        try:
            num, den = float(num_s), float(den_s)
            return num / den if den > 0 else None
        except ValueError:
            return None
    try:
        return float(value)
    except ValueError:
        return None


def parse_sar(value: str | None) -> float:
    if not value or ":" not in value:
        return 1.0
    num_s, den_s = value.split(":", 1)
    try:
        num, den = float(num_s), float(den_s)
        return num / den if num > 0 and den > 0 else 1.0
    except ValueError:
        return 1.0


def extract_stream_kbps(stream: dict) -> int:
    if raw := stream.get("bit_rate"):
        try:
            bps = int(float(raw))
            if bps > 0:
                return max(1, round(bps / 1000))
        except ValueError:
            pass
    for key, val in stream.get("tags", {}).items():
        if key.upper() == "BPS" or key.upper().startswith("BPS-"):
            try:
                bps = int(float(val))
                if bps > 0:
                    return max(1, round(bps / 1000))
            except ValueError:
                pass
    return 0


def scan_audio_packet_kbps(path: Path, duration: float) -> dict[int, int]:
    """Slow fallback used only when container metadata omits audio bitrates."""
    raw = run_capture([
        "ffprobe", "-v", "error", "-select_streams", "a",
        "-show_entries", "packet=stream_index,size", "-of", "json", str(path),
    ])
    bytes_per_stream: Counter[int] = Counter()
    for pkt in json.loads(raw).get("packets", []):
        if "stream_index" in pkt and "size" in pkt:
            bytes_per_stream[int(pkt["stream_index"])] += int(pkt["size"])
    return {
        idx: max(1, round(total * 8 / duration / 1000))
        for idx, total in bytes_per_stream.items()
    }


def probe_source(path: Path) -> SourceInfo:
    raw = run_capture([
        "ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path),
    ])
    info = json.loads(raw)
    streams = info.get("streams", [])
    fmt = info.get("format", {})

    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if not video:
        raise CompressionError(f"No video stream found in {path}")

    duration = float(fmt.get("duration") or video.get("duration") or 0)
    if duration <= 0:
        raise CompressionError("Could not determine video duration")

    width = int(video["width"])
    height = int(video["height"])
    sar = parse_sar(video.get("sample_aspect_ratio"))
    display_w = max(2, round(width * sar))
    display_h = max(2, height)

    rotation = 0.0
    for side_data in video.get("side_data_list", []):
        if "rotation" in side_data:
            rotation = float(side_data["rotation"])
            break
    else:
        if "rotate" in video.get("tags", {}):
            rotation = float(video["tags"]["rotate"])
    if round(rotation) % 180 == 90:
        display_w, display_h = display_h, display_w

    # Prefer avg_frame_rate (handles VFR/WebM); fall back to r_frame_rate.
    fps = 30.0
    for field in ("avg_frame_rate", "r_frame_rate"):
        parsed = parse_fraction(video.get(field))
        if parsed and 1.0 <= parsed <= 240.0:
            fps = parsed
            break

    # Collect audio streams; only packet-scan if metadata bitrate is missing.
    raw_audio = [s for s in streams if s.get("codec_type") == "audio"]
    missing_bitrate = any(extract_stream_kbps(s) == 0 for s in raw_audio)
    scanned = scan_audio_packet_kbps(path, duration) if (raw_audio and missing_bitrate) else {}

    audio_streams: list[AudioStreamInfo] = []
    for s in raw_audio:
        idx = int(s["index"])
        kbps = extract_stream_kbps(s) or scanned.get(idx, 128)
        channels = max(1, int(s.get("channels") or 2))
        codec = str(s.get("codec_name") or "").lower()
        audio_streams.append(AudioStreamInfo(idx, codec, channels, kbps))

    video_kbps = extract_stream_kbps(video)
    if not video_kbps:
        fmt_bps = int(float(fmt.get("bit_rate") or 0))
        if fmt_bps > 0:
            total_audio_kbps = sum(a.kbps for a in audio_streams)
            video_kbps = max(0, round(fmt_bps / 1000) - total_audio_kbps)

    return SourceInfo(
        file_bytes=path.stat().st_size,
        duration=duration,
        display_width=display_w,
        display_height=display_h,
        fps=fps,
        video_kbps=video_kbps,
        audio_streams=tuple(audio_streams),
    )


# --------------------------------------------------------------------------- #
# Quality Model & Pareto-Pruned Ladder
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class AudioOption:
    kbps: int
    channels: int
    copy: bool
    penalty: float


@dataclass(frozen=True)
class Rung:
    width: int
    height: int
    fps: float
    audio: AudioOption
    min_video_kbps: int
    overhead_kbps: float
    penalty: float
    is_floor: bool = False

    @property
    def short_side(self) -> int:
        return min(self.width, self.height)

    @property
    def min_gross_kbps(self) -> float:
        return self.min_video_kbps + self.audio.kbps + self.overhead_kbps


@dataclass(frozen=True)
class Plan:
    rung: Rung
    video_kbps: int

    @property
    def total_kbps(self) -> int:
        return self.video_kbps + self.rung.audio.kbps


def estimate_overhead_kbps(target_bytes: int, duration: float, fps: float, has_audio: bool) -> float:
    overhead_bytes = (
        MP4_FIXED_OVERHEAD_BYTES
        + duration * fps * MP4_BYTES_PER_VIDEO_FRAME
        + (duration * MP4_BYTES_PER_AUDIO_SEC if has_audio else 0.0)
        + target_bytes * MP4_SAFETY_MARGIN
    )
    return overhead_bytes * 8.0 / duration / 1000.0


def scaled_dimensions(src: SourceInfo, target_short: int) -> tuple[int, int]:
    """Compute exact even (width, height) for a target short side, preserving aspect ratio."""
    if target_short >= src.short_side:
        return max(2, (src.display_width // 2) * 2), max(2, (src.display_height // 2) * 2)
    factor = target_short / src.short_side
    out_w = max(2, round(src.display_width * factor / 2) * 2)
    out_h = max(2, round(src.display_height * factor / 2) * 2)
    return out_w, out_h


def demand_factor(width: int, height: int, fps: float) -> float:
    return ((width * height) / REF_AREA) ** AREA_EXPONENT * (fps / REF_FPS) ** FPS_EXPONENT


def min_video_kbps_for(
    width: int, height: int, fps: float, src: SourceInfo, codec: CodecSpec
) -> int:
    model = codec.base_720p30_kbps * demand_factor(width, height, fps)
    if src.video_kbps > 0:
        src_factor = demand_factor(src.display_width, src.display_height, src.fps)
        rel_factor = demand_factor(width, height, fps) / max(src_factor, 1e-6)
        # Never demand more bits than a gently reduced version of the source stream itself.
        model = min(model, src.video_kbps * rel_factor * 0.90)
    return max(MIN_USABLE_VIDEO_KBPS, round(model))


def resolution_candidates(src: SourceInfo, cfg: Config) -> list[int]:
    ceiling = min(src.short_side, cfg.max_height)
    tiers = [ceiling]
    for h in RESOLUTION_TIERS:
        if h <= ceiling * MICRO_SCALE_RATIO:
            tiers.append(h)
    return tiers


def fps_candidates(src: SourceInfo, cfg: Config, short_side: int) -> list[tuple[float, float]]:
    """Return (out_fps, extra_penalty) pairs using clean integer halving to avoid judder."""
    base_fps = min(src.fps, cfg.max_fps)
    # Never keep >35fps at tiny resolutions (<=360p): halving fps saves container
    # overhead and doubles bits-per-frame where bitrate is already starved.
    max_for_res = 35.0 if short_side <= 360 else base_fps

    cur = base_fps
    while cur > max_for_res:
        cur /= 2.0

    options: list[tuple[float, float]] = [(cur, 0.0)]
    while cur > 35.0:
        cur /= 2.0
        options.append((cur, 0.0))

    # Extreme squeeze fallback: allow ~15fps at <=480p.
    if short_side <= 480 and cur >= 24.0:
        options.append((cur / 2.0, 0.35))

    return options


def audio_candidates(src: SourceInfo, cfg: Config) -> list[AudioOption]:
    if not src.audio_streams:
        return [AudioOption(kbps=0, channels=0, copy=False, penalty=0.0)]

    mix_mode = cfg.audio_tracks == "mix" and len(src.audio_streams) > 1
    primary = src.audio_streams[0]
    src_channels = max(s.channels for s in src.audio_streams) if mix_mode else primary.channels
    src_ref_kbps = max(s.kbps for s in src.audio_streams) if mix_mode else primary.kbps
    source_is_mono = src_channels == 1

    can_copy = (
        not mix_mode
        and primary.codec in MP4_COPY_AUDIO_CODECS
        and primary.kbps > 0
    )

    by_key: dict[tuple[int, int], AudioOption] = {}

    def register(opt: AudioOption) -> None:
        key = (opt.kbps, opt.channels)
        if key not in by_key or opt.penalty < by_key[key].penalty:
            by_key[key] = opt

    if can_copy:
        # Always allow stream-copying an MP4-safe track, even if below min_audio_kbps.
        register(AudioOption(kbps=primary.kbps, channels=primary.channels, copy=True, penalty=0.0))

    encode_cap = min(src_ref_kbps, MAX_AAC_ENCODE_KBPS)
    if encode_cap >= MIN_AUDIO_KBPS:
        floor = max(MIN_AUDIO_KBPS, min(cfg.min_audio_kbps, encode_cap))

        for kbps, tier_ch, base_pen in AUDIO_TRANSCODE_TIERS:
            if kbps > encode_cap or kbps < floor:
                continue
            channels = min(src_channels, tier_ch)
            pen = base_pen - (0.20 if (tier_ch == 1 and source_is_mono) else 0.0)
            register(AudioOption(kbps=kbps, channels=channels, copy=False, penalty=max(0.0, pen)))

        floor_ch = 1 if (floor <= 48 or source_is_mono) else min(src_channels, 2)
        if (floor, floor_ch) not in by_key:
            est_pen = max(0.05, 0.85 * math.log2(max(128 / floor, 1.0)) / math.log2(128 / 48))
            register(AudioOption(kbps=floor, channels=floor_ch, copy=False, penalty=est_pen))
    elif not by_key:
        # Uncopyable ultra-low-bitrate track (e.g. silent Opus): clamp to encoder floor.
        register(AudioOption(kbps=MIN_AUDIO_KBPS, channels=1, copy=False, penalty=0.0))

    return sorted(by_key.values(), key=lambda o: (o.penalty, -o.kbps))


def build_ladder(src: SourceInfo, cfg: Config, target_bytes: int) -> list[Rung]:
    """Generate all (resolution, fps, audio) rungs, ranked by quality and Pareto-pruned."""
    codec = CODECS[cfg.codec]
    ref_short = min(src.short_side, cfg.max_height)
    ref_fps = min(src.fps, cfg.max_fps)
    audio_weight = AUDIO_WEIGHTS[cfg.favor]

    audio_opts = audio_candidates(src, cfg)
    raw_rungs: list[Rung] = []

    for short_side in resolution_candidates(src, cfg):
        out_w, out_h = scaled_dimensions(src, short_side)
        res_pen = RES_WEIGHT * max(0.0, math.log2(ref_short / short_side))

        for out_fps, extra_fps_pen in fps_candidates(src, cfg, short_side):
            fps_pen = FPS_WEIGHT * max(0.0, math.log2(ref_fps / out_fps)) + extra_fps_pen
            min_v = min_video_kbps_for(out_w, out_h, out_fps, src, codec)

            for audio in audio_opts:
                ovhd = estimate_overhead_kbps(target_bytes, src.duration, out_fps, audio.kbps > 0)
                total_pen = res_pen + fps_pen + audio_weight * audio.penalty
                raw_rungs.append(Rung(out_w, out_h, out_fps, audio, min_v, ovhd, total_pen))

    # Best quality first; ties prefer lower required gross bitrate.
    raw_rungs.sort(key=lambda r: (r.penalty, r.min_gross_kbps, -(r.width * r.height)))

    # Pareto-prune: discard any rung that is both worse quality AND needs >= gross bitrate.
    pruned: list[Rung] = []
    lowest_req = math.inf
    for rung in raw_rungs:
        if rung.min_gross_kbps < lowest_req:
            pruned.append(rung)
            lowest_req = rung.min_gross_kbps

    # Append a hard-floor last-resort rung if the lowest rung still has headroom above the floor.
    if pruned and pruned[-1].min_video_kbps > MIN_USABLE_VIDEO_KBPS:
        last = pruned[-1]
        pruned.append(dataclasses.replace(
            last, min_video_kbps=MIN_USABLE_VIDEO_KBPS, is_floor=True,
        ))

    return pruned


def select_plan(
    ladder: list[Rung], gross_budget_kbps: float, extra_overhead_kbps: float = 0.0
) -> tuple[Plan, int]:
    for idx, rung in enumerate(ladder):
        video_kbps = int(gross_budget_kbps - rung.overhead_kbps - rung.audio.kbps - extra_overhead_kbps)
        if video_kbps >= rung.min_video_kbps:
            return Plan(rung=rung, video_kbps=video_kbps), idx

    last = ladder[-1]
    avail = max(0, int(gross_budget_kbps - last.overhead_kbps - last.audio.kbps - extra_overhead_kbps))
    raise CompressionError(
        f"Budget leaves only {avail} kbps for video after container overhead "
        f"(minimum usable is {MIN_USABLE_VIDEO_KBPS} kbps). "
        "Increase target size, lower --min-audio, use --codec h265, or trim the clip."
    )


# --------------------------------------------------------------------------- #
# Encoding & Progress
# --------------------------------------------------------------------------- #

def build_video_filter(src: SourceInfo, rung: Rung) -> str:
    filters = [f"scale={rung.width}:{rung.height}:flags=lanczos", "setsar=1"]
    if rung.fps < src.fps - 0.5:
        filters.append(f"fps={rung.fps:g}")
    return ",".join(filters)


def build_audio_args(src: SourceInfo, cfg: Config, audio: AudioOption) -> list[str]:
    if audio.kbps <= 0 or not src.audio_streams:
        return ["-an"]
    if audio.copy:
        return ["-map", "0:a:0", "-c:a", "copy"]

    encode = ["-c:a", "aac", "-b:a", f"{audio.kbps}k", "-ac", str(audio.channels)]
    if cfg.audio_tracks == "first" or len(src.audio_streams) == 1:
        return ["-map", "0:a:0", *encode]

    count = len(src.audio_streams)
    inputs = "".join(f"[0:a:{i}]" for i in range(count))
    mix = (
        f"{inputs}amix=inputs={count}:duration=longest:dropout_transition=0:normalize=0,"
        "alimiter=limit=0.95:attack=5:release=50[aout]"
    )
    return ["-filter_complex", mix, "-map", "[aout]", *encode]


def codec_pass_args(codec: CodecSpec, pass_num: int) -> list[str]:
    if codec.name == "h265":
        return ["-x265-params", f"pass={pass_num}:stats=x265_2pass.log:log-level=error"]
    return ["-pass:v", str(pass_num), "-passlogfile:v", "x264_2pass"]


def run_ffmpeg_pass(
    cmd: list[str], duration: float, label: str, workdir: Path, quiet: bool
) -> None:
    err_path = workdir / "ffmpeg_stderr.log"
    show_progress = not quiet and sys.stderr.isatty()

    with err_path.open("w", encoding="utf-8") as err_file:
        proc = subprocess.Popen(
            cmd,
            cwd=workdir,
            stdout=subprocess.PIPE,
            stderr=err_file,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                if show_progress and line.startswith("out_time_us="):
                    raw = line.split("=", 1)[1].strip()
                    try:
                        us = int(raw)
                    except ValueError:
                        continue
                    pct = min(100.0, max(0.0, (us / 1_000_000.0) / duration * 100.0))
                    bar_len = 24
                    filled = int(bar_len * pct / 100.0)
                    bar = "#" * filled + "-" * (bar_len - filled)
                    sys.stderr.write(f"\r    {label}: [{bar}] {pct:5.1f}%")
                    sys.stderr.flush()
            ret = proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise
        finally:
            if show_progress:
                sys.stderr.write("\r" + " " * 56 + "\r")
                sys.stderr.flush()

    if ret != 0:
        tail = "\n".join(err_path.read_text(encoding="utf-8", errors="replace").splitlines()[-12:])
        raise CompressionError(f"ffmpeg ({label}) failed:\n{tail}")


def encode_plan(
    input_file: Path,
    output_file: Path,
    src: SourceInfo,
    cfg: Config,
    plan: Plan,
    workdir: Path,
    skip_pass1: bool = False,
) -> None:
    codec = CODECS[cfg.codec]
    rung = plan.rung
    audio_desc = (
        "none" if rung.audio.kbps == 0
        else f"{rung.audio.kbps}k {'copy' if rung.audio.copy else f'aac {rung.audio.channels}ch'}"
    )
    reuse_note = " (reusing pass 1)" if skip_pass1 else ""
    if not cfg.quiet:
        print(
            f"  -> {rung.width}x{rung.height} @ {rung.fps:g}fps | "
            f"video {plan.video_kbps}k ({codec.name}/{cfg.preset}) | audio {audio_desc}{reuse_note}"
        )

    common = [
        "ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-progress", "pipe:1", "-nostats",
        "-i", str(input_file.resolve()),
        "-map", "0:v:0",
        "-vf", build_video_filter(src, rung),
        "-c:v", codec.encoder,
        "-preset:v", cfg.preset,
        "-b:v", f"{plan.video_kbps}k",
        "-pix_fmt", "yuv420p",
        *codec.extra_args,
    ]

    if not skip_pass1:
        pass1 = [*common, *codec_pass_args(codec, 1), "-an", "-f", "null", os.devnull]
        run_ffmpeg_pass(pass1, src.duration, "Pass 1/2", workdir, cfg.quiet)

    pass2 = [
        *common,
        *codec_pass_args(codec, 2),
        *build_audio_args(src, cfg, rung.audio),
        "-movflags", "+faststart",
        str(output_file.resolve()),
    ]
    run_ffmpeg_pass(pass2, src.duration, "Pass 2/2", workdir, cfg.quiet)


def next_retry_plan(
    current: Plan,
    actual_bytes: int,
    target_bytes: int,
    duration: float,
    ladder: list[Rung],
    current_idx: int,
    extra_overhead_kbps: float,
) -> tuple[Plan, int, float, bool]:
    """Return (new_plan, new_idx, new_extra_overhead_kbps, can_reuse_pass1)."""
    target_with_margin = target_bytes * RETRY_SAFETY_FACTOR
    overshoot_kbps = max(1.0, (actual_bytes - target_with_margin) * 8.0 / duration / 1000.0)
    new_extra = extra_overhead_kbps + overshoot_kbps
    gross_budget = target_bytes * 8.0 / duration / 1000.0

    # First try staying on the current rung (reusing Pass 1 stats).
    new_video = int(gross_budget - current.rung.overhead_kbps - current.rung.audio.kbps - new_extra)
    if new_video >= current.rung.min_video_kbps:
        return Plan(rung=current.rung, video_kbps=new_video), current_idx, new_extra, True

    # Step strictly downward in the ladder without ever increasing FPS.
    for idx in range(current_idx + 1, len(ladder)):
        rung = ladder[idx]
        if rung.fps > current.rung.fps + 0.5:
            continue
        vid = int(gross_budget - rung.overhead_kbps - rung.audio.kbps - new_extra)
        if vid >= rung.min_video_kbps:
            same_video = (
                rung.width == current.rung.width
                and rung.height == current.rung.height
                and math.isclose(rung.fps, current.rung.fps, rel_tol=1e-3)
            )
            return Plan(rung=rung, video_kbps=vid), idx, new_extra, same_video

    # Final fallback on the current rung down to the absolute usable floor.
    if new_video >= MIN_USABLE_VIDEO_KBPS:
        return Plan(rung=current.rung, video_kbps=new_video), current_idx, new_extra, True

    raise CompressionError(
        f"Could not fit within {target_bytes / BYTES_PER_MIB:g} MiB "
        f"(would leave only {max(0, new_video)} kbps for video)."
    )


# --------------------------------------------------------------------------- #
# Reporting & Orchestration
# --------------------------------------------------------------------------- #

def print_ladder(ladder: list[Rung], gross_budget_kbps: float, chosen: Plan | None) -> None:
    print("\nComputed Pareto Ladder (best quality -> lowest gross bitrate):")
    print(f"  {'Resolution':<12} {'FPS':>5} {'Audio':<14} {'MinVid':>7} {'OvHd':>6} {'MinTot':>7} {'Pen':>6}  Status")
    print("  " + "-" * 78)
    for rung in ladder:
        aud = (
            "none" if rung.audio.kbps == 0
            else f"{rung.audio.kbps}k {'copy' if rung.audio.copy else f'{rung.audio.channels}ch'}"
        )
        if chosen and rung == chosen.rung:
            status = f"<-- SELECTED (video {chosen.video_kbps}k)"
        elif gross_budget_kbps >= rung.min_gross_kbps:
            status = "fits"
        else:
            status = "too tight"
        floor_tag = " [floor]" if rung.is_floor else ""
        print(
            f"  {f'{rung.width}x{rung.height}':<12} {rung.fps:>5.1f} {aud:<14} "
            f"{rung.min_video_kbps:>6}k {rung.overhead_kbps:>5.1f}k "
            f"{rung.min_gross_kbps:>6.1f}k {rung.penalty:>6.2f}  {status}{floor_tag}"
        )


def compress(
    input_file: Path, output_file: Path, cfg: Config, *, dry_run: bool = False, explicit_output: bool = False
) -> None:
    if not input_file.is_file():
        raise CompressionError(f"File not found: {input_file}")
    if not dry_run and output_file.resolve() == input_file.resolve():
        raise CompressionError("Output path must differ from input path")

    limit_bytes = int(cfg.target_mb * BYTES_PER_MIB)
    src = probe_source(input_file)

    if src.file_bytes <= limit_bytes and not cfg.force and not dry_run:
        if not cfg.quiet:
            print(
                f"Input is already {src.file_bytes / BYTES_PER_MIB:.2f} MiB "
                f"(under {cfg.target_mb:g} MiB target). Use --force to re-encode."
            )
        if explicit_output:
            output_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(input_file, output_file)
            if not cfg.quiet:
                print(f"Copied unchanged -> {output_file}")
        return

    gross_budget = limit_bytes * 8.0 / src.duration / 1000.0
    ladder = build_ladder(src, cfg, limit_bytes)

    if not cfg.quiet or dry_run:
        audio_summary = (
            "none" if not src.audio_streams
            else f"{len(src.audio_streams)}x ({src.audio_streams[0].codec} {src.audio_streams[0].kbps}k)"
        )
        print(
            f"Source: {src.display_width}x{src.display_height} @ {src.fps:g}fps, "
            f"{src.duration:.1f}s ({src.file_bytes / BYTES_PER_MIB:.2f} MiB), audio {audio_summary}\n"
            f"Target: {cfg.target_mb:g} MiB (gross {gross_budget:.1f} kbps) | "
            f"favor {cfg.favor} | codec {cfg.codec}"
        )

    try:
        plan, rung_idx = select_plan(ladder, gross_budget)
    except CompressionError:
        if dry_run:
            print_ladder(ladder, gross_budget, None)
        raise

    if dry_run:
        print_ladder(ladder, gross_budget, plan)
        return

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".compress_", dir=output_file.parent) as scratch:
        workdir = Path(scratch)
        partial = workdir / output_file.name
        skip_pass1 = False
        extra_overhead = 0.0
        size = 0

        for attempt in range(MAX_SIZE_RETRIES + 1):
            encode_plan(input_file, partial, src, cfg, plan, workdir, skip_pass1=skip_pass1)
            size = partial.stat().st_size
            if size <= limit_bytes or attempt == MAX_SIZE_RETRIES:
                break
            if not cfg.quiet:
                print(
                    f"  ! {size / BYTES_PER_MIB:.2f} MiB exceeds {cfg.target_mb:g} MiB target; adjusting..."
                )
            plan, rung_idx, extra_overhead, skip_pass1 = next_retry_plan(
                plan, size, limit_bytes, src.duration, ladder, rung_idx, extra_overhead
            )

        os.replace(partial, output_file)

    if not cfg.quiet:
        pct_of_target = size / limit_bytes * 100.0
        print(f"\nDone -> {output_file} ({size / BYTES_PER_MIB:.2f} MiB, {pct_of_target:.1f}% of target)")
    if size > limit_bytes:
        print(
            f"Warning: final output ({size / BYTES_PER_MIB:.2f} MiB) still exceeds {cfg.target_mb:g} MiB",
            file=sys.stderr,
        )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Compress a video to fit under a target file size.")
    p.add_argument("input_file", type=Path, help="source video path")
    p.add_argument("-o", "--output", type=Path, default=None, help="output path (default: <input>_compressed.mp4)")
    p.add_argument("-s", "--size", type=float, dest="target_mb", help="target max size in MiB")
    p.add_argument("--favor", choices=("video", "balanced", "audio"), help="quality trade-off priority")
    p.add_argument("--codec", choices=("h264", "h265"), help="video codec")
    p.add_argument("--preset", help="encoder speed/efficiency preset (e.g. fast, medium, slow)")
    p.add_argument("--min-audio", type=int, dest="min_audio_kbps", help="lowest audio bitrate in kbps")
    p.add_argument("--audio-tracks", choices=("mix", "first"), help="multi-track audio behavior")
    p.add_argument("--max-height", type=int, help="maximum short-side resolution")
    p.add_argument("--max-fps", type=float, help="maximum output frame rate")
    p.add_argument("--force", action="store_true", help="re-encode even if input is already under target")
    p.add_argument("--dry-run", action="store_true", help="show computed ladder and chosen plan without encoding")
    p.add_argument("-c", "--config", type=Path, help="path to TOML config file")
    p.add_argument("-q", "--quiet", action="store_true", help="suppress progress and status output")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if missing := [t for t in ("ffmpeg", "ffprobe") if not shutil.which(t)]:
            raise CompressionError(f"Required tool(s) not found on PATH: {', '.join(missing)}")

        cfg = load_config(args.config)
        for field in (
            "target_mb", "favor", "codec", "preset", "min_audio_kbps",
            "audio_tracks", "max_height", "max_fps",
        ):
            val = getattr(args, field)
            if val is not None:
                setattr(cfg, field, val)
        if args.force:
            cfg.force = True
        if args.quiet:
            cfg.quiet = True
        cfg.__post_init__()

        output = args.output or args.input_file.with_name(f"{args.input_file.stem}_compressed.mp4")
        compress(args.input_file, output, cfg, dry_run=args.dry_run, explicit_output=args.output is not None)
    except CompressionError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
