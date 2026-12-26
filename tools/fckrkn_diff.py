#!/usr/bin/env python3
"""Compare two local recordings; preview differences before packing selected inserts."""

import argparse
from pathlib import Path
import subprocess
import wave

import numpy as np

from fckrkn import pack
from fckrkn_align import align

RATE = 12000
MS = RATE // 1000


def decode(path):
    if not path.is_file():
        raise ValueError(f"expected a local audio file: {path}")
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-xerror", "-nostdin", "-protocol_whitelist", "file,pipe",
         "-i", str(path.resolve()), "-map", "0:a:0", "-ac", "2", "-ar", str(RATE),
         "-f", "f32le", "pipe:1"], capture_output=True)
    if result.returncode:
        raise ValueError(result.stderr.decode(errors="replace").strip() or f"cannot decode {path}")
    audio = np.frombuffer(result.stdout, dtype="<f4").reshape(-1, 2)
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError(f"empty or invalid audio: {path}")
    return audio


def differences(base, other, first_ms):
    """Compare aligned stereo blocks, ignoring the typical codec residual and quiet noise."""
    block = 20 * MS

    def power(samples):
        frames = np.sum(samples * samples, axis=1)
        return np.add.reduceat(frames, np.arange(0, len(frames), block)) / (2 * block)

    energy = np.maximum(power(base), power(other))
    floor = max(float(np.percentile(energy, 95)) * 1e-5, 1e-12)
    residual = np.sqrt(power(base - other) / (energy + floor))
    active = residual[energy > floor]
    if not len(active):
        return []
    threshold = max(0.22, 3 * float(np.median(active)))
    if threshold > 0.75:
        raise ValueError("too much background difference for reliable detection; use manual mode")
    changed = np.flatnonzero((residual > threshold) & (energy > floor))
    intervals = []
    for index in changed.tolist():
        start = first_ms + max(0, index * 20 - 30)
        end = first_ms + min(len(base) // MS, index * 20 + 50)
        if intervals and start <= intervals[-1][1] + 40:
            intervals[-1] = (intervals[-1][0], end)
        else:
            intervals.append((start, end))
    return intervals


def preview(path, base, other, start, end):
    region = slice(max(0, start - 500) * MS, (end + 500) * MS)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(2)
        out.setsampwidth(2)
        out.setframerate(RATE)
        for part in (base[region], np.zeros((RATE // 2, 2)), other[region]):
            out.writeframes((np.clip(part, -1, 1) * 32767).astype("<i2").tobytes())


def run(args):
    if bool(args.output) != (args.select is not None):
        raise ValueError("use --output and --select together")
    if args.output and (args.output.suffix.lower() != ".fckrkn" or args.output.exists()):
        raise ValueError("choose a new .fckrkn output file")
    base, other = decode(args.base), decode(args.alternate)
    offset, gain, confidence = align(base.mean(axis=1), other.mean(axis=1), RATE, args.max_shift)
    # Only use whole milliseconds covered by both recordings on the player's timeline.
    first = max(0, -offset + MS - 1) // MS
    last = min(len(base), len(other) - offset) // MS
    print(f"Alternate offset {offset / MS:+.3f} ms, gain {gain:.4f}, correlation {confidence:.3f}")
    print(f"Compared base interval [{first}, {last}) ms")
    base = base[first * MS:last * MS]
    other = other[first * MS + offset:last * MS + offset] * gain
    intervals = differences(base, other, first)
    if not intervals:
        if args.output:
            raise ValueError("no differences found; no container written")
        print("No differences detected.")
        return
    if args.preview:
        args.preview.mkdir(parents=True, exist_ok=False)
    for number, (start, end) in enumerate(intervals, 1):
        print(f"{number:03}: {start} {end} ms ({end - start} ms)")
        if args.preview:
            preview(args.preview / f"{number:03}.wav", base, other, start - first, end - first)
    if args.output:
        selected = set(args.select)
        if not selected or not selected.issubset(range(1, len(intervals) + 1)):
            raise ValueError("select valid candidate numbers from the list")
        clips = []
        for number in sorted(selected):
            clips.extend((*intervals[number - 1], args.alternate))
        pack(args.output, clips, offset_frames=offset * (48000 // RATE), gain=gain)
        print(f"Wrote {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="recording on the player's timeline")
    parser.add_argument("alternate", type=Path, help="recording containing replacement audio")
    parser.add_argument("--max-shift", type=int, default=5, help="search radius in seconds (default 5)")
    parser.add_argument("--preview", type=Path, help="new directory for numbered base/alternate WAVs")
    parser.add_argument("--select", type=int, nargs="+", help="candidate numbers to pack, separated by spaces")
    parser.add_argument("--output", type=Path, help="new .fckrkn file")
    args = parser.parse_args()
    try:
        if args.max_shift <= 0:
            raise ValueError("--max-shift must be positive")
        run(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
