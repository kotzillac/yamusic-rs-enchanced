#!/usr/bin/env python3
"""Pack local audio clips into a version 1 FCKRKN container."""

import argparse
from pathlib import Path
import struct
import subprocess


def ogg_opus(data):
    """Read packets and the final granule position from FFmpeg's Ogg output."""
    packets = []
    packet = bytearray()
    offset = 0
    final_granule = None
    while offset < len(data):
        if data[offset:offset + 5] != b"OggS\x00" or offset + 27 > len(data):
            raise ValueError("invalid Ogg page in FFmpeg output")
        flags = data[offset + 5]
        granule, = struct.unpack_from("<Q", data, offset + 6)
        segment_count = data[offset + 26]
        segment_start = offset + 27
        offset = segment_start + segment_count
        if offset > len(data) or bool(flags & 1) != bool(packet):
            raise ValueError("invalid Ogg segment table or continuation")
        for size in data[segment_start:offset]:
            packet.extend(data[offset:offset + size])
            offset += size
            if size < 255:
                packets.append(bytes(packet))
                packet.clear()
        if offset > len(data):
            raise ValueError("truncated Ogg page")
        if flags & 4:
            final_granule = granule
            break
    if packet or offset != len(data) or final_granule is None or len(packets) < 2:
        raise ValueError("incomplete Ogg Opus output")
    head, tags, *audio = packets
    if len(head) != 19 or head[:10] != b"OpusHead\x01\x02" or head[18] != 0:
        raise ValueError("expected a stereo Opus stream with channel mapping 0")
    if not tags.startswith(b"OpusTags"):
        raise ValueError("missing OpusTags packet")
    preskip, = struct.unpack_from("<H", head, 10)
    return preskip, final_granule, audio


def encode(path, frames, start_frame=0, gain=1.0):
    if not path.is_file():
        raise ValueError(f"input file does not exist: {path}")
    if start_frame < 0:
        raise ValueError("insert starts before the replacement audio")
    filters = f"aresample=48000,atrim=start_sample={start_frame}:end_sample={start_frame + frames},asetpts=PTS-STARTPTS"
    if gain != 1.0:
        filters += f",volume={gain:.10g}"
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
         "-protocol_whitelist", "file,pipe", "-i", str(path.resolve()),
         "-map", "0:a:0", "-map_metadata", "-1", "-af",
         filters, "-ac", "2", "-ar", "48000",
         "-c:a", "libopus", "-b:a", "128k", "-frame_duration", "20",
         "-f", "ogg", "pipe:1"],
        capture_output=True,
    )
    if result.returncode:
        raise ValueError(f"FFmpeg failed for {path}: {result.stderr.decode(errors='replace').strip()}")
    preskip, granule, packets = ogg_opus(result.stdout)
    if granule < frames + preskip:
        raise ValueError(f"{path} is shorter than the requested insert")
    expected_count = (frames + preskip + 959) // 960
    if (granule != frames + preskip or preskip > 960 or len(packets) != expected_count
            or any(not 1 <= len(packet) <= 1275 for packet in packets)):
        raise ValueError(f"unexpected Opus duration or packet size from FFmpeg for {path}")
    return preskip, packets


def pack(output, arguments, *, offset_frames=None, gain=1.0):
    """Use standalone clips by default, or one aligned recording with a 48 kHz offset."""
    if not arguments or len(arguments) % 3 or len(arguments) > 64 * 3:
        raise ValueError("specify 1 to 64 groups of START_MS END_MS FILE")
    clips = []
    for index in range(0, len(arguments), 3):
        start, end, path = arguments[index:index + 3]
        clips.append((int(start), int(end), Path(path)))
    clips.sort(key=lambda clip: clip[0])
    total_ms = 0
    previous_end = 0
    for start, end, _ in clips:
        if not previous_end <= start < end <= 0xFFFFFFFF:
            raise ValueError("intervals must be non-overlapping and satisfy 0 <= start < end <= 4294967295")
        total_ms += end - start
        previous_end = end
    if total_ms > 60_000:
        raise ValueError("total insert duration exceeds 60000 ms")
    container = bytearray(struct.pack("<6sHH", b"FCKRKN", 1, len(clips)))
    for start, end, path in clips:
        first = 0 if offset_frames is None else start * 48 + offset_frames
        preskip, packets = encode(path, (end - start) * 48, first, gain)
        container.extend(struct.pack("<IIHH", start, end, preskip, len(packets)))
        for packet in packets:
            container.extend(struct.pack("<H", len(packet)))
            container.extend(packet)
    output.write_bytes(container)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, metavar="OUTPUT.fckrkn")
    parser.add_argument("clips", nargs="+", metavar="START_MS END_MS FILE",
                        help="repeat for each insert; read audio from the beginning of FILE")
    args = parser.parse_args()
    try:
        pack(args.output, args.clips)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
