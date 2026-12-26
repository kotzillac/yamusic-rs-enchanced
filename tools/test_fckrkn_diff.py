"""Synthetic regression tests. Run python -B tools/test_fckrkn_diff.py from the repo root."""

import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

from fckrkn import pack
from fckrkn_align import align
from fckrkn_diff import RATE, decode, differences, main


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(17)
        self.base = sosfilt(butter(4, 0.42, output="sos"), rng.normal(0, 0.14, RATE * 12)).astype("f4")

    def test_shift_gain_codec_preview_and_pack(self):
        offset = 375 * RATE // 1000
        other = self.base.copy()
        other[4 * RATE:5 * RATE] = 0.2 * np.sin(2 * np.pi * 880 * np.arange(RATE) / RATE)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, source, mp3 = root / "base.wav", root / "other.wav", root / "other.mp3"
            wavfile.write(base, RATE, self.base)
            wavfile.write(source, RATE, np.pad(other * 0.5, (offset, 0)))
            subprocess.run(["ffmpeg", "-v", "error", "-i", source, "-ar", "44100",
                            "-b:a", "128k", mp3], check=True)
            review, output = root / "review", root / "123.fckrkn"
            command = ["fckrkn_diff.py", str(base), str(mp3)]
            with patch("sys.argv", command + ["--preview", str(review)]):
                main()
            self.assertEqual([p.name for p in review.iterdir()], ["001.wav"])
            self.assertFalse(output.exists())
            with patch("sys.argv", command + ["--select", "1", "--output", str(output)]):
                main()
            data = output.read_bytes()
            magic, version, count, start, end, skip, packets = struct.unpack_from("<6sHHIIHH", data)
            self.assertEqual((magic, version, count), (b"FCKRKN", 1, 1))
            self.assertTrue(3940 <= start <= 4000 and 5000 <= end <= 5060)
            self.assertEqual(packets, ((end - start) * 48 + skip + 959) // 960)
            a, b = decode(base), decode(mp3)
            shift, gain, _ = align(a.mean(1), b.mean(1), RATE, 5)
            self.assertEqual(shift, offset)
            # Independently trim the alternate at the known offset and use the manual packer.
            clip = root / "clip.wav"
            subprocess.run(["ffmpeg", "-v", "error", "-i", mp3, "-af",
                            f"aresample=48000,atrim=start_sample={(start + 375)*48}:end_sample={(end + 375)*48},volume={gain:.10g}",
                            "-ac", "2", "-c:a", "pcm_f32le", clip], check=True)
            manual = root / "manual.fckrkn"
            pack(manual, [start, end, clip])
            self.assertTrue(data == manual.read_bytes())

    def test_negative_offset_and_no_false_candidates(self):
        other = self.base[3000:] * 0.25
        shift, gain, _ = align(self.base, other, RATE, 2)
        self.assertEqual(shift, -3000)
        self.assertAlmostEqual(gain, 4)
        self.assertEqual(differences(self.base[3000:, None], other[:, None] * gain, 250), [])

    def test_selected_intervals_respect_format_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "test.fckrkn"
            for clips in ([0, 60001, "unused"], [0, 1, "unused"] * 65,
                          [0, 50, "unused", 49, 60, "unused"]):
                with self.assertRaises(ValueError):
                    pack(out, clips, offset_frames=1200)
                self.assertFalse(out.exists())

    def test_ambiguous_silent_unrelated_and_changed_timeline(self):
        tone = np.sin(2 * np.pi * 440 * np.arange(len(self.base)) / RATE)
        for a, b in [(tone, tone), (self.base, np.zeros_like(self.base)), (self.base, self.base[::-1]),
                     (self.base, np.insert(self.base, RATE * 6, np.zeros(1000)))]:
            with self.assertRaisesRegex(ValueError, "unreliable alignment"):
                align(a, b, RATE, 2)


if __name__ == "__main__":
    unittest.main()
