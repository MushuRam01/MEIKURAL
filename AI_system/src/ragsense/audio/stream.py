"""Bounded mono float32 decoding with one consistent continuous resampler."""

import json
import subprocess
import tempfile

import numpy as np


def decoder_version():
    return (
        subprocess.run(
            ["ffmpeg", "-version"], capture_output=True, text=True, check=True
        ).stdout.splitlines()[0]
        + "; arithmetic_channel_mean_pan_v1"
    )


def blocks(path, sample_rate, block_samples=65536):
    channels = json.loads(
        subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=channels",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )["streams"][0]["channels"]
    if not 1 <= channels <= 64:
        raise ValueError("Unsupported audio channel count")
    mean = "pan=mono|c0=" + "+".join(
        f"{1 / channels:.17g}*c{i}" for i in range(channels)
    )
    command = [
        "ffmpeg",
        "-hide_banner",
        "-v",
        "error",
        "-xerror",
        "-threads",
        "1",
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-af",
        mean,
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-threads",
        "1",
        "-f",
        "f32le",
        "-",
    ]
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors)
        try:
            while True:
                data = process.stdout.read(block_samples * 4)
                if not data:
                    break
                if len(data) % 4:
                    raise ValueError("Truncated PCM sample")
                values = np.frombuffer(data, dtype="<f4").copy()
                if not np.isfinite(values).all():
                    raise ValueError("Nonfinite decoded audio")
                yield values
            if process.wait() != 0:
                errors.seek(0)
                raise RuntimeError(
                    f"Decode failed: {path}: {errors.read().decode(errors='replace')}"
                )
        finally:
            process.stdout.close()
            if process.poll() is None:
                process.terminate()
            process.wait()


def count_samples(path, sample_rate):
    return sum(len(block) for block in blocks(path, sample_rate))


def window_bounds(total, window, stride):
    if total <= 0:
        return
    start = 0
    while True:
        valid = min(window, total - start)
        yield start, valid
        if start + window >= total:
            break
        start += stride


def windows(path, sample_rate, total, window, stride):
    stream = blocks(path, sample_rate)
    buffer = np.empty(0, dtype=np.float32)
    base = 0
    decoded = 0
    try:
        for start, valid in window_bounds(total, window, stride):
            while base + len(buffer) < start + valid:
                try:
                    part = next(stream)
                except StopIteration as error:
                    raise ValueError(
                        "Audio shorter than frozen sample index"
                    ) from error
                decoded += len(part)
                buffer = np.concatenate([buffer, part])
            offset = start - base
            yield start, buffer[offset : offset + valid].copy()
            discard = min(start + stride - base, len(buffer))
            buffer = buffer[discard:]
            base += discard
        for part in stream:
            decoded += len(part)
        if decoded != total:
            raise ValueError("Audio sample count changed since indexing")
    finally:
        stream.close()
