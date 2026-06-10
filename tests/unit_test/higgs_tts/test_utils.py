# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import base64
import io
import struct
import wave

import numpy as np

from sglang_omni.models.higgs_tts.utils import load_audio_to_24k


def _tiny_wav_bytes() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(struct.pack("<h", 0) * 100)
    return buf.getvalue()


def test_load_audio_to_24k_accepts_reference_base64_dict() -> None:
    encoded = base64.b64encode(_tiny_wav_bytes()).decode()
    audio, sample_rate = load_audio_to_24k({"base64": encoded, "media_type": "audio/wav"})
    assert sample_rate == 24000
    assert audio.dtype == np.float32
    assert audio.shape[0] == 100


def test_load_audio_to_24k_accepts_raw_base64_string() -> None:
    encoded = base64.b64encode(_tiny_wav_bytes()).decode()
    audio, sample_rate = load_audio_to_24k(encoded)
    assert sample_rate == 24000
    assert audio.shape[0] == 100


def test_load_audio_to_24k_accepts_data_uri_string() -> None:
    encoded = base64.b64encode(_tiny_wav_bytes()).decode()
    data_uri = f"data:audio/wav;base64,{encoded}"
    audio, sample_rate = load_audio_to_24k(data_uri)
    assert sample_rate == 24000
    assert audio.shape[0] == 100
