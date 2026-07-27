"""MuQ-MuLan scoring pipeline for the encoder-swap probe.

The released TuneJury checkpoint (``tunejury.pt``) reads LAION-CLAP and MERT
features and is served by :class:`tunejury.score.Scorer`. The encoder-swap
probe (``tunejury_muq_leave_MA.pt``, Appendix D) replaces both encoders with
MuQ-MuLan-large, whose joint audio and text embeddings are 512-d each, so the
head takes a 1024-d input instead of 2048-d.

This module keeps that path separate from :mod:`tunejury.score` so the encoder
swap cannot perturb the released CLAP+MERT numbers.

Conventions match the runs behind the paper's encoder-swap table:

* audio is loaded with ``torchaudio``, mixed to mono, resampled to 24 kHz, and
  truncated to ``audio_seconds`` (default 120, the value used in the paper);
* an empty prompt maps to a 512-d zero vector rather than the MuQ-MuLan
  encoding of the empty string, matching Section 3 and the CLAP+MERT path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torchaudio

from .model import TuneJury

MUQ_HF_NAME = "OpenMuQ/MuQ-MuLan-large"
MUQ_SR = 24_000
MUQ_EMBED_DIM = 512
#: Audio truncation used for every MuQ number reported in the paper. MuQ-MuLan
#: accepts longer inputs, but the reported values depend on this cap, so it is
#: pinned here rather than left to the caller's default.
DEFAULT_AUDIO_SECONDS = 120.0


def _hidden_widths(state: dict) -> list[int]:
    """Recover the head's hidden widths from a checkpoint state dict."""
    widths = []
    for key in sorted(state, key=lambda k: int(k.split(".")[1])):
        if not key.endswith(".weight"):
            continue
        tensor = state[key]
        if tensor.dim() == 2:
            widths.append(tensor.shape[0])
    return widths[:-1]  # drop the scalar output layer


def _to_net_prefix(state: dict) -> dict:
    """Rename ``score.*`` parameters to the ``net.*`` names used by TuneJury."""
    if any(k.startswith("net.") for k in state):
        return state
    return {k.replace("score.", "net.", 1): v for k, v in state.items()}


@dataclass
class MuQScorer:
    """TuneJury scoring head on frozen MuQ-MuLan-large embeddings."""

    head: TuneJury
    muq: object  # muq.MuQMuLan
    device: str
    audio_seconds: float = DEFAULT_AUDIO_SECONDS

    @classmethod
    def from_pretrained(
        cls,
        head_ckpt_path: str,
        device: str | None = None,
        audio_seconds: float = DEFAULT_AUDIO_SECONDS,
    ) -> "MuQScorer":
        from muq import MuQMuLan

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        state = torch.load(head_ckpt_path, map_location=device, weights_only=False)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        head = TuneJury(
            input_dim=2 * MUQ_EMBED_DIM, hidden_layers=_hidden_widths(state)
        )
        head.load_state_dict(_to_net_prefix(state))
        head.eval().to(device)

        muq = MuQMuLan.from_pretrained(MUQ_HF_NAME).to(device).eval()
        return cls(head=head, muq=muq, device=device, audio_seconds=audio_seconds)

    @torch.no_grad()
    def _audio_embed(self, audio_path: str) -> torch.Tensor:
        wav, sr = torchaudio.load(audio_path)
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        if sr != MUQ_SR:
            wav = torchaudio.functional.resample(wav, sr, MUQ_SR)
        limit = int(self.audio_seconds * MUQ_SR)
        if wav.shape[-1] > limit:
            wav = wav[..., :limit]
        return self.muq(wavs=wav.to(self.device)).squeeze(0)

    @torch.no_grad()
    def _text_embed(self, prompt: str) -> torch.Tensor:
        if not prompt:
            return torch.zeros(MUQ_EMBED_DIM, device=self.device)
        return self.muq(texts=[prompt]).squeeze(0)

    @torch.no_grad()
    def score(self, audio_path: str, prompt: str = "") -> float:
        """Score one clip against an optional prompt."""
        features = torch.cat(
            [self._audio_embed(audio_path), self._text_embed(prompt)], dim=0
        )
        return float(self.head(features.unsqueeze(0).float()).item())

    @torch.no_grad()
    def score_batch(
        self, audio_paths: Sequence[str], prompts: Sequence[str] | None = None,
    ) -> list[float]:
        prompts = prompts or [""] * len(audio_paths)
        return [
            self.score(path, prompt=prompt)
            for path, prompt in zip(audio_paths, prompts)
        ]
