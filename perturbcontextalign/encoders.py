"""Optional text-to-vector adapters and an explicit extension registry.

Precomputed representations are the default evaluation input. Optional model
adapters load local files only and are not imported by the evaluation CLI.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol, Sequence, runtime_checkable
import hashlib
import json

import numpy as np


@runtime_checkable
class TextEncoder(Protocol):
    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return one finite vector per input text, retaining input order."""


_REGISTRY: dict[str, Callable[..., TextEncoder]] = {}


def register_encoder(name: str, factory: Callable[..., TextEncoder], *, replace: bool = False) -> None:
    if not name or not callable(factory):
        raise ValueError("encoder registration requires a name and callable factory")
    if name in _REGISTRY and not replace:
        raise ValueError(f"encoder already registered: {name}")
    _REGISTRY[name] = factory


def create_encoder(name: str, **options: Any) -> TextEncoder:
    if name not in _REGISTRY:
        raise ValueError(f"unknown encoder {name!r}; registered: {sorted(_REGISTRY)}")
    encoder = _REGISTRY[name](**options)
    if not isinstance(encoder, TextEncoder) or not callable(getattr(encoder, "encode", None)):
        raise TypeError("encoder factory must return an object with encode(texts)")
    return encoder


def available_encoders() -> tuple[str, ...]:
    return tuple(sorted(_REGISTRY))


def _validated_vectors(values: Any, n: int, normalize: bool) -> np.ndarray:
    matrix = np.asarray(values)
    if matrix.ndim != 2 or matrix.shape[0] != n or not matrix.shape[1]:
        raise ValueError("encoder output must have one nonempty vector per text")
    if matrix.dtype.kind not in "fiu" or not np.isfinite(matrix).all():
        raise ValueError("encoder output must be finite numeric values")
    if normalize:
        # Keep the archived float32 normalization for its ordinary finite
        # range, while refusing overflow/underflow instead of returning NaN
        # or silently replacing a finite vector by zeros.
        original_nonzero = np.any(matrix != 0, axis=1)
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            matrix = matrix.astype(np.float32)
            norm = np.linalg.norm(matrix, axis=1, keepdims=True)
        if not np.isfinite(matrix).all() or not np.isfinite(norm).all():
            raise ValueError("encoder vectors exceed the safe float32 normalization range")
        if np.any((norm[:, 0] == 0) & original_nonzero):
            raise ValueError("encoder vector norms underflow at float32 precision")
        matrix = matrix / np.maximum(norm, 1e-12)
        if not np.isfinite(matrix).all():
            raise ValueError("encoder normalization produced nonfinite values")
    return matrix


@dataclass
class CallableEncoder:
    """Adapt any user-supplied embedding function without model assumptions."""
    function: Callable[[Sequence[str]], Any]
    normalize: bool = False

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return _validated_vectors(self.function(list(texts)), len(texts), self.normalize)


@dataclass
class PrecomputedEncoder:
    """Text-keyed lookup for vectors already produced by a frozen encoder."""
    vectors: dict[str, Any]
    normalize: bool = False

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        missing = [text for text in texts if text not in self.vectors]
        if missing:
            raise ValueError(f"no precomputed vector for {len(missing)} input text(s)")
        return _validated_vectors([self.vectors[text] for text in texts], len(texts), self.normalize)


class SentenceTransformerEncoder:
    """Local sentence-transformers adapter using the original encode convention.

    This delegates pooling to the checkpoint's sentence-transformers modules,
    as in the archived BGE-M3 and Qwen3-Embedding baseline producer. It does not
    replace that checkpoint configuration with a generic pooling rule.
    """
    def __init__(self, model_path: str, *, device: str = "cpu", batch_size: int = 32,
                 max_length: int = 512, trust_remote_code: bool = False) -> None:
        if batch_size < 1 or max_length < 1:
            raise ValueError("batch_size and max_length must be positive")
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_path, device=device, local_files_only=True,
                                         trust_remote_code=trust_remote_code)
        self.model.max_seq_length = max_length
        self.batch_size = batch_size

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        values = self.model.encode(list(texts), batch_size=self.batch_size,
                                   show_progress_bar=False, convert_to_numpy=True,
                                   normalize_embeddings=True)
        return _validated_vectors(values, len(texts), normalize=False)


class TransformersEncoder:
    """Local Hugging Face encoder with explicitly selected masked-mean or CLS pooling.

    These two pooling conventions reproduce the forms used by the archived
    SapBERT/BiomedBERT and MedCPT adapters, respectively. Model revisions and
    local weight hashes belong in the caller's provenance. Merely matching a
    model name does not establish identity with the archived baseline weights.
    """
    def __init__(self, model_path: str, *, pooling: str, device: str = "cpu",
                 batch_size: int = 32, max_length: int = 512,
                 trust_remote_code: bool = False) -> None:
        if pooling not in {"mean", "cls"}:
            raise ValueError("pooling must be explicitly 'mean' or 'cls'")
        if batch_size < 1 or max_length < 1:
            raise ValueError("batch_size and max_length must be positive")
        from transformers import AutoModel, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True,
                                                       trust_remote_code=trust_remote_code)
        self.model = AutoModel.from_pretrained(model_path, local_files_only=True,
                                               trust_remote_code=trust_remote_code).to(device)
        self.model.eval()
        self.pooling, self.device = pooling, device
        self.batch_size, self.max_length = batch_size, max_length

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        import torch
        chunks = []
        for start in range(0, len(texts), self.batch_size):
            batch = self.tokenizer(list(texts[start:start + self.batch_size]), padding=True,
                                   truncation=True, max_length=self.max_length,
                                   return_tensors="pt")
            batch = {key: value.to(self.device) for key, value in batch.items()}
            with torch.inference_mode():
                state = self.model(**batch).last_hidden_state
                if self.pooling == "cls":
                    values = state[:, 0]
                else:
                    mask = batch["attention_mask"].unsqueeze(-1).to(state.dtype)
                    values = (state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            chunks.append(values.float().cpu().numpy())
        if not chunks:
            raise ValueError("provide at least one text")
        return _validated_vectors(np.concatenate(chunks), len(texts), normalize=True)


def embedding_fingerprint(texts: Sequence[str], *, encoder: str, options: dict[str, Any]) -> str:
    """Hash ordered literal texts and declared encoder options for cache identity."""
    payload = {"texts": list(texts), "encoder": encoder, "options": options}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def encode_conditions(conditions, encoder: TextEncoder, *, text_column: str,
                      id_column: str = "condition_id", provenance: dict[str, Any] | None = None):
    """Encode an explicitly chosen text column while binding vectors to IDs.

    The caller defines the text view and records checkpoint/revision details.
    No expression, split label or donor field is appended to text implicitly.
    """
    from .data import MatrixData
    if id_column not in conditions or text_column not in conditions:
        raise ValueError("the declared ID and text columns must both exist")
    if conditions[text_column].isna().any():
        raise ValueError("the selected text column contains missing text")
    texts = conditions[text_column].astype(str).tolist()
    if any(not text.strip() for text in texts):
        raise ValueError("the selected text column contains empty text")
    values = _validated_vectors(encoder.encode(texts), len(texts), normalize=False)
    declared = dict(provenance or {})
    declared.update({"text_column": text_column,
                     "encoder_class": type(encoder).__module__ + "." + type(encoder).__qualname__,
                     "ordered_text_sha256": hashlib.sha256(json.dumps(texts, ensure_ascii=False,
                                                                         separators=(",", ":")).encode()).hexdigest()})
    return MatrixData(values, conditions[id_column].to_numpy(), provenance=declared)


register_encoder("callable", CallableEncoder)
register_encoder("precomputed", PrecomputedEncoder)
register_encoder("sentence-transformers", SentenceTransformerEncoder)
register_encoder("transformers", TransformersEncoder)
