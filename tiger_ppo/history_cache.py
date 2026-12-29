"""Inference-only memoization of independent historical task graph embeddings."""
from __future__ import annotations

from types import MethodType
import torch


def cache_history_encoder(model):
    """Cache per-job encoder outputs with frozen parameters, never during training."""
    if model.training or any(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError('Historical embedding cache requires a frozen evaluation model')
    encoder = model.history_encoder
    original = encoder.forward
    cache = {}

    def cached(self, bank, indices):
        if self.training or not torch.is_inference_mode_enabled():
            return original(bank, indices)
        ids = indices.detach().cpu().tolist()
        for job_id in ids:
            if job_id not in cache:
                index = torch.tensor([job_id], dtype=indices.dtype, device=indices.device)
                embedding, reconstruction = original(bank, index)
                cache[job_id] = (embedding[0], reconstruction)
        return torch.stack([cache[i][0] for i in ids]), torch.stack([cache[i][1] for i in ids]).mean()

    encoder.forward = MethodType(cached, encoder)
    return original, cache


class CacheMismatch(RuntimeError):
    """A replay must restart from its scenario boundary without the cache."""


def guarded_history_cache(model, check_interval=100, margin=1e-4):
    """Use the original encoder at near-ties and periodically audit full logits."""
    original_encoder, cache = cache_history_encoder(model)
    cached_encoder = model.history_encoder.forward
    original_forward = model.forward
    calls = 0

    def guarded(self, obs, mode='joint'):
        nonlocal calls
        calls += 1
        output = original_forward(obs, mode)
        logits = output['logits']
        top = torch.topk(logits, min(2, logits.numel())).values
        near_tie = len(top) == 2 and float(top[0] - top[1]) <= margin
        audit = calls == 1 or calls % check_interval == 0
        if audit or near_tie:
            self.history_encoder.forward = original_encoder
            try:
                reference = original_forward(obs, mode)
            finally:
                self.history_encoder.forward = cached_encoder
            if audit and (not torch.allclose(logits, reference['logits'], atol=1e-5, rtol=1e-5)
                          or int(logits.argmax()) != int(reference['logits'].argmax())):
                raise CacheMismatch('Cached policy logits differ from original inference')
            return reference
        return output

    model.forward = MethodType(guarded, model)

    def restore():
        model.forward = original_forward
        model.history_encoder.forward = original_encoder

    return restore, cache


def exact_history_cache(model, max_entries=2048, audit_every=256):
    """Memoize the original encoder on identical ordered batch indices only."""
    from collections import OrderedDict
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError('Exact cache requires frozen inference parameters')
    encoder = model.history_encoder
    original = encoder.forward
    entries = OrderedDict()
    hits = 0

    def cached(self, bank, indices):
        nonlocal hits
        if self.training or not torch.is_inference_mode_enabled():
            return original(bank, indices)
        key = (id(bank), str(indices.device), str(indices.dtype), tuple(indices.detach().cpu().tolist()))
        if key not in entries:
            result = original(bank, indices)
            entries[key] = result
            if len(entries) > max_entries:
                entries.popitem(last=False)
            return result
        hits += 1
        entries.move_to_end(key)
        result = entries[key]
        if hits % audit_every == 0:
            reference = original(bank, indices)
            if not all(torch.equal(a, b) for a, b in zip(result, reference)):
                raise CacheMismatch('Exact batch history cache differs from original encoder')
        return result

    encoder.forward = MethodType(cached, encoder)

    def restore():
        encoder.forward = original

    return restore, entries
