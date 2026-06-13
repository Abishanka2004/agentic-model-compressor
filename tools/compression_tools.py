import torch
import torch.nn as nn
from torch.nn.utils import prune
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from optimum.onnxruntime import ORTModelForSequenceClassification
import os
import gc

# ─────────────────────────────────────────
# 1. LOAD MODEL
# ─────────────────────────────────────────
def load_model(model_path: str):
    """Load a HuggingFace model and tokenizer from path or hub name."""
    print(f"[Tool] Loading model: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        torch_dtype=torch.float32
    )
    model.eval()
    return model, tokenizer


# ─────────────────────────────────────────
# 2. PROFILE MODEL
# ─────────────────────────────────────────
def profile_model(model: nn.Module) -> dict:
    """Returns memory footprint, parameter count, and layer breakdown."""
    print("[Tool] Profiling model...")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Estimate memory in MB (float32 = 4 bytes per param)
    memory_mb = (total_params * 4) / (1024 ** 2)

    # Layer breakdown
    layer_info = []
    for name, module in model.named_modules():
        if isinstance(module, (nn.Linear, nn.Embedding, nn.LayerNorm)):
            params = sum(p.numel() for p in module.parameters())
            layer_info.append({
                "name": name,
                "type": type(module).__name__,
                "params": params,
                "memory_mb": round((params * 4) / (1024 ** 2), 4)
            })

    report = {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "estimated_memory_mb": round(memory_mb, 2),
        "num_layers": len(layer_info),
        "layer_breakdown": layer_info[:10]  # top 10 layers
    }

    print(f"[Tool] Profile done — {total_params:,} params, ~{memory_mb:.1f} MB")
    return report


# ─────────────────────────────────────────
# 3. QUANTIZE MODEL (Dynamic INT8)
# ─────────────────────────────────────────
def quantize_model(model: nn.Module) -> nn.Module:
    """Apply dynamic INT8 quantization — no calibration data needed."""
    print("[Tool] Applying INT8 dynamic quantization...")

    quantized = torch.quantization.quantize_dynamic(
        model,
        {nn.Linear},       # quantize all Linear layers
        dtype=torch.qint8
    )

    print("[Tool] Quantization complete.")
    return quantized


# ─────────────────────────────────────────
# 4. PRUNE MODEL
# ─────────────────────────────────────────
def prune_model(model: nn.Module, sparsity: float = 0.3) -> nn.Module:
    """
    Apply unstructured L1 pruning to all Linear layers.
    sparsity: fraction of weights to zero out (0.3 = 30%)
    """
    print(f"[Tool] Pruning model at {sparsity*100:.0f}% sparsity...")

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            prune.l1_unstructured(module, name='weight', amount=sparsity)
            prune.remove(module, 'weight')  # make pruning permanent

    print("[Tool] Pruning complete.")
    return model


# ─────────────────────────────────────────
# 5. SAVE COMPRESSED MODEL
# ─────────────────────────────────────────
def save_model(model: nn.Module, tokenizer, save_path: str):
    """Save compressed model and tokenizer to disk."""
    os.makedirs(save_path, exist_ok=True)
    print(f"[Tool] Saving compressed model to {save_path}...")

    # quantized models can't use save_pretrained directly
    # so we save via torch.save
    torch.save(model, os.path.join(save_path, "model.pt"))
    tokenizer.save_pretrained(save_path)
    print("[Tool] Save complete.")