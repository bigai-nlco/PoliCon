"""Utility helpers for data and model operations."""

from importlib import import_module as _import_module

# Lazy exports to avoid importing heavy dependencies at package import time.
_EXPORTS = {
    "load_json": ".load_json",
    "load_jsonl": ".load_json",
    "save_json": ".save_json",
    "save_jsonl": ".save_json",
    "continue_save_json": ".save_json",
    "apply_template": ".apply_template",
    "apply_template_vllm": ".apply_template",
    "apply_template_multi_sys": ".apply_template",
    "apply_template_multi": ".apply_template",
    "apply_template_single": ".apply_template",
    "apply_template_mistral": ".apply_template",
    "gen_model_responses": ".call_models",
    "gen_chatgpt_outputs": ".call_gpt",
    "sampling_data": ".sample_data",
    "load_models": ".load_models",
}

def __getattr__(name):
    if name in _EXPORTS:
        module = _import_module(_EXPORTS[name], package=__name__)
        return getattr(module, name)
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")

def __dir__():
    return sorted(set(list(globals().keys()) + list(_EXPORTS.keys())))

__all__ = sorted(_EXPORTS.keys())
