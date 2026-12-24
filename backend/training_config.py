"""Training configuration: validate config and build CLI arguments."""
import math

_META_KEYS = {"source", "origin", "meta", "provenance"}

def _validate_hidden(value):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("hidden must be an int")
    if not 16 <= value <= 2048:
        raise ValueError("hidden must be in 16..2048")
    return value

def _validate_lr(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("learning_rate must be a number")
    if not math.isfinite(value) or not 0 < value < 1:
        raise ValueError("learning_rate must be finite and in (0, 1)")
    return value

def training_arguments(config):
    """Pure function: build training CLI args from validated config."""
    if not isinstance(config, dict):
        raise ValueError("config must be a dict")
    hidden = _validate_hidden(config.get("hidden", 128))
    lr = _validate_lr(config.get("learning_rate", 0.001))
    return ["--hidden", hidden, "--learning-rate", lr]
