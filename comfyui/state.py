"""ComfyUI-owned state shared by patcher clones of a compressed model."""

from collections import OrderedDict
from dataclasses import dataclass, field
from weakref import WeakKeyDictionary


@dataclass
class AdapterState:
    running: bool = False
    sampling: bool = False
    run_hooks: object = None
    metadata_hook: object = None
    cover_hook: object = None
    budget: tuple = (0, 1024)
    patches: object = field(default_factory=object)
    patcher: object = None
    factors: tuple = field(default_factory=lambda: ({}, set()))
    loras: OrderedDict = field(default_factory=OrderedDict)
    lora_hooks: list = field(default_factory=list)


_states = WeakKeyDictionary()


def state(model):
    if model not in _states:
        _states[model] = AdapterState()
    return _states[model]


def models():
    """The compressed models that are alive."""
    return list(_states)
