"""Model interface and registry.

A model is any object with

    answer(media: MediaInput, prior: str, question: str, depth_info: str = "") -> Answer

Register a factory under a name and it appears in the app's model dropdown:

    from prototype.models import PhysicsQAModel, Answer, register

    @register("my_model")
    class MyModel(PhysicsQAModel):
        def answer(self, media, prior, question, depth_info=""):
            return Answer(value=1.0, unit="m", raw_text="1.0 m")

Factories are only called when the model is picked, so heavy loading belongs in __init__.
"""
import math
import re
from dataclasses import dataclass, field
from typing import Callable

from ..media import MediaInput  # noqa: F401  (re-exported for model authors)

MODELS: dict[str, Callable[[], "PhysicsQAModel"]] = {}
DESCRIPTIONS: dict[str, str] = {}


@dataclass
class Answer:
    value: float | None  # parsed number; None/NaN if the reply had no number
    unit: str | None = None
    raw_text: str = ""  # what the model actually said
    extra: dict = field(default_factory=dict)  # debug info shown in the app (prompt, frames, ...)
    evidence: dict | None = None  # optional, actual measurement provenance (not generated explanation)

    @property
    def ok(self):
        return self.value is not None and not math.isnan(self.value)


class PhysicsQAModel:
    name = "base"

    def answer(self, media, prior, question, depth_info="") -> Answer:
        raise NotImplementedError


def register(name, factory=None, description=""):
    """Register `factory` (a class or zero-arg callable) as `name`. Works as a decorator too."""
    def wrap(f):
        MODELS[name] = f
        DESCRIPTIONS[name] = description or (f.__doc__ or "").strip().split("\n")[0]
        return f
    return wrap(factory) if factory is not None else wrap


def available_models():
    return list(MODELS)


def build_model(name) -> PhysicsQAModel:
    if name not in MODELS:
        raise KeyError(f"Unknown model {name!r}; available: {available_models()}")
    model = MODELS[name]()
    model.name = name
    return model


_UNIT_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?\s*([A-Za-z°²³/^\d.]+(?:/[A-Za-z²³^\d]+)?)")


def guess_unit(text):
    """Unit written right after the first number in `text`, e.g. '2.5 cm/s' -> 'cm/s'."""
    match = _UNIT_RE.search(str(text or ""))
    if not match:
        return None
    unit = match.group(1).rstrip(".")
    return unit if re.search(r"[A-Za-z°]", unit) else None


def question_unit(question):
    """Unit a question asks for, e.g. '... velocity of the car in m/s?' -> 'm/s'."""
    match = re.search(r"\bin\s+([A-Za-z°][A-Za-z°²³/^\d]*)\s*[?.]?\s*$", str(question or "").strip())
    return match.group(1) if match else None


# Built-in models register themselves on import. Order = order in the dropdown.
from . import stub  # noqa: E402,F401
from . import qp_models  # noqa: E402,F401
from . import geometry  # noqa: E402,F401
