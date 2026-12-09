"""One model per QuantiPhy/configs/*.yaml, run through the QuantiPhy repo's own code
(qp.backends for the model, qp.data for frame sampling, qp.prompting for prompt and parsing).

Drop a new YAML into QuantiPhy/configs/ and it shows up as "qp:<name>" in the app.
"""
import math
from time import perf_counter

from .._paths import QUANTIPHY_ROOT
from ..media import image_as_video
from . import Answer, PhysicsQAModel, guess_unit, question_unit, register
from ..prepared_cache import prepared_frames, preparation_key

CONFIG_DIR = QUANTIPHY_ROOT / "configs"
IMAGE_NOTE = " (The input is a single still image, not a video.)"


class QPConfigModel(PhysicsQAModel):
    """A QuantiPhy YAML config: loads its backend once and answers one question at a time."""

    def __init__(self, config_path):
        from qp.backends import build_backend
        from qp.config import load_config
        from qp.prompting import PARSERS, SYSTEM_PROMPT

        self.cfg = load_config(config_path)
        self.parse = PARSERS[self.cfg.answer_parser]
        self.system_prompt = self.cfg.system_prompt or SYSTEM_PROMPT
        self.backend = build_backend(self.cfg)

    def _frames(self, media):
        from qp.data import sample_video

        cfg = self.cfg
        if media.kind == "video":
            return sample_video(media.path, media.fps, cfg.num_frames, cfg.min_pixels, cfg.max_pixels)
        video, metadata = image_as_video(media.path, 2, cfg.min_pixels, cfg.max_pixels)
        if cfg.backend != "hf_multimodal":  # API backends get the picture once
            video, metadata = video[:1], {**metadata, "frames_indices": [0], "total_num_frames": 1}
        return video, metadata

    def answer(self, media, prior, question, depth_info=""):
        from qp.prompting import build_question_text

        started = perf_counter()
        key = preparation_key(media, self.cfg)
        video, metadata, preparation_hit = prepared_frames.get(key, lambda: self._frames(media))
        prepared = perf_counter()
        user_text = build_question_text(question, prior, depth_info)
        if media.kind == "image":
            user_text += IMAGE_NOTE
        user_text += self.cfg.prompt_suffix
        raw = self.backend.generate(video, metadata, user_text, self.system_prompt)
        generated = perf_counter()
        value = self.parse(raw)
        finished = perf_counter()
        return Answer(
            value=None if math.isnan(value) else value,
            unit=guess_unit(raw) or question_unit(question),
            raw_text=raw,
            extra={
                "model_id": self.cfg.model_id,
                "system_prompt": self.system_prompt,
                "user_prompt": user_text,
                "frames": f"{tuple(video.shape)} (T, C, H, W), fps={metadata['fps']}",
                "Preparation cache hit": preparation_hit,
                "Timing (seconds)": dict(preparation=prepared-started, generation=generated-prepared,
                                          parsing=finished-generated, total=finished-started),
            },
        )


def _register_configs():
    import yaml

    for path in sorted(CONFIG_DIR.glob("*.yaml")):
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except Exception:
            continue
        name = data.get("name", path.stem)
        desc = f"QuantiPhy config {path.name}: {data.get('model_id', '?')} ({data.get('backend', 'hf_multimodal')})"
        register(f"qp:{name}", lambda p=path: QPConfigModel(p), description=desc)


_register_configs()
