"""Maya 2 Native on the Mac, through mlx-audio.

Built-in voices (20, see engine.voices) or a copied voice from a 3-10 s clip
plus its exact transcript. Language codes: hi, en, and 10 other Indian languages.
Run inside .venv-mlx.
"""
from __future__ import annotations

import numpy as np

from pipeline.backends.base import Voice, VoiceEngine, collect_audio, seed_everything

DEFAULT_MODEL = "aruntemme/maya2-native-mlx-8bit"


class MayaMLX(VoiceEngine):
    name = "maya_mlx"
    sample_rate = 24000

    def __init__(self, model: str | None = None):
        super().__init__(model or DEFAULT_MODEL)

    def load(self) -> None:
        if self._model is None:
            from mlx_audio.tts.utils import load
            self._model = load(self.model_id)
            self.sample_rate = int(getattr(self._model, "sample_rate", 24000))

    @property
    def voices(self) -> list[str]:
        self.load()
        v = getattr(self._model, "voices", [])
        return list(v.keys()) if isinstance(v, dict) else list(v)

    def synthesize(self, text: str, voice: Voice, *, lang: str = "hi", seed: int = 0, **gen) -> np.ndarray:
        self.load()
        seed_everything(seed)
        gen.pop("description", None)
        history = gen.pop("history", None)
        kw: dict = {"lang_code": lang, **gen}
        if voice.ref_audio:
            kw.update(ref_audio=voice.ref_audio, ref_text=voice.ref_text,
                      ref_lang=voice.ref_lang or lang)
        else:
            kw["voice"] = voice.builtin
        if history:
            return self._generate_with_history(text, voice, history, kw)
        return collect_audio(self._model.generate(text, **kw))

    def _generate_with_history(self, text: str, voice: Voice, history: list[tuple[str, str, str]],
                               kw: dict) -> np.ndarray:
        """Speak `text` after hearing the last few lines of the conversation.

        `history` is a list of (voice name, words, clip path). Maya's library accepts only one
        earlier clip, so its prompt builder is swapped for this call. The speaker's own reference
        clip goes first, and the voice-identity signal is applied only to that clip and the new
        line, so the other host's lines give context without being copied.
        """
        if not voice.ref_audio or not voice.builtin:
            raise ValueError("Conversation history needs a voice with both a name and a reference clip")
        from mlx_audio.tts.models.maya2 import maya2 as maya_module
        past = [(name, words, self._model._reference(path, "icl")[0]) for name, words, path in history]

        def pack(tokenizer, new_text, lang, _voice=None, ref_text=None, ref_codes=None, ref_lang=None):
            q = ref_codes.shape[0]
            tokens, kinds, codes = [], [], []

            def add_text(content: str, language: str | None) -> int:
                ids = [] if language is None else [tokenizer.convert_tokens_to_ids(f"<|lang:{language}|>")]
                ids += tokenizer.encode(content, add_special_tokens=False)
                ids.append(tokenizer.convert_tokens_to_ids("<|audio|>"))
                if any(i is None or i < 0 for i in ids):
                    raise ValueError("Tokenizer is missing Maya2 control tokens")
                tokens.extend(ids)
                kinds.extend([0] * len(ids))
                codes.extend([[-1] * q for _ in ids])
                return len(tokens) - 1

            def add_audio(clip_codes) -> None:
                n = clip_codes.shape[1]
                tokens.extend([0] * (n + 1))
                kinds.extend([1] * n + [3])
                codes.extend(np.asarray(clip_codes).T.tolist() + [[-1] * q])

            own_clip = add_text(f"{{{voice.builtin}}}: {ref_text.strip()}", ref_lang or lang)
            add_audio(ref_codes)
            for name, words, clip_codes in past:
                add_text(f"{{{name}}}: {words.strip()}", None)
                add_audio(clip_codes)
            new_line = add_text(f"{{{voice.builtin}}}: {new_text.strip()}", None)
            return {"tokens": tokens, "kind": kinds, "codes": codes, "sentinels": [own_clip, new_line]}

        original = maya_module.pack_prompt
        maya_module.pack_prompt = pack
        try:
            return collect_audio(self._model.generate(text, **kw))
        finally:
            maya_module.pack_prompt = original
