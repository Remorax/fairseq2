from __future__ import annotations

from dataclasses import dataclass

_DEFAULT_FASTTEXT_PATH = "/fs/alvis0/viyer/models/langid/lid.176.bin"


@dataclass
class LangIdConfig:
    """Configuration for the language identification model.

    Currently uses fasttext; ``model_path`` points at a fasttext .bin file
    (e.g. lid.176.bin from https://fasttext.cc/docs/en/language-identification.html).
    """
    model_path: str = _DEFAULT_FASTTEXT_PATH


class LangConsistencyChecker:
    """Detects whether two strings are written in the same language.

    The fasttext model is loaded lazily on first use.
    """

    def __init__(self, config: LangIdConfig | None = None) -> None:
        self.config = config or LangIdConfig()
        self._model = None

    def _get_model(self):
        if self._model is None:
            import fasttext
            self._model = fasttext.load_model(self.config.model_path)
        return self._model

    def detect(self, text: str) -> str:
        if not text:
            return "unknown"
        clean = text.replace("\n", " ").strip()
        if not clean:
            return "unknown"
        return self._get_model().predict(clean, k=1)[0][0].replace("__label__", "")

    def check(self, pred_text: str, ref_text: str) -> bool:
        return self.detect(ref_text) == self.detect(pred_text)
