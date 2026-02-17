"""Unit tests for MHIM masking / candidate scaffolding."""

import pytest
import torch

from safespeech.models.mitigator import HateIntensityMitigator


class TestMitigatorMasking:
    @pytest.mark.unit
    def test_create_masked_text_masks_exact_tokens_only(self):
        m = HateIntensityMitigator.__new__(HateIntensityMitigator)
        m.mask_token = "[MASK]"

        text = "a ab abc ab"
        masked = m._create_masked_text(text, ["ab", "abc"])

        # First "ab" and "abc" should be masked; "a" should stay; last "ab" stays (only first match per word).
        assert masked == "a [MASK] [MASK] ab"

    @pytest.mark.unit
    def test_generate_candidate_texts_is_bounded_by_top_k_replacements(self):
        class DummyBatch(dict):
            def to(self, device):
                return self

        class DummyTokenizer:
            mask_token = "[MASK]"
            mask_token_id = 0
            _word_to_id = {
                "[MASK]": 0,
                "hate": 5,
                "speech": 6,
                "now": 7,
            }
            _id_to_word = {
                0: "[MASK]",
                2: "calm",
                3: "civil",
                4: "kind",
                5: "hate",
                6: "speech",
                7: "now",
            }

            def __call__(self, text, return_tensors="pt"):
                ids = [self._word_to_id.get(tok, 1) for tok in text.split()]
                return DummyBatch({"input_ids": torch.tensor([ids], dtype=torch.long)})

            def decode(self, token_ids, skip_special_tokens=True):
                if isinstance(token_ids, torch.Tensor):
                    token_ids = token_ids.tolist()
                words = [self._id_to_word.get(int(t), "unk") for t in token_ids]
                if skip_special_tokens:
                    words = [w for w in words if w != "[MASK]"]
                return " ".join(words)

        class DummyModel:
            def __call__(self, **encoded):
                input_ids = encoded["input_ids"][0]
                seq_len = input_ids.shape[0]
                vocab_size = 10
                logits = torch.zeros((1, seq_len, vocab_size), dtype=torch.float32)
                for pos, token_id in enumerate(input_ids.tolist()):
                    if token_id == 0:
                        logits[0, pos, 2] = 5.0
                        logits[0, pos, 3] = 4.0
                        logits[0, pos, 4] = 3.0
                return type("Output", (), {"logits": logits})()

        m = HateIntensityMitigator.__new__(HateIntensityMitigator)
        m.mask_token = "[MASK]"
        m.mask_token_id = 0
        m.device = "cpu"
        m.top_k_replacements = 3
        m.mlm_tokenizer = DummyTokenizer()
        m.mlm_model = DummyModel()

        candidates = m._generate_candidate_texts("hate speech now", ["hate", "speech"])

        assert len(candidates) <= m.top_k_replacements
        assert len(candidates) == 3
        assert candidates == ["calm calm now", "civil civil now", "kind kind now"]

    @pytest.mark.unit
    def test_select_words_to_mask_resolves_surface_tokens(self):
        m = HateIntensityMitigator.__new__(HateIntensityMitigator)

        text = "सब रंडी नाच देखने मे व्यस्त"
        # "रड" mirrors subword-aggregated explainer output, but surface token is "रंडी".
        selected = m._select_words_to_mask_from_text(text, ["रड"])

        assert selected == ["रंडी"]
