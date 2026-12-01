import tempfile
import unittest
from pathlib import Path

from server_stego import _format_humanizer_prompt, _prepare_prompt, _tokenize_cover
from stego_gui import _resolve_model_option


class StubTokenizer:
    def tokenize(self, text):
        return {
            b"draft": [10],
            b"draftcover": [99, 20],
            b"cover": [20],
        }[text]


class GPT2LargeOptionTests(unittest.TestCase):
    def test_resolves_hugging_face_alias_and_enforces_context_limit(self):
        self.assertEqual(
            _resolve_model_option(
                "https://huggingface.co/openai-community/gpt2-large/", 1024
            ),
            "openai-community/gpt2-large",
        )
        with self.assertRaisesRegex(ValueError, "1024"):
            _resolve_model_option("gpt2-large", 1025)

    def test_requires_existing_file_for_gguf_model(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "model.gguf"
            model_path.touch()
            self.assertEqual(_resolve_model_option(str(model_path), 2048), model_path)

        with self.assertRaises(FileNotFoundError):
            _resolve_model_option("missing-model.gguf", 1024)

    def test_gpt2_falls_back_to_separate_cover_tokenization(self):
        prompt_tokens, cover_tokens, generated_tokens = _tokenize_cover(
            StubTokenizer(), "draft", "cover", "gpt2-large"
        )

        self.assertEqual(prompt_tokens, [10])
        self.assertEqual(cover_tokens, [10, 20])
        self.assertEqual(generated_tokens, [20])

    def test_gpt2_uses_the_draft_as_its_prompt(self):
        self.assertEqual(_prepare_prompt("  source draft  ", "gpt2-large"), "source draft")

    def test_humanizer_uses_the_bundled_prompt_format(self):
        self.assertEqual(_format_humanizer_prompt("  source draft  "), "source draft\n\n")

    def test_gguf_still_rejects_prompt_tokenization_mismatch(self):
        with self.assertRaisesRegex(ValueError, "tokenization is not a prefix"):
            _tokenize_cover(StubTokenizer(), "draft", "cover", "model.gguf")


if __name__ == "__main__":
    unittest.main()