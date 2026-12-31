"""The text tokenizer, loaded from a tiny local tokenizer (no download, no model)."""

import json
import os
import tempfile
import unittest
from unittest import mock

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

import generator

BOS, EOS = "<|begin_of_text|>", "<|end_of_text|>"


def _write(directory: str, bos=BOS, eos=EOS) -> None:
    tokenizer = Tokenizer(WordLevel({"[UNK]": 0, "hello": 1, "there": 2}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.add_special_tokens([BOS, EOS])  # ids 3 and 4
    tokenizer.save(os.path.join(directory, "tokenizer.json"))
    with open(os.path.join(directory, "tokenizer_config.json"), "w", encoding="utf-8") as f:
        json.dump({"bos_token": bos, "eos_token": eos}, f)


class TextTokenizerTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name

    def _load(self, name: str, revision: str = ""):
        with mock.patch.dict(os.environ, {"MISO_TTS_TOKENIZER": name, "MISO_TTS_TOKENIZER_REVISION": revision}):
            return generator.load_llama3_tokenizer()

    def test_encode_wraps_the_text_in_bos_and_eos(self):
        _write(self.dir)
        self.assertEqual(self._load(self.dir).encode("hello there"), [3, 1, 2, 4])
        self.assertEqual(self._load(self.dir).encode(""), [3, 4])

    def test_special_tokens_may_be_objects(self):
        _write(self.dir, bos={"content": BOS, "lstrip": False}, eos={"content": EOS})
        self.assertEqual(self._load(self.dir).encode("hello"), [3, 1, 4])

    def test_a_tokenizer_without_its_special_tokens_is_refused(self):
        _write(self.dir, eos="<nope>")
        with self.assertRaisesRegex(ValueError, "<nope>"):
            self._load(self.dir)

    def test_the_default_mirror_is_pinned_and_another_repo_is_not(self):
        _write(self.dir)

        def download(_repo, filename, revision=None):
            return os.path.join(self.dir, filename)

        for name, revision, expected in (
            ("unsloth/Llama-3.2-1B", "", "9535bd9b1d1dea6acafbdc4813b728796aeb28da"),
            ("unsloth/Llama-3.2-1B", "abc", "abc"),
            ("meta-llama/Llama-3.2-1B", "", None),
        ):
            with mock.patch.object(generator, "hf_hub_download", side_effect=download) as fetch:
                self._load(name, revision)
            self.assertEqual(
                [c.kwargs["revision"] for c in fetch.call_args_list], [expected] * 2, (name, revision)
            )
            self.assertEqual({c.args[0] for c in fetch.call_args_list}, {name})

    def test_default_mirror_spellings_keep_the_commit_pin(self):
        _write(self.dir)

        def download(_repo, filename, revision=None):
            return os.path.join(self.dir, filename)

        for name in (
            "",
            "  unsloth/Llama-3.2-1B  ",
            "unsloth/llama-3.2-1b",
            "https://huggingface.co/unsloth/Llama-3.2-1B",
            "https://huggingface.co/unsloth/llama-3.2-1b/",
        ):
            with mock.patch.object(generator, "hf_hub_download", side_effect=download) as fetch:
                self._load(name)
            self.assertEqual(
                [c.kwargs["revision"] for c in fetch.call_args_list],
                ["9535bd9b1d1dea6acafbdc4813b728796aeb28da"] * 2,
                name,
            )
            self.assertEqual({c.args[0] for c in fetch.call_args_list}, {"unsloth/Llama-3.2-1B"}, name)


if __name__ == "__main__":
    unittest.main()
