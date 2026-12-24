"""A later public bucket-policy Resource must fail the voice-clone privacy rule.

The rule used to stop at the first ``"Resource"`` (``re.search``). These cases are docs a
second statement would produce; the rule has to reject them, not only the live doc.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

_RULES = Path(__file__).resolve().parent / "test_repo_rules.py"
_RESOURCE = re.compile(r'"Resource": \["arn:aws:s3:::voice/([^"]*)"\]')


def _load_rules():
    spec = importlib.util.spec_from_file_location("repo_rules_under_test", _RULES)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _with_later_statement(doc: str, resource: str) -> str:
    needle = '"Resource": ["arn:aws:s3:::voice/generated/voice/*"]'
    assert needle in doc
    return doc.replace(
        needle,
        needle + "\n    },\n    {\n"
        '      "Effect": "Allow",\n'
        '      "Principal": {"AWS": ["*"]},\n'
        '      "Action": ["s3:GetObject"],\n'
        f'      "Resource": ["arn:aws:s3:::{resource}"]',
        1,
    )


def _with_later_raw_resource(doc: str, rendered: str) -> str:
    """The live doc with one more statement whose Resource value is *rendered* verbatim."""
    needle = '"Resource": ["arn:aws:s3:::voice/generated/voice/*"]'
    assert needle in doc
    return doc.replace(
        needle,
        needle + "\n    },\n    {\n"
        '      "Effect": "Allow",\n'
        '      "Principal": {"AWS": ["*"]},\n'
        '      "Action": ["s3:GetObject"],\n'
        f'      "Resource": {rendered}',
        1,
    )


@pytest.mark.parametrize("rendered", ['"*"', '["*"]', '"arn:aws:s3:::*"'])
def test_a_broad_resource_that_is_not_a_voice_arn_fails_voice_clone_privacy(
    rendered: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A statement granting every resource must fail. The scan kept only ``arn:aws:s3:::`` strings, so a
    bare ``*`` (or an ARN with no key in it) added nothing and the set looked correctly scoped."""
    rules = _load_rules()
    bad = _with_later_raw_resource((rules.ROOT / "docs" / "miso-config.md").read_text(), rendered)
    assert bad.count('"Resource"') == 2
    assert "*" in rendered
    real_read = Path.read_text

    def read_text(self: Path, *args, **kwargs):
        if self.name == "miso-config.md":
            return bad
        return real_read(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    with pytest.raises(AssertionError):
        rules.test_the_miso_s3_docs_keep_voice_clones_private()


@pytest.mark.parametrize(
    "resource",
    ["voice/voice_clones/*", "voice/*", "voice/voice_clones/alice/prompt.pt"],
)
def test_a_later_public_statement_fails_voice_clone_privacy(resource: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The privacy test reads docs/miso-config.md. A second public Resource must make it fail."""
    rules = _load_rules()
    bad = _with_later_statement((rules.ROOT / "docs" / "miso-config.md").read_text(), resource)
    # The first match is still the allowed prefix, which is all re.search checked.
    first = _RESOURCE.search(bad)
    assert first is not None and first.group(1) == "generated/voice/*"
    assert len(_RESOURCE.findall(bad)) > 1
    assert "Only `generated/voice/` must be readable there; keep `voice_clones/` private" in bad
    real_read = Path.read_text

    def read_text(self: Path, *args, **kwargs):
        if self.name == "miso-config.md":
            return bad
        return real_read(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    with pytest.raises(AssertionError):
        rules.test_the_miso_s3_docs_keep_voice_clones_private()
