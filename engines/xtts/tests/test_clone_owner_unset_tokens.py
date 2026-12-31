"""The without-tokens owner test deletes ECHO_CLONE_TOKENS. That delete must not KeyError when the variable is
already absent — conftest pops it, and the absent state is what the test exercises."""

from test_clone_owner import env  # noqa: F401  # pytest fixture; imported so this module can request it
from test_clone_owner import (
    test_without_tokens_an_owned_clone_stays_closed_and_an_unowned_one_open as _owner_without_tokens,
)


def test_without_tokens_owner_check_runs_when_echo_clone_tokens_is_unset(env, monkeypatch):  # noqa: F811
    # The env fixture sets the variable. Drop it first so the owner test's own delenv sees the absent state.
    monkeypatch.delenv("ECHO_CLONE_TOKENS", raising=False)
    _owner_without_tokens(env, monkeypatch)
