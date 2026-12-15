"""Instruction files (AGENTS.md) in the first message: read up to the cap only, and never a reason not to start."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from freehand import session


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="needs a file its owner cannot read")
def test_an_unreadable_agents_md_is_named_and_the_session_still_starts(tmp_path, isolated_home):
    isolated_home.mkdir(parents=True, exist_ok=True)
    (isolated_home / "AGENTS.md").write_bytes(b"mine \xff\xfe rules\n")       # not UTF-8: replaced, not refused
    locked = tmp_path / "AGENTS.md"
    locked.write_text("project rules\n")
    locked.chmod(0)
    try:
        block = session.context_block(tmp_path)
    finally:
        locked.chmod(0o644)
    assert f'<project_instructions path="{locked}">\n[could not read this file: Permission denied]\n' in block
    assert "mine \ufffd\ufffd rules" in block and "<environment>" in block


def test_a_large_agents_md_is_read_no_further_than_the_cap(tmp_path, monkeypatch):
    big = tmp_path / "AGENTS.md"
    big.write_text("x" * 1_000_000)
    reads, real_open = [], Path.open

    class Spy:
        def __init__(self, inner):
            self.inner = inner

        def read(self, n=-1):
            reads.append(n)
            return self.inner.read(n)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.inner.close()

    monkeypatch.setattr(Path, "open", lambda self, *a, **kw: Spy(real_open(self, *a, **kw)) if self == big
                        else real_open(self, *a, **kw))
    block = session.context_block(tmp_path, max_chars=100)
    assert reads == [101]
    assert f"{'x' * 100}\n…[truncated; full file: {big}]\n</project_instructions>" in block
    assert "x" * 101 not in block
