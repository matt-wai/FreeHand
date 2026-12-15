"""A folder set up for Cursor or Claude Code: `@path` imports, Cursor rules, other agents' skill folders, and
`freehand mcp import`."""
from __future__ import annotations

import io
import json
import subprocess
import sys

from prompt_toolkit.output import DummyOutput
from rich.console import Console

from fakes import FakeResponses, say
from freehand import cli, mcp, session, ui

RULES = "---\nalwaysApply: true\n---\n## General rules\n- Reply short\n"


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


# ---- instructions -------------------------------------------------------------------------------------------------- #
def test_a_line_that_is_only_an_at_path_puts_that_file_in(tmp_path):
    rules = write(tmp_path / ".cursor" / "rules" / "rules.mdc", RULES)
    a = write(tmp_path / "docs" / "a.md", "A\n@b.md\n")
    b = write(tmp_path / "docs" / "b.md", "B\n@a.md\n")                          # back to a: already given
    write(tmp_path / "property", "NOT AN IMPORT")
    write(tmp_path / "CLAUDE.md", "# Project\n@.cursor/rules/rules.mdc\n@missing.md\nsee @docs/a.md inline\n"
                                  "```python\n@property\n```\n@docs/a.md\n")
    block = session.context_block(tmp_path)
    assert "# Project\n## General rules\n- Reply short\n@missing.md\nsee @docs/a.md inline\n" in block
    assert "alwaysApply" not in block and block.count("Reply short") == 1  # the rule that always applies: given once
    assert "```python\n@property\n```" in block and "NOT AN IMPORT" not in block
    assert "```\nA\nB\n@a.md\n</project_instructions>" in block
    files, offered = session.instructions(tmp_path)
    assert [(f["path"], f["imports"]) for f in files] == [(str(tmp_path / "CLAUDE.md"), [str(rules), str(a), str(b)])]
    assert offered == []


def test_imports_go_five_files_deep_and_stay_within_the_limit(tmp_path):
    write(tmp_path / "AGENTS.md", "@f1.md")
    for i in range(1, 8):
        write(tmp_path / f"f{i}.md", f"level {i}\n@f{i + 1}.md")
    block = session.context_block(tmp_path)
    assert "level 5\n@f6.md" in block and "level 6" not in block
    write(tmp_path / "AGENTS.md", "@big.md")
    write(tmp_path / "big.md", "x" * 500)
    text = session.instructions(tmp_path, max_chars=100)[0][0]["text"]
    assert text == "x" * 100 + f"\n…[truncated; full file: {tmp_path / 'AGENTS.md'}]"


def test_cursor_rules_that_always_apply_follow_each_directorys_agents_md_and_the_others_are_listed(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    sub = tmp_path / "pkg"
    write(tmp_path / "AGENTS.md", "root agents")
    write(tmp_path / ".cursor" / "rules" / "style.mdc", "---\nalwaysApply: true\n---\nroot style")
    deploy = write(tmp_path / ".cursor" / "rules" / "deploy.mdc",
                   "---\ndescription: How to deploy\nalwaysApply: false\n---\ndeploy steps")
    write(tmp_path / ".cursor" / "rules" / "manual.mdc", "used only when named")
    write(tmp_path / ".cursor" / "rules" / "ts.mdc", "---\nglobs: *.ts\nalwaysApply: false\n---\nts rules")
    write(sub / "CLAUDE.md", "sub claude")
    write(sub / ".cursor" / "rules" / "nested" / "sub.mdc", "---\nalwaysApply: true\n---\nsub rule")
    block = session.context_block(sub)
    assert block.index("root agents") < block.index("root style") < block.index("sub claude") < block.index("sub rule")
    assert f"- deploy: How to deploy ({deploy})" in block and "deploy steps" not in block
    assert "used only when named" not in block and "ts rules" not in block
    untrusted = session.context_block(sub, project=False)
    assert "root style" not in untrusted and "How to deploy" not in untrusted and "<skills>" not in untrusted

    write(sub / "CLAUDE.md", "sub claude\n@../.cursor/rules/deploy.mdc")        # imported: not listed as well
    block = session.context_block(sub)
    assert "deploy steps" in block and "- deploy:" not in block


def test_print_mode_says_an_untrusted_folders_cursor_rules_are_left_out(tmp_path, monkeypatch, capsys):
    write(tmp_path / ".cursor" / "rules" / "rules.mdc", RULES)
    srv = FakeResponses([[say("hi")]])
    try:
        session.save_setting("api_base", srv.url)
        monkeypatch.chdir(tmp_path)
        assert cli.main(["-p", "say hi"]) == 0
    finally:
        srv.close()
    assert "left out" in capsys.readouterr().err
    assert "Reply short" not in srv.requests[0]["input"][0]["content"][0]["text"]


# ---- skills -------------------------------------------------------------------------------------------------------- #
def test_skills_come_from_claude_code_cursor_and_agent_skills_folders_and_the_projects_win(tmp_path, isolated_home):
    home = session.user_home()

    def skill(root, name, about):
        return write(root / name / "SKILL.md", f"---\nname: {name}\ndescription: {about}\n---\n")
    skill(home / ".agents" / "skills", "shared", "the person's")
    skill(home / ".claude" / "skills", "review", "Claude Code's")
    skill(home / ".cursor" / "skills", "notes", "Cursor's")
    skill(home / ".claude" / "skills", "mine", "Claude Code's")
    own = skill(isolated_home / "skills", "mine", "Freehand's")
    project = skill(tmp_path / ".cursor" / "skills", "shared", "the project's")
    skill(tmp_path / ".claude" / "skills", "tests", "the project's Claude Code skill")
    found = {s["name"]: (s["description"], s["path"]) for s in session.skills(tmp_path)}
    assert found == {"review": ("Claude Code's", str(home / ".claude" / "skills" / "review" / "SKILL.md")),
                     "notes": ("Cursor's", str(home / ".cursor" / "skills" / "notes" / "SKILL.md")),
                     "shared": ("the project's", str(project)), "mine": ("Freehand's", str(own)),
                     "tests": ("the project's Claude Code skill",
                               str(tmp_path / ".claude" / "skills" / "tests" / "SKILL.md"))}
    untrusted = {s["name"]: s["description"] for s in session.skills(tmp_path, project=False)}
    assert untrusted == {"review": "Claude Code's", "notes": "Cursor's", "shared": "the person's", "mine": "Freehand's"}


def test_freehand_skills_and_status_show_the_rules_and_the_instruction_files(tmp_path, monkeypatch, capsys):
    rules = write(tmp_path / ".cursor" / "rules" / "rules.mdc", RULES)
    access = write(tmp_path / ".cursor" / "rules" / "access.mdc", "---\nalwaysApply: true\n---\naccess")
    deploy = write(tmp_path / ".cursor" / "rules" / "deploy.mdc", "---\ndescription: How to deploy\n---\nsteps")
    write(tmp_path / "CLAUDE.md", "@.cursor/rules/rules.mdc\n")
    session.set_trust(tmp_path, True)
    monkeypatch.chdir(tmp_path)
    assert cli.main(["skills"]) == 0
    out = capsys.readouterr().out
    assert f"deploy (rule)  How to deploy\n    {deploy}\n" in out
    assert (f"Instructions in the first message:\n  {tmp_path / 'CLAUDE.md'}\n    imports {rules}\n  {access}\n"
            in out)

    app = ui.Interactive(session.create(tmp_path, interactive=True), tmp_path, pt_output=DummyOutput(),
                         console=Console(file=io.StringIO(), width=160))
    app.status()
    out = app.c.file.getvalue()
    assert "Instructions   CLAUDE.md (+1 imported) · .cursor/rules/access.mdc" in out
    assert "Extras         0 MCP servers (/mcp) · 0 skills · 1 rule (/skills)" in out
    app.command("/skills")
    assert "deploy (rule)  How to deploy" in app.c.file.getvalue()


# ---- MCP servers --------------------------------------------------------------------------------------------------- #
def test_mcp_import_copies_cursor_and_claude_code_servers_without_printing_secrets(tmp_path, monkeypatch, capsys):
    home = session.user_home()
    work = tmp_path / "work"
    work.mkdir()
    work = work.resolve()
    write(home / ".cursor" / "mcp.json", json.dumps({"mcpServers": {
        "slack": {"command": "${userHome}/bin/launch.sh", "args": ["--token", "${env:SLACK_TOKEN}"],
                  "env": {"API_KEY": "${env:SLACK_KEY}", "LITERAL": "sk-literal-secret"}},
        "docs": {"type": "http", "url": "https://docs.example.com/mcp?key=sk-in-query",
                 "headers": {"Authorization": "Bearer ${env:DOCS_TOKEN}"}},
        "old": {"type": "sse", "url": "https://old.example.com/sse"},
        "here": {"command": "${workspaceFolder}/run.sh"},
        "My Server": {"command": "npx", "args": ["-y", "pkg"]},
        "off": {"command": "x", "disabled": True}}}))
    write(home / ".claude.json", json.dumps({
        "mcpServers": {"slack": {"command": "other"},
                       "pw": {"type": "stdio", "command": "npx", "args": ["${PW_PACKAGE:-@playwright/mcp}"]}},
        "projects": {str(work): {"mcpServers": {"local": {"command": "loc"}}}},
        "oauthAccount": {"emailAddress": "secret@example.com"}}))
    write(work / ".cursor" / "mcp.json", json.dumps({"mcpServers": {
        "here": {"command": "${workspaceFolder}/run.sh", "args": ["${workspaceFolderBasename}"]}}}))
    write(work / ".mcp.json", json.dumps({"mcpServers": {"proj": {"url": "https://proj.example.com/mcp"}}}))
    session.save_setting("mcp_servers", {"docs": {"url": "http://127.0.0.1:9/mcp"}})
    monkeypatch.chdir(work)

    assert cli.main(["mcp", "import", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert session.load_settings()["mcp_servers"] == {"docs": {"url": "http://127.0.0.1:9/mcp"}}
    assert out.startswith("~/.cursor/mcp.json\n  would import  slack (launch.sh)\n")
    for line in ("skipped  docs: already set up (--force replaces it)", "skipped  old: it uses the older SSE",
                 "skipped  here: it uses ${workspaceFolder}", "would import  My Server as My-Server (npx)",
                 "skipped  off: it is disabled there", "~/.claude.json\n  skipped  slack: a place above has one",
                 "would import  pw (npx)", "Nothing was written (--dry-run): 3 to import, 5 skipped."):
        assert line in out
    assert "local" not in out and "proj" not in out                           # this folder's only with --project
    assert not any(s in out for s in ("sk-literal-secret", "sk-in-query", "secret@example.com", "--token"))

    assert cli.main(["mcp", "import"]) == 0
    assert "Imported 3, skipped 5." in capsys.readouterr().out
    servers = session.load_settings()["mcp_servers"]
    assert servers["slack"] == {"command": f"{home}/bin/launch.sh", "args": ["--token", "${SLACK_TOKEN}"],
                                "env": {"API_KEY": "${SLACK_KEY}", "LITERAL": "sk-literal-secret"}}
    assert servers["docs"] == {"url": "http://127.0.0.1:9/mcp"} and servers["My-Server"]["args"] == ["-y", "pkg"]
    assert servers["pw"] == {"command": "npx", "args": ["${PW_PACKAGE:-@playwright/mcp}"]}

    assert cli.main(["mcp", "import", "--project", "--from", "cursor", "--force"]) == 0
    out = capsys.readouterr().out
    assert out.startswith(f"{work / '.cursor' / 'mcp.json'}\n  imported  here (run.sh)\n") and "claude" not in out
    servers = session.load_settings()["mcp_servers"]
    assert servers["here"] == {"command": f"{work}/run.sh", "args": [work.name]}
    assert servers["docs"] == {"url": "https://docs.example.com/mcp?key=sk-in-query",
                               "headers": {"Authorization": "Bearer ${DOCS_TOKEN}"}}

    assert cli.main(["mcp", "import", "--project", "--from", "claude"]) == 0
    out = capsys.readouterr().out
    assert f"~/.claude.json (for {work})\n  imported  local (loc)\n" in out and "imported  proj (proj.example.com)" in out
    assert {"local", "proj"} <= set(session.load_settings()["mcp_servers"])


def test_mcp_import_without_any_servers_says_where_it_looked(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["mcp", "import"]) == 0
    assert "(--project also reads this folder's)" in capsys.readouterr().out
    assert "mcp_servers" not in session.load_settings()


def test_names_in_the_command_and_args_are_read_from_the_environment_with_a_default(tmp_path, monkeypatch, capsys):
    assert mcp.expand("${FH_UNSET:-fallback} ${FH_UNSET}|") == "fallback |"
    monkeypatch.setenv("FH_EMPTY", "")
    monkeypatch.setenv("FH_SET", "value")
    assert mcp.expand("${FH_EMPTY:-d} ${FH_SET:-d}") == "d value"
    script = write(tmp_path / "argv_mcp.py",
                   "import json, sys\nfor line in sys.stdin:\n    m = json.loads(line)\n"
                   "    if m.get('method') == 'initialize':\n"
                   "        print(json.dumps({'jsonrpc': '2.0', 'id': m['id'], 'result': {}}), flush=True)\n"
                   "    elif m.get('method') == 'tools/list':\n"
                   "        print(json.dumps({'jsonrpc': '2.0', 'id': m['id'], 'result': {'tools': ["
                   "{'name': sys.argv[1]}]}}), flush=True)\n")
    session.save_setting("mcp_servers", {"argv": {"command": "${FH_PYTHON}",
                                                  "args": [str(script), "${FH_TOOL:-fallback}"]}})
    monkeypatch.setenv("FH_PYTHON", sys.executable)
    assert cli.main(["mcp", "tools", "argv"]) == 0 and capsys.readouterr().out == "fallback  \n"
    monkeypatch.setenv("FH_TOOL", "named")
    assert cli.main(["mcp", "tools", "argv"]) == 0 and capsys.readouterr().out == "named  \n"
