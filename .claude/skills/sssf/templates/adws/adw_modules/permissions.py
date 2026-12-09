"""What an agent may CHANGE, enforced in code after the fact.

`tools:` is a capability list, not a sandbox, and two holes make it
unenforceable on its own:

  * `bash` runs anything. A builder handed bash to run a test suite can also
    run `git checkout adws/` — which is not hypothetical: one did, discarding
    uncommitted changes to the very quality check it was about to be judged by.
  * `write` reaches any path, not just the one report file an agent was given
    it for. A reviewer configured with "no edit, so it cannot quietly fix"
    could still rewrite the code it was reviewing.

So permission is verified the way every other claim in this system is —
after the fact, against the repo itself. `snapshot()` fingerprints the working
tree's change-set before an agent runs; `enforce()` compares it afterwards and
fails the phase if the agent touched anything outside its allowlist.

A snapshot is a git TREE of the whole working state (tracked and untracked,
written through a scratch index), so comparing two snapshots is exact to the
byte, and rolling a path back restores precisely what was there — including
uncommitted work an agent reverted with `git checkout`. Appearing,
disappearing, and changing all count.

Four more holes are closed here:

  * HEAD is pinned per call. Only the harness commits; an agent that runs
    `git commit` would otherwise make its edits vanish from the diff. A moved
    HEAD is reset (the edits stay in the tree and are judged like any other),
    and the move itself is a breach.
  * Gitignored files are invisible to git, so `.env` files are fingerprinted
    on their own (`WATCHED_IGNORED`) and judged against `protected_files`.
  * The grader: a test or test-config file that existed at the run's baseline
    may be modified only if the plan declared it (`PlanOutput.may_modify`),
    and may never be deleted. New tests are always fine; new test CONFIG
    (`grader_config`: a conftest.py, a pytest.ini) needs the same declaration,
    because one file there can skip or pass the whole suite.
  * Nested git repositories are deleted before anything else runs git: an
    empty one makes `git add -A` fail (and with it the snapshot), and a
    committed one would have the harness run its config on the host.

A breach is NOT a gate violation. Gates are for work an agent can be asked to
redo; a breach cannot be corrected by re-prompting, because the write already
happened. It aborts the phase and names every offending path.

Keys that drive it, all in sssf.config.yaml:
    defaults.protected_files   paths no agent may touch unless it names them itself
    defaults.grader_files      existing tests, locked unless the plan declares them
    defaults.grader_config     test config, existing or new, locked unless the plan declares it
    agents[].writes            None = unrestricted · [] = read-only · [...] = only these
"""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from .data_types import AgentConfig, SSSFConfig

# Ignored files worth watching anyway: credentials live in them.
WATCHED_IGNORED = [":(glob)**/.env", ":(glob)**/.env.*", ":(glob).env", ":(glob).env.*"]


class PermissionBreach(RuntimeError):
    """An agent modified a path it was not permitted to modify."""


MAX_WATCHED_BYTES = 1 << 20     # larger watched files are fingerprinted, not read


@dataclass(frozen=True)
class Link:
    """A watched file that is a symlink, recorded by where it points. Never followed."""

    target: str


@dataclass(frozen=True)
class Oversized:
    """A watched file too large to keep: its stat, which any rewrite changes (ctime included)."""

    size: int
    mtime_ns: int
    ctime_ns: int
    inode: int


@dataclass
class Snapshot:
    head: str                                   # HEAD when the snapshot was taken
    tree: str                                   # git tree of the full working state
    ignored: dict[str, bytes | Link | Oversized] = field(default_factory=dict)   # watched ignored files


def _git(args: list[str], cwd, env=None) -> str:
    result = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, env=env)
    return result.stdout if result.returncode == 0 else ""


def _git_ok(args: list[str], cwd) -> bool:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True).returncode == 0


def _working_tree(cwd) -> str:
    """Write the working state (tracked + untracked, minus ignored) as a tree.

    Goes through a scratch copy of the index, so the real index is untouched and
    git's stat cache still spares it re-hashing every file.
    """
    index = Path(cwd) / _git(["rev-parse", "--git-path", "index"], cwd).strip()
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp) / "index"
        if index.exists():
            scratch.write_bytes(index.read_bytes())
        env = {**os.environ, "GIT_INDEX_FILE": str(scratch)}
        added = subprocess.run(["git", "add", "-A"], cwd=cwd, env=env, capture_output=True, text=True)
        if added.returncode != 0:
            # A half-written snapshot would hide every change after the failure.
            raise RuntimeError(f"permission snapshot failed: git add -A: {added.stderr.strip()}")
        return _git(["write-tree"], cwd, env=env).strip()


def _nested_repos(cwd) -> list[str]:
    """Untracked directories git sees as repositories of their own.

    An agent that makes one (`git init x`, or a `.git` file pointing anywhere)
    breaks the harness two ways: `git add -A` aborts on an empty one, and once
    one is committed, `git status` runs its config (core.fsmonitor, filters)
    on the host, outside the sandbox. git lists them with a trailing slash.
    """
    return [line.rstrip("/") for line in
            _git(["ls-files", "--others", "--exclude-standard"], cwd).splitlines()
            if line.endswith("/")]


def snapshot(run, head: str | None = None) -> Snapshot:
    cwd = run.repo_root
    head = head or _git(["rev-parse", "HEAD"], cwd).strip()
    ignored = {}
    for path in _git(["ls-files", "--others", "--ignored", "--exclude-standard", "--",
                      *WATCHED_IGNORED], cwd).splitlines():
        try:
            ignored[path] = _read_watched(Path(cwd) / path)
        except OSError:
            pass
    return Snapshot(head=head, tree=_working_tree(cwd), ignored=ignored)


def _read_watched(path: Path) -> bytes | Link | Oversized:
    """One watched ignored file, read without following anything an agent planted.

    The harness reads these on the host. A symlink is recorded, not followed:
    followed, it reads whatever the agent named, a host secret or /dev/zero
    (a read that never ends). git lists only regular files and symlinks, and
    anything else found here is refused. A huge file, sparse ones included,
    is fingerprinted rather than loaded into memory.
    """
    if path.is_symlink():
        return Link(os.readlink(path))
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise OSError(f"{path} is not a regular file")
        if st.st_size > MAX_WATCHED_BYTES:
            return Oversized(st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino)
        return f.read(MAX_WATCHED_BYTES + 1)


def changed(before: Snapshot, after: Snapshot, cwd) -> list[str]:
    """Every path whose content differs — appeared, vanished, or rewritten."""
    paths = set(_git(["diff-tree", "-r", "--name-only", "--no-renames",
                      before.tree, after.tree], cwd).split("\n"))
    paths |= {p for p in set(before.ignored) | set(after.ignored)
              if before.ignored.get(p) != after.ignored.get(p)}
    return sorted(p for p in paths if p)


def _glob(pattern: str) -> re.Pattern:
    """Translate a pattern, with `*` stopping at a path separator.

    fnmatch would let `*` cross `/`, which quietly widens every pattern:
    `adws/adw_*.py` would match `adws/adw_data/sessions/x/y.py` as well as the
    ADW scripts it means. `**` is the way to say "cross directories".
    """
    out, i = [], 0
    while i < len(pattern):
        char = pattern[i]
        if pattern.startswith("**/", i):        # zero or more whole directories
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif char == "*":
            out.append("[^/]*")
            i += 1
        elif char == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(char))
            i += 1
    return re.compile("".join(out))


def _matches(path: str, pattern: str) -> bool:
    if pattern.endswith("/"):                      # directory prefix
        return path.startswith(pattern)
    if "*" in pattern or "?" in pattern:
        return _glob(pattern).fullmatch(path) is not None
    return path == pattern


def always_writable(cfg: SSSFConfig, root=None) -> list[str]:
    """The session runtime, which EVERY agent must be able to write.

    `context_handoff/` is the one place agents hand work to each other, and an
    agent's own prompts, raw_output.jsonl, and envelope.json land beside it.
    In an isolated run it lives in the operator's checkout, outside the
    worktree, and never appears in a snapshot at all; this grant covers a run
    that is not isolated, where it would. Returned relative to `root`.
    """
    data_dir = Path(cfg.defaults.data_dir)
    if data_dir.is_absolute():
        try:
            data_dir = data_dir.relative_to(Path(root or Path.cwd()).resolve())
        except ValueError:
            return []                      # outside the repo: never in a snapshot
    return [str(data_dir).rstrip("/") + "/"]


def permitted(path: str, agent: AgentConfig, cfg: SSSFConfig, root=None) -> bool:
    """Session runtime first, then the agent's own list, then what is protected."""
    if any(_matches(path, p) for p in always_writable(cfg, root)):
        return True
    if any(_matches(path, p) for p in (agent.writes or [])):
        return True                      # naming a path is what unlocks a protected one
    if any(_matches(path, p) for p in cfg.defaults.protected_files):
        return False
    return agent.writes is None          # None = unrestricted, [] = no repo writes


def grader_violation(run, path: str) -> str:
    """Why changing this grader file is not allowed, or "" when it is."""
    ws, defaults = run.workspace, run.cfg.defaults
    config = any(_matches(path, p) for p in defaults.grader_config)
    if not ws.baseline or not (config or any(_matches(path, p) for p in defaults.grader_files)):
        return ""
    existed = _git_ok(["cat-file", "-e", f"{ws.baseline}:{path}"], run.repo_root)
    if not existed and not config:
        return ""                        # a new test
    if existed and not (Path(run.repo_root) / path).exists():
        return "deleted an existing test/grader file"
    if path not in ws.may_modify:
        return (f"{'modified an existing test/grader file' if existed else 'created test config'} "
                f"the plan did not declare in may_modify")
    return ""


def _unlink_symlinked_parents(root: Path, target: Path) -> None:
    """Remove any symlink standing where `target`'s parent dirs should be.

    A watched ignored file was snapshotted at a real path (git does not list
    paths beneath a symlink), so a symlink on that path now is the agent's
    doing. The harness restores on the host: writing through it would land
    wherever the agent pointed it. Removing it is the rollback.
    """
    for parent in reversed(target.relative_to(root).parents[:-1]):
        if (root / parent).is_symlink():
            (root / parent).unlink()
            return


def _roll_back(run, path: str, before: Snapshot) -> str:
    """Put one path back exactly as it was before the agent ran."""
    cwd = run.repo_root
    target = Path(cwd) / path
    if path in before.ignored:
        saved = before.ignored[path]
        if isinstance(saved, Oversized):
            return f"could not restore (over {MAX_WATCHED_BYTES} bytes, so never copied)"
        _unlink_symlinked_parents(Path(cwd), target)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.unlink(missing_ok=True)       # never write through a symlink the agent left
        if isinstance(saved, Link):
            os.symlink(saved.target, target)
            return "restored"
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(saved)
        return "restored"
    if _git_ok(["cat-file", "-e", f"{before.tree}:{path}"], cwd):
        ok = _git_ok(["restore", f"--source={before.tree}", "--worktree", "--", path], cwd)
        return "restored" if ok else "could not restore"
    try:
        target.unlink()
        return "deleted"
    except FileNotFoundError:
        return "already gone"
    except OSError as error:
        return f"could not delete ({error})"


def enforce(run, phase, agent: AgentConfig, before: Snapshot) -> list[str]:
    """Compare the tree against `before`; undo and raise if the agent overstepped.

    Returns the paths it legitimately changed, so the trace records what an
    agent actually touched rather than only what it claimed in its envelope.
    Anything it introduced outside its permissions is rolled back before the
    phase dies; what cannot be undone is named.
    """
    cwd = run.repo_root
    problems: list[str] = []
    # Before any git command that could descend into them.
    for path in _nested_repos(cwd):
        shutil.rmtree(Path(cwd) / path, ignore_errors=True)
        problems.append(f"  - {path} — a nested git repository (its config would run outside "
                        f"the sandbox); deleted")
    head = _git(["rev-parse", "HEAD"], cwd).strip()
    if before.head and head != before.head:
        # Keep the agent's changes in the tree, drop its commits, judge the rest.
        _git(["reset", "-q", before.head], cwd)
        problems.append(f"  - HEAD — moved {before.head[:7]} → {head[:7]}: only the harness "
                        f"commits; the commit(s) were undone and their changes judged below")

    after = snapshot(run, before.head)
    touched = changed(before, after, cwd)
    reasons = {}
    for path in touched:
        why = grader_violation(run, path)
        if why:
            reasons[path] = why
        elif not permitted(path, agent, run.cfg, cwd):
            reasons[path] = "outside this agent's write permission"
    if not (reasons or problems):
        return touched

    for path, why in reasons.items():
        problems.append(f"  - {path} — {why}; {_roll_back(run, path, before)}")
    scope = ("read-only" if agent.writes == []
             else f"limited to {agent.writes}" if agent.writes
             else f"barred from {run.cfg.defaults.protected_files}")
    raise PermissionBreach(
        f"{agent.name} ({scope}) broke {len(problems)} rule(s):\n" + "\n".join(problems))
