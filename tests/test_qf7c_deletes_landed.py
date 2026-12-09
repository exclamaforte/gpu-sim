"""Behavioural guard (gpu-sim-qf7c): a branch that deletes a RECENT land's line must name that land.

The exemption is an assertion with an evidence pointer, so these are the properties, one per test:

  * a deletion with no token is refused, and the refusal names the land that added the line;
  * a token naming a REAL land that added the line exempts it, and the guard says which land it
    verified;
  * a token whose land is NOT an ancestor of the branch is refused (the stale-token shape: the
    gate once printed OK for a deletion the branch's own rebase had erased);
  * a token covers only the lines ITS land added, so deleting two lands' lines with one token
    still fails on the second;
  * a token whose land touches the path but did not add the line exempts nothing;
  * a token for another path, a token without a reason, and a malformed token all exempt nothing;
  * an ASSERT-LOSS-OK paragraph -- the pre-submit's own free-text lint -- is not evidence about a
    land and exempts nothing here;
  * a line older than the window is not protected (a legitimate rewrite of old code must pass).
"""
import json
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "check_deletes_landed.py"


def _git(root, *args):
    out = subprocess.run(["git"] + list(args), cwd=str(root), capture_output=True, text=True)
    assert out.returncode == 0, (args, out.stdout, out.stderr)
    return out.stdout.strip()


def _commit(root, message, *, file="f.txt", text=None, add=True):
    if text is not None:
        (root / file).write_text(text)
    if add:
        _git(root, "add", file)
    _git(root, "commit", "-qm", message)
    return _git(root, "rev-parse", "HEAD")


def _setup_repo(td):
    """A trunk whose last commit ADDS the protected line; returns (root, land_sha)."""
    root = Path(td) / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    _git(root, "config", "user.email", "t@e.com")
    _git(root, "config", "user.name", "t")
    _commit(root, "initial", text="line1\nline3\n")
    land = _commit(root, "add guard", text="line1\nguard_line\nline3\n")
    return root, land


def _branch_deleting(root, branch, delete_line, message, text="line1\nline3\n"):
    _git(root, "checkout", "-q", "-b", branch)
    _commit(root, message, text=text)
    return branch


def _guard(root, branch):
    return subprocess.run(
        ["python3", str(SCRIPT), "--strict", "--base", "main", "--branch", branch],
        cwd=str(root), capture_output=True, text=True,
    )


def test_deletes_recent_line_refused():
    with tempfile.TemporaryDirectory() as td:
        root, land = _setup_repo(td)
        _branch_deleting(root, "lab/t1", "guard_line", "delete guard")
        r = _guard(root, "lab/t1")
        assert r.returncode == 1, (r.returncode, r.stdout, r.stderr)
        assert "guard_line" in r.stdout
        assert land[:12] in r.stdout, r.stdout


def test_the_refusal_names_the_land_and_the_base_it_measured_against():
    """The load-bearing property: name the LAND, not just a hash."""
    with tempfile.TemporaryDirectory() as td:
        root, land = _setup_repo(td)
        _branch_deleting(root, "lab/t2", "guard_line", "delete guard")
        r = _guard(root, "lab/t2")
        assert r.returncode == 1, (r.returncode, r.stdout, r.stderr)
        assert "added by" in r.stdout and "add guard" in r.stdout, r.stdout
        assert "merge-base" in r.stdout, r.stdout


def test_structured_token_naming_the_real_land_passes_and_says_which():
    """Acceptance: a token naming the land that added the line passes, and the guard SAYS so."""
    with tempfile.TemporaryDirectory() as td:
        root, land = _setup_repo(td)
        _branch_deleting(root, "lab/t3", "guard_line",
                         "delete guard DELETES-LANDED:f.txt:%s:the landed line moves into a "
                         "helper" % land)
        r = _guard(root, "lab/t3")
        assert r.returncode == 0, (r.returncode, r.stdout, r.stderr)
        assert "VERIFIED f.txt" in r.stdout, r.stdout
        assert land[:12] in r.stdout, r.stdout
        assert "add guard" in r.stdout, r.stdout


def test_token_naming_a_land_that_is_not_an_ancestor_fails():
    """Acceptance: a stale token -- a real commit the branch does not contain -- is REFUSED.

    This is the shape that let the first cut of this guard print OK for a deletion its own rebase
    had erased: the token was honoured without anyone asking whether the land was still there.

    kv5r: the side land is ADVERSARIAL on purpose -- it touches f.txt and adds the exact
    protected line, so ancestry is the ONLY check that can refuse it. The earlier arm used an
    orphan commit on side.txt, which failed "did not add the line" even with the ancestry
    check removed; it could never flip, so it did not pin the check it named.
    """
    with tempfile.TemporaryDirectory() as td:
        root, land = _setup_repo(td)
        _git(root, "checkout", "-q", "--orphan", "side")
        _git(root, "rm", "-q", "-rf", ".")
        side = _commit(root, "a land this branch does not contain", file="f.txt",
                       text="line1\nguard_line\nline3\n")
        _git(root, "checkout", "-q", "-b", "lab/t4", "main")
        _commit(root, "delete guard DELETES-LANDED:f.txt:%s:stale token" % side,
                text="line1\nline3\n")
        r = _guard(root, "lab/t4")
        assert r.returncode == 1, (r.returncode, r.stdout, r.stderr)
        assert side[:12] in r.stdout, r.stdout
        assert "NOT an ancestor" in r.stdout, r.stdout


def test_an_unresolvable_merge_base_exits_2_and_names_both_refs():
    """kv5r: a guard that cannot find the base has no basis for certifying a deletion.

    Measured on main: the same call printed "could not find merge-base" and returned 0,
    which is a fail-open at a HARD stage. Exit 2 is the could-not-measure contract.
    """
    with tempfile.TemporaryDirectory() as td:
        root, _land = _setup_repo(td)
        _git(root, "checkout", "-q", "-b", "lab/kv5r")
        r = subprocess.run(
            ["python3", str(SCRIPT), "--strict", "--base", "no-such-base-kv5r",
             "--branch", "lab/kv5r"],
            cwd=str(root), capture_output=True, text=True,
        )
        assert r.returncode == 2, (r.returncode, r.stdout, r.stderr)
        named = r.stdout + r.stderr
        assert "no-such-base-kv5r" in named, named
        assert "lab/kv5r" in named, named
        assert "cannot" in named.lower(), named

    # The other door into the same empty answer: two roots with NO common ancestor.
    with tempfile.TemporaryDirectory() as td:
        root, _land = _setup_repo(td)
        _git(root, "checkout", "-q", "--orphan", "disconnected")
        _git(root, "rm", "-q", "-rf", ".")
        _commit(root, "disconnected root", file="g.txt", text="g\n")
        r = subprocess.run(
            ["python3", str(SCRIPT), "--strict", "--base", "main",
             "--branch", "disconnected"],
            cwd=str(root), capture_output=True, text=True,
        )
        assert r.returncode == 2, (r.returncode, r.stdout, r.stderr)
        assert "no merge-base" in (r.stdout + r.stderr), (r.stdout, r.stderr)


def test_two_deletions_only_one_covered_fails_on_the_uncovered():
    """Acceptance: one token covers one land's lines, not every deletion in the path."""
    with tempfile.TemporaryDirectory() as td:
        root, land_a = _setup_repo(td)
        _commit(root, "add second", text="line1\nguard_line\nsecond_line\nline3\n")
        _git(root, "checkout", "-q", "-b", "lab/t5")
        _commit(root, "delete both DELETES-LANDED:f.txt:%s:only the first land is named" % land_a,
                text="line1\nline3\n")
        r = _guard(root, "lab/t5")
        assert r.returncode == 1, (r.returncode, r.stdout, r.stderr)
        # the covered line is REPORTED as verified; the uncovered one is what the refusal names
        assert ": second_line" in r.stdout, r.stdout
        assert ": guard_line" not in r.stdout, r.stdout


def test_token_for_a_land_that_did_not_add_the_line_is_refused():
    """A land that touches the path but added something else does not cover this line."""
    with tempfile.TemporaryDirectory() as td:
        root, land = _setup_repo(td)
        initial = _git(root, "rev-parse", "HEAD~1")
        _branch_deleting(root, "lab/t6", "guard_line",
                         "delete guard DELETES-LANDED:f.txt:%s:wrong land" % initial)
        r = _guard(root, "lab/t6")
        assert r.returncode == 1, (r.returncode, r.stdout, r.stderr)
        assert "did NOT add this line" in r.stdout, r.stdout


def test_a_token_for_another_path_does_not_exempt():
    """A token naming a DIFFERENT file must not license deleting this one."""
    with tempfile.TemporaryDirectory() as td:
        root, land = _setup_repo(td)
        _branch_deleting(root, "lab/t7", "guard_line",
                         "delete guard DELETES-LANDED:other.txt:%s:not this file" % land)
        r = _guard(root, "lab/t7")
        assert r.returncode == 1, (r.returncode, r.stdout, r.stderr)
        assert "guard_line" in r.stdout, r.stdout


def test_a_token_without_a_reason_does_not_exempt():
    """'DELETES-LANDED:<path>:<sha>:' with no reason says nothing, so it is not a token."""
    with tempfile.TemporaryDirectory() as td:
        root, land = _setup_repo(td)
        _branch_deleting(root, "lab/t8", "guard_line",
                         "delete guard DELETES-LANDED:f.txt:%s:   " % land)
        r = _guard(root, "lab/t8")
        assert r.returncode == 1, (r.returncode, r.stdout, r.stderr)
        assert "not the structured form" in r.stdout, r.stdout


def test_a_near_miss_token_is_named_back_to_the_author():
    """An author who wrote a token believes it exempts something; dropping it silently is worse."""
    with tempfile.TemporaryDirectory() as td:
        root, land = _setup_repo(td)
        _branch_deleting(root, "lab/t9", "guard_line",
                         "delete guard DELETES-LANDED:f.txt:no-sha-here")
        r = _guard(root, "lab/t9")
        assert r.returncode == 1, (r.returncode, r.stdout, r.stderr)
        assert "not the structured form" in r.stdout and "no-sha-here" in r.stdout, r.stdout


def test_assert_loss_ok_alone_does_not_exempt():
    """ASSERT-LOSS-OK is the pre-submit's free-text lint; it is not evidence about a land."""
    with tempfile.TemporaryDirectory() as td:
        root, land = _setup_repo(td)
        _branch_deleting(root, "lab/t10", "guard_line",
                         "delete guard\n\nASSERT-LOSS-OK: this landed line is removed because the "
                         "stage it belonged to was replaced.")
        r = _guard(root, "lab/t10")
        assert r.returncode == 1, (r.returncode, r.stdout, r.stderr)
        assert "guard_line" in r.stdout, r.stdout


def test_a_branch_that_deletes_old_code_passes_with_no_token():
    """gpu-sim-hyhk: the WINDOW asserted on the guard's VERDICT, not only on its helper.

    The rework that made the exemption a verified claim about a land dropped the window condition, so
    every deleted line became a violation -- and a line older than the window can never be covered by
    a token, because there is no land to name. A branch refactoring old code was therefore
    impossible to gate. This arm fails on that guard and passes on this one; the previous arm only
    asserted on recent_added_lines(), which is why the regression got through.
    """
    from scripts.check_deletes_landed import N_COMMITS
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "repo"
        root.mkdir()
        _git(root, "init", "-q", "-b", "main")
        _git(root, "config", "user.email", "t@e.com")
        _git(root, "config", "user.name", "t")
        _commit(root, "add old_line", text="old_line\nkeep\n")
        for i in range(N_COMMITS + 2):
            _commit(root, "churn %d" % i, text="old_line\nkeep\no%d\n" % i)
        _git(root, "checkout", "-q", "-b", "lab/t11")
        _commit(root, "refactor old code away", text="keep\no%d\n" % (N_COMMITS + 1))
        r = _guard(root, "lab/t11")
        assert r.returncode == 0, (r.returncode, r.stdout, r.stderr)
        assert "NOT PROTECTED" in r.stdout, r.stdout
        assert "old_line" in r.stdout, r.stdout


REGENERATED = '{\n  "a": 1\n}\n'


def _artifact_repo(td, outputs=("metrics.json",), delete=("metrics.json",)):
    """A trunk whose last land adds a line to artifact files, and a branch that deletes them.

    `outputs` is what measure.json DECLARES; `delete` is which files the branch deletes. Returns
    (root, branch, land_sha).
    """
    root = Path(td) / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    _git(root, "config", "user.email", "t@e.com")
    _git(root, "config", "user.name", "t")
    art = root / "experiments" / "gpu-sim-x"
    art.mkdir(parents=True)
    (art / "metrics.json").write_text('{\n  "a": 1,\n  "b": 2\n}\n')
    (art / "output.log").write_text("run one\nrun two\n")
    (art / "measure.json").write_text(json.dumps({"command": ["bash", "run.sh"], "gpu": False,
                                                  "outputs": list(outputs)}) + "\n")
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "artifact")
    for f, text in (("metrics.json", '{\n  "a": 1,\n  "landed_b": 3\n}\n'),
                    ("output.log", "run one\nlanded line\n")):
        (art / f).write_text(text)
        _git(root, "add", ".")
        _git(root, "commit", "-qm", "land adds a line to %s" % f)
    land = _git(root, "rev-parse", "HEAD")
    _git(root, "checkout", "-q", "-b", "lab/art")
    for f in delete:
        (art / f).write_text(REGENERATED if f == "metrics.json" else "run one\n")
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "regenerate the record")
    return root, "lab/art", land


def test_a_declared_generator_owned_output_needs_no_token():
    """gpu-sim-yesa (PI ruling): a DECLARED generated record is exempt -- and the guard says so.

    The exemption is never inferred: it comes from experiments/<id>/measure.json's outputs list, and the
    guard prints which declaration it used, because a silent skip is a licence.
    """
    with tempfile.TemporaryDirectory() as td:
        root, branch, land = _artifact_repo(td)
        r = _guard(root, branch)
        assert r.returncode == 0, (r.returncode, r.stdout, r.stderr)
        assert "GENERATOR-OWNED experiments/gpu-sim-x/metrics.json" in r.stdout, r.stdout
        assert "experiments/gpu-sim-x/measure.json" in r.stdout, r.stdout


def test_a_file_the_declaration_does_not_cover_still_needs_a_token():
    """The same artifact, the same branch, but output.log is NOT declared: the token rule applies."""
    with tempfile.TemporaryDirectory() as td:
        root, branch, land = _artifact_repo(td, outputs=("metrics.json",), delete=("output.log",))
        r = _guard(root, branch)
        assert r.returncode == 1, (r.returncode, r.stdout, r.stderr)
        assert "output.log" in r.stdout and "landed line" in r.stdout, r.stdout


def test_a_human_written_path_still_needs_a_token():
    """No declaration, no exemption: a docs file a person writes keeps the token requirement."""
    with tempfile.TemporaryDirectory() as td:
        root, land = _setup_repo(td)
        docs = root / "docs"
        docs.mkdir()
        (docs / "note.md").write_text("one\ntwo\n")
        _git(root, "add", ".")
        _git(root, "commit", "-qm", "land adds a docs line")
        docs_land = _git(root, "rev-parse", "HEAD")
        _git(root, "checkout", "-q", "-b", "lab/docs")
        (docs / "note.md").write_text("one\n")
        _git(root, "add", ".")
        _git(root, "commit", "-qm", "edit docs")
        r = _guard(root, "lab/docs")
        assert r.returncode == 1, (r.returncode, r.stdout, r.stderr)
        assert "docs/note.md" in r.stdout, r.stdout
        assert docs_land[:12] in r.stdout, r.stdout


def test_an_out_of_tree_declaration_is_not_a_licence():
    """A declaration that names ../x is refused as a declaration, not honoured as an exemption."""
    with tempfile.TemporaryDirectory() as td:
        root, branch, land = _artifact_repo(td, outputs=("metrics.json", "../elsewhere.txt"),
                                            delete=("metrics.json",))
        r = _guard(root, branch)
        # metrics.json itself is declared, so the deletion is skipped; the out-of-tree entry is simply not
        # a licence for anything (nothing else in this repo is deleted), and the guard stays green.
        assert r.returncode == 0, (r.returncode, r.stdout, r.stderr)
        assert "GENERATOR-OWNED experiments/gpu-sim-x/metrics.json" in r.stdout, r.stdout


def test_a_line_added_before_the_window_is_not_protected():
    """The guard protects RECENT additions: an old line may be deleted without a token.

    N_COMMITS commits touch the path here, the protected line is added in the first of them and
    then a later commit rewrites the file, so the line's addition falls out of the last-N window --
    that is the boundary the bead asks for, and a guard that flagged every historical line would
    refuse every legitimate rewrite.
    """
    import sys
    sys.path.insert(0, str(ROOT))
    from scripts.check_deletes_landed import recent_added_lines, N_COMMITS
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "repo"
        root.mkdir()
        _git(root, "init", "-q", "-b", "main")
        _git(root, "config", "user.email", "t@e.com")
        _git(root, "config", "user.name", "t")
        _commit(root, "add old_line", text="line1\nold_line\n")
        for i in range(N_COMMITS + 2):
            _commit(root, "churn %d" % i, text="line1\no%d\n" % i)
        added = recent_added_lines("f.txt", "main", cwd=str(root))
        assert "old_line" not in added, "a line outside the window must not be protected"
        assert "o%d" % (N_COMMITS + 1) in added, added
