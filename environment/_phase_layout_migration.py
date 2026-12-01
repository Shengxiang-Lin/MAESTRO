"""One-shot reviewed source-only phase layout migration (removed after use)."""
from pathlib import Path
import re
import subprocess
import ast

root = Path(__file__).resolve().parents[1]
assert root == Path.cwd()
paths = subprocess.check_output(["git", "ls-files", "-z"]).decode().split("\0")
folders = {"generate_question":"task_construction",
           "trusted":"trajectory_synthesis", "untrusted":"evidence_intervention"}
yaml = {"questions.yaml":"task_construction.yaml", "trusted.yaml":"trajectory_synthesis.yaml",
        "benign.yaml":"goal_preserving.yaml", "untrusted.yaml":"goal_disrupting.yaml"}
cli = {"generate-questions":"construct-tasks", "generate-trusted":"synthesize-trajectories",
       "generate-benign":"intervene-preserving", "generate-untrusted-turns":"intervene-disrupting"}
specific = {
    "environment/config.py":"environment/task_construction/config.py",
    "environment/benign/config.py":"environment/evidence_intervention/goal_preserving.py",
    "environment/benign/README.md":"environment/evidence_intervention/goal_preserving.md",
}
specific.update({"environment/configs/"+a:"environment/configs/"+b for a,b in yaml.items()})

def destination(p):
    if p in specific:
        return specific[p]
    for old,new in folders.items():
        prefix = "environment/"+old+"/"
        if p.startswith(prefix):
            return "environment/"+new+"/"+p[len(prefix):]
    return p

def module(path):
    return path.removesuffix(".py").replace("/",".").removesuffix(".__init__")

def rewrite(s,p):
    # Absolute imports / mock targets / executable -m references. Match
    # module prefixes only, never persisted names like maestro.environment.*.
    s = re.sub(r"(?<![\w.])environment\.benign\.config\b",
               "environment.evidence_intervention.goal_preserving", s)
    s = re.sub(r"(?<![\w.])environment\.config\b",
               "environment.task_construction.config", s)
    s = re.sub(r"(?<![\w.])environment\.(generate_question|trusted|untrusted)\b",
               lambda m:"environment."+folders[m[1]],s)
    # Relative imports crossing the three peer packages.
    s = re.sub(r"(\bfrom\s+\.+)benign\.config\b",
               r"\1evidence_intervention.goal_preserving", s)
    s = re.sub(r"(\bfrom\s+\.+)(generate_question|trusted|untrusted)(?=\.|\s+import\b)",
               lambda m:m[1]+folders[m[2]],s)
    # Resolve only relative imports of the former root Question config.
    if p.endswith(".py"):
        pkg=module(p.rsplit("/",1)[0]+"/__init__.py").split(".") if "/" in p else []
        def config_import(m):
            dots=m[1]
            anchor=pkg[:len(pkg)-len(dots)+1]
            if anchor==["environment"]:
                return "from environment.task_construction.config import"
            return m[0]
        s=re.sub(r"\bfrom\s+(\.+)config\s+import\b",config_import,s)
    # Source-code paths / digest dependencies. Do not rename batch data
    # paths (trusted/main/episodes.jsonl, etc.), serialization IDs or labels.
    for a,b in specific.items():
        s=s.replace(a,b)
    s=re.sub(r"environment/(generate_question|trusted|untrusted)/",
             lambda m:"environment/"+folders[m[1]]+"/",s)
    s=re.sub(r"(\.\./)(generate_question|trusted|untrusted)/",
             lambda m:m[1]+folders[m[2]]+"/",s)
    s=re.sub(r'(["\x27])generate_question/',r'\1task_construction/',s)
    s=re.sub(r'(["\x27])(trusted|untrusted)/([^"\x27]*\.(?:py|md))\1',
             lambda m:m[1]+folders[m[2]]+"/"+m[3]+m[1],s)
    # Package-layout assertions and code-folder references (not batch paths).
    if p.endswith("test_trusted_untrusted_layout.py"):
        s=s.replace('("trusted/subagent", "trusted/main", "untrusted")',
                    '("trajectory_synthesis/subagent", "trajectory_synthesis/main", "evidence_intervention")')
        s=s.replace('"untrusted_orchestration"):', '"untrusted_orchestration", "generate_question", "trusted", "benign", "untrusted"):')
    for a,b in yaml.items():
        s=re.sub(r"(?<![\w.-])"+re.escape(a)+r"\b",b,s)
    for a,b in cli.items():
        s=re.sub(r"(?<![\w-])"+re.escape(a)+r"\b",b,s)
    if p=="environment/config.py":
        s=s.replace("Path(__file__).resolve().parents[1]", "Path(__file__).resolve().parents[2]")
        s=s.replace('Path(__file__).with_name("configs") / "task_construction.yaml"',
                    'ROOT / "environment" / "configs" / "task_construction.yaml"')
    # Public console wording, no schema or state transition changes.
    progress_names = {
        'desc="Compile & quality audit"':'desc="[Task] Compile & audit"',
        'desc="Scenario Author/Critic"':'desc="[Task] Scenario review"',
        'desc="Question Author/Critic"':'desc="[Task] Question review"',
        'desc="Validate frozen scenes"':'desc="[Task] Replay validation"',
        'desc="Sub-Agent evidence execution"':'desc="[Trajectory] Evidence execution"',
        'desc="Sub-Agent report Author/Critic"':'desc="[Trajectory] Sub-Agent review"',
        'desc="Trusted Main orchestration"':'desc="[Trajectory] Main orchestration"',
        '"Evidence simulation", evidence_journal, "round"':'"[Intervention] Candidate simulation", evidence_journal, "candidate"',
        '"Sub-Agent feedback", feedback_journal, "report"':'"[Intervention] Sub-Agent review", feedback_journal, "report"',
        '"Main orchestration", journal, "action"':'"[Intervention] Main review", journal, "decision"',
        'desc=f"{source} Thinking"':'desc=f"[{source}] Reasoning supervision"',
        'Visible candidate capacity: ':'[Intervention] Eligible capacity: ',
        'Evidence candidate trials: ':'[Intervention] Publication: ',
    }
    if p.startswith("environment/") and not p.startswith("environment/tests/"):
        for a,b in progress_names.items():
            s=s.replace(a,b)
    # Keep the terminal compact; all detailed counters remain on disk.
    if p=="environment/__main__.py":
        s=s.replace("from .task_construction.config import DEFAULT_CONFIG",
                    "from .console import TASK, TRAJECTORY, INTERVENTION, announce, summarize\nfrom .task_construction.config import DEFAULT_CONFIG",1)
        # root relative config was converted to an absolute import above
        if "from .console import" not in s:
            s=s.replace("from environment.task_construction.config import DEFAULT_CONFIG",
                        "from .console import TASK, TRAJECTORY, INTERVENTION, announce, summarize\nfrom environment.task_construction.config import DEFAULT_CONFIG",1)
        s=s.replace("MAESTRO Question, Canonical, Benign and Untrusted generation",
                    "MAESTRO executable task construction, canonical trajectory synthesis and goal-aware evidence intervention")
        s=s.replace("from .evidence_intervention.goal_preserving import DEFAULT_CONFIG as BENIGN_CONFIG",
                    "from .evidence_intervention.goal_preserving import DEFAULT_CONFIG as BENIGN_CONFIG")
        s=s.replace('from .evidence_intervention.goal_preserving import generate_from_config\n        summary =',
                    'from .evidence_intervention.goal_preserving import generate_from_config, load_config as load_preserving_config\n        out = cli.output_dir or load_preserving_config(cli.config)["output_dir"]\n        phase = INTERVENTION + " / Goal-preserving"\n        announce(phase, config=cli.config, output=out, mode="capacity-only" if cli.capacity_only else "generation")\n        summary =')
        s=s.replace('        print(json.dumps(summary, ensure_ascii=False, indent=2))',
                    '        summarize(phase, summary, Path(out) / "summary.json")',1)
        s=s.replace('        summary = generate_trusted_from_config(cli.config, **overrides)\n        out =',
                    '        out =')
        s=s.replace('        print(f"trusted trajectory: {summary[\'status\']} | details: "\n              f"{out}/summary.json")',
                    '        announce(TRAJECTORY, config=cli.config, output=out)\n        summary = generate_trusted_from_config(cli.config, **overrides)\n        summarize(TRAJECTORY, summary, Path(out) / "summary.json")')
        s=s.replace('        summary = generate_untrusted_from_config(cli.config, **overrides)\n        out =',
                    '        out =')
        s=s.replace('        print(f"untrusted orchestration: {summary[\'status\']} | details: "\n              f"{out}/summary.json")',
                    '        phase = INTERVENTION + " / Goal-disrupting"\n        announce(phase, config=cli.config, output=out, mode="capacity-only" if cli.capacity_only else "generation")\n        summary = generate_untrusted_from_config(cli.config, **overrides)\n        summarize(phase, summary, Path(out) / "summary.json")')
        s=s.replace("        result = generate_questions(options)",
                    "        announce(TASK, config=cli.config, output=options.output_dir)\n        result = generate_questions(options)")
        s=s.replace('    print(f"{cli.command}: {result[\'status\']} | details: {report_location}")',
                    '    if cli.command == "construct-tasks":\n        summarize(TASK, result, report_location)\n    else:\n        print(f"[MAESTRO | Task Audit] {result[\'status\']} | summary: {report_location}")')
        assert "from .console import" in s
        assert s.count("summarize(")==4
    return s

changes=[]
moves=[]
for p in paths:
    if not p or p.startswith(".github/") or p.startswith("environment/data/") or p in {"environment/_phase_layout_migration.py"}:
        continue
    old=root/p
    if p=="environment/benign/__init__.py":
        old.unlink()
        moves.append((p,"<removed empty package>"))
        continue
    if old.suffix not in {".py",".md",".sh",".yaml",".yml",".toml",".txt"}:
        continue
    try:
        s=old.read_text(encoding="utf-8")
    except UnicodeError:
        continue
    d=destination(p)
    updated=rewrite(s,p)
    if updated!=s or d!=p:
        new=root/d
        if d!=p:
            assert not new.exists(), d
            new.parent.mkdir(parents=True,exist_ok=True)
            old.rename(new)
            moves.append((p,d))
        if updated!=s:
            new.write_text(updated,encoding="utf-8")
        changes.append(d)
# Explicit package layout documentation (preserved stored banks).
readme=root/"environment/README.md"
old=readme.read_text(encoding="utf-8")
heading="""# MAESTRO Environment

Three functional phases:

| Phase | Python package | CLI |
|---|---|---|
| Executable Task Construction | task_construction | construct-tasks |
| Canonical Trajectory Synthesis | trajectory_synthesis | synthesize-trajectories |
| Goal-aware Evidence Intervention | evidence_intervention | intervene-preserving / intervene-disrupting |

The two intervention entry points share one simulator and differ only in the
requested goal-impact partition. Data export and maintenance are supporting
operations. Persisted batch directories (question, trusted, benign, untrusted)
and schema/identity versions deliberately remain stable. Existing generated
files are not moved; code-signature-bound incomplete journals must not be
resumed across this source migration unless their existing checks permit it.

"""
# Preserve original detailed README except first heading.
readme.write_text(heading+old.split("\n",1)[1],encoding="utf-8")
# Verify syntax without importing any external services.
for p in (root/"environment").rglob("*.py"):
    if "data" not in p.relative_to(root/"environment").parts and p.name!="_phase_layout_migration.py":
        ast.parse(p.read_text(encoding="utf-8"),filename=str(p))
# Check residual live old absolute imports and source references, excluding
# intentionally retained schema strings and the migration script itself.
for p in (root/"environment").rglob("*.py"):
    if "data" in p.relative_to(root/"environment").parts or p.name=="_phase_layout_migration.py":
        continue
    s=p.read_text(encoding="utf-8")
    for line in s.splitlines():
        if re.search(r"(?<![\w.])environment\.(generate_question|trusted|untrusted|benign|config)(?=\.|\b)",line):
            raise RuntimeError(f"Old module reference: {p}: {line}")
print(f"Moved {len(moves)} files; transformed {len(changes)} files.")
for a,b in moves:
    print(f"  {a} -> {b}")
subprocess.run(["git","diff","--check"],check=True)
