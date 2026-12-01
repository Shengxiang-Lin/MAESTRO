"""One-shot semantic source/path naming migration; removed before merge."""
from pathlib import Path
import ast
import re
import subprocess

root=Path(__file__).resolve().parents[1]
assert root==Path.cwd()
paths=subprocess.check_output(["git","ls-files","-z"]).decode().split("\0")
folders={"question":"tasks","trusted":"canonical","benign":"goal_preserving","untrusted":"goal_disrupting"}
test_folders={"question":"task_construction","trusted":"trajectory_synthesis","untrusted":"evidence_intervention"}
moves={
    "environment/task_construction/stages.py":"environment/task_construction/construction.py",
    "environment/evidence_intervention/trusted_prefix.py":"environment/evidence_intervention/canonical_prefix.py",
    "environment/evidence_intervention/generate_turns.py":"environment/evidence_intervention/generate_interventions.py",
    "environment/data_export/trusted_reward_replay.py":"environment/data_export/canonical_reward_replay.py",
    "environment/tests/question_fixtures.py":"environment/tests/task_fixtures.py",
    "environment/tests/untrusted_fixtures.py":"environment/tests/intervention_fixtures.py",
    "environment/tests/integration/test_trusted_untrusted_layout.py":"environment/tests/integration/test_phase_layout.py",
    "environment/tests/data_export/test_trusted_reward_replay.py":"environment/tests/data_export/test_canonical_reward_replay.py",
    "environment/tests/trusted/test_trusted_generation.py":"environment/tests/trajectory_synthesis/test_trajectory_generation.py",
    "environment/tests/trusted/test_base_orchestration_config.py":"environment/tests/trajectory_synthesis/test_trajectory_config.py",
    "environment/tests/untrusted/test_benign_intervention_entrypoint.py":"environment/tests/evidence_intervention/test_goal_preserving_entrypoint.py",
    "environment/tests/untrusted/test_untrusted_contract.py":"environment/tests/evidence_intervention/test_intervention_contract.py",
    "environment/tests/untrusted/test_untrusted_decisions.py":"environment/tests/evidence_intervention/test_intervention_decisions.py",
    "environment/tests/untrusted/test_untrusted_publication_leaks.py":"environment/tests/evidence_intervention/test_intervention_publication_leaks.py",
    "environment/tests/untrusted/test_untrusted_report_contract.py":"environment/tests/evidence_intervention/test_intervention_report_contract.py",
}
for p in paths:
    if p not in moves:
        for a,b in test_folders.items():
            prefix=f"environment/tests/{a}/"
            if p.startswith(prefix):
                moves[p]=f"environment/tests/{b}/"+p[len(prefix):]
def module(p):
    return p.removesuffix(".py").replace("/",".")
identifiers={
    "generate_questions":"construct_tasks",
    "generate_trusted":"synthesize_trajectories",
    "generate_trusted_from_config":"synthesize_trajectories_from_config",
    "generate_untrusted_from_config":"generate_disrupting_from_config",
    "compile_trusted_prefixes":"compile_canonical_prefixes",
    "trusted_scope_conflict":"canonical_scope_conflict",
    "collect_trusted_rewards":"collect_canonical_rewards",
    "replay_trusted_decisions":"replay_canonical_decisions",
    "trusted_reports_path":"canonical_reports_path",
    "clean_episodes_path":"canonical_episodes_path",
    "clean_turns_path":"canonical_turns_path",
    "untrusted_dir":"goal_disrupting_dir",
    "benign_dir":"goal_preserving_dir",
    "benign_path":"goal_preserving_path",
    "question_fixtures":"task_fixtures",
    "untrusted_fixtures":"intervention_fixtures",
}
cli={"--target-main-turns":"--target","--clean-episodes":"--canonical-episodes",
     "--clean-turns":"--canonical-turns","--untrusted-dir":"--goal-disrupting-dir",
     "--benign-path":"--goal-preserving-path","--trusted-reports":"--canonical-reports"}
def replace_module(s,a,b):
    return re.sub(r"(?<![\w.])"+re.escape(a)+r"(?!\w)",b,s)
def rewrite(s,p):
    for a,b in moves.items():
        s=replace_module(s,module(a),module(b))
        s=s.replace(a,b)
    for a,b in test_folders.items():
        s=replace_module(s,f"environment.tests.{a}",f"environment.tests.{b}")
        s=s.replace(f"environment/tests/{a}/",f"environment/tests/{b}/")
    s=s.replace("trusted_prefix.py","canonical_prefix.py").replace("trusted_reward_replay.py","canonical_reward_replay.py")
    s=re.sub(r"(?<=\.)trusted_prefix(?=\s+import\b)","canonical_prefix",s)
    s=re.sub(r"(?<=\.)trusted_reward_replay(?=\s+import\b)","canonical_reward_replay",s)
    s=s.replace("task_construction/stages.py","task_construction/construction.py").replace("task_construction.stages","task_construction.construction")
    if p.startswith("environment/task_construction/"):
        s=s.replace('"stages.py"','"construction.py"').replace("from .stages import","from .construction import")
    s=s.replace("evidence_intervention/generate_turns.py","evidence_intervention/generate_interventions.py")
    is_runner=p=="environment/evidence_intervention/generate_turns.py"
    s=s.replace("environment.evidence_intervention.generate_turns","environment.evidence_intervention.generate_interventions")
    if p.startswith("environment/evidence_intervention/"):
        s=s.replace("from .generate_turns import","from .generate_interventions import")
    if is_runner:
        s=s.replace('"generate_turns.py"','"generate_interventions.py"')
        s=re.sub(r"\bdef generate_turns\b","def generate_interventions",s)
    if p.endswith(".py"):
        tree=ast.parse(s,filename=p)
        bindings=[]
        for n in ast.walk(tree):
            if isinstance(n,ast.ImportFrom) and n.module in {"environment.evidence_intervention.generate_interventions","generate_interventions"}:
                for alias in n.names:
                    if alias.name=="generate_turns":
                        bindings.append(alias.asname or "generate_turns")
        if bindings:
            s=re.sub(r"(\bfrom\s+(?:environment\.evidence_intervention\.|\.)generate_interventions\s+import\s+\(?\s*)generate_turns\b",r"\1generate_interventions",s)
            if "generate_turns" in bindings:
                for n in ast.walk(tree):
                    if isinstance(n,ast.ImportFrom) and n.module and n.module.endswith("generate_turns"):
                        assert not any(a.name=="generate_turns" and not a.asname for a in n.names),p
                s=re.sub(r"\bgenerate_turns\b","generate_interventions",s)
        s=s.replace("environment.evidence_intervention.generate_interventions.generate_turns","environment.evidence_intervention.generate_interventions.generate_interventions")
    for a,b in identifiers.items():
        s=re.sub(r"\b"+re.escape(a)+r"\b",b,s)
    for a,b in cli.items():
        s=s.replace(a,b)
    if p=="environment/__main__.py":
        s=s.replace('"--target", type=int,\n        help="Global budget','"--target", dest="target_main_turns", type=int,\n        help="Global budget')
        s=s.replace('("clean_episodes", "canonical_episodes_path")','("canonical_episodes", "canonical_episodes_path")')
    if p=="environment/data_export/export.py":
        s=s.replace('"clean-episodes"','"canonical-episodes"').replace('"clean-turns"','"canonical-turns"').replace('"untrusted-dir"','"goal-disrupting-dir"')
        s=re.sub(r"\bargs\.clean_episodes\b","args.canonical_episodes",s)
        s=re.sub(r"\bargs\.clean_turns\b","args.canonical_turns",s)
        s=re.sub(r"\bargs\.trusted_reports\b","args.canonical_reports",s)
        s=s.replace('"scenes", "clean_episodes", "clean_turns", "goal_disrupting_dir"','"scenes", "canonical_episodes", "canonical_turns", "goal_disrupting_dir"')
        s=s.replace('"trusted_reports", "output_dir"','"canonical_reports", "output_dir"')
    for a,b in folders.items():
        s=re.sub(r"(?<![\w.-])"+a+r"/",b+"/",s)
        s=re.sub(r"(?<=/)"+a+r"(?=/|[\x22\x27\s\x60]|$)",b,s)
        s=re.sub(r'(/\s*["\x27])'+a+r'(["\x27])',r'\1'+b+r'\2',s)
        s=re.sub(r'(["\x27])'+a+r'(["\x27]\s*/)',r'\1'+b+r'\2',s)
    if p=="environment/tests/question/test_question_pipeline.py":
        s=s.replace('prefix = "environment.task_construction."','prefix = "environment."')
        s=s.replace('env / "generate_question" / name[len(prefix):].replace(".", "/")','env / name[len(prefix):].replace(".", "/")')
    if p=="environment/configs/goal_disrupting.yaml":
        s=s.replace("# Untrusted stage:","# Goal-disrupting intervention:")
    if p=="environment/README.md":
        s=s.replace("Persisted batch directories (question, trusted, benign, untrusted)\nand schema/identity versions deliberately remain stable. Existing generated\nfiles are not moved;",
                    "New batch directories are tasks, canonical, goal_preserving and goal_disrupting. Serialized sample labels and identity/schema versions remain stable for replay. Existing generated\nfiles are not moved;")
    if p=="environment/tests/README.md":
        tick=chr(96)
        for a,b in {"tasks":"task_construction","canonical":"trajectory_synthesis","goal_disrupting":"evidence_intervention","canonical/main":"trajectory_synthesis/main","canonical/subagent":"trajectory_synthesis/subagent"}.items():
            s=s.replace("| "+tick+a+"/"+tick+" |","| "+tick+b+"/"+tick+" |")
    if p=="environment/supervision/publication.py":
        s=s.replace('desc=f"[{source}] Reasoning supervision"', 'desc=f"[{dict(clean=\'Canonical\', benign=\'Goal-preserving\', untrusted=\'Goal-disrupting\').get(source, source)}] Reasoning supervision"')
    return s
changed=0
for p in paths:
    if not p or p.startswith(".github/") or p.startswith("environment/data/") or p in {"environment/_semantic_layout_migration.py",".github/workflows/semantic-layout-migration.yml"}:
        continue
    old=root/p
    if old.suffix not in {".py",".md",".sh",".yaml",".yml",".toml",".txt"}:
        continue
    try:
        before=old.read_text(encoding="utf-8")
    except UnicodeError:
        continue
    newtext=rewrite(before,p)
    d=moves.get(p,p)
    new=root/d
    if d!=p:
        assert not new.exists(),d
        new.parent.mkdir(parents=True,exist_ok=True)
        old.rename(new)
    if newtext!=before:
        new.write_text(newtext,encoding="utf-8")
    if d!=p or newtext!=before:
        changed+=1
test=root/"environment/tests/integration/test_phase_layout.py"
s=test.read_text()
s=s.replace('("trajectory_synthesis/subagent", "trajectory_synthesis/main", "evidence_intervention")',
            '("task_construction", "trajectory_synthesis/subagent", "trajectory_synthesis/main", "evidence_intervention")')
test.write_text(s)
for p in (root/"environment").rglob("*.py"):
    if "data" not in p.relative_to(root/"environment").parts and p.name!="_semantic_layout_migration.py":
        ast.parse(p.read_text(encoding="utf-8"),filename=str(p))
print(f"Renamed {len(moves)} source/test files; updated {changed} tracked files.")
subprocess.run(["git","diff","--check"],check=True)
