# Stage 1 — executable Question and evidence-scene generation

The **only maintained** Question entrypoint is:

```bash
python -m environment construct-tasks --config environment/configs/task_construction.yaml
python -m environment quality --config environment/configs/task_construction.yaml
```

The default configuration creates **500 frozen candidate ProblemSpecs**
using up to 2,000 candidate seeds, then independently reviews their natural
questions. Author/Critic rejection can reduce the count of published Scenes;
do not equate `generation.target` with LLM-reviewed output size.

## Construction

`Goal → typed evidence requirements → Macro DAG → synthetic World →
executable Program/WorkProducts → independently reviewed Question`

YAGO supplies structural motifs and relation vocabulary; the synthesized
World, Gold and source permissions are code-owned. Image/audio/video evidence
is a **textual synthetic observation**, not decoded external media. Question
Author/Critic can edit question language but cannot mutate evidence, Gold or
task dependencies.

| Module | Role |
| --- | --- |
| `planning/` | Goal and scoped evidence plans; typed Macro DAG |
| `grounding/` | source vocabulary, YAGO motifs, synthetic observations |
| `execution/` | exact World, Program IR, evidence source access and Replay |
| `authoring/` | optional Scenario Author and reviewed Question language |
| `auditing/` | strict Replay and evidence/graph-quality diagnostics |
| `stages.py` | ordered candidate construction and crash-safe review journals |
| `pipeline.py` | one supported generation pipeline and quality reporting |

## Outputs and acceptance

`question/constructed/scenes.jsonl` is the deterministic frozen corpus.
`question/questions/scenes.jsonl` contains **only accepted LLM-reviewed**
questions. Downstream Stages 2–4 must consume the latter. Check
`question/summary.json` and `question/quality_report.json` for acceptance,
rejection reasons, replay correctness and structural diversity.

The defaults use the local `local-qwen3.5-9b` OpenAI-compatible server at
`http://127.0.0.1:8807/v1`; Scenario Author/Critic is disabled. Ensure
`data/world-source/YAGO-4.6` is available. No DashScope key is required
for this local default.

An offline test can be run without the 500-scene LLM batch:

```bash
python -m unittest discover -s environment/tests -p 'test_*.py'
python -m environment.tests.question_validation --target 100 \
  --output-dir environment/data/question_validation
```

Keep original Scene identifiers and provenance intact across later Stages.
No older generator variants or compatibility facades are maintained.


## Ungraded structural generation

The canonical configuration uses `generation.macro_task_range: [5, 12]`
and samples 2–3 semantic hops independently of discovery query count.
The lower floor admits naturally compact plans without capping complex ones
more tightly. A Macro represents a meaningful delegated information goal,
not a single primitive operator or evidence atom. The existing executable
source and information-necessity checks remain unchanged.
Only real information handoffs can form Macro boundaries; the planner
searches for a feasible budget rather than padding short questions.
The former three-way difficulty mix is no longer a configuration input.
Historical graded specs keep their original deterministic replay path.
New specs carry the neutral serialized marker `ungraded` and a frozen
`macro_task_range`.

`joint_candidate_probability` samples the existing closed-candidate
obligation independently of source-producer selection. Corroborated
routes can coexist with a joint candidate constraint when the Macro
budget permits. The ordinary source inventory, World and executable
operator chain remain authoritative. Clean executed claim overlap is
audited by aligned route claims and direct observation provenance, not
by matching Macro DAG edges or field names. Audit results are private
and do not constitute Untrusted public witness proof.


For new closed-candidate Worlds, the additional nonmatching dossiers
have variable multi-clue exclusions. The six necessary one-clue shadows
and at least one globally nonmatching dossier remain. Thus the exact
set sizes and pairwise intersections can vary without sacrificing
singleton joint identification, clue necessity or substitution feasibility.
This is a constrained variation of the existing three-query construction,
not yet arbitrary multiway relation generation.


## Source-context delivery

New ungraded plans carry the frozen `relational_source_context` delivery policy.
Project identification returns the already acquired project name together
with its ID; event selection returns the already acquired event name
alongside its ID. These descriptive fields come from the existing World
records and do not require a new source, a new Macro, or a new goal
obligation. The event eligibility predicate remains unchanged and its
existing substitution audit remains mandatory. A consumer's actual field
requirements, not the mere presence of a descriptive value, determine
whether a later omission is blocking. The new policy participates in the
ProblemSpec identity and replay reconstruction; previously frozen plans
without it preserve their projection contracts. Use a fresh output directory.

For compatible scalar measurement goals, a seed-controlled half of eligible
plans place both independently browsable measurement sources in one Macro.
The executor scans both sources, joins the candidate records on entity identity,
and retains both source values and provenance in the handoff. The remaining
eligible plans preserve separate source Macros, retaining inter-report and
parallel scheduling opportunities. One-to-many observation ledgers are never
merged into this group; they retain their own aggregation semantics. The
final synthesis consumes the grouped handoff once. This is complementary
evidence, not proof of independent corroboration of the same fact or an OR
alternative path. The policy is frozen in the ProblemSpec identity and replay;
older `source_context` plans keep their separate measurement Macros.

Nonterminal multi-hop relation Macros also retain the intermediate objects
already acquired from their own keyed source lookups, alongside the original
handoff. The source facts and their direct references are not regenerated
or borrowed from later tasks. The terminal answer schema, Macro dependency
graph, source scopes and required goal fields stay unchanged. The existing
realized-evidence audit checks each retained object's value against its
cited observation and verifies the object-to-subject link across successive
relations. These are within-Macro dependency links, not independent votes
for the same fact. This audit is private and does not prove that a reviewed
Main-visible report exposes every relation or that every injected fault is
actionable. Earlier frozen `grouped_source_context` plans retain their
original projection.

The existing decision-opportunity quality report now measures Macro count
distribution, primitive operators, source scopes and delivered fields per
Macro, and contextual-field coverage. These are workload proxies, not
measurements of model accuracy or semantic difficulty.

## Measurement acquisition diversity

New ungraded plans also freeze the `mixed_measurement_access` policy
and a per-source `measurement_access` map. Grouped scalar measurements
retain their independent browse-only media acquisition. For separate
scalar measurements, each eligible source independently samples browse
or keyed lookup with probability one half. A keyed source is an indexed
text or table record, not an image/audio source pretending to accept a key.
Its Macro depends on the resolved entity and the executable lookup returns
only addressed rows. Browse retains independent roots and the final
target-bound synthesis. The observation ledger stays keyed and separate.
All original goal fields remain necessary; no optional OR routes or
additional source calls are introduced.

Replay reconstructs the acquisition map and checks actual source access
contracts. Earlier frozen plans without the policy retain the original
browse layout. Quality reporting counts actual scalar-source access modes
and ordered access layouts. Sampled probabilities are not guaranteed
accepted-corpus proportions. Use fresh batch directories.

## Alternative archive access

New ungraded plans deterministically sample an equivalent keyed mirror for
the identity crosswalk on half of eligible seeds/ordinals. The two
endpoints have separate stored record views and the same logical schema,
lookup key, original FactRefs and provenance. They are not independent
publishers, and accessing both does not satisfy two evidence requirements.
The mirror is advertised in the initial public source catalog without
its record contents. The frozen plan includes the endpoint, and the
existing World replay plus archive-equivalence audit reject drift.

The Trusted reference still executes the canonical primary endpoint,
while its decision reward contract accepts either legal endpoint for
the same acquisition goal. A missing public delivery in Untrusted
orchestration selects the available equivalent mirror in the reference
assignment; the recovery executor binds the actual named endpoint and
reads that stored record view. The lookup still requires the delivered
upstream key. This is source-access OR (primary OR mirror), not a general
OR graph over independent multi-hop paths. No new Macro or fault family
is introduced. Earlier frozen plans do not acquire a mirror implicitly.
Use a fresh batch directory.

## Compact claim projection

New ungraded Scenes use a compact claim policy. The existing source record
and executable Macro WorkProduct remain authoritative; semantic atom IDs
are computed on demand from cited, directly acquired observations. No
additional evidence graph, solver, LLM call, or per-column atom store
is introduced. Discovery sets and aggregate ledgers retain their existing
set semantics. Only meaningful identity, association, eligibility,
relationship and count/date assertions are projected.

In event routes, the keyed event-reference record also records exactly
one eligibility attribute (status OR year) drawn from the canonical
fictional event. Both clean source records are independently modeled
within the simulator. The new field is not a Macro output or input to
Gold derivation: it is accessible only after the existing event handoff.
The private audit checks cross-wave corroboration using the existing
semantic claim comparator, never inherited provenance. This is not yet
proof that Stage 2 publishes the claim or Stage 3 can observe a fault.
Historical frozen Worlds keep their original replay and audit shape.

Per-Scene audit fields remain in the frozen Scene records and strict aggregate
quality report. The duplicate diagnostic projection is disabled by default;
set `generation.diagnostics: true` or `--diagnostics` to publish
`private/diagnostics/scene_audit.jsonl` in each Question substep.

The default quality report is a compact production projection of the full strict
audit. It retains acceptance, replay, graph contract issues, evidence and task
coverage, and current grounding statistics. Use
`python -m environment quality --scenes PATH --diagnostics` for the full
current Task Plan engineering report. Generation with `--diagnostics` also writes the
full report. Neither mode changes the quality gates or Scene acceptance.
Retired generator families are not supported by the current replay engine;
use the matching historical Git revision for their old reports.
