# Executable Task Construction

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

`tasks/constructed/scenes.jsonl` is the deterministic frozen corpus.
`tasks/questions/scenes.jsonl` contains **only accepted LLM-reviewed**
questions. Canonical trajectory synthesis must consume the latter. Check
`tasks/summary.json` and `tasks/quality_report.json` for acceptance,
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

## Alternative evidence acquisition

The producer registry matches exact typed input/output obligations and
requires disjoint source capabilities for an independent alternative.
For sampled ungraded, unqualified project-subject goals, the primary
`project_ref` and `subject_registry` producers can independently establish
the same project-to-entity mapping. The latter is a separate simulated
source projected from the complete typed World, with distinct source ID,
FactRefs, provenance roots and keyed access. Neither producer is allowed
to replace an event qualification or mandatory corroboration obligation.

The same route-selection, source-grant, tool-contract and action-binding
interface handles both producer alternatives and same-origin archive
mirrors. Mirrors remain valid access fallbacks, not independent sources.
The alternate source is advertised without exposing its contents, and
the actual upstream key is required at lookup time. The strict audit
executes the whole existing Macro graph using the alternative source
with the primary source removed, checking the answer and provenance.
A missing public delivery may switch to the other producer; conflicting
claims are not resolved by arbitrarily choosing a producer.

The canonical reference still takes the primary route. A configured
alternative is not an already returned independent report. This bounded
OR acquisition does not implement general multi-Macro OR dependencies,
or turn missing evidence into Benign without an actually received
sufficient witness. The existing evidence-opportunity audit separately
reports configured independent routes and canonical reference usage.
Previously frozen archive mirrors keep their original serialization.
Use fresh directories for new task generation.

## Compact claim projection

New ungraded Scenes use a compact claim policy. The existing source record
and executable Macro WorkProduct remain authoritative; semantic atom IDs
are computed on demand from cited, directly acquired observations. No
additional evidence graph, solver, LLM call, or per-column atom store
is introduced. Discovery sets and aggregate ledgers retain their existing
set semantics. Only meaningful identity, association, eligibility,
relationship and count/date assertions are projected.

In event routes, the ledger and the keyed event-reference record both
carry the native status and year of the canonical fictional event.
Both sources are actually required for their distinct event-selection and
subject-resolution obligations. The chosen predicate alone determines
eligibility; the other native attribute is not automatically goal-critical.
The reference record is acquired only after the existing event handoff.
Both attributes are checked by the same direct-origin claim comparator,
and available in the existing typed record publication and perturbation
mechanism. The compact eligibility assertion still projects only the
requested predicate. This adds no Macro, tool, or second evidence store.
Historical frozen Worlds with one attribute replay their declared schema.
Actual received support and nonblocking intervention capacity still require
a fresh reviewed Canonical pilot.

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

### Shared evidence-profile construction

The current typed relational records are composed directly from their profile contracts, using the same source/dependency traversal as older serialized catalog records. The materializer does not generate legacy page fields and then overwrite them. Historical replay support remains a data-format branch, not a separate planner. Supplemental records remain available until native goal-conditioned evidence has been validated across all six anomaly families.

For fresh year-qualified event goals, the frozen native value policy distributes eligible events across the threshold year and the following year while keeping exactly one eligible event per project. This creates both same-side and crossing source-backed alternatives without conditioning the source on an intervention label. A deterministic one-third subset of these year-goal scenes omits supplemental profiles from both event endpoints; other sources and goals retain the existing profile contract. Both cohorts use the same Macro executor and perturbation sampler. Native substitutions preserve unrelated report content; repeated structured representations use the existing shared mutation. Measure actual eligible and accepted coverage before removing the remaining supplemental profiles.
