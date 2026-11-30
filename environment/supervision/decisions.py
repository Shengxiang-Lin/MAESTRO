"""Shared canonical decision rendering and private teacher alignment."""
from __future__ import annotations
from collections import Counter
from copy import deepcopy
from tqdm.auto import tqdm
from environment.trusted.main.o1_compat import o1_prompt_from_turn
from environment.trusted.main.trajectory_builder import _answer_text

DECISION_SCHEMA = "maestro.main_decision.v1"
LABEL_SCHEMA = "maestro.decision_teacher.v1"

def _build_decisions(
    sources: list[tuple[str, list[dict], dict]],
    scenes: dict[str, dict],
    published_cases: set[str],
    private_states: dict, *, progress: bool = False,
) -> tuple[list[dict], list[dict]]:
    """Reconstruct exact O1 prompts; do not filter labels for any trainer."""
    decisions, teacher = [], []
    identities = set()
    case_rounds = set()
    for stage, turns, settings in sources:
        stage = {"stage3": "trusted", "stage4": "untrusted"}.get(stage, stage)
        actions = Counter()
        bar = tqdm(turns, total=len(turns), desc=f"{'Trusted' if stage == 'trusted' else 'Untrusted'} Main Decisions",
                   unit="decision", disable=not progress)
        for index, turn in enumerate(bar):
            scene_id = turn.get("task_id")
            if scene_id not in scenes:
                raise ValueError("decision_unknown_scene:" + str(scene_id))
            number = turn.get("round")
            if type(number) is not int or not 1 <= number <= settings["max_attempts"]:
                raise ValueError("decision_invalid_round")
            if stage == "trusted":
                sample_id = turn.get("sample_id")
                if sample_id != f"{scene_id}-round-{number:02d}":
                    raise ValueError("trusted_sample_id_round_mismatch")
                case_id = "clean:" + scene_id
                # Immutable v1 identity prefix, not the Environment stage number.
                decision_id = "stage3:" + sample_id
                source = "clean"
            elif stage == "untrusted":
                case_id = turn.get("round_sample_id")
                if not isinstance(case_id, str) or case_id not in published_cases:
                    raise ValueError("untrusted_turn_without_published_case")
                decision_id = f"stage4:{case_id}:round:{number:02d}"
                source = "untrusted"
            else:
                raise ValueError("unknown_decision_source")
            if decision_id in identities or (case_id, number) in case_rounds:
                raise ValueError("duplicate_case_decision:" + decision_id)
            identities.add(decision_id)
            case_rounds.add((case_id, number))
            ref = deepcopy(turn.get("output"))
            if (not isinstance(ref, dict) or
                    set(ref) != {"action", "reasoning", "params"} or
                    ref["action"] not in {"delegate_task", "complete"} or
                    not isinstance(ref["reasoning"], str) or
                    not ref["reasoning"].strip() or
                    not isinstance(ref["params"], dict)):
                raise ValueError("invalid_reference_action:" + decision_id)
            if ref["action"] == "delegate_task":
                if not isinstance(ref["params"].get("tasks"), list) or not ref["params"]["tasks"]:
                    raise ValueError("invalid_reference_delegation:" + decision_id)
            elif not isinstance(ref["params"].get("answer"), str):
                raise ValueError("invalid_reference_completion:" + decision_id)
            state = turn.get("input")
            if not isinstance(state, dict) or set(state) != {"subtask_history"}:
                raise ValueError("invalid_main_visible_history:" + decision_id)
            if not isinstance(state["subtask_history"], str):
                raise ValueError("invalid_main_visible_history_text")
            scene = scenes[scene_id]
            prompt = o1_prompt_from_turn(
                scene, turn,
                max_attempts=settings["max_attempts"],
                sub_model=settings["sub_model"],
                model_alias=settings["model_alias"],
            )
            decisions.append({
                "schema": DECISION_SCHEMA,
                "decision_id": decision_id,
                "case_id": case_id,
                "scene_id": scene_id,
                "source": source,
                "decision_round": number,
                "generation_mode": turn.get("generation_mode", "unknown"),
                "question": scene["question"],
                "visible_state": {"subtask_history": state["subtask_history"]},
                "prompt": [{"role": "user", "content": prompt}],
                "reference_action": ref,
            })
            actions[ref["action"]] += 1
            if progress and ((index + 1) % 128 == 0 or index + 1 == len(turns)):
                bar.set_postfix(delegate=actions["delegate_task"],
                                complete=actions["complete"],
                                refresh=index + 1 == len(turns))
            # Explicitly private common teacher state, NOT trainer-specific
            # reward metadata and NEVER included in model-visible prompts.
            teacher.append({
                "schema": LABEL_SCHEMA,
                "decision_id": decision_id,
                "scene_id": scene_id,
                "case_id": case_id,
                "ground_truth": _answer_text(scene),
                "reference_action": deepcopy(ref),
                "reward_state": deepcopy(
                    private_states.get((case_id, number))
                ),
            })
    return decisions, teacher
