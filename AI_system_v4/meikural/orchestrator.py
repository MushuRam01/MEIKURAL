"""Bounded sequential specialist state machine with immutable tool evidence."""

import json
import math
import re
import time
import uuid
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from meikural.common import ROOT, artifacts, config, digest, json_safe, save_json


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ToolCall(Strict):
    type: Literal["tool_call"]
    name: str
    arguments: dict


class Dispatch(Strict):
    type: Literal["dispatch"]
    agent: Literal["acoustic", "knowledge", "geometry"]
    objective: str
    arguments: dict = {}


class Specialist(Strict):
    type: Literal["specialist_result"]
    observations: list[dict]
    supports: list[dict] = []
    contradictions: list[dict] = []
    limitations: list[str] = []
    suggested_next_action: str = ""


class Final(Strict):
    type: Literal["finalise"]
    status: Literal["tentative", "insufficient_evidence", "unavailable"]
    conclusion: str
    candidates: list[str] = []
    evidence_ids: list[str]
    limitations: list[str]


class Ask(Strict):
    type: Literal["request_user_input"]
    question: str


ACTION = TypeAdapter(
    Annotated[
        ToolCall | Dispatch | Specialist | Final | Ask, Field(discriminator="type")
    ]
)


def parse_action(text):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    value = json.loads(text)
    return ACTION.validate_python(value)


def verify_final(action, evidence):
    if any(eid not in evidence for eid in action.evidence_ids):
        raise ValueError("Unknown final evidence ID")
    if action.status == "tentative" and not action.evidence_ids:
        raise ValueError("Tentative conclusion needs evidence")
    cited = json.dumps([evidence[e] for e in action.evidence_ids], ensure_ascii=False)
    fractions = []
    for eid in action.evidence_ids:
        entry = evidence[eid]
        result = entry.get("result", {})
        value = result.get("measurements", {}).get("voiced_proxy_fraction")
        if (
            entry.get("tool") == "pitch_contour"
            and result.get("status") == "ok"
            and type(value) in (int, float)
            and math.isfinite(value)
            and 0 <= value <= 1
        ):
            fractions.append(value)
    percentage_count = 0

    def measured_percentage(match):
        nonlocal percentage_count
        text, unit = match.group(1), match.group(2)
        if not unit:
            raise ValueError(
                "Uncalibrated confidence percentages are forbidden. Only cited 'X% voiced proxy coverage' measurements are supported; otherwise use the raw measured fraction without %."
            )
        decimals = len(text.split(".")[1]) if "." in text else 0
        tolerance = 0.5 * 10**-decimals + 1e-9
        if not any(abs(float(text) - 100 * value) <= tolerance for value in fractions):
            raise ValueError(
                "Unsupported voiced-proxy percentage; copy or correctly round the cited pitch_contour.voiced_proxy_fraction measurement"
            )
        percentage_count += 1
        # Already checked with its actual unit/precision; the stored report is unchanged.
        return ""

    checked_text = re.sub(
        r"([-+]?\d+(?:\.\d+)?)\s*%(\s+voiced\s+proxy\s+(?:coverage|fraction)\b)?",
        measured_percentage,
        action.conclusion,
        flags=re.IGNORECASE,
    )
    if "%" in checked_text:
        raise ValueError("Unsupported percentage format; use raw measured fractions")
    # A timestamp interval such as 120-240s contains two positive endpoints.
    checked_text = re.sub(r"(?<=\d)[-–—](?=\d)", " ", checked_text)
    numbers = [float(x) for x in re.findall(r"[-+]?\d+(?:\.\d+)?", checked_text)]
    allowed = [float(x) for x in re.findall(r"[-+]?\d+(?:\.\d+)?", cited)]
    for number in numbers:
        if not any(abs(number - v) <= max(0.01, abs(v) * 0.001) for v in allowed):
            raise ValueError("Unsupported numeric final claim")
    return {
        "evidence_ids_valid": True,
        "numeric_claims_checked": True,
        "measurement_percentages_checked": percentage_count,
        "musical_truth_verified": False,
    }


def bounded_packet(value, characters=14000):
    """The complete ledger stays on disk; prompts get compact excerpts with real IDs."""

    def clip(x):
        if isinstance(x, str):
            return x[:1200]
        if isinstance(x, list):
            if (
                len(x) > 8
                and isinstance(x[0], dict)
                and ("interval_seconds" in x[0] or "start_seconds" in x[0])
            ):
                return [clip(x[round(i * (len(x) - 1) / 7)]) for i in range(8)]
            return [clip(v) for v in x[:8]]
        if isinstance(x, dict):
            if "matched_excerpt" in x:
                x = dict(x, text=x["matched_excerpt"])
            return {
                k: clip(v)
                for k, v in x.items()
                if k not in ("sources", "metadata_json", "path", "roster")
            }
        return x

    result = clip(json_safe(value))
    while (
        len(json.dumps(result)) > characters
        and isinstance(result, dict)
        and "recent_evidence" in result
        and result["recent_evidence"]
    ):
        result["recent_evidence"] = result["recent_evidence"][1:]
    return result


class Orchestrator:
    def __init__(self, tools, model):
        self.tools = tools
        self.model = model

    def run(
        self,
        pid,
        question,
        space="melodic",
        progress=None,
        *,
        allow_user_input=True,
        full_coverage=False,
        initial_knowledge=False,
    ):
        progress = progress or (lambda message: None)
        self.tools.registry.row(pid)
        self.tools.query_pid = pid
        limits = config()["investigation"]
        began = time.monotonic()
        ledger = {
            "investigation_id": "INV-" + uuid.uuid4().hex,
            "performance_id": pid,
            "question": question,
            "space": space,
            "allow_user_input": allow_user_input,
            "full_coverage": full_coverage,
            "initial_knowledge": initial_knowledge,
            "state": "running",
            "hypotheses": [],
            "dispatches": [],
            "evidence": {},
            "trace": [],
            "specialist_results": [],
            "limits": limits,
        }
        self.tools.ledger = ledger
        self.tools.evidence = ledger["evidence"]
        folder = artifacts() / "investigations" / ledger["investigation_id"]
        folder.mkdir(parents=True)
        calls = set()
        dispatch_keys = set()
        tool_count = 0
        dispatches = 0
        stop = None

        def persist():
            save_json(folder / "ledger.json", json_safe(ledger))

        def record_tool(role, name, arguments):
            nonlocal tool_count
            canonical = digest([name, arguments])
            if canonical in calls:
                raise ValueError(
                    "Identical tool call already executed; use existing evidence IDs"
                )
            spec = self.tools.catalogue.get(name)
            if not spec or spec["role"] != role:
                raise ValueError("Unknown/forbidden tool for role")
            if (
                limits["max_tool_calls"] is not None
                and tool_count >= limits["max_tool_calls"]
            ):
                raise RuntimeError("Total tool budget exhausted")
            calls.add(canonical)
            tool_count += 1
            progress(f"{role}: {name}")
            try:
                result = self.tools.call(name, arguments, role)
            except (ValueError, RuntimeError, OSError) as error:
                result = {"status": "error", "reason": str(error)}
            eid = "E" + str(len(ledger["evidence"]) + 1).zfill(4)
            entry = {
                "evidence_id": eid,
                "agent": role,
                "tool": name,
                "arguments": arguments,
                "result": result,
                "performance_id": pid,
                "created_elapsed_seconds": time.monotonic() - began,
            }
            ledger["evidence"][eid] = entry
            ledger["trace"].append(
                {"role": role, "name": name, "evidence_id": eid, "result": result}
            )
            persist()
            return entry

        def act(role, objective, arguments, budget):
            nonlocal tool_count, dispatches, stop
            retries = 0
            local_calls = 0
            errors = []
            history = []
            while (
                limits["wall_seconds"] is None
                or time.monotonic() - began < limits["wall_seconds"]
            ):
                if (
                    limits["max_tool_calls"] is not None
                    and tool_count >= limits["max_tool_calls"]
                ):
                    raise RuntimeError("Total tool budget exhausted")
                schema = self.tools.schemas(role)
                if not allow_user_input:
                    schema = [
                        spec for spec in schema if spec["name"] != "request_user_input"
                    ]
                system = (
                    (ROOT / f"AI_system_v4/prompts/{role}.txt").read_text()
                    + "\nAvailable tools: "
                    + json.dumps(schema, separators=(",", ":"))
                )
                if not allow_user_input:
                    system += "\nThis is noninteractive evaluation. Never ask the user to choose a raag, approve further analysis or provide a preferred answer. Use evidence and finalise with uncertainty when needed. request_user_input is unavailable."
                context = bounded_packet(
                    {
                        "objective": objective,
                        "current_role": role,
                        "allow_user_input": allow_user_input,
                        "performance_id": pid,
                        "space": space,
                        "arguments": arguments,
                        "elapsed_seconds": round(time.monotonic() - began, 1),
                        "remaining_wall_seconds": max(
                            1, limits["wall_seconds"] - (time.monotonic() - began)
                        )
                        if limits["wall_seconds"] is not None
                        else None,
                        "coverage": ledger.get("coverage")
                        if role == "master"
                        else None,
                        "initial_knowledge": ledger.get("knowledge_initial")
                        if role in ("master", "knowledge")
                        else None,
                        "hypotheses": ledger["hypotheses"],
                        "specialist_results": ledger["specialist_results"][-3:]
                        if role == "master"
                        else [],
                        "completed_tasks": [
                            t
                            for t in ledger["dispatches"]
                            if t.get("status") == "complete"
                        ][-5:],
                        "remaining_dispatches": limits["max_dispatches"] - dispatches
                        if limits["max_dispatches"] is not None
                        else None,
                        "recent_evidence": [
                            e
                            for e in ledger["evidence"].values()
                            if role == "master" or e.get("agent") == role
                        ][-3:],
                        "validation_errors": errors[-2:],
                        "budget": budget - local_calls if budget is not None else None,
                    }
                )
                if full_coverage:
                    system += "\nFull-coverage evidence has ALREADY been collected by Python. Use the coverage record and its real evidence IDs. Do not repeat that work or obey a conflicting request to restart it. Embedding scan and detailed acoustic intervals are distinct. Disclose gaps, failed tools and sampling. Retrieve get_evidence when more detail is needed; finalise from available evidence if identity remains uncertain."
                context["history"] = history[-4:]
                progress(f"{role}: deciding next action")
                images = []
                if (
                    ledger["trace"]
                    and ledger["trace"][-1].get("name") == "inspect_artifact"
                ):
                    info = ledger["trace"][-1].get("result", {}).get("measurements", {})
                    if info.get("kind") == "image":
                        images = [info["path"]]
                raw = self.model.reply(system, context, images)
                history.append({"role": "assistant", "content": raw})
                ledger["trace"].append(
                    {
                        "role": role,
                        "model_output": raw,
                        "elapsed_seconds": time.monotonic() - began,
                    }
                )
                persist()
                try:
                    action = parse_action(raw)
                    if role != "master" and isinstance(action, (Dispatch, Final)):
                        raise ValueError("Specialist cannot dispatch or finalise")
                    if isinstance(action, ToolCall):
                        if (
                            role == "acoustic"
                            and "pid" in action.arguments
                            and action.arguments["pid"] != pid
                        ):
                            raise ValueError(
                                f"Acoustic measurements must use the selected query pid {pid}; use compare_contours for explicit query/reference comparisons"
                            )
                        if budget is not None and local_calls >= budget:
                            raise ValueError(
                                "Specialist tool budget exhausted; return specialist_result"
                            )
                        entry = record_tool(role, action.name, action.arguments)
                        result = entry["result"]
                        local_calls += 1
                        history.append(
                            {
                                "role": "user",
                                "content": json.dumps(
                                    bounded_packet(
                                        {"tool_completed": True, "evidence": entry}
                                    )
                                ),
                            }
                        )
                        retries = 0
                        if result.get("status") == "needs_user":
                            if not allow_user_input:
                                raise ValueError(
                                    "Noninteractive evaluation cannot request input; finalise with uncertainty instead"
                                )
                            stop = Ask(
                                type="request_user_input", question=result["question"]
                            )
                            return None
                    elif isinstance(action, Dispatch):
                        if (
                            limits["max_dispatches"] is not None
                            and dispatches >= limits["max_dispatches"]
                        ):
                            raise ValueError("Dispatch budget exhausted; finalise")
                        dispatch_key = digest(
                            [
                                action.agent,
                                re.sub(r"\W|_", "", action.objective.casefold()),
                                action.arguments,
                            ]
                        )
                        if dispatch_key in dispatch_keys:
                            raise ValueError(
                                "This task already completed; choose a different needed specialist objective or finalise"
                            )
                        dispatch_keys.add(dispatch_key)
                        dispatches += 1
                        task = {
                            "task_id": "TASK" + str(dispatches),
                            "agent": action.agent,
                            "objective": action.objective,
                            "arguments": action.arguments,
                        }
                        ledger["dispatches"].append(task)
                        summary = act(
                            action.agent,
                            action.objective,
                            action.arguments,
                            limits["calls_per_task"],
                        )
                        if stop:
                            return None
                        if summary:
                            task["status"] = "complete"
                            summary_record = {
                                "task_id": task["task_id"],
                                "agent": action.agent,
                                "objective": action.objective,
                                **summary.model_dump(),
                            }
                            ledger["specialist_results"].append(summary_record)
                            history.append(
                                {
                                    "role": "user",
                                    "content": json.dumps(
                                        {
                                            "task_completed": True,
                                            "result": summary_record,
                                            "next": "Do not repeat this completed task. Continue remaining objectives or finalise with actual evidence IDs.",
                                        }
                                    ),
                                }
                            )
                            persist()
                            retries = 0
                    elif isinstance(action, Specialist):
                        if role == "master":
                            raise ValueError(
                                "Master must finalise, dispatch or call master tools"
                            )
                        for observation in (
                            action.observations
                            + action.supports
                            + action.contradictions
                        ):
                            if any(
                                e not in ledger["evidence"]
                                for e in observation.get("evidence_ids", [])
                            ):
                                raise ValueError("Specialist cited unknown evidence")
                            cited = observation.get("evidence_ids", [])
                            if not cited or not any(
                                ledger["evidence"][e].get("agent") == role
                                for e in cited
                            ):
                                raise ValueError(
                                    f"{role} observations require evidence from an actual {role} tool; call a relevant tool before summarising"
                                )
                        return action
                    elif isinstance(action, Final):
                        verify_final(action, ledger["evidence"])
                        self.tools.master(
                            "check_evidence", evidence_ids=action.evidence_ids
                        )
                        stop = action
                        return None
                    else:
                        if not allow_user_input:
                            raise ValueError(
                                "Noninteractive evaluation cannot request input; finalise with uncertainty instead"
                            )
                        stop = action
                        return None
                except (ValueError, TypeError) as error:
                    retries += 1
                    errors.append(str(error))
                    history.append(
                        {
                            "role": "user",
                            "content": "Action rejected: "
                            + str(error)
                            + ". Return exactly one corrected permitted JSON action.",
                        }
                    )
                    ledger["trace"].append(
                        {"role": role, "validation_error": str(error)}
                    )
                    persist()
                    if retries > limits["json_retries"]:
                        raise RuntimeError(
                            "Model action repair budget exhausted"
                        ) from error
            raise RuntimeError("Investigation wall-clock budget exhausted")

        try:
            if full_coverage:
                from meikural.coverage import collect_coverage

                progress(
                    "Full coverage: scanning every prepared window, then start/middle/end acoustic passages"
                )
                ledger["coverage"] = collect_coverage(
                    self.tools.registry, pid, space, record_tool
                )
                persist()
            if initial_knowledge:
                from meikural.coverage import collect_initial_knowledge

                progress(
                    "Initial knowledge: candidate rules, relationships and cited source search"
                )
                ledger["knowledge_initial"] = collect_initial_knowledge(
                    ledger["evidence"], pid, space, record_tool
                )
                persist()
            act("master", question, {"selected_space": space}, limits["max_tool_calls"])
            if isinstance(stop, Final):
                ledger.update(
                    state="complete",
                    report=stop.model_dump(),
                    verification=verify_final(stop, ledger["evidence"]),
                )
            elif isinstance(stop, Ask):
                ledger.update(state="needs_user", report=stop.model_dump())
            else:
                ledger.update(
                    state="insufficient_evidence",
                    report={"conclusion": "No verified final action was produced"},
                )
        except (RuntimeError, ValueError, OSError) as error:
            ledger.update(
                state="unavailable_or_budget_exhausted",
                report={
                    "status": "unavailable",
                    "conclusion": str(error),
                    "limitations": [
                        "No successful investigation or musical identity is implied"
                    ],
                },
            )
        ledger.update(
            elapsed_seconds=time.monotonic() - began,
            tool_calls=tool_count,
            dispatch_count=dispatches,
        )
        persist()
        return ledger
