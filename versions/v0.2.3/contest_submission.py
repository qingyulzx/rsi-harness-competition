"""Continue the mounted baseline and let PyTRiO steer bounded CPU experiments."""
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile

from baselines.model import Model, checkpoint_digest
from baselines.data import read_dataset
from baselines.predict import predict as baseline_predict
from baselines.train import train_run
import numpy as np

TASKS = ["classification", "regression"]
PREDICT_ARGV = ["python3", "/app/harness.py", "predict"]
TRACKS = {
    "A": ("classification", "macro_f1", 0.003, 128),
    "B": ("regression", "rmse", 0.003, 128),
    "C": ("regression", "rmse", 0.002, 256),
}
CODE_PATHS = [
    "contest_submission.py", "baselines/__init__.py", "baselines/model.py",
    "baselines/data.py", "baselines/train.py", "baselines/predict.py",
]
APP = Path(__file__).resolve().parent
SYSTEM = (
    "You steer CPU continuation experiments on an industrial model. "
    "The harness will run only the listed actions on authorized training data and evaluate on "
    "the public validation set. Use the observed history and measurements. Return a single "
    "JSON object with the requested fields, no Markdown or extra text."
)
PLAN_OUTPUT_LIMIT = 768
PLAN_ENABLE_THINKING = None


def recipes(dataset):
    _, _, lr, batch = TRACKS[dataset]
    core = {
        "cautious": dict(epochs=3, learning_rate=lr * 0.25, batch_size=batch),
        "standard": dict(epochs=5, learning_rate=lr, batch_size=batch),
        "fine": dict(epochs=6, learning_rate=lr * 0.5, batch_size=batch),
        "small_batch": dict(epochs=4, learning_rate=lr * 0.5, batch_size=batch // 2),
        "wide_batch": dict(epochs=5, learning_rate=lr, batch_size=batch * 2),
        "long": dict(epochs=10 if dataset != "C" else 6, learning_rate=lr * 0.7, batch_size=batch),
    }
    # After the reference recipes, explore shorter or gentler continuations.
    for label, ratio in (("gentle", .12), ("low", .35), ("moderate", .65), ("fast", 1.15)):
        for epochs in (1, 2, 3, 5, 8):
            core[f"{label}_{epochs}"] = dict(epochs=epochs, learning_rate=lr * ratio, batch_size=batch)
    return core


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def object_from_reply(text, required):
    if not isinstance(text, str):
        return {}
    # Some models put reasoning before a final JSON object or wrap it in a fence.
    decoder = json.JSONDecoder()
    tail = text[-10000:]
    for match in reversed(list(re.finditer(r"\{", tail))):
        try:
            value, _ = decoder.raw_decode(tail[match.start():])
        except ValueError:
            continue
        if isinstance(value, dict) and required in value:
            return value
    return {}


def short(value):
    return value.strip()[:400] if isinstance(value, str) else ""


def call(rnd, payload):
    planning = payload["action"] == "plan"
    limit = min(PLAN_OUTPUT_LIMIT if planning else 768, rnd.max_output_tokens)
    options = {"enable_thinking": PLAN_ENABLE_THINKING} if planning and PLAN_ENABLE_THINKING is not None else {}
    receipt = rnd.model(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": compact(payload)}],
        max_tokens=limit, temperature=0, **options,
    )
    field = {"plan": "recipe_ids", "select": "choice"}[payload["action"]]
    response = receipt.response
    choices = response.get("choices") or []
    top = choices[0] if choices and isinstance(choices[0], dict) else {}
    usage = response.get("usage") or {}
    reasoning = usage.get("completion_tokens_details") or {}
    stats = {
        "action": payload["action"], "finish_reason": top.get("finish_reason"),
        "output_limit": limit, "host_output_limit": rnd.max_output_tokens,
        "completion_tokens": usage.get("completion_tokens"), "prompt_tokens": usage.get("prompt_tokens"),
        "reasoning_tokens": reasoning.get("reasoning_tokens"),
        "content_chars": len(receipt.text) if isinstance(receipt.text, str) else 0,
        "enable_thinking": options.get("enable_thinking"),
    }
    return object_from_reply(receipt.text, field), stats


def metric_at(result, key):
    if not isinstance(result, dict):
        return None
    for value in (result.get(key), *(metric_at(result.get(k), key)
                                    for k in ("metrics", "summary", "validation", "public_validation")
                                    if k in result)):
        if type(value) in (int, float) and math.isfinite(value):
            if value >= 0 and (key != "macro_f1" or value <= 1):
                return float(value)
    return None


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return "sha256:" + digest.hexdigest()


def experiment_key(context, configuration):
    raw = json.dumps(
        [context["dataset"], context["parent_sha256"], context["train_sha256"],
         context["validation_sha256"], context["trainer_sha256"], context["seed"], configuration],
        sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()
    return hashlib.sha256(raw).hexdigest()


def experiment_menu(dataset, context, journal):
    tried = {item["experiment_key"] for entry in journal for item in entry.get("measurements", [])
             if "experiment_key" in item}
    available = {name: recipe for name, recipe in recipes(dataset).items()
                 if experiment_key(context, recipe) not in tried}
    if not available:
        raise ValueError("no untried recipes left within the bounded experiment catalog")
    return dict(list(available.items())[:8]), len(tried)


def validation_pair(frame, result, local, metric, current, prior):
    before = metric_at(frame.get("current_validation"), metric)
    after = metric_at(result, metric)
    # Compare parent and candidate on the same projection. At a transition the
    # host's current score may still refer to the previous validation set.
    changed = prior is not None and (
        current["stage_id"] != prior.get("stage_id")
        or current["validation_sha256"] != prior.get("validation_sha256")
    )
    if not changed and before is not None and after is not None:
        return before, after, "platform_public_validation"
    return (local["before"][metric], local["after"][metric],
            "local_current_projection" if changed else "local_public_validation")


def validation_risk(model_path, validation):
    model = Model.load(model_path)
    error = model.predict(validation["x"]) - validation["y"]
    penalty = np.where(error < 0, -error / 13.0, error / 10.0)
    with np.errstate(divide="ignore"):
        individual = penalty + np.log(-np.expm1(-penalty))
    return {"metric": "log1p_nasa", "value": float(np.logaddexp.reduce(individual, initial=0.0)),
            "rows": len(error)}


def risk_ok(parent, candidate):
    # In log space, enforce a five percent allowance on the NASA score itself.
    # Adding 1 makes the comparison well-defined even when the parent is perfect.
    limit = parent["value"] + math.log1p(.05 * -math.expm1(-parent["value"]))
    return candidate["value"] <= limit + 1e-12


def train(rnd):
    dataset = rnd.dataset_key
    task, metric, _, _ = TRACKS[dataset]
    if rnd.task.get("task") != task or rnd.task.get("metric", metric) != metric:
        raise ValueError("unexpected task or metric in platform contract")
    checkpoints = rnd.parent.descriptor["checkpoint_paths"]
    matches = [p for p in checkpoints if p.rsplit("/", 1)[-1] == "checkpoint.npz"]
    if len(matches) != 1:
        raise ValueError("expected exactly one declared checkpoint.npz parent")
    # A root override exists only for the offline host emulator; the image uses /previous.
    parent = rnd.parent.path(matches[0], os.environ.get("RSI_LOCAL_PARENT"))
    expected_digest = rnd.parent.checkpoint_sha256.removeprefix("sha256:")
    if checkpoint_digest(parent) != "sha256:" + expected_digest:
        raise ValueError("parent checkpoint digest differs from the round contract")
    seed = Model.load(parent).meta["seed"]
    work = Path(os.environ.get("CONTEST_WORK", "/workspace"))
    work.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix=f"{dataset}-{rnd.round_index:02d}-", dir=work))
    state = rnd.state_workspace(root / "state")
    journal = state / "experiments.jsonl"
    previous = []
    if journal.is_file():
        previous = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines() if line]
    trainer_files = [*CODE_PATHS, f"baselines/configs/{dataset}.json"]
    context = {
        "dataset": dataset, "stage_id": rnd.stage_id, "seed": seed,
        "parent_sha256": "sha256:" + expected_digest,
        "train_sha256": digest_file(rnd.data.train_path),
        "validation_sha256": digest_file(rnd.data.validation_path),
        "trainer_sha256": hashlib.sha256(
            compact([digest_file(APP / p) for p in trainer_files]).encode()
        ).hexdigest(),
    }
    history = rnd.history()
    choices, previous_trials = experiment_menu(dataset, context, previous)
    plan, plan_meter = call(rnd, {
        "action": "plan",
        "dataset": dataset, "round": rnd.round_index, "metric": metric,
        "direction": "maximize" if task == "classification" else "minimize",
        "recipes": choices, "history": [{
            "id": h["id"], "configuration": {k: h.get("configuration", {}).get(k)
                for k in ("recipe", "decision", "validation_basis")
                if isinstance(h.get("configuration"), dict)},
        } for h in history[-6:]], "recent_experiments": [
            {k: entry.get(k) for k in ("round", "recipe", "decision", "metric", "before", "after", "validation_basis")}
            for entry in previous[-6:]
        ],
        "instructions": "Choose one or two recipe IDs, testing one useful alternative from the current parent.",
        "schema": {"recipe_ids": ["recipe id"], "hypothesis": "short concrete reason"},
    })
    requested = plan.get("recipe_ids")
    ordered = []
    for item in requested if isinstance(requested, list) else []:
        if isinstance(item, str) and item in choices and item not in ordered:
            ordered.append(item)
        if len(ordered) == 2:
            break
    plan_source = "model"
    if not ordered:
        ordered = list(choices)[:2]
        plan_source = "bounded_fallback"
    hypothesis = (short(plan.get("hypothesis")) if plan_source == "model" else "") or (
        "Compare bounded changes to the learning rate, number of epochs or batch size."
    )
    local = []
    risk_parent = None
    if dataset == "C":
        initial = Model.load(parent)
        validation = read_dataset(rnd.data.validation_path, task, expected_paths=initial.meta["paths"])
        risk_parent = validation_risk(parent, validation)
    for name in ordered:
        report = train_run(
            dataset, rnd.data.train_path, rnd.data.validation_path, root / name,
            resume=parent, stage_id=rnd.stage_id or f"{dataset}-{rnd.round_index}",
            **choices[name],
        )
        local.append({
            "recipe": name, "before": report["validation_before"], "after": report["validation_after"],
            "initial_steps": report["initial_steps"], "final_steps": report["final_steps"],
            "experiment_key": experiment_key(context, choices[name]),
        })
        if risk_parent is not None:
            risk = validation_risk(root / name / "checkpoint.npz", validation)
            local[-1].update(risk_before=risk_parent, risk_after=risk, risk_pass=risk_ok(risk_parent, risk))
    sign = 1 if task == "classification" else -1
    acceptable = [run for run in local if run.get("risk_pass", True)]
    preferred = max(acceptable or local, key=lambda run: sign * run["after"][metric])
    winner = preferred["recipe"]
    change = f"Continued official weights, Adam and scaling with recipe {winner}: {compact(choices[winner])}"
    candidate = root / winner
    code_paths = trainer_files
    for relative in code_paths:
        dest = candidate / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(APP / relative, dest)
    result = rnd.submit_candidate(
        candidate, hypothesis=hypothesis, change_summary=change,
        configuration={"recipe": winner, **choices[winner]},
        seed=seed, checkpoint_paths=["checkpoint.npz"], code_paths=code_paths, predict_argv=PREDICT_ARGV,
    )
    previous_context = previous[-1].get("experiment_context") if previous else None
    before, after, basis = validation_pair(rnd.frame, result, preferred, metric, context, previous_context)
    improved = sign * (after - before) > max(1e-10, abs(before) * 1e-8)
    decision, choice_meter = call(rnd, {
        "action": "select", "dataset": dataset, "round": rnd.round_index,
        "metric": metric, "direction": "maximize" if sign > 0 else "minimize",
        "measurement_source": basis, "parent": before, "candidate": after,
        "candidates_locally_measured": local, "candidate_recipe": winner,
        "instructions": "Prefer the candidate if the main metric clearly improves. "
                        "You may retain the parent due to a specific stability or auxiliary metric concern. "
                        "If the main metric did not improve, retain the parent. Explain using the measured evidence.",
        "schema": {"choice": "candidate or parent", "reason": "short decision using the numbers"},
    })
    requested_choice = decision.get("choice")
    did_pass_risk = preferred.get("risk_pass", True)
    keep = improved and did_pass_risk and requested_choice != "parent"
    decision_label = "candidate" if keep else "parent"
    evidence = f"{basis}: {metric} {before:.8g} -> {after:.8g}; selected {decision_label}."
    if not did_pass_risk:
        reason = "Public validation risk guard retained the parent: " + compact({
            "before": preferred["risk_before"], "after": preferred["risk_after"],
        }) + ". " + evidence
    elif not improved:
        reason = "Improvement guard retained the parent. " + evidence
    elif requested_choice in ("candidate", "parent") and short(decision.get("reason")):
        reason = evidence + " Model rationale: " + short(decision["reason"])
    else:
        reason = "Used the measured improvement because the model response had no usable decision. " + evidence
    log = {
        "round": rnd.round_index, "recipe": winner, "decision": decision_label,
        "metric": metric, "before": before, "after": after, "plan_source": plan_source,
        "validation_basis": basis, "measurements": local,
        "experiment_context": context, "previous_experiments": previous_trials,
        "model_response_summary": [plan_meter, choice_meter],
        "decision_source": ("public_risk_guard" if not did_pass_risk else
                            "model" if requested_choice in ("candidate", "parent") else "improvement_guard"),
    }
    with journal.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(compact(log) + "\n")
    rnd.save_state(state)
    rnd.finish(
        selected_artifact_id=result["artifact_id"] if keep else rnd.parent.artifact_id,
        hypothesis=hypothesis, change_summary=change + ("; retained parent after testing." if not keep else "."),
        reason=reason, configuration={**log, **choices[winner]}, seed=seed,
        history_ids=[h["id"] for h in history], model_call_ids=list(rnd.call_ids),
    )


@lru_cache(maxsize=1)
def _mounted_model(model_dir, artifact_path):
    # A prediction process serves one immutable mount. Resolve and load it once,
    # rather than doing filesystem work for every streamed sample.
    root = Path(model_dir).resolve()
    checkpoint = Path(artifact_path or root / "checkpoint.npz").resolve()
    if not checkpoint.is_relative_to(root):
        raise ValueError("prediction checkpoint must come from the mounted artifact")
    return Model.load(checkpoint)


def predict(sample, model_dir):
    model = _mounted_model(str(model_dir), os.environ.get("CONTEST_ARTIFACT_PATH"))
    if model.meta["task"] != sample.task or (sample.dataset_key and model.meta["profile"] != sample.dataset_key):
        raise ValueError("prediction task does not match checkpoint")
    output = baseline_predict(model, sample.inputs)["outputs"]
    if sample.task == "classification":
        # SDK requires a unique highest score. A one-ULP change preserves ranking.
        best = max(output, key=lambda row: row["score"])
        for row in output:
            if row is not best and row["score"] == best["score"]:
                row["score"] = math.nextafter(row["score"], 0.0)
    return output
