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
from baselines.predict import predict as baseline_predict
from baselines.train import train_run
from baselines.data import read_dataset
from adaptive_policy import design_one, diagnostics, tail_safe

TASKS = ["classification", "regression"]
PREDICT_ARGV = ["python3", "/app/harness.py", "predict"]
TRACKS = {
    "A": ("classification", "macro_f1", 0.003, 128),
    "B": ("regression", "rmse", 0.003, 128),
    "C": ("regression", "rmse", 0.002, 256),
}
CODE_PATHS = [
    "contest_submission.py", "adaptive_policy.py", "baselines/__init__.py", "baselines/model.py",
    "baselines/data.py", "baselines/train.py", "baselines/predict.py",
]
APP = Path(__file__).resolve().parent
SYSTEM = (
    "You steer CPU continuation experiments on an industrial model. "
    "The harness will run only the listed actions on authorized training data and evaluate on "
    "the public validation set. Use the observed history and measurements. Return a single "
    "JSON object with the requested fields, no Markdown or extra text."
)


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
    receipt = rnd.model(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": compact(payload)}],
        max_tokens=min(768, rnd.max_output_tokens), temperature=0,
    )
    field = {"diagnose": "detail", "design": "experiments"}[payload["action"]]
    response = receipt.response
    choices = response.get("choices") or []
    finish = choices[0].get("finish_reason") if choices and isinstance(choices[0], dict) else None
    usage = response.get("usage")
    metering = {k: usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens")
                if isinstance(usage, dict) and type(usage.get(k)) is int}
    return object_from_reply(receipt.text, field), {"finish_reason": short(finish), **metering}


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


def train(rnd):
    dataset = rnd.dataset_key
    task, metric, base_lr, base_batch = TRACKS[dataset]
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
    parent_model = Model.load(parent)
    seed = parent_model.meta["seed"]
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
    previous_context = previous[-1].get("experiment_context") if previous else None
    labels = parent_model.meta["classes"]
    validation = read_dataset(rnd.data.validation_path, task, labels, parent_model.meta["paths"])
    available_detail = ["overview", "classes"] if task == "classification" else ["overview", "tail", "lifetime"]
    history_context = [
        {k: row.get(k) for k in ("round", "objective", "epochs", "learning_rate", "batch_size",
                                 "decision", "before", "after", "diagnosis", "tail_safe")}
        for row in previous[-4:]
    ]
    phase = {
        "stage_id": rnd.stage_id, "round": rnd.round_index,
        "projection_changed": bool(previous_context and any(
            context[k] != previous_context.get(k)
            for k in ("stage_id", "train_sha256", "validation_sha256"))),
    }
    overview = diagnostics(parent_model, validation, None)
    inquiry, diagnostic_meter = call(rnd, {
        "action": "diagnose", "dataset": dataset, "phase": phase, "objective_metric": metric,
        "parent_now": overview, "recent_experiments": history_context,
        "host_history_ids": [h["id"] for h in history[-6:]],
        "instructions": "Choose one aggregate diagnosis pertinent to the current projection.",
        "available": available_detail, "schema": {"detail": "one available value", "reason": "one sentence"},
    })
    detail = inquiry.get("detail")
    diagnosis_source = "model" if detail in available_detail else "bounded_fallback"
    if diagnosis_source != "model":
        detail = "classes" if task == "classification" else "tail"
    evidence = diagnostics(parent_model, validation, detail) if detail != "overview" else overview
    objective_schema = [{"kind": "baseline"}]
    if task == "classification":
        objective_schema.append({"kind": "class_weight", "label": labels, "weight": "1.05..2.5"})
    else:
        objective_schema.extend([
            {"kind": "huber", "delta": "0.3..2.5 in checkpoint target standard deviations"},
            {"kind": "asymmetric", "over": "1..2.5", "under": "1..2.5",
             "constraint": "only one direction may be greater than 1"},
        ])
    plan, design_meter = call(rnd, {
        "action": "design", "dataset": dataset, "phase": phase, "metric": metric,
        "diagnosis": {"detail": detail, "reason": short(inquiry.get("reason")), "measurements": evidence},
        "recent_experiments": history_context, "base_learning_rate": base_lr,
        "instructions": "Propose one or two new experiments to test a concrete hypothesis. Specify actual parameters. "
                        "Consider an unchanged loss as a control. Do not repeat exact failed configurations. "
                        "Positive signed errors mean overestimation. C also guards the NASA tail on the same projection.",
        "schema": {"experiments": [{"epochs": "1..8 (12 total max)", "lr_factor": "0.08..1.2 times base",
                                     "batch_size": [base_batch // 2, base_batch, base_batch * 2],
                                     "objective": objective_schema}], "hypothesis": "one sentence tied to the evidence"},
    })
    tried = {item["experiment_key"] for row in previous for item in row.get("measurements", [])
             if "experiment_key" in item}
    requested = plan.get("experiments")
    ordered = {}
    epochs_used = 0
    requested_keys = set()
    for item in requested[:2] if isinstance(requested, list) else []:
        try:
            recipe = design_one(item, task, base_lr, base_batch, labels)
        except ValueError:
            continue
        key = experiment_key(context, recipe)
        if key not in tried and key not in requested_keys and epochs_used + recipe["epochs"] <= 12:
            ordered[f"design-{len(ordered) + 1}"] = recipe
            requested_keys.add(key)
            epochs_used += recipe["epochs"]
    plan_source = "model" if ordered else "bounded_fallback"
    if not ordered:
        for name, recipe in recipes(dataset).items():
            recipe = {**recipe, "objective": {"kind": "baseline"}}
            if experiment_key(context, recipe) not in tried:
                ordered[f"fallback-{name}"] = recipe
                break
    if not ordered:
        raise ValueError("no untried fallback experiment")
    hypothesis = (short(plan.get("hypothesis")) if plan_source == "model" else "") or (
        "Test continuation from the verified parent on this projection with bounded changes."
    )
    local = []
    for name in ordered:
        report = train_run(
            dataset, rnd.data.train_path, rnd.data.validation_path, root / name,
            resume=parent, stage_id=rnd.stage_id or f"{dataset}-{rnd.round_index}",
            **ordered[name],
        )
        local.append({
            "recipe": name, "before": report["validation_before"], "after": report["validation_after"],
            "initial_steps": report["initial_steps"], "final_steps": report["final_steps"],
            "experiment_key": experiment_key(context, ordered[name]), "configuration": ordered[name],
        })
    sign = 1 if task == "classification" else -1
    preferred = max(local, key=lambda run: (tail_safe(dataset, run), sign * run["after"][metric]))
    winner = preferred["recipe"]
    change = f"Continued parent weights, Adam and scaling with {winner}: {compact(ordered[winner])}"
    candidate = root / winner
    code_paths = trainer_files
    for relative in code_paths:
        dest = candidate / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(APP / relative, dest)
    result = rnd.submit_candidate(
        candidate, hypothesis=hypothesis, change_summary=change,
        configuration={"recipe": winner, **ordered[winner]},
        seed=seed, checkpoint_paths=["checkpoint.npz"], code_paths=code_paths, predict_argv=PREDICT_ARGV,
    )
    before, after, basis = validation_pair(rnd.frame, result, preferred, metric, context, previous_context)
    improved = sign * (after - before) > max(1e-10, abs(before) * 1e-8)
    stable_tail = tail_safe(dataset, preferred)
    keep = improved and stable_tail
    decision_label = "candidate" if keep else "parent"
    reason = f"{basis}: {metric} {before:.8g} -> {after:.8g}; selected {decision_label}."
    if dataset == "C":
        reason += (f" Local paired log(1+NASA) {preferred['before']['log1p_nasa']:.8g}"
                   f" -> {preferred['after']['log1p_nasa']:.8g}; tail guard {'passed' if stable_tail else 'rejected'}.")
    log = {
        "round": rnd.round_index, "recipe": winner, "decision": decision_label,
        "metric": metric, "before": before, "after": after, "plan_source": plan_source,
        "validation_basis": basis, "measurements": local,
        "experiment_context": context, "previous_experiments": len(tried),
        "diagnosis": detail, "diagnosis_source": diagnosis_source, "diagnosis_metrics": evidence,
        "model_response_summary": [diagnostic_meter, design_meter], "decision_source": "paired_metric_guard",
        "tail_safe": stable_tail, **ordered[winner],
    }
    with journal.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(compact(log) + "\n")
    rnd.save_state(state)
    rnd.finish(
        selected_artifact_id=result["artifact_id"] if keep else rnd.parent.artifact_id,
        hypothesis=hypothesis, change_summary=change + ("; retained parent after testing." if not keep else "."),
        reason=reason, configuration=log, seed=seed,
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
