"""Offline workspace-v2 host emulator. Model responses here are always simulated."""
import argparse
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
BUCKET = {"A": "cpu-a-guide", "B": "cpu-b-rul", "C": "cpu-c-guide"}
RECIPES = ("standard", "fine", "small_batch", "cautious", "wide_batch", "long")


def digest(raw):
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def send(process, message):
    process.stdin.write(json.dumps(message, ensure_ascii=True, allow_nan=False) + "\n")
    process.stdin.flush()


def file_manifest(root, relative):
    raw = (root / relative).read_bytes()
    return {"path": relative, "size_bytes": len(raw), "sha256": digest(raw)}


def projection(source, destination):
    with source.open(encoding="utf-8") as incoming, destination.open("w", encoding="utf-8") as outgoing:
        for line in incoming:
            row = json.loads(line)
            outgoing.write(json.dumps({k: row[k] for k in ("id", "inputs", "answer")}, separators=(",", ":")) + "\n")


def docker_runner(image, folders, envs, entrypoint):
    cmd = ["docker", "run", "--rm", "-i", "--platform", "linux/amd64",
           "--network", "none", "--read-only", "--cpus", "2", "--memory", "4g", "--tmpfs", "/tmp"]
    for source, destination, mode in folders:
        cmd += ["-v", f"{source}:{destination}:{mode}"]
    for key, value in envs.items():
        cmd.extend(["-e", f"{key}={value}"])
    return [*cmd, image, "python3", "/app/harness.py", entrypoint]


def summary(dataset, rows, outputs):
    expected = [row["answer"] for row in rows]
    if dataset == "A":
        predicted = [max(out, key=lambda item: item["score"])["label"] for out in outputs]
        labels = set(expected + predicted)
        f1 = []
        for label in sorted(labels):
            denominator = expected.count(label) + predicted.count(label)
            f1.append(2 * sum(a == b == label for a, b in zip(expected, predicted)) / denominator)
        return {"macro_f1": sum(f1) / len(f1), "accuracy": sum(a == b for a, b in zip(expected, predicted)) / len(expected)}
    errors = [out["value"] - target for out, target in zip(outputs, expected)]
    result = {"rmse": math.sqrt(sum(x * x for x in errors) / len(errors)),
              "mae": sum(abs(x) for x in errors) / len(errors)}
    if dataset == "C":
        result["nasa_score"] = sum(math.expm1(-x / 13 if x < 0 else x / 10) for x in errors)
    return result


def evaluate(dataset, rows, checkpoint, artifact_id, image, env):
    task = "classification" if dataset == "A" else "regression"
    context = json.dumps({"protocol": "contest.predict-context.v1", "dataset_key": dataset,
                          "task": task, "artifact": {}, "artifact_id": artifact_id})
    opts = {"CONTEST_PREDICTION_CONTEXT": context, "CONTEST_TASK": task, "CONTEST_DATASET_KEY": dataset}
    request = "".join(json.dumps({"task": task, "inputs": row["inputs"]}) + "\n" for row in rows)
    if image:
        # Mount the request stream so EOF is controlled by the file, rather than
        # waiting for the Docker CLI to close an attached, non-TTY stdin stream.
        with tempfile.TemporaryDirectory(prefix="prediction-", dir=checkpoint.parent.parent) as scratch:
            path = Path(scratch) / "inputs.jsonl"
            path.write_text(request, encoding="utf-8")
            cmd = docker_runner(image, [(checkpoint.parent, "/model", "ro"), (path, "/prediction.jsonl", "ro")],
                                {**opts, "CONTEST_ARTIFACT_PATH": "/model/" + checkpoint.name}, "predict")
            cmd.remove("-i")
            cmd[-3:] = ["sh", "-c", "exec python3 /app/harness.py predict </prediction.jsonl"]
            run = subprocess.run(cmd, cwd=ROOT, env=env, encoding="utf-8",
                                 stdout=subprocess.PIPE, check=True, timeout=160)
    else:
        opts.update(CONTEST_ARTIFACT_PATH=str(checkpoint), RSI_TEST_MODEL_DIR=str(checkpoint.parent))
        cmd = [sys.executable, "-c", "from pathlib import Path; import os, sys; "
               "from contest_harness import predict as p; "
               "p.model_dir = lambda: Path(os.environ['RSI_TEST_MODEL_DIR']); "
               "from contest_harness.cli import main; raise SystemExit(main(['harness.py','predict']))"]
        run = subprocess.run(cmd, cwd=ROOT, env={**env, **opts}, input=request, encoding="utf-8",
                             stdout=subprocess.PIPE, check=True, timeout=160)
    outputs = [json.loads(line)["outputs"] for line in run.stdout.splitlines()]
    if len(outputs) != len(rows):
        raise RuntimeError("independent prediction returned the wrong number of rows")
    return summary(dataset, rows, outputs)


def host(dataset, start, folders, parent, prior_state, rows, folder, history, parent_scores, image, env, stress,
         remote=None):
    work = folder / "workspace"
    work.mkdir()
    train, valid = folders
    options = {"CONTEST_WORK": "/workspace" if image else str(work)}
    if image:
        mounts = [(train.parent, "/data", "ro"), (parent.parent, "/previous", "ro"), (work, "/workspace", "rw")]
        if prior_state is not None:
            mounts.append((prior_state, "/state", "ro"))
        cmd = docker_runner(image, mounts, options, "train")
    else:
        options["RSI_LOCAL_PARENT"] = str(parent.parent)
        cmd = [sys.executable, str(ROOT / "harness.py"), "train"]
    process = subprocess.Popen(cmd, cwd=ROOT, env={**env, **options}, encoding="utf-8",
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        send(process, start)
        uploads = {}
        call_ids = []
        sequence = 0
        candidates = {}
        new_state = None
        round_number = start["round_index"]
        while line := process.stdout.readline():
            f = json.loads(line)
            kind = f["type"]
            if kind == "round_failed":
                raise RuntimeError(f"participant failed: {f}")
            if kind == "round_complete":
                record = f["record"]
                if (not candidates or new_state is None or record["model_call_ids"] != call_ids
                        or record["history_ids"] != [entry["id"] for entry in history]):
                    raise RuntimeError("round omitted artifact, state, history or model receipts")
                if record["selected_artifact_id"] in candidates:
                    parent, parent_scores = candidates[record["selected_artifact_id"]]
                elif record["selected_artifact_id"] != start["parent_artifact"]["artifact_id"]:
                    raise RuntimeError("unknown selected artifact")
                send(process, {"type": "round_ack", "accepted": True})
                process.stdin.close()
                if process.wait(timeout=20):
                    raise RuntimeError("train process failed after acknowledgment")
                return {**record, "id": f"record-{dataset}-{round_number}"}, parent, parent_scores, new_state
            if f["id"] != sequence:
                raise RuntimeError("RPC sequence mismatch")
            sequence += 1
            reply = {"id": f["id"], "type": kind.replace("_request", "_response")}
            if kind == "history_request":
                reply["records"] = history
            elif kind == "model_request":
                call_id = f"{'pytrio-local' if remote else 'stub'}-{dataset}-{round_number}-{len(call_ids) + 1}"
                call_ids.append(call_id)
                if remote:
                    reply.update(call_id=call_id, response=remote(f, start))
                    send(process, reply)
                    continue
                prompt = json.loads(f["messages"][-1]["content"])
                if prompt["action"] == "plan":
                    i = (round_number - 1) % len(RECIPES)
                    value = {"recipe_ids": [RECIPES[i], RECIPES[(i + 1) % len(RECIPES)]],
                             "hypothesis": "Offline stub: rotate adjacent allowed recipes."}
                elif prompt["action"] == "select":
                    higher = prompt["direction"] == "maximize"
                    won = (prompt["candidate"] - prompt["parent"]) * (1 if higher else -1) > 0
                    value = {"choice": "candidate" if won else "parent", "reason": "Offline stub: compare the main metric."}
                elif prompt["action"] == "diagnose":
                    value = {"detail": prompt["available"][-1] if dataset == "A" else "tail",
                             "reason": "Offline stub: inspect the weak classes or the distribution of residuals."}
                elif prompt["action"] == "design":
                    schema = prompt["schema"]["experiments"][0]
                    batch = schema["batch_size"][1]
                    objective = {"kind": "asymmetric", "over": 1.5, "under": 1.0}
                    if dataset == "A":
                        classes = prompt["parent_public_diagnostics"].get("class_metrics") or []
                        weakest = min((row for row in classes if row["support"]), key=lambda row: row["f1"], default=None)
                        objective = {"kind": "class_weight", "label": weakest["label"], "weight": 1.6} if weakest else {"kind": "baseline"}
                    value = {"experiments": [
                        {"epochs": 1 + round_number % 5, "lr_factor": .4, "batch_size": batch, "objective": objective},
                        {"epochs": 2 + round_number % 5, "lr_factor": .25, "batch_size": batch, "objective": {"kind": "baseline"}},
                    ], "hypothesis": "Offline stub: contrast a targeted loss against a baseline loss."}
                elif prompt["action"] == "select_experiment":
                    eligible = [c for c in prompt["candidates"] if c["eligible"]]
                    preferred = max(eligible, key=lambda c: c["after"],
                                    default=None) if prompt["direction"] == "maximize" else min(
                                        eligible, key=lambda c: c["after"], default=None)
                    value = {"choice": preferred["choice"] if preferred else "parent",
                             "reason": "Offline stub: choose the best eligible public result."}
                else:
                    raise RuntimeError(f"unknown model action {prompt['action']}")
                content = json.dumps(value)
                if stress and prompt["action"] == "plan":
                    if round_number == 1:
                        content = ""
                    elif round_number == 2:
                        content = '{"recipe_ids": ["fine",'
                    elif round_number == 3:
                        name = next(iter(prompt["recipes"]))
                        content = "Use this bounded action.\n```json\n" + json.dumps({"recipe_ids": [name]}) + "\n```"
                if stress and prompt["action"] == "select" and round_number == 1:
                    content = '{"choice":'
                if stress and prompt["action"] == "diagnose" and round_number == 1:
                    content = ""
                if stress and prompt["action"] == "design":
                    if round_number == 1:
                        content = '{"experiments": ['
                    elif round_number == 2:
                        bad = {**value["experiments"][0], "epochs": 1000}
                        content = json.dumps({"experiments": [bad, value["experiments"][1]]})
                    elif round_number == 3:
                        content = "Final:\n```json\n" + json.dumps(value) + "\n```"
                if stress and prompt["action"] == "select_experiment":
                    if round_number == 1:
                        content = '{"choice":'
                    if round_number == 2:
                        content = '{"choice":"ineligible-or-nonexistent"}'
                finish_reason = "length" if content in ('{"experiments": [', '{"choice":') else "stop"
                reply.update(call_id=call_id, response={"choices": [{"message": {"content": content},
                                                                     "finish_reason": finish_reason}]})
            elif kind == "upload_begin_request":
                slot = str(len(uploads))
                uploads[slot] = (f["kind"], {m["path"]: (m, bytearray()) for m in f["files"]})
                reply["upload_id"] = slot
            elif kind == "upload_chunk_request":
                manifest, received = uploads[f["upload_id"]][1][f["path"]]
                if f["offset"] != len(received):
                    raise RuntimeError("upload byte offset mismatch")
                received.extend(base64.b64decode(f["data_base64"], validate=True))
                reply["offset"] = len(received)
            elif kind == "upload_finish_request":
                for manifest, raw in uploads[f["upload_id"]][1].values():
                    if len(raw) != manifest["size_bytes"] or digest(raw) != manifest["sha256"]:
                        raise RuntimeError("uploaded file differs from manifest")
                reply["upload_id"] = f["upload_id"]
            elif kind in ("candidate_request", "state_request"):
                slot_kind, incoming = uploads[f["upload_id"]]
                if kind != slot_kind + "_request":
                    raise RuntimeError("wrong upload type")
                target = folder / (f"candidate-{len(candidates) + 1}" if slot_kind == "candidate" else slot_kind)
                target.mkdir()
                for relative, (_, raw) in incoming.items():
                    dest = (target / relative).resolve()
                    if not dest.is_relative_to(target.resolve()):
                        raise RuntimeError("invalid path in uploaded file")
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(raw)
                if slot_kind == "candidate":
                    signed_parent = start["parent_checkpoint_sha256"]
                    if f["parent_checkpoint_sha256"] != signed_parent or f["parent_artifact_id"] != start["parent_artifact"]["artifact_id"]:
                        raise RuntimeError("candidate does not bind to the actual parent")
                    if f["artifact"]["predict_argv"] != ["python3", "/app/harness.py", "predict"]:
                        raise RuntimeError("unexpected prediction command")
                    candidate = target / f["artifact"]["checkpoint_paths"][0]
                    report = json.loads((target / "training.json").read_text(encoding="utf-8"))
                    if report["parent_checkpoint_sha256"] != signed_parent or report["final_steps"] <= report["initial_steps"]:
                        raise RuntimeError("training report does not show genuine continuation")
                    artifact_id = f"candidate-{dataset}-{round_number}-{len(candidates) + 1}"
                    new_scores = evaluate(dataset, rows, candidate, artifact_id, image, env)
                    candidates[artifact_id] = (candidate, new_scores)
                    reply.update(artifact_id=artifact_id,
                                 summary={"metrics": {} if stress and round_number == 2 else new_scores})
                else:
                    if f["parent_state_sha256"] != start["state_sha256"]:
                        raise RuntimeError("state lineage mismatch")
                    new_state = target
                    reply["state_sha256"] = digest((target / "experiments.jsonl").read_bytes())
            else:
                raise RuntimeError(f"unrecognized SDK request {kind}")
            send(process, reply)
        raise RuntimeError("train process ended without finishing")
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()
        process.stdout.close()
        if not process.stdin.closed:
            process.stdin.close()


def run(args, remote=None, model_name="offline-model-stub"):
    sdk = args.sdk.resolve() if args.sdk else None
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("PYTRIO_API_KEY", None)
    if sdk:
        env["PYTHONPATH"] = str(sdk)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    results = {}
    for dataset in args.datasets:
        folder = output / dataset
        folder.mkdir()
        matches = list(args.baselines.resolve().glob(BUCKET[dataset] + "-*"))
        if len(matches) != 1:
            raise RuntimeError(f"expected exactly one training bundle for {dataset}")
        baseline = matches[0]
        starter = folder / "starter"
        starter.mkdir()
        parent = Path(shutil.copyfile(baseline / "checkpoint.npz", starter / "checkpoint.npz"))
        data = folder / "data"
        data.mkdir()
        train, val = data / "train.jsonl", data / "validation.jsonl"
        projection(baseline / "public" / train.name, train)
        projection(baseline / "public" / val.name, val)
        rows = [json.loads(line) for line in val.read_text(encoding="utf-8").splitlines()]
        stress = args.scenario == "shift-and-faults"
        if stress:
            shifted = folder / "data-shift"
            shifted.mkdir()
            stress_train, stress_val = shifted / "train.jsonl", shifted / "validation.jsonl"
            shutil.copyfile(train, stress_train)
            stress_rows = rows[::2]
            stress_val.write_text("".join(json.dumps(row) + "\n" for row in stress_rows), encoding="utf-8")
        artifact_id = f"baseline-{dataset}"
        original = scores = evaluate(dataset, rows, parent, artifact_id, args.image, env)
        task = "classification" if dataset == "A" else "regression"
        metric = "macro_f1" if dataset == "A" else "rmse"
        state = None
        history = []
        for number in range(1, args.rounds + 1):
            slot = folder / f"{number:02d}"
            slot.mkdir()
            manifest = file_manifest(parent.parent, parent.name)
            state_sha = digest((state / "experiments.jsonl").read_bytes()) if state else ""
            mounted_train, mounted_val, available_rows = train, val, rows
            score_from_host = scores
            if stress and number >= 3:
                mounted_train, mounted_val, available_rows = stress_train, stress_val, stress_rows
                if number == 3:
                    # Keep the previous headline deliberately stale while measuring the parent anew.
                    score_from_host = {metric: 1.0 if dataset == "A" else 0.0}
                    scores = evaluate(dataset, available_rows, parent, artifact_id, args.image, env)
                else:
                    score_from_host = scores
            start = {
                "protocol": "contest.harness.workspace.v2", "run_id": f"offline-{dataset}",
                "dataset_key": dataset, "round_index": number,
                "stage_id": "offline-shift" if stress and number >= 3 else "offline-public-development",
                "prompt": "Continue the mounted industrial model using only authorized public training data.",
                "prompt_version": "industrial-workspace-flexible-v3", "rounds_per_dataset": 10,
                "parent_checkpoint_sha256": manifest["sha256"],
                "task_contract": {"dataset_key": dataset, "task": task, "metric": metric,
                    "metric_direction": "higher" if dataset == "A" else "lower",
                    "public_projection": {"train_path": "/data/train.jsonl" if args.image else str(mounted_train),
                                          "validation_path": "/data/validation.jsonl" if args.image else str(mounted_val)}},
                "model_name": model_name, "max_output_tokens": args.host_output_tokens,
                "state_path": ("/state" if args.image else str(state)) if state else None,
                "state_sha256": state_sha, "artifacts": [],
                "parent_artifact": {"artifact_id": artifact_id, "files": [manifest], "artifact": {
                    "checkpoint_paths": [parent.name], "code_paths": [], "predict_argv": ["python3", "/app/harness.py", "predict"]}},
                "resource_limits": {"artifact_upload_protocol": "chunked-v1", "artifact_bytes": 64 * 1024 * 1024},
                "current_validation": {"metrics": score_from_host},
            }
            record, parent, scores, state = host(dataset, start, (mounted_train, mounted_val), parent, state,
                                                 available_rows, slot, history, scores, args.image, env, stress, remote)
            artifact_id = record["selected_artifact_id"]
            history.append(record)
            print(f"{dataset} {number:02d}: {metric}={scores[metric]:.6f} [{record['configuration']['decision']}]", flush=True)
        results[dataset] = {"rounds": args.rounds, "baseline": original, "selected": scores, "history": history}
        (output / "summary.json").write_text(json.dumps({"mode": model_name, "scenario": args.scenario,
                                                        "results": results},
                                                        indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baselines", required=True, type=Path)
    parser.add_argument("--sdk", type=Path, help="Unpacked official SDK for local Python.")
    parser.add_argument("--image", help="Instead of local Python, use the actual Docker image under test.")
    parser.add_argument("--datasets", nargs="+", choices=BUCKET, default=list(BUCKET))
    parser.add_argument("--rounds", type=int, choices=range(1, 11), default=3)
    parser.add_argument("--scenario", choices=("standard", "shift-and-faults"), default="standard")
    parser.add_argument("--host-output-tokens", type=int, choices=range(1, 8193),
                        metavar="1..8192", default=3072)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args())
