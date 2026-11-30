"""Render the matched 500/80 and 400/80 Minikube trial using the existing manifests."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
K8S = ROOT / "k8s"
POLICIES = (
    "batch_b_11_hostel_rules_v2026.md",
    "batch_b_12_scholarship_policy_v2026.md",
)
SIZES = {"baseline": 500, "candidate": 400}
EVAL_INPUTS = (
    "assemble_release_report.py", "run_cluster_eval.py", "run_eval.py", "trial_checkpoint.py",
    "eval_embeddings.py", "eval_retrieval.py", "run_reproducibility.py",
    "release_gate.py", "gate_config.yaml", "golden.jsonl", "embedding_pairs.json",
)


def evaluation_image():
    digest = hashlib.sha256((K8S / "eval.Dockerfile").read_bytes())
    for name in EVAL_INPUTS:
        digest.update(name.encode() + b"\0" + (ROOT / "eval" / name).read_bytes() + b"\0")
    return "rahbar-eval:trial-" + digest.hexdigest()[:12]


def resource(kind, name, **fields):
    return {"apiVersion": "v1", "kind": kind, "metadata": {"name": name, "namespace": "rahbar"}, **fields}


def snapshot():
    entries = json.loads((ROOT / "corpus/raw/_index.json").read_text())
    verification = json.loads((ROOT / "eval/results/minikube/batch-b-verification.json").read_text())
    accepted = {row["source"]: row["metadata"] for row in verification["results"] if row["passed"]}
    files = {}
    for name in POLICIES:
        if name not in accepted or any(entry["file"] == name for entry in entries):
            raise ValueError(f"Expected one separately verified Batch B policy: {name}")
        raw = (ROOT / "corpus/batch_b" / name).read_bytes()
        text = raw.decode()
        metadata = accepted[name]
        if hashlib.sha256(raw).hexdigest() != metadata["sha256"] or metadata["superseded"]:
            raise ValueError(f"Policy differs from the accepted Batch B record: {name}")
        entries.append({"file": name, "sha256": metadata["sha256"], "doc_version": metadata["doc_version"],
                        "superseded": False, "name": metadata["title"]})
        files[name] = text
    manifest = json.dumps(entries, sort_keys=True, indent=2) + "\n"
    files["_index.json"] = manifest
    files["stage.py"] = (ROOT / "scripts/stage_trial_corpus.py").read_text()
    return hashlib.sha256(manifest.encode()).hexdigest()[:12], files


def stage(digest, files):
    name = f"trial-snapshot-{digest}"
    yield resource("ConfigMap", name, immutable=True, data=files)
    for arm, size in SIZES.items():
        trial = f"trial-{arm}-{digest}"
        yield resource("PersistentVolumeClaim", trial, spec={
            "accessModes": ["ReadWriteOnce"], "resources": {"requests": {"storage": "1Gi"}},
        })
        job = json.loads((K8S / "candidate-ingestion.yaml").read_text())
        job["metadata"]["name"] = f"ingest-{trial}"
        pod = job["spec"]["template"]["spec"]
        pod["volumes"][0]["persistentVolumeClaim"]["claimName"] = trial
        pod["volumes"].extend([
            {"name": "approved", "persistentVolumeClaim": {"claimName": "corpus-pvc", "readOnly": True}},
            {"name": "snapshot", "configMap": {"name": name}},
        ])
        container = pod["containers"][0]
        container["env"] = [{"name": key, "value": value} for key, value in {
            "CHROMA_COLLECTION": trial, "CHUNK_SIZE": str(size), "CHUNK_OVERLAP": "80",
            "ALLOW_FIXTURE_FALLBACK": "false",
        }.items()]
        pod["initContainers"] = [{
            "name": "stage-corpus", "image": container["image"], "imagePullPolicy": "IfNotPresent",
            "command": ["python", "/snapshot/stage.py"],
            "volumeMounts": [*container["volumeMounts"],
                             {"name": "approved", "mountPath": "/approved", "readOnly": True},
                             {"name": "snapshot", "mountPath": "/snapshot", "readOnly": True}],
        }]
        yield job


def serve(digest):
    for arm in SIZES:
        service = "api-candidate" if arm == "candidate" else "api-trial-baseline"
        template = (K8S / "candidate-api.yaml").read_text()
        if arm == "baseline":
            template = template.replace("api-candidate", service)
            template = template.replace("candidate-api-network", "trial-baseline-network")
            template = template.replace("candidate-to-chroma", "trial-baseline-to-chroma")
            template = template.replace("evaluator-to-candidate", "evaluator-to-trial-baseline")
        resources = json.loads(template)["items"]
        deployment = next(item for item in resources if item["kind"] == "Deployment")
        env = deployment["spec"]["template"]["spec"]["containers"][0]["env"]
        next(item for item in env if item["name"] == "CHROMA_COLLECTION")["value"] = f"trial-{arm}-{digest}"
        yield from resources


def evaluate(digest):
    image = evaluation_image()
    api_config = json.loads((K8S / "candidate-api.yaml").read_text())["items"][0]
    api = api_config["spec"]["template"]["spec"]["containers"][0]
    model = next(item["value"] for item in api["env"] if item["name"] == "LLM_MODEL")
    for arm, size in SIZES.items():
        trial = f"trial-{arm}-{digest}"
        service = "api-candidate" if arm == "candidate" else "api-trial-baseline"
        job = json.loads((K8S / "eval-candidate-job.yaml").read_text())
        job["metadata"]["name"] = f"eval-{trial}-{image[-12:]}"
        pod = job["spec"]["template"]["spec"]
        container = pod["containers"][0]
        container["image"] = image
        container["args"] = ["--api", f"http://{service}:8000",
                             "--results", f"/results/gemini-{arm}-$(POD_NAME)",
                             "--resume-dir", f"/results/{trial}-{image[-12:]}"]
        container["env"] = [entry for entry in container["env"] if entry["name"] in
                            {"POD_NAME", "ALLOW_FIXTURE_FALLBACK", "PYTHONHASHSEED"}]
        for key, value in {"CHROMA_COLLECTION": trial, "CHUNK_SIZE": str(size), "CHUNK_OVERLAP": "80",
                           "CORPUS_DIR": "/app/corpus/raw", "LLM_MODEL": model, "TRIAL_EVAL_IMAGE": image,
                           "TRIAL_API_IMAGE": api["image"]}.items():
            container["env"].append({"name": key, "value": value})
        next(vol for vol in pod["volumes"] if vol["name"] == "corpus")["persistentVolumeClaim"]["claimName"] = trial
        pod["volumes"].append({"name": "traces", "persistentVolumeClaim": {"claimName": "query-traces", "readOnly": True}})
        container["volumeMounts"].append({"name": "traces", "mountPath": "/traces", "readOnly": True})
        yield job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "serve", "evaluate", "image", "build-inputs"))
    args = parser.parse_args()
    if args.action == "image":
        print(evaluation_image())
        return
    if args.action == "build-inputs":
        print("\n".join(EVAL_INPUTS))
        return
    digest, files = snapshot()
    if args.action == "stage":
        items = stage(digest, files)
    elif args.action == "serve":
        items = serve(digest)
    else:
        items = evaluate(digest)
    print(json.dumps({"apiVersion": "v1", "kind": "List", "items": list(items)}))


if __name__ == "__main__":
    main()
