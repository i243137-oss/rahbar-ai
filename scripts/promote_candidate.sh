#!/usr/bin/env bash
set -euo pipefail

cluster=(kubectl --context minikube -n rahbar)
candidate_job=${1:-eval-gemini-candidate}
job=${2:-eval-gate}
passed=$("${cluster[@]}" get job "$job" --ignore-not-found \
    -o jsonpath='{.status.conditions[?(@.type=="Complete")].status}')
if [[ "$passed" != True ]]; then
    echo "Promotion blocked. The release gate Job has not completed successfully." >&2
    exit 1
fi

candidate=$("${cluster[@]}" get deployment api-candidate \
    -o jsonpath='{.spec.template.spec.containers[?(@.name=="api")].env[?(@.name=="CHROMA_COLLECTION")].value}')
candidate_path=$("${cluster[@]}" get job "$job" \
    -o jsonpath='{.spec.template.spec.containers[?(@.name=="gate")].env[?(@.name=="CANDIDATE_DIR")].value}')
candidate_pod=$("${cluster[@]}" get pod -l "batch.kubernetes.io/job-name=$candidate_job" \
    --field-selector status.phase=Succeeded -o jsonpath='{range .items[*]}{.metadata.name}{"\n"}{end}')
candidate_complete=$("${cluster[@]}" get job "$candidate_job" \
    -o jsonpath='{.status.conditions[?(@.type=="Complete")].status}')
evaluated_collection=$("${cluster[@]}" get job "$candidate_job" \
    -o jsonpath='{.spec.template.spec.containers[?(@.name=="evaluator")].env[?(@.name=="CHROMA_COLLECTION")].value}')
evaluated_model=$("${cluster[@]}" get job "$candidate_job" \
    -o jsonpath='{.spec.template.spec.containers[?(@.name=="evaluator")].env[?(@.name=="LLM_MODEL")].value}')
evaluated_provider=$("${cluster[@]}" get job "$candidate_job" \
    -o jsonpath='{.spec.template.spec.containers[?(@.name=="evaluator")].env[?(@.name=="TRIAL_PROVIDER")].value}')
evaluated_output=$("${cluster[@]}" get job "$candidate_job" -o json | python3 -c '
import json, sys
containers = json.load(sys.stdin)["spec"]["template"]["spec"]["containers"]
args = next(c for c in containers if c["name"] == "evaluator")["args"]
if "--results" in args:
    print(args[args.index("--results") + 1].replace("$(POD_NAME)", sys.argv[1]))
' "$candidate_pod")
if [[ -z "$candidate" || -z "$candidate_pod" || "$candidate_pod" == *$'\n'* || "$candidate_complete" != True ||
      "$candidate" != "$evaluated_collection" || -z "$evaluated_output" || "$candidate_path" != "$evaluated_output" ]]; then
    echo "Promotion blocked. The gate must use the completed candidate Job's reports." >&2
    exit 1
fi

"${cluster[@]}" rollout status deployment/api-candidate --timeout=120s
release_patch=$("${cluster[@]}" get deployment api-candidate -o json | python3 -c '
import json, sys
pod = json.load(sys.stdin)["spec"]["template"]["spec"]
api = next(c for c in pod["containers"] if c["name"] == "api")
env = {item["name"]: item for item in api.get("env", [])}
collection, model, provider = sys.argv[1:]
live_provider = env.get("LLM_PROVIDER", {}).get("value", "")
trace_provider = "ollama" if live_provider.startswith("ollama-") else live_provider
if (env["CHROMA_COLLECTION"]["value"] != collection or
    env.get("LLM_MODEL", {}).get("value") != model or trace_provider != provider):
    sys.exit("Promotion blocked. The candidate provider or model does not match the completed evaluation.")
keys = ["CHROMA_COLLECTION", "LLM_PROVIDER", "LLM_MODEL", "HOSTED_BASE_URL", "LLM_API_KEY"]
release_env = [env[key] if key in env else {"name": key, "$patch": "delete"} for key in keys]
print(json.dumps({"spec": {"template": {"spec": {"containers": [{"name": "api", "image": api["image"], "env": release_env}]}}}}))
' "$candidate" "$evaluated_model" "${evaluated_provider:-hosted}")
"${cluster[@]}" patch deployment api --type=strategic --patch "$release_patch"
"${cluster[@]}" rollout status deployment/api --timeout=120s
