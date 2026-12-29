#!/usr/bin/env bash
# Usage, from the repository root with Azure CLI and its ml extension: azure_ml/run.sh <create|train|deploy|check|delete>
set -euo pipefail
cd "$(dirname "$0")"
RG=${RG:-rg-fraud-ml} WS=${WS:-ws-fraud-ml} LOC=${LOC:-canadacentral} OUT=${OUT:-/tmp/azureml-out}
mkdir -p "$OUT"
ml() { az ml "$@" -g "$RG" -w "$WS" --only-show-errors; }
name() { cat "$OUT/endpoint" 2>/dev/null || { echo "fraud-$RANDOM$RANDOM" | tee "$OUT/endpoint"; }; }
case "$1" in
  create)
    az group create -n "$RG" -l "$LOC" -o none
    az ml workspace create -n "$WS" -g "$RG" -l "$LOC" --only-show-errors -o none
    ml compute create -f compute.yml ${SIZE:+--size "$SIZE"} -o table ;;
  train)
    JOB=$(ml job create -f pipeline.yml --query name -o tsv); echo "$JOB" > "$OUT/job"
    ml job stream -n "$JOB"
    ml model create -n fraud-lightgbm --type custom_model -p "azureml://jobs/$JOB/outputs/model/paths/" \
      --query '{name:name,version:version,job:job_name}' -o json | tee "$OUT/model.json"
    # "az ml job download" failed here with a TypeError of the CLI extension; the registered copy downloads fine
    ml model download -n fraud-lightgbm -v "$(python3 -c "import json;print(json.load(open('$OUT/model.json'))['version'])")" -p "$OUT/named-outputs/model" ;;
  deploy)
    E=$(name)
    ml online-endpoint create -f endpoint.yml -n "$E" -o none
    ml online-deployment create -f deployment.yml -e "$E" ${SERVE_SIZE:+--set instance_type="$SERVE_SIZE"} --all-traffic -o none
    ml online-endpoint show -n "$E" --query '{state:provisioning_state,traffic:traffic}' -o json ;;
  check)
    E=$(name)
    ENDPOINT_KEY=$(ml online-endpoint get-credentials -n "$E" --query primaryKey -o tsv) \
      python3 check_endpoint.py --url "$(ml online-endpoint show -n "$E" --query scoring_uri -o tsv)" \
      --model "$OUT/named-outputs/model" --out "$OUT/endpoint_check.json" ;;
  delete)
    az group delete -n "$RG" --yes ;;
esac
