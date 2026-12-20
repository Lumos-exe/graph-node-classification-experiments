#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 VLLM_USE_FLASHINFER_SAMPLER=0
export TRITON_CACHE_DIR="$PWD/.cache/triton" TORCHINDUCTOR_CACHE_DIR="$PWD/.cache/inductor" XDG_CACHE_HOME="$PWD/.cache/xdg"
unset PYTHONOPTIMIZE
task=${1:-help}
gpu=${GPU:-0}
rollout=${ROLLOUT_GPU:-1}
export CUDA_VISIBLE_DEVICES="$gpu"
names=(amazon-computers amazon-photo ogbn-products ogbn-arxiv pubmed)
if [[ $task == check ]]; then exec python3 data/check.py; fi
if [[ $task == help ]]; then
    echo 'Usage: ./run.sh {check|prepare|trn-data|trn-train|trn-eval|search-r1-train|search-r1-eval|graph-cot|search-o1|hipporag2|routerag|routerag-sample|graph-counselor|counselor-pilot}'
    exit 0
fi
mkdir -p runs .cache
if [[ $task == prepare ]]; then
    python3 data/splits.py
    python3 data/check.py --files
    python3 data/datasets_from_raw.py
    python3 data/method_inputs.py
    exec python3 data/index.py
fi
python3 data/check.py --files
case "$task" in
  graph-cot)
    for ((i=0;i<5000;i+=250)); do
        python3 Graph-CoT/evaluate.py --offset "$i" --limit 250 --out runs/graph_cot_steps
    done
    python3 Graph-CoT/score.py runs/graph_cot_steps ;;
  search-o1)
    export OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 OMP_NUM_THREADS=3
    mkdir -p runs/search_o1
    for shard in 0 1; do python3 Search-o1/runner.py "$shard"; done
    python3 Search-o1/merge.py ;;
  trn-data)
    export PYTHONPATH="$PWD/TRN-R1-Zero${PYTHONPATH:+:$PYTHONPATH}"
    [[ ! -e runs/trn/config.json ]] || { echo 'Existing TRN run. Use a clean run directory.' >&2; exit 2; }
    python3 data/method_inputs.py --trn-only
    python3 -m trn_r1_zero.prompts.build_training_dataset --mode train --datasets "${names[@]}" \
        --tag-root datasets/trn/tags --neighbors 3 --fix_k --augmentations 1 --seed 1024 --system simple \
        --score-device cuda --score-sgc-layers 1 \
        --score-encoder "$PWD/models/all-MiniLM-L6-v2" --save-dir datasets/trn/prompts_aug1
    python3 -m trn_r1_zero.prompts.data_preprocessing --dataset_name datasets/trn/prompts_aug1/multi_train_nei3_prompts \
        --splits train --out_dir datasets/trn/verl_aug1
    python3 data/check.py --files --prompts ;;
  trn-train|search-r1-train)
    [[ "$gpu" != "$rollout" ]] || { echo 'Choose distinct GPU and ROLLOUT_GPU' >&2; exit 2; }
    [[ "$task" == trn-train ]] && method=trn || method=search_r1_off
    [[ ! -e runs/$method/config.json ]] || { echo 'Existing training run. Use a clean run directory.' >&2; exit 2; }
    args=(--out "$PWD/runs/$method" --gpu-train "$gpu" --gpu-rollout "$rollout" --seed 43 --max-new 2048 --port "${PORT:-18438}")
    if [[ "$method" == trn ]]; then
        python3 data/check.py --files --prompts
        python3 -u TRN-R1-Zero/train.py "${args[@]}"
    else
        python3 -u Search-R1/train.py "${args[@]}" --max-prompt 2048 --max-context 16384 --batch-prompts 32 \
            --mini-prompts 8 --n 5 --max-turns 2 --topk 3 --save-every 20
    fi ;;
  trn-eval)
    if [[ ! -e runs/trn/eval_final_inputs/manifest.json ]]; then python3 TRN-R1-Zero/prepare_eval.py; fi
    python3 -u TRN-R1-Zero/evaluate.py ;;
  search-r1-eval)
    python3 -u Search-R1/evaluate.py --adapter runs/search_r1_off/ckpt/final --out runs/search_r1_off/eval_final \
        --gpu "$gpu" --port "${PORT:-18439}" --max-new 2048 ;;
  counselor-pilot) python3 -u Graph-Counselor/pilot.py ;;
  routerag-sample) python3 -u RouteRAG/sample.py ;;
  graph-counselor) python3 -u Graph-Counselor/evaluate.py ;;
  hipporag2)
    python3 -u HippoRAG2/extract.py
    python3 -u HippoRAG2/evaluate.py ;;
  routerag)
    python3 RouteRAG/prepare.py
    if [[ -z ${ROUTERAG_INDEX_ROOT:-} ]]; then python3 -u RouteRAG/extract.py; fi
    python3 -u RouteRAG/run.py ;;
  *) echo 'Unknown task. See ./run.sh help' >&2; exit 2 ;;
esac
