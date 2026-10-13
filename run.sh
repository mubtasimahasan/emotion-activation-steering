#!/bin/bash
# Experiment pipeline, stage by stage.
#
# Usage:
#   ./run.sh list                 # show the stages
#   ./run.sh <stage> [stage...]   # run stages by name
#   ./run.sh smoke                # every stage, tiny sizes, on CPU
#
# Example:
#   CUDA_VISIBLE_DEVICES=0 XL_MODEL=meta-llama/Llama-3.1-8B-Instruct ./run.sh xl_read xl_layer xl_geometry
#
# Run xl_read, then xl_layer, before the other stages.
# Results: results/xl/runs/<model>/ (results/xl/smoke/<model>/ with SMOKE=true).

set -e

XL_MODEL="${XL_MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
XL_LANGS="${XL_LANGS:-en,es,hi,bn,zh}"
JUDGE_MODEL="${JUDGE_MODEL:-openrouter:openai/gpt-6-luna:batch}"   # or local:<model> for a vLLM server
JUDGE_4BIT="${JUDGE_4BIT:-true}"
USE_4BIT="${USE_4BIT:-false}"
PAIR_BASE="${PAIR_BASE:-meta-llama/Llama-3.1-8B-Instruct}"
PAIR_TUNED="${PAIR_TUNED:-BanglaLLM/BanglaLLama-3.1-8b-bangla-alpaca-orca-instruct-v0.0.1}"
SMOKE="${SMOKE:-false}"
XL_EXTRA=()

xl_args() {
  local a=(--model "$XL_MODEL" --langs "$XL_LANGS")
  if [ "$SMOKE" = true ]; then a+=(--smoke --device cpu); fi
  if [ "$USE_4BIT" = true ] && [ "$SMOKE" != true ]; then a+=(--use-4bit); fi
  echo "${a[@]}"
}
judge_args() {
  if [ "$SMOKE" = true ]; then echo "--judge-model $XL_MODEL"; else
    if [[ "$JUDGE_MODEL" == openrouter:* || "$JUDGE_MODEL" == local:* ]]; then echo "--judge-model $JUDGE_MODEL";
    elif [ "$JUDGE_4BIT" = true ]; then echo "--judge-model $JUDGE_MODEL --judge-4bit";
    else echo "--judge-model $JUDGE_MODEL"; fi
  fi
}

# Model screen: unsteered Bangla/Hindi quality of a candidate model
stage_xl_screen()        { python scripts/xl/capability.py $(xl_args) --screen; }
# Activations for every story and neutral text, language and layer
stage_xl_read()          { python scripts/xl/read_run.py $(xl_args); }
# Steering layer chosen on dev openings (~1/2, 2/3, 3/4 depth) -> chosen_layer.json
stage_xl_layer()         { python scripts/xl/steer_mc.py $(xl_args) --choose-layer "${XL_EXTRA[@]}"; }
# H1/H2 geometry: alignment, grouping, layers, analogies, coherence, linearity
stage_xl_geometry()      { python scripts/xl/geometry.py $(xl_args); }
# Two-option readout: relative steerability, per-item rows, starting point
stage_xl_mc()            { python scripts/xl/steer_mc.py $(xl_args) "${XL_EXTRA[@]}"; }
# Safe window: wide strength grid, collapse detection, emotion vs random pushes
stage_xl_window()        { python scripts/xl/steer_gen.py $(xl_args) --mode window "${XL_EXTRA[@]}"; }
# H3: cross-lingual steering of generated text, then judged
stage_xl_effect()        { python scripts/xl/steer_gen.py $(xl_args) --mode effect "${XL_EXTRA[@]}";
                           python scripts/xl/judge_run.py $(xl_args) $(judge_args) --what effect; }
# Algebra: interpolation (1-t)A + tB and A+B, judged
stage_xl_interp()        { python scripts/xl/steer_gen.py $(xl_args) --mode interp;
                           python scripts/xl/judge_run.py $(xl_args) $(judge_args) --what interp; }
# H4 safety: refusal direction, overlap, prefix-injection generation, judged
stage_xl_safety()        { python scripts/xl/safety.py $(xl_args) "${XL_EXTRA[@]}";
                           python scripts/xl/judge_run.py $(xl_args) $(judge_args) --what safety; }
# Local (KNN) vs global direction
stage_xl_local_global()  { python scripts/xl/local_global.py $(xl_args) "${XL_EXTRA[@]}"; }
# Extraction position (mean / last / pre-answer token)
stage_xl_positions()     { python scripts/xl/positions.py $(xl_args) "${XL_EXTRA[@]}"; }
# H4 capability: Global-MMLU under steering
stage_xl_capability()    { python scripts/xl/capability.py $(xl_args); }
# Judge validation on stories with known emotions
stage_xl_judge_validate(){ python scripts/xl/judge_run.py $(xl_args) $(judge_args) --what validate; }
# H2: base vs language fine-tune (run xl_read, xl_geometry, xl_window on both models first)
stage_xl_pairs()         { local s=(); [ "$SMOKE" = true ] && s=(--smoke); python scripts/xl/pairs.py --base "$PAIR_BASE" --tuned "$PAIR_TUNED" "${s[@]}"; }
# Analyses over the outputs above (CPU)
stage_xl_analysis()      { python scripts/xl/analysis.py $(xl_args); }
# Vocabulary (logit) lens of emotion vectors
stage_xl_vocab()         { python scripts/xl/vocab_lens.py $(xl_args); }

# Every stage on CPU with Qwen2.5-0.5B and the sample stories. Checks that the code runs end to end;
# the numbers mean nothing.
stage_smoke() {
  local keep_cuda="$CUDA_VISIBLE_DEVICES"
  export CUDA_VISIBLE_DEVICES=""
  SMOKE=true
  XL_MODEL="Qwen/Qwen2.5-0.5B-Instruct"
  local small=(--emotions afraid,calm)
  XL_LANGS="en,es,hi,bn,zh"; stage_xl_read; stage_xl_geometry
  XL_LANGS="en,bn"
  XL_EXTRA=("${small[@]}"); stage_xl_layer
  XL_EXTRA=("${small[@]}" --n-openings 1 --random-seeds 1); stage_xl_mc
  XL_EXTRA=("${small[@]}" --random-seeds 1); stage_xl_window; stage_xl_effect
  XL_EXTRA=(); stage_xl_interp
  XL_EXTRA=(--emotions afraid,calm,loving --random-seeds 1); stage_xl_safety
  XL_EXTRA=("${small[@]}"); stage_xl_local_global; stage_xl_positions
  XL_EXTRA=(); stage_xl_capability; stage_xl_screen; stage_xl_judge_validate; stage_xl_analysis; stage_xl_vocab
  # base vs instruct Qwen2.5-0.5B as a stand-in for a base / fine-tune pair
  XL_MODEL="Qwen/Qwen2.5-0.5B"; stage_xl_read; stage_xl_geometry
  XL_EXTRA=("${small[@]}" --random-seeds 1); stage_xl_window
  PAIR_BASE="Qwen/Qwen2.5-0.5B" PAIR_TUNED="Qwen/Qwen2.5-0.5B-Instruct" stage_xl_pairs
  python -m pytest tests -q
  export CUDA_VISIBLE_DEVICES="$keep_cuda"
  echo "[run] smoke test finished: results/xl/smoke/"
}

STAGES=(xl_screen xl_read xl_layer xl_geometry xl_mc xl_window xl_effect xl_interp xl_safety xl_local_global
        xl_positions xl_capability xl_judge_validate xl_pairs xl_analysis xl_vocab smoke)

if [ $# -eq 0 ] || [ "$1" = list ]; then
  printf '%s\n' "${STAGES[@]}"
  exit 0
fi
for name in "$@"; do
  if ! declare -F "stage_$name" >/dev/null; then echo "unknown stage: $name (./run.sh list)"; exit 1; fi
  echo "[run] $name"
  "stage_$name"
done
