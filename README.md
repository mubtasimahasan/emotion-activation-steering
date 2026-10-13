# Emotion Activation Steering Across Languages: Shared Geometry, Coherence, Transfer and Side Effects

Code for the paper *Emotion Activation Steering Across Languages: Shared Geometry, Coherence, Transfer and Side Effects*
([arXiv:2612.14333](https://arxiv.org/abs/2612.14333)).

Large language models represent emotions as linear directions that identify emotions in text and steer generation.
Steering activations along these directions controls the emotional tone of model responses, but has been tested
mainly in English. We test whether emotion steering transfers across languages, particularly into low-resource ones.
Across five open-weight models, we extract vectors for 20 emotions from stories written natively in English, Spanish,
Chinese, Hindi, Bangla and Swahili. Emotion steering transfers across all tested language pairs without changing the
output language: non-native vectors reach 61–131% of the native steering effect, and English vectors steer Bangla,
Hindi and Swahili text as well as native ones. A shared emotion geometry tracks steering beyond general semantic
alignment. Bangla and Swahili have less coherent emotion directions, and Bangla text responds less to steering;
fine-tuning a model on Bangla emotional stories strengthens both, whereas matched fine-tuning without emotional
content does not. At the steering strengths used, emotion vectors preserve knowledge, answer quality and
sycophancy, cost little beyond a random push of the same size, and keep refusal intact when combined with a small
refusal component.

**Dataset:** the stories are on Hugging Face at
[`mubtasim/emotion-activation-steering-stories`](https://huggingface.co/datasets/mubtasim/emotion-activation-steering-stories) (CC BY 4.0).

The code tests four hypotheses:

- **H1** emotion geometry is shared across languages;
- **H2** emotion directions are less coherent in lower-resource languages;
- **H3** emotion steering transfers across languages;
- **H4** emotion vectors add few side effects beyond a same-size push.

The vector method follows Anthropic's *Emotion Concepts and their Function in a Large Language Model* (2026).
The code base builds on [EmotionScope](https://github.com/AidanZach/EmotionScope) by Aidan Zach (MIT); its original
copyright notice is kept in `LICENSE`.

## Setup

Python 3.10+, an NVIDIA GPU with at least 24 GB for 7–12B models (a CPU is enough for the smoke test).

```bash
pip install -e ".[all]"
huggingface-cli login        # gated models and datasets (e.g. Llama-3.1, Global-MMLU)
python -m pytest tests -q    # unit tests, no model needed
./run.sh smoke               # every stage in tiny form on CPU with Qwen2.5-0.5B
```

## Data

| Path | Contents |
|---|---|
| `data/story_gen/`, `topics.txt`, `main_paper_prompt.txt` | the story generation plan: 20 emotions x 100 topics, the prompt, forbidden-word lexicons |
| `data/stories_sample/` | a small sample of the stories in each language (the smoke test uses it) |
| `data/xl_tasks/` | story openings, refusal pairs, MultiJail, XSTest, m-ArenaHard, sycophancy, arithmetic and capital questions |
| `data/validation/`, `data/<lang>/validation/` | intensity and implicit-scenario validation sets |
| `data/emotions_core20.json` | the 20 emotions with their valence and arousal quadrant |

The stories are on Hugging Face at
[`mubtasim/emotion-activation-steering-stories`](https://huggingface.co/datasets/mubtasim/emotion-activation-steering-stories)
(CC BY 4.0), which the code downloads by default: the six-language corpus (`<lang>.jsonl`, 6,000 stories each)
and the second-generator and second-template corpora (`stories_haiku/`, `stories_diary/`). To use a local copy,
place the same files in `data/stories/`, `data/stories_haiku/` and `data/stories_diary/`, or set `EMOACT_STORIES`
to another dataset with the same layout.
Other external data are read from environment variables: `FLORES_DIR` (FLORES-200, neutral texts),
`NRC_VAD` (NRC-VAD lexicon), `BN_WIKI` (Bangla Wikipedia parquet for the LoRA control), `BN_EMOTION_XLSX`
(the human-written Bengali emotion dataset, Mendeley Data, DOI 10.17632/4dnrwbxt8n.2); EmoBank and crowd-enVENT
are read from `data/external/` (see `scripts/xl/external_read.py`). The native-rater study reads and writes
`data/human_eval/` (`HUMAN_EVAL_WEB`); the ratings themselves are not released.

Stories are generated with `scripts/prepare_story_generation.py` and `scripts/generate_stories_openrouter.py`
(or `_batch.py`), then checked with `scripts/check_stories.py`. API judges and generators read
`OPENROUTER_API_KEY` from the environment.

## Running

```bash
./run.sh list
CUDA_VISIBLE_DEVICES=0 XL_MODEL=meta-llama/Llama-3.1-8B-Instruct ./run.sh xl_read xl_layer xl_geometry xl_effect
```

Run `xl_read`, then `xl_layer`, before the other stages. Results go to `results/xl/runs/<model>/`.
One steering-strength range is used for all languages; every steering run includes zero strength and
norm-matched random directions; a steered model never judges its own outputs.

## Code

`emoactsteer/xl/`: model loading, activation reading and steering hooks (`core.py`), vectors and geometry
(`geometry.py`), data loading (`data.py`), judge backends and prompts (`judge.py`, `judge_prompt.py`).

`scripts/xl/`, by hypothesis (each script's docstring gives its usage):

| | Scripts |
|---|---|
| Stories | `pilot_lowres.py`, `swahili_corpus.py`, `haiku_corpus.py`, `diary_corpus.py`, `neutral_stories.py` |
| Activations and layer choice | `read_run.py` (`--add-lang` for a new language), `steer_mc.py --choose-layer` |
| H1 shared geometry | `geometry.py`, `geometry_stats.py`, `rank_checks.py`, `robustness_checks.py`, `external_read.py`, `ext_bn_emotion.py`, `haiku_tests.py`, `cka_grouping.py`, `va_judge.py`, `validation.py`, `translate_validation.py`, `cpu_checks.py` |
| H2 coherence | `geometry.py`, `cross_agree.py`, `steer_gen.py --mode window`, `probe_readout.py --what window`, `lora_train.py`, `lora_stories.py`, `extract_lora.py`, `lora_seed_dprime.py`, `lora_steering.py`, `pairs.py` |
| H3 transfer | `steer_gen.py --mode effect`, `judge_run.py`, `judged_analysis.py`, `probe_readout.py`, `leakage.py`, `downstream.py`, `steer_mc.py` |
| H4 side effects | `collapse_permutation.py`, `capability.py`, `task_runs.py`, `arena_long.py`, `safety.py`, `prep_tasks.py`, `prep_safety_150.py`, `refusal_component.py`, `refusal_validity.py`, `judge_free_refusal.py`, `sycophancy_translate.py`, `sycophancy_bn_hi.py`, `sycophancy_strong_stats.py`, `side_effects_summary.py` |
| Judges and human ratings | `judge_pilot.py`, `human_check_judges.py`, `human_eval_build.py`, `translate_hi_batch.py`, `human_eval_server.py`, `human_eval_score.py` |
| Statistics across experiments | `more_stats.py` |
| Context and appendix | `steer_gen.py --mode interp/mixed`, `local_global.py`, `positions.py`, `vocab_lens.py`, `analysis.py` |
| Figures | `paper_figures.py` |

Some file and option names keep short run labels (e.g. `r13`, `a4s02`, `c2`); they only name result files.

Each script's docstring states what it computes, its inputs and its output file.

## Citation

```bibtex
@misc{ahasan2026emotionsteering,
  title         = {Emotion Activation Steering Across Languages: Shared Geometry, Coherence, Transfer and Side Effects},
  author        = {Ahasan, Md Mubtasim and Mazumder, Akm Moshiur Rahman and Rashid, Sami and Hoque, Syed Mohaiminul and Rahman, A K M Mahbubur and Ali, Amin Ahsan},
  year          = {2026},
  eprint        = {2612.14333},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2612.14333}
}
```

## License

MIT (see `LICENSE`).
