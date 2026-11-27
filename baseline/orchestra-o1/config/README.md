# Orchestra-o1 benchmark configurations

Configuration files are split by **dataset** and **experiment stage**.
Use the same model filename across OmniGAIA stages for controlled comparison.

| Directory | Benchmark | Questions | Fixed task-ID manifest |
| --- | --- | ---: | --- |
| [omnigaia/pretest](omnigaia/pretest/) | OmniGAIA pre-experiment | 60 | `data/OmniGAIA/splits/pretest_60_ids.txt` |
| [omnigaia/final](omnigaia/final/) | OmniGAIA final evaluation | 100 | `data/OmniGAIA/splits/final_100_ids.txt` |
| [mm_browsecomp/final](mm_browsecomp/final/) | MM-BrowseComp final evaluation | 100 | `data/MM-BrowseComp/splits/final_100_ids.txt` |

All configurations set `max_tasks: null` so the selected manifest is not
truncated, and use distinct output directories under `logs/` for each
dataset/stage/model combination. The model settings are unchanged across
the paired OmniGAIA pretest/final YAMLs.

From the **MAESTRO repository root**:

```bash
# OmniGAIA 60-task pretest (default)
python baseline/orchestra-o1/bench_orchestra_o1_omnigaia.py \
  --config baseline/orchestra-o1/config/omnigaia/pretest/orchestra_o1_omnigaia.yaml

# OmniGAIA 100-task final
python baseline/orchestra-o1/bench_orchestra_o1_omnigaia.py \
  --config baseline/orchestra-o1/config/omnigaia/final/orchestra_o1_omnigaia.yaml

# MM-BrowseComp 100-task final
python baseline/orchestra-o1/bench_orchestra_o1_omnigaia.py \
  --config baseline/orchestra-o1/config/mm_browsecomp/final/orchestra_o1_mm_browsecomp.yaml
```

To run a different model combination, select the corresponding YAML file
inside the relevant stage directory. No source data or model inference is
needed to validate the config paths; see `benchmark/test_orchestra_o1_config_splits.py`.

## MAESTRO Stage1 (Joint CER) final evaluation

The trained Stage1 adapter has its own registered model, `qwen3-8b-maestro-stage1-lora`, in `config/model_config.yaml`. It uses the original Qwen3-8B base, the saved `joint-epoch2-bf16/adapter`, GPU 1 and port 8813 with Qwen3 thinking enabled. It does not load Stage2 GRPO weights. Run from the repository root, with the model and adapter files present locally and GPU 1 free:

```bash
python -u baseline/orchestra-o1/bench_orchestra_o1_omnigaia.py \\
  --config baseline/orchestra-o1/config/omnigaia/final/orchestra_o1_omnigaia_maestro_stage1_qwen37_flash.yaml \\
  --max-tasks 5 --max-concurrency 1
```

Omit the two overrides for the fixed final-100 run. The benchmark uses the same Qwen3.7-Flash Sub-Agent, tools, evaluator, trace summarizer and task IDs as the matching Qwen3-8B baseline, with separate logs. Change deployment settings centrally in `config/model_config.yaml` if needed. No new inference backend or LoRA merge is required.
