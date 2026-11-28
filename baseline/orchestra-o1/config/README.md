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

## MAESTRO Stage1 (CER) final evaluation

The shared registry uses `maestro-stage1-lora` and `maestro-stage2-lora`.
Set `MODEL` and the corresponding `MAESTRO_STAGE1_ADAPTER_PATH` or
`MAESTRO_STAGE2_ADAPTER_PATH` explicitly; the serving names are independent of
parameter count. Verify the base and adapter belong to the same experiment.
Use a distinct benchmark `result_folder` and `trajectory_folder` (in a local copy
of the benchmark YAML) for each model/checkpoint. The registry supplies GPU,
port and thinking settings. For example, for a trained Stage1 adapter:

```bash
export MODEL=/path/to/base_model
export MAESTRO_STAGE1_ADAPTER_PATH=/path/to/stage1/adapter
python -u baseline/orchestra-o1/bench_orchestra_o1_omnigaia.py \\
  --config baseline/orchestra-o1/config/omnigaia/final/orchestra_o1_omnigaia_maestro_stage1_qwen37_flash.yaml \\
  --max-tasks 5 --max-concurrency 1
```

Omit the two overrides for the fixed final-100 run. The benchmark uses the same Qwen3.7-Flash Sub-Agent, tools, evaluator, trace summarizer and task IDs as the matching base-model baseline, with separate logs. Change deployment settings centrally in `config/model_config.yaml` if needed. No new inference backend or LoRA merge is required.
