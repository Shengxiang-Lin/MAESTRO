# Shared tokenization helper

`dataset.tokenization.extract_token_ids` is shared by training methods. The standalone historical DA-GRPO converter is retired. Use the canonical method-owned converters after unified Environment export:

- `baseline/da-sft/prepare_data.py`
- `baseline/da-grpo/prepare_data.py`
- `train_maestro_8b/data/prepare_grpo.py`

See `environment/data_export/README.md` for the complete workflow.
