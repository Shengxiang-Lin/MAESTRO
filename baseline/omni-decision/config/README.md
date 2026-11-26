# Final evaluation

One canonical YAML per model pairing and dataset. Configurations retain the
matching O1 model roles, tools, fixed task IDs, budgets and concurrency.
All launchers use the current implementation. Result directories live under
logs/<dataset>_final/omni_decision/ and do not overlap historical flat run
directories. No trained planner configurations or version-specific aliases.
