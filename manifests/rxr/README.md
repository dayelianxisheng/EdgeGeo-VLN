# RxR-CE episode manifests

Supply a JSON file with `split` set to `val_unseen` and `episodes` set to a
list of unique episode IDs from the encoded RxR-CE guide annotations. Use the
same file for each paired evaluation. Record the selection seed and retain
`instruction_id` and `language` in your selection records for per-language
analysis.

For an initial rollout, pass `--episodes 1` without a manifest. For a full
evaluation, omit both flags.
