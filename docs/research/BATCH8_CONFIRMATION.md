# Batch-8 confirmation

Upload ttt_batch8_bundle.zip as a private Kaggle Dataset. Import batch8_multiseed_confirmation.ipynb, attach that dataset, enable one GPU and run setup. Set RUN_TRAINING=True. Keep the GPU otherwise idle.

The study runs ten TTT jobs, pairing batch 4/accumulation 4 with batch 8/accumulation 2 for fresh seeds 7, 11, 13, 17 and 19. Both use eager execution, learning rate 0.0015, sequence length 256 and 1,000 optimizer steps, or 4,096,000 target tokens per run. Order alternates across seeds. Dropout remains enabled, so different microbatching can change random draws and training trajectories.

The analysis reports each paired validation-NLL difference and a median paired runtime speedup. It uses a proposed practical tolerance of 0.01 NLL, roughly 1% perplexity, and an upper one-sided 95% Student-t bound. This tolerance is an experimental choice, not proof of identical accuracy. The bound assumes approximately normal independent seed differences; five seeds give limited evidence. All five completed pairs are required for the tolerance flag. This remains development validation, not a held-out test claim.

Times include training, validation, checkpoint writing and process startup. They are measured consistently for both batch sizes. Resumed jobs remain usable for loss analysis but are excluded from runtime comparisons. The notebook skips already completed runs and resumes matching last.pt checkpoints. Restore saved run folders after a session reset. Do not mix variants from other studies into this output folder.

Download batch8_confirmation_runs.zip after the analysis cell and save a notebook version with outputs. The archive includes metrics, specs, timings, checkpoints, runs.csv, paired_nll.csv and report.json. Analysis explicitly defines its paths and imports so a kernel restart does not produce the earlier OUT NameError. If the working files disappeared, restore them or rerun setup as directed; this does not require repeating completed training.

The earlier screenshot's NameError means only that the analysis cell had no OUT variable in that kernel. It does not mean saved training failed. previous_accuracy_analysis_fixed.ipynb supplies the repaired older analysis cell. Restore speed_accuracy_runs in /kaggle/working and run only its final analysis cell to recover that CSV.

GPU execution of this new study remains pending. The analysis and notebook structure are checked locally; no new speed or quality result is claimed by this package.
