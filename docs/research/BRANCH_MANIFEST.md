# Git Branch Manifest (Phase 5)

**Recorded Baseline Commit SHA on `main`:** `4d4fbdedf898eedd5950beb3c80e863ebdc92a00`  
*(Note: `main` was not modified.)*

| Branch | Parent | Head SHA | Purpose |
| :--- | :--- | :--- | :--- |
| `main` | `origin/main` | `4d4fbde` | Untouched recorded baseline |
| `audit/repository-verification` | `main` (`4d4fbde`) | `1617eb4` | Phase 0 repository audit report |
| `fix/ttt-persistent-state` | `main` (`4d4fbde`) | `6ee0ded` | Phase 1 persistent TTT state + 10 tests |
| `fix/long-context-evaluation` | `fix/ttt-persistent-state` (`6ee0ded`) | `74894b5` | Phase 2 stateful long-context eval + EOS isolation + recall |
| `fix/ngram-checkpoint-persistence` | `main` (`4d4fbde`) | `5fd0fd8` | Phase 3 persistent n-gram table + manifest/checksums |
| `fix/reproducible-training-resume` | `main` (`4d4fbde`) | `96f792c` | Phase 4 atomic v2.0 checkpoints + exact resume |
| `integration/verified-ttt-research` | `4d4fbde` + all 4 fix branches | `e5fcb01`+ | Phase 5-8 integrated verified baseline & reports |
| `experiment/transformer-baseline` | `integration/verified-ttt-research` | `b7035be` | Isolated Transformer baseline experiments |
| `experiment/ttt-linear` | `integration/verified-ttt-research` | `b7035be` | Isolated Vanilla TTT-Linear experiments |
| `experiment/ttt-e2e` | `integration/verified-ttt-research` | `b7035be` | Isolated TTT-E2E experiments |
| `experiment/ngram-ttt-hybrid` | `integration/verified-ttt-research` | `b7035be` | Isolated n-gram + TTT hybrid experiments |
| `experiment/gensim-integration` | `integration/verified-ttt-research` | `b7035be` | Isolated Gensim selective-prior ablation |
