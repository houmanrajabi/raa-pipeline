raa/
├── config.py               # all constants — model names, thresholds,
│                           # Ollama host, paths, language settings
├── logging_setup.py        # rotating file handler + console handler,
│                           # structured JSON lines for machine parsing
│                           # + human-readable for terminal
│
├── data/
│   ├── schemas.py          # StanceConfig, GeneratedExample,
│   │                       # ContrastivePair, InstructVerdict dataclasses
│   └── keywords.py         # MultiPRIDE Table 7 slur lists + pride terms
│                           # per language (it/es/en), used by irec.py
│
├── models/
│   ├── sentiment.py        # twitter-xlm-roberta-base-sentiment wrapper
│   │                       # → returns S ∈ [0,1] and T (toxicity proxy)
│   ├── base_generator.py   # call_base_model → Ollama /api/generate
│   │                       # _messages_to_completion_prompt()
│   │                       # _strip_leading_artifacts()
│   │                       # _stop_at_template_leak()
│   └── instruct_validator.py  # call_instruct_model → Ollama /api/chat
│                              # validate_with_instruct()
│
├── scoring/
│   ├── irec.py             # irec_score() using model-derived S, T
│   │                       # (not regex) — P = S × (1-T)
│   │                       # irec_passes(), build_regen_feedback()
│   └── similarity.py       # _text_similarity(), _is_valid_output()
│
├── prompts/
│   ├── generation.py       # build_identity_anchored_prompt()
│   │                       # SYSTEM_PROMPT_BASE, ROLE_DEFINITIONS,
│   │                       # REGISTER_INSTRUCTIONS
│   └── contrastive.py      # build_contrastive_counterpart_prompt()
│
├── pipeline/
│   ├── stages.py           # generate_candidate(), generate_counterpart()
│   │                       # Stage 1-4 loop logic, isolated per stage
│   ├── pair.py             # make_nonreclaimed_config()
│   │                       # run_raa_pipeline() — orchestrates stages
│   └── metrics.py          # evaluate_instruction_following()
│                           # calibration cases
│
├── analysis/
│   └── dla.py              # compute_dla_irec_correlation()
│                           # TransformerLens-based DLA computation
│                           # Latent Conflict Monitor from §6.3
│
└── run.py                  # CLI entry point — argparse, loads config,
                            # runs calibration then pipeline