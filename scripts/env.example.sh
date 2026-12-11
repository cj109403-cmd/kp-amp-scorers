# env.example.sh -- environment variables read by scripts/run_stage_v2.sh and scripts/s4_score_v2.sh (copy, edit, then `source` it).
# Everything below is a PLACEHOLDER: point it at your own installations.  Nothing here is needed for the statistics-only reproduction.
export PYE=/path/to/conda/envs/amp-esmc/bin/python        # E1 scorer, amPEPpy, Macrel, data-prep scripts (python 3.12, torch, esm, peft, edlib ...)
export PYA=/path/to/conda/envs/apex_env/bin/python        # APEX (CPU torch 1.11)
export TF1=/path/to/conda/envs/tf1_amp/bin/python         # AMPlify and AMP Scanner v2 (python 3.6, TensorFlow 1.12, Keras 2.2.4)
export RS=/path/to/conda/envs/ampir_r/bin/Rscript         # ampir (R)
export ESMC=/path/to/huggingface/hub/models--biohub--ESMC-600M/snapshots/5e366569e675ad5ae3512f66bf0b53ffe80ee83e   # ESM-C 600M files (model.safetensors etc.)
export KP=/path/to/external                               # root of the external inputs (docs/HOW_TO_GET_DATA.md); default: <pack>/external
export E1P=/path/to/e1_pack                               # the E1 classifier package (weights, training table); default: $KP/e1_pack
# export IVV_BASE=/path/to/work_copy_of_this_pack         # optional: write outputs somewhere else than the pack folder
