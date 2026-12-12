# BiomedCLIP study environment (source this). Same Python environment as the Qwen FP8 work.
# Also set HF_HOME (Hugging Face cache with the BiomedCLIP snapshot) and DATA_ROOT (folder with ARCH/pubmed_set.zip).
source "${WORK_DIR:?set WORK_DIR to this repository}/fp8_env.sh"
export SNAP="${HF_HOME:?set HF_HOME}"/hub/models--microsoft--BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/snapshots/9f341de24bfb00180f1b847274256e9b65a3a32e
export ARCH="${DATA_ROOT:?set DATA_ROOT}"/ARCH/pubmed_set.zip
