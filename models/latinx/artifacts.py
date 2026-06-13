from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]

# Local paths expected after downloading artifacts from the Hugging Face Hub.
# Keep these paths stable so the HF download step can materialize the same tree.
G2P_CHECKPOINT = REPO_ROOT / "modelos_treinados/g2p/v2_small_balanced/models_95001.pt"
AR_DECODER_CHECKPOINT = (
    REPO_ROOT
    / "modelos_treinados/auto-regressive/preference/400k_basev5_hb/models_3601.pt"
)
HIFI_CHECKPOINT = REPO_ROOT / "modelos_treinados/hifi/hifi_novo_big_v2/last.pt"
VQ_AUTOENCODER_CHECKPOINT = (
    REPO_ROOT / "modelos_treinados/vq_autoencoder/vq_autoencoder_v43/last.pt"
)
PHONEME_TOKENIZER = REPO_ROOT / "src/PhonTokenizer/tokenizer_v3.json"

# Small tokenizer tables used by the G2P model. These are kept in git for now.
G2P_TOKENIZE = REPO_ROOT / "models/g2p/dicts/tokenize_3.json"
G2P_UNTOKENIZE = REPO_ROOT / "models/g2p/dicts/untokenize_3.json"
