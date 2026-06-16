import math
from pathlib import Path

import torch

from models.hifi.model import Generator
from models.vqautoencoder.model_2 import VQAutoEncoder
from models.vqautoencoder.configs import model_5_params

from models.hifi.model import Generator
import models.hifi.configs as hifi_configs

from src.PhonTokenizer.tokenizer import PhonTokenizer

from models.g2p.predictor import Charylu_G2P, EncDecParams
from models.armodel.inference import (
    DecoderParams,
    ConditinedFlattenARCodecDecoder,
)

from models.latinx.inference_utils import (
    prepare_texts,
    run_generation,
    finaliza_processamento,
    make_cond_from_file,
)


def load_g2p(
    load_model: bool = True, device: torch.device = torch.device("cpu")
) -> Charylu_G2P:
    enc_dec_params = {
        "embed_dim": 256,
        "hidden_size": 1024,
        "num_heads": 8,
        "dropout": 0.1,
        "encoder_vocab": 101 + 8,
        "decoder_vocab": 101 + 8,
        "encoder_layers": 4,
        "decoder_layers": 4,
        "max_encoder_len": 32,
        "max_decoder_len": 64,
    }
    params = EncDecParams(**enc_dec_params)
    g2p = Charylu_G2P(params, device=device)

    g2p.load(
        # "./modelos_treinados/g2p/v2_small_balanced/models_95001.pt",
        "pesos/g2p.pt",
        load_model=load_model,
    )
    g2p.eval()
    return g2p


def load_mel_generator(device: torch.device):
    decoder_params = DecoderParams(
        **{
            "codec_embed_dim": 1024,
            "pos_embed_dim": 16,  # deixa dois tercos pelo menos para o codec
            "embed_dim": 1024,
            "hidden_size": 1024 * 4,
            "text_embed_size": 1024,
            "num_layers": 12,
            "num_heads": 16,
            "dropout": 0.05,
            "attention_window_size": -1,
            "max_tokens": 8192,
            "audio_vocab_size": 4096 + 3,
            "phon_vocab_size": 860,
            "use_cache": True,
        }
    )

    model = ConditinedFlattenARCodecDecoder(params=decoder_params, device=device)
    return model


def load_phoneme_tokenizer():
    tokenizer = PhonTokenizer(
        tokenizer_path="/home/luis/projetos/LatinX/src/PhonTokenizer/tokenizer_v3.json"
    )
    tokenizer.load()
    return tokenizer


def load_hifi():
    generator = Generator(
        configs=hifi_configs.generator_configs,
        n_mels=hifi_configs.n_mels,
        model_dim=hifi_configs.model_dim,
    )
    # checkpoint = torch.load(
    #     f"/home/luis/projetos/LatinX/modelos_treinados/hifi/hifi_novo_v1/last.pt",
    #     map_location="cpu",
    # )
    checkpoint = torch.load(
        # f"/home/luis/projetos/LatinX/modelos_treinados/hifi/hifi_novo_big_v2/last.pt",
        "pesos/hifi.pt",
        map_location="cpu",
    )
    # generator.load_state_dict(checkpoint["generator"])
    generator.load_state_dict(checkpoint)
    generator.eval()
    return generator


def load_image_autoencoder():
    model = VQAutoEncoder(params=model_5_params)
    model.load_state_dict(
        torch.load(
            # "/home/luis/projetos/LatinX/modelos_treinados/vq_autoencoder/vq_autoencoder_v43/last.pt",
            "pesos/vq_autoencoder.pt",
            map_location="cpu",
        )
        # )["autoencoder"]
    )
    model.eval()
    return model


class LatinX:
    def __init__(
        self,
        device: torch.device = torch.device("cpu"),
    ):
        self.device = device

        # Carregar modelos
        self.g2p_model = load_g2p(device=self.device)

        self.ar_decoder = load_mel_generator(self.device)

        self.vqvae = load_image_autoencoder().to(self.device)

        self.hifi = load_hifi().to(self.device)

        self.phoneme_tokenizer = load_phoneme_tokenizer()

    def generate(self, texts, langs, cond_audio_path: str = None):
        # prepara os textos
        phons = prepare_texts(texts, langs, self.g2p_model, self.phoneme_tokenizer).to(
            self.device
        )
        batch_size = phons.shape[0]

        # prepara o condicional
        if cond_audio_path is not None:
            cond_tokens = make_cond_from_file(
                cond_audio_path, self.vqvae, self.device, limit=False
            )
            # faz a dimensao de batch do condicional
            if len(cond_tokens.shape) == 1:
                cond_tokens = cond_tokens.unsqueeze(0)
            cond_tokens = cond_tokens.repeat(batch_size, 1)
            cond_tokens = cond_tokens.to(self.device)
        else:
            cond_tokens = None

        # agora gera os tokens de mel
        generated_mel_tokens = run_generation(
            self.ar_decoder,
            cond_tokens,
            phons,
            self.device,
            temperature=0.7,
            top_p=1.0,
            repetition_window_size=240,
            repetition_max_r=10,
        )
        # e por fim gera o audio
        audios = finaliza_processamento(
            gerados=generated_mel_tokens,
            audio_decoder=self.vqvae,
            hifi_model=self.hifi,
            device=self.device,
            tokens_originais=cond_tokens,
        )
        return audios
