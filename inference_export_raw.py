import math
from pathlib import Path

import torch

import torchaudio
import numpy as np
from tqdm import tqdm

from models.hifi.model import Generator
from models.vqautoencoder.model_2 import VQAutoEncoder
from models.vqautoencoder.configs import model_5_params

from models.hifi.model import Generator
import models.hifi.configs as hifi_configs

from src.decoding import LMPipeline
from src.PhonTokenizer.tokenizer import PhonTokenizer

from models.g2p.predictor import Charylu_G2P, EncDecParams
from models.armodel.inference import (
    DecoderParams,
    ConditinedFlattenARCodecDecoder,
)

from src.audio_utils import load_16k, make_mel_oficial, post_process_generated

# torch.manual_seed(62)
# np.random.seed(62)

device = "cuda"


def load_g2p(load_model: bool = True) -> Charylu_G2P:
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
    # enc_dec_params = {
    #     "embed_dim": 512,
    #     "hidden_size": 2048,
    #     "num_heads": 8,
    #     "dropout": 0.1,
    #     "encoder_vocab": 118 + 7,
    #     "decoder_vocab": 118 + 7,
    #     "encoder_layers": 6,
    #     "decoder_layers": 6,
    #     "max_encoder_len": 32, #31,
    #     "max_decoder_len": 64, #61,
    # }
    # small
    # enc_dec_params = {
    #     "embed_dim": 256,
    #     "hidden_size": 1024,
    #     "num_heads": 8,
    #     "dropout": 0.1,
    #     "encoder_vocab": 118 + 7,
    #     "decoder_vocab": 118 + 7,
    #     "encoder_layers": 4,
    #     "decoder_layers": 4,
    #     "max_encoder_len": 32,
    #     "max_decoder_len": 64,
    # }
    params = EncDecParams(**enc_dec_params)
    print(params)
    g2p = Charylu_G2P(params, device="cuda")

    # g2p.load(
    #     "/home/luis/projetos/g2p/charylu_g2p/modelos_treinados/v0/last.pt",
    #     load_model=load_model,
    # )
    g2p.load(
        "./modelos_treinados/g2p/v2_small_balanced/models_95001.pt",
        load_model=load_model,
    )
    g2p.eval()
    return g2p


def load_mel_generator():
    decoder_params = DecoderParams(
        **{
            "codec_embed_dim": 768,
            "pos_embed_dim": 16,  # deixa dois tercos pelo menos para o codec
            "embed_dim": 768,
            "hidden_size": 768 * 4,
            "text_embed_size": 768,
            "num_layers": 8,
            "num_heads": 12,
            "dropout": 0.05,
            "attention_window_size": -1,
            "max_tokens": 8192,
            "audio_vocab_size": 4096 + 3,
            "phon_vocab_size": 860,
            "use_cache": True,
        }
    )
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
    from src.utils import CheckpointHandler, count_parameters

    model = ConditinedFlattenARCodecDecoder(params=decoder_params)
    print("QUANTIDADE DE PARAMETROS DO MODELO: ", count_parameters(model))
    return model


def load_phoneme_tokenizer():
    tokenizer = PhonTokenizer(
        tokenizer_path="/home/luis/projetos/LatinX/src/PhonTokenizer/tokenizer_v3.json"
    )
    tokenizer.load()
    return tokenizer


# hifi
print("loading hifi")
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
    f"/home/luis/projetos/LatinX/modelos_treinados/hifi/hifi_novo_big_v2/last.pt",
    map_location="cpu",
)
generator.load_state_dict(checkpoint["generator"])
generator.eval()
generator.to(device)

# image autoencoder
print("loading vq autoencoder")
model = VQAutoEncoder(params=model_5_params)
model.load_state_dict(
    torch.load(
        "/home/luis/projetos/LatinX/modelos_treinados/vq_autoencoder/vq_autoencoder_v43/last.pt",
        map_location="cpu",
    )["autoencoder"]
)
model.to("cuda")
model.eval()

# mel decoder
print("loading mel decoder")
mel_generator = load_mel_generator()

# phon tokenizer
print("loading phon tokenizer")
tokenizer = load_phoneme_tokenizer()

# g2p
g2p = load_g2p()


def prepare_texts(texts, langs):
    tokens_fons = []
    for t, l in zip(texts, langs):
        f = g2p.predict_batch_of_texts([t], [l])
        # tokenized = tokenizer.tokenize(" suə ˈpeyʃə ˈdoydə, ˈtʃi ˈãmʊ")
        tokenized = tokenizer.tokenize(f"<LANG_{l.upper()}>" + f[0])
        t = torch.tensor(tokenized)
        diff = 256 - t.shape[0]
        if diff > 0:
            t = torch.concat([t, torch.zeros((diff,))])
        else:
            t = torch.concat([t[:255], t[-1:]])
        tokens_fons.append(t.unsqueeze(0).int())
    phons = torch.concat(tokens_fons, dim=0)
    return phons


def prepare_cond(tokens: torch.Tensor, raw: bool = False):
    if raw:
        tokens += 3
        tokens = tokens.transpose(1, 0).reshape((-1,))

    # tokens = torch.concat(
    #     [
    #         torch.tensor([4096 + 3], dtype=torch.int),
    #         tokens,
    #         torch.tensor([4096 + 3 + 1], dtype=torch.int),
    #     ]
    # )

    # # agora arruma o tamanho dele
    # mel_len = tokens.shape[0]
    # max_mel_tokens = (8192 - 256) // 2
    # # regra de truncamento
    # if mel_len > max_mel_tokens:
    #     tokens = tokens[:max_mel_tokens]
    #     # adiciona o EOS OBRIGATORIAMENTE
    #     tokens[-1] = 4096 + 3 + 1
    # elif mel_len < max_mel_tokens:
    #     # adiciona o padding
    #     diff = max_mel_tokens - mel_len
    #     tokens = torch.concat([tokens, torch.zeros((diff,), dtype=torch.int)])
    return tokens.unsqueeze(0)


def run_generation(
    conditioned_tokens,
    phons,
    temperature: float = 0.7,
    top_p: float = 1.0,
    repetition_window_size: int = 160,
    repetition_max_r: int = 10,
):
    finalizados = []
    indices_finalizados = []
    batch_size = phons.shape[0]
    tokens_gerados = torch.ones((batch_size, 1), dtype=torch.int, device=device)
    print("Gerando os tokens")
    # for idx in tqdm(range(205)):
    for idx in tqdm(range((8192 - 256) // 2)):
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = mel_generator(
                    tokens_gerados,
                    phons,
                    conditioned=conditioned_tokens,
                )
            novos_tokens, _ = LMPipeline.new_nucleus_sample_batch_repetition(
                logits.detach().cpu()[:, -1, :],
                temperature=temperature,
                p=top_p,
                tokens=tokens_gerados.cpu(),
                window_size=repetition_window_size,
                max_r=repetition_max_r,
            )

            algum_terminou = True
            while algum_terminou:
                algum_terminou = False
                for i in range(novos_tokens.shape[0]):
                    if novos_tokens[i, 0] == 2:
                        # guarda o finalizado
                        finalizados.append(tokens_gerados[i])
                        indices_finalizados.append(i)
                        # agora remove esse batch de tudo
                        # do cache
                        mel_generator.clear_batch_from_cache(i)
                        # dos que estao gerando
                        tokens_gerados = torch.concat(
                            [tokens_gerados[:i], tokens_gerados[i + 1 :]],
                            dim=0,
                        )
                        # dos tokens gerados
                        novos_tokens = torch.concat(
                            [novos_tokens[:i], novos_tokens[i + 1 :]],
                            dim=0,
                        )
                        algum_terminou = True
                        break

            tokens_gerados = torch.concat(
                [tokens_gerados, novos_tokens.to(device)], dim=1
            )
        # print(tokens_gerados)
        if len(finalizados) == batch_size:
            break
    # se ainda tinha alguem gerando coloca como finalizado
    while len(finalizados) < batch_size:
        finalizados.append(tokens_gerados[0])
        tokens_gerados = tokens_gerados[1:]
        indices_finalizados.append(0)
    # print(encoded_indices)
    mel_generator.clear_cache()
    # ordena os finalizados para deixar na ordem original
    indices_originais = [i for i in range(batch_size)]
    lista_indices_desordenada = []
    for idx in indices_finalizados:
        lista_indices_desordenada.append(indices_originais.pop(idx))
    gerados_sem_ordem = {i: g for i, g in zip(lista_indices_desordenada, finalizados)}
    ordenado = sorted(gerados_sem_ordem.items(), key=lambda x: x[0])
    gerados_ordenados = [o[1] for o in ordenado]
    return gerados_ordenados


@torch.no_grad()
def finaliza_e_salva(gerados, output_path: str, tokens_originais):
    Path(output_path).mkdir(parents=True, exist_ok=True)

    offset = (
        0  # no caso de ja ter coisas no repo, vamos aumentar i indice ate nao ter mais
    )
    offset_path = Path(output_path) / f"{offset}_audio.mp3"
    while offset_path.exists():
        offset += 1
        offset_path = Path(output_path) / f"{offset}_audio.mp3"

    for finalizado_idx, finalizado in enumerate(gerados):
        # agora a gente tem que transformar essa parada em imagem pra ver qualequeeh
        tokens_imagem = finalizado[1:]  # tira o primeiro que eh o BOS
        # remove padding, eos, e bos
        tokens_imagem -= 3
        while any(tokens_imagem < 0):
            tokens_imagem = tokens_imagem[:-1]
        # o shape precisa ser multiplo de 20
        tamanho_multiplo = math.floor(tokens_imagem.shape[0] / 20) * 20
        tokens_imagem_m = tokens_imagem[:tamanho_multiplo]

        # reshapa a parada
        tokens_imagem_m = tokens_imagem_m.reshape((-1, 20)).transpose(1, 0)

        # agora precisa transformar em imagem bonita
        try:
            with torch.no_grad():
                imagem = model.decode(tokens_imagem_m.unsqueeze(0))
        except Exception as e:
            print(e)
            print(tokens_imagem_m)
            break

        imagem = imagem / max(
            imagem.max().detach().cpu().item(),
            -1 * imagem.min().detach().cpu().item(),
        )
        # save_image(
        #     imagem.squeeze(),
        #     f"{output_path}/{finalizado_idx}_imagem.png",
        # )

        # salva a original tambem para comparar
        if finalizado_idx == 0:
            original = tokens_originais[0].clone()
            if original[0] == 4096 + 3:
                original = original[1:]
            while original[-1] == 0 or original[-1] == 4096 + 3 + 1:
                original = original[:-1]
            tamanho_multiplo = math.floor(original.shape[0] / 20) * 20
            original = original[:tamanho_multiplo]
            original = original.reshape((-1, 20)).transpose(1, 0).to(device)
            original -= 3
            with torch.no_grad():
                imagem_og = model.decode(original.unsqueeze(0))
            imagem_og = imagem_og / max(
                imagem_og.max().detach().cpu().item(),
                -1 * imagem_og.min().detach().cpu().item(),
            )
            # save_image(
            #     imagem_og.squeeze(),
            #     f"{output_path}/imagem_og_{finalizado_idx + offset}.png",
            # )

        # por ultimo vamos gerar os audios
        try:
            with torch.no_grad():
                audio_gerado = generator(imagem.squeeze().unsqueeze(0))
                if finalizado_idx == 0:
                    audio_original = generator(imagem_og.squeeze().unsqueeze(0))
                audio_gerado = post_process_generated(audio_gerado, audio_original)

            torchaudio.save(
                f"{output_path}/{finalizado_idx + offset}_audio.mp3",
                audio_gerado.detach().cpu().squeeze().unsqueeze(0),
                sample_rate=16000,
            )
            if finalizado_idx == 0:
                torchaudio.save(
                    f"{output_path}/audio_og_{finalizado_idx + offset}.mp3",
                    audio_original.detach().cpu().squeeze().unsqueeze(0),
                    sample_rate=16000,
                )
        except Exception as e:
            print(e)
            print(imagem)
            print(imagem.shape)
            break

    return offset


def random_conditioning_selection(mel_indices):
    B, M, L = mel_indices.shape
    print(mel_indices.shape)
    if L > 3960 // 20:  # 198
        start = np.random.randint(0, L - 198)
        end = start + 198
        return mel_indices[:, :, start:end]
    else:
        return mel_indices


@torch.no_grad()
def make_cond_from_file(audio_path, limit: bool = False):
    audio = load_16k(audio_path, remove_noise=True, limit_seconds=5, limit=limit)
    mel = make_mel_oficial(audio)
    indices = model.encode(mel.transpose(1, 0).unsqueeze(0).to(device))
    indices = random_conditioning_selection(indices)
    cond = prepare_cond(indices.squeeze().cpu(), raw=True)
    return cond


if __name__ == "__main__":
    cond_audio = "/media/luis/BIGEST/backup/Downloads/minha_voz_demo.mp3"

    phons = prepare_texts(
        [
            "Ele abriu a porta devagar e percebeu que a sala estava estranhamente vazia.",
            # "He opened the door slowly and noticed the room was strangely empty.",
            # "Abrió la puerta despacio y notó que la sala estaba extrañamente vacía.",
            # "Il ouvrit la porte lentement et vit que la pièce était étrangement vide.",
            # "Aprì la porta piano e notò che la stanza era stranamente vuota.",
            # "A deschis încet ușa și a văzut că încăperea era ciudat de goală.",
        ],
        [
            "pt",
            # "en",
            # "es",
            # "fr",
            # "it",
            # "ro",
        ],
    )

    tokens = make_cond_from_file(cond_audio, limit=True)

    batch_size = phons.shape[0]
    # faz a dimensao de batch
    if len(tokens.shape) == 1:
        tokens = tokens.unsqueeze(0)
    tokens = tokens.repeat(batch_size, 1)

    tokens = tokens.to(device)
    phons = phons.to(device)

    # gera tudo
    finalizados = run_generation(
        tokens,
        phons,
        temperature=0.7,  # 0.9,  # 0.8,
        top_p=1.0,  # 0.90,  # 1.0
        repetition_window_size=240,  # 280,
        repetition_max_r=10,
    )

    finaliza_e_salva(
        finalizados,
        output_path=f"./teste_inferencia_final/",
        tokens_originais=tokens,
    )
