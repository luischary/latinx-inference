from pathlib import Path
import math
import logging

import torch
from tqdm import tqdm
import numpy as np

from src.decoding import LMPipeline
from src.audio_utils import post_process_generated, load_16k, make_mel_oficial
from src.num_to_text.conversor import converte_numeros_texto


def prepare_texts(texts, langs, g2p_model, tokenizer):
    tokens_fons = []
    for t, l in zip(texts, langs):
        t = converte_numeros_texto(t, l)
        f = g2p_model.predict_batch_of_texts([t], [l])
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
    return tokens.unsqueeze(0)


def random_conditioning_selection(mel_indices):
    B, M, L = mel_indices.shape
    logging.getLogger(__name__).debug("conditioning mel indices shape: %s", mel_indices.shape)
    if L > 3960 // 20:  # 198
        start = np.random.randint(0, L - 198)
        end = start + 198
        return mel_indices[:, :, start:end]
    else:
        return mel_indices


@torch.no_grad()
def make_cond_from_file(audio_path, audio_encoder, device, limit: bool = False):
    audio = load_16k(audio_path, remove_noise=True, limit_seconds=5, limit=limit)
    mel = make_mel_oficial(audio)
    indices = audio_encoder.encode(mel.transpose(1, 0).unsqueeze(0).to(device))
    indices = random_conditioning_selection(indices)
    cond = prepare_cond(indices.squeeze().cpu(), raw=True)
    return cond


def run_generation(
    mel_generator: torch.nn.Module,
    conditioned_tokens,
    phons,
    device,
    temperature: float = 0.7,
    top_p: float = 1.0,
    repetition_window_size: int = 160,
    repetition_max_r: int = 10,
):
    finalizados = []
    indices_finalizados = []
    batch_size = phons.shape[0]
    tokens_gerados = torch.ones((batch_size, 1), dtype=torch.int, device=device)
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
def finaliza_processamento(
    audio_decoder, hifi_model, gerados, tokens_originais, device
):
    audios_gerados = []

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
                imagem = audio_decoder.decode(tokens_imagem_m.unsqueeze(0))
        except Exception as e:
            print(e)
            print(tokens_imagem_m)
            break

        imagem = imagem / max(
            imagem.max().detach().cpu().item(),
            -1 * imagem.min().detach().cpu().item(),
        )

        # faz o original para o pos processamento ficar mais adequado
        if finalizado_idx == 0 and tokens_originais is not None:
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
                imagem_og = audio_decoder.decode(original.unsqueeze(0))
            imagem_og = imagem_og / max(
                imagem_og.max().detach().cpu().item(),
                -1 * imagem_og.min().detach().cpu().item(),
            )

        # por ultimo vamos gerar os audios
        try:
            with torch.no_grad():
                audio_gerado = hifi_model(imagem.squeeze().unsqueeze(0))
                if finalizado_idx == 0 and tokens_originais is not None:
                    audio_original = hifi_model(imagem_og.squeeze().unsqueeze(0))
                    audio_gerado = post_process_generated(audio_gerado, audio_original)

            audios_gerados.append(audio_gerado.detach().cpu().squeeze().unsqueeze(0))
        except Exception as e:
            print(e)
            print(imagem)
            print(imagem.shape)
            break

    return audios_gerados
