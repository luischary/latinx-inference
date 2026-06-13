import numpy as np
import torch
import torchaudio

import librosa
import numpy as np
import soundfile as sf


def normalize_loudness(
    input_audio_path: str, reference_audio_path: str, output_audio_path: str
):
    """
    Normaliza o loudness de um arquivo de áudio baseado em um áudio de referência usando RMS.

    Args:
        input_audio_path (str): Caminho para o áudio que será normalizado.
        reference_audio_path (str): Caminho para o áudio de referência de loudness.
        output_audio_path (str): Caminho para salvar o áudio normalizado.
    """
    try:
        # 1. Carregar os áudios
        # Usamos a mesma sample rate (sr) para garantir a consistência
        audio_input, sr_input = librosa.load(input_audio_path, sr=None)
        audio_ref, sr_ref = librosa.load(reference_audio_path, sr=sr_input)

        # 2. Calcular o RMS de cada áudio
        # librosa.feature.rms retorna um array de valores RMS por frame, então pegamos a média.
        rms_input = np.mean(librosa.feature.rms(y=audio_input))
        rms_ref = np.mean(librosa.feature.rms(y=audio_ref))

        print(f"Loudness (RMS) do Input: {rms_input:.4f}")
        print(f"Loudness (RMS) da Referência: {rms_ref:.4f}")

        # Evitar divisão por zero se o áudio de entrada for silêncio
        if rms_input == 0:
            print("Áudio de entrada é silencioso, não é possível normalizar.")
            return

        # 3. Calcular o fator de ganho
        ganho = rms_ref / rms_input
        print(f"Fator de Ganho Aplicado: {ganho:.4f}")

        # 4. Aplicar o ganho ao áudio de entrada
        audio_normalizado = audio_input * ganho

        # 5. Verificar e corrigir clipping
        # Se algum valor absoluto da amostra for maior que 1.0, o áudio irá "clipar" (distorcer).
        # Normalizamos o pico para 0.99 para evitar isso, se necessário.
        max_amplitude = np.max(np.abs(audio_normalizado))
        if max_amplitude > 1.0:
            print(
                f"Aviso: Clipping detectado (amplitude máxima {max_amplitude:.4f}). Normalizando o pico para 0.99."
            )
            audio_normalizado /= max_amplitude * 1.01  # Um pouco de headroom

        # 6. Salvar o áudio resultante
        sf.write(output_audio_path, audio_normalizado, sr_input)
        print(f"Áudio normalizado e salvo com sucesso em: {output_audio_path}")

    except Exception as e:
        print(f"Ocorreu um erro: {e}")


# agora vamos tirar os silencios
def remove_silencio_igual_sox(
    waveform,
    sample_rate,
    min_silence_duration: float = 0.1,
    silence_threshold: float = 0.1,
):
    max_amplitude = np.max(np.abs(waveform))
    silence_limit = silence_threshold * max_amplitude
    min_silence_duration = min_silence_duration * sample_rate
    curr_ind = 0
    tamanho_wave = waveform.shape[0]
    inicio_silencio = None
    fim_silencio = None
    while curr_ind < tamanho_wave:
        valor = waveform[curr_ind]
        valor_abs = abs(valor)
        if valor_abs <= silence_limit:
            if inicio_silencio is None:
                # detectou o inicio do silencio
                inicio_silencio = curr_ind
        else:
            # sera que eh o fim de um silencio?
            if inicio_silencio is not None and fim_silencio is None:
                fim_silencio = curr_ind

        if fim_silencio is not None and inicio_silencio is not None:
            # tem o tamanho minimo?
            tamanho = fim_silencio - inicio_silencio
            if tamanho >= min_silence_duration:
                # precisa remover do sinal
                waveform = np.concatenate(
                    [waveform[:inicio_silencio], waveform[fim_silencio:]], axis=0
                )
                curr_ind -= tamanho
                tamanho_wave -= tamanho
            inicio_silencio = None
            fim_silencio = None
        curr_ind += 1

    return waveform


def remove_silencio_igual_sox_2(
    waveform,
    sample_rate,
    min_silence_duration: float = 0.1,
    silence_threshold: float = 0.1,
    remove_all=True,
):
    max_amplitude = np.max(np.abs(waveform))
    silence_limit = silence_threshold * max_amplitude
    min_silence_duration = min_silence_duration * sample_rate
    silence_regions = (np.abs(waveform) <= silence_limit).astype(int)
    silence_breaks = (np.abs(waveform) > silence_limit).astype(int)
    breaks_indices = silence_breaks.nonzero()[0]
    silence_indices = silence_regions.nonzero()[0]

    ponteiro_break = 0
    ponteiro_silence = 0
    tamanho = waveform.shape[0]
    intervalos_silencio = []
    next_break = None
    already_removed = False
    while ponteiro_break < len(breaks_indices) and ponteiro_silence < len(
        silence_indices
    ):
        valor_break = breaks_indices[ponteiro_break]
        valor_silence = silence_indices[ponteiro_silence]

        if next_break is not None:
            if valor_silence >= next_break:
                next_break = None
            else:
                ponteiro_silence += 1
                continue

        if valor_silence < valor_break:  # encontramos um silencio
            # o silencio vai ate o break
            tamanho = valor_break - valor_silence
            if tamanho >= min_silence_duration and (
                remove_all or (not remove_all and not already_removed)
            ):
                # precisa retirar
                intervalos_silencio.append([valor_silence, valor_break])
                already_removed = True
            # precisa andar com o ponteiro de silencio agora ate ele ficar maior que o break
            next_break = valor_break
        else:
            # precisa andar no valor break que o silence esta na frente
            ponteiro_break += 1
    # pode ser que tenha ficado um silencio no final, precisa verificar
    if len(silence_indices[ponteiro_silence:]) >= min_silence_duration:
        intervalos_silencio.append(
            [silence_indices[ponteiro_silence], silence_indices[-1]]
        )

    # no final percorre os intervalos de silencio retirando as paradas
    for intervalo in reversed(intervalos_silencio):
        inicio, fim = intervalo
        waveform = np.concatenate([waveform[:inicio], waveform[fim:]], axis=0)

    return waveform


def post_process_generated(
    generated_audio,
    reference_audio=None,
    sample_rate: int = 16_000,
    remove_silence: bool = True,
    min_silence_duration: float = 0.3,
    silence_threshold: float = 0.02,
):
    """
    Remove silencios excessivos e normaliza o volume tambem com base na referencia
    """
    if isinstance(generated_audio, torch.Tensor):
        tratado = generated_audio.detach().cpu().float().numpy()
    else:
        tratado = generated_audio

    if remove_silence:
        # remove silencios excecivos
        tratado = remove_silencio_igual_sox_2(
            tratado,
            sample_rate=sample_rate,
            min_silence_duration=min_silence_duration,
            silence_threshold=silence_threshold,
            remove_all=False,
        )

    if reference_audio is not None:
        if isinstance(reference_audio, torch.Tensor):
            reference_audio = reference_audio.detach().cpu().float().numpy()

        target_rms = np.sqrt(np.mean(reference_audio**2))
        current_rms = np.sqrt(np.mean(tratado**2))
        gain = target_rms / current_rms

        normalizado = tratado * gain

        # verifica se nao precisa normalizar o pico
        pico = np.max(np.abs(normalizado))
        if pico > 1.0:
            normalizado /= pico * 1.01  # deixa um pouquinho

        tratado = normalizado

    return torch.from_numpy(tratado)


def frequencia_passa_zero(waveform, sample_rate):
    contagem_mudanca = 0
    ultimo_valor = None
    maginitude = np.sum(np.abs(waveform))
    # for valor in waveform:
    #     if ultimo_valor is None:
    #         ultimo_valor = valor
    #     elif (valor > 0 and ultimo_valor < 0) or (valor < 0 and ultimo_valor > 0):
    #         contagem_mudanca += 1
    #         ultimo_valor = valor

    from itertools import groupby

    sinais_pos = (waveform > 0).astype(int)
    sinais_pos = [k for k, g in groupby(sinais_pos)]
    sinais_neg = (waveform < 0).astype(int)
    sinais_neg = [k for k, g in groupby(sinais_neg)]
    return (
        np.sum(sinais_pos) + np.sum(sinais_neg)
    ) / sample_rate, maginitude / sample_rate


def slice_respecting_silence(
    waveform,
    sample_rate,
    start: float,
    duration: float,
    silence_threshold: float = 0.1,
    min_silence_duration: float = 0.1,
):
    start = int(start * sample_rate)
    end = start + int(duration * sample_rate)

    max_amplitude = np.max(np.abs(waveform[start:end]))
    silence_limit = silence_threshold * max_amplitude
    silence_regions = (np.abs(waveform) <= silence_limit).astype(int)

    def acha_silencio_proximo(
        index, silence_regions, max_steps: int, min_duration: int = 160
    ):
        """
        Encontra o silencio que esta mais proximo do index, para frente ou para tras
        """

        tamanho_silencio_direita = 0
        tamanho_silencio_esquerda = 0
        for i in range(max_steps):
            if index + i >= silence_regions.shape[0]:
                return index

            if silence_regions[index + i] == 1:
                tamanho_silencio_direita += 1
                if tamanho_silencio_direita >= min_duration:
                    return index + i
            else:
                tamanho_silencio_direita = 0

            if silence_regions[index - i] == 1:
                tamanho_silencio_esquerda += 1
                if tamanho_silencio_esquerda >= min_duration:
                    return index - 1
            else:
                tamanho_silencio_esquerda = 0

        return index

    start = acha_silencio_proximo(
        start,
        silence_regions=silence_regions,
        max_steps=sample_rate,
        min_duration=int(min_silence_duration * sample_rate),
    )
    end = acha_silencio_proximo(
        end,
        silence_regions=silence_regions,
        max_steps=sample_rate,
        min_duration=int(min_silence_duration * sample_rate),
    )

    return waveform[start:end], start / sample_rate, (end - start) / sample_rate


def make_mel_oficial(audio: torch.Tensor):
    transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000,
        n_fft=512,
        win_length=512,
        hop_length=128,
        n_mels=80,
        center=True,
    )
    mel = transform(audio)
    if len(mel.shape) > 2:
        mel = mel[0]
    mel = 10 * torch.log10(mel + 1e-10) - 10 * torch.log10(mel.max())
    limit = torch.ones_like(mel) * -80
    mel = torch.max(mel, limit)  # esta entre -80 e 0
    # ja limita entre -1 e 1
    mel = ((mel + 80.0) / 80.0) * 2.0 - 1.0
    return mel


def make_mel_oficial_from_audiopath(audio_path: str):
    transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000,
        n_fft=512,
        win_length=512,
        hop_length=128,
        n_mels=80,
        center=True,
    )

    audiowave, sr = torchaudio.load(audio_path)

    if sr != 16000:
        sr_trans = torchaudio.transforms.Resample(sr, 16000)
        audiowave = sr_trans(audiowave)

    audiowave = audiowave.reshape((-1,))

    audiowave = torch.tensor(
        remove_silencio_igual_sox_2(
            audiowave.squeeze().detach().cpu().numpy(),
            sample_rate=16000,
            min_silence_duration=0.3,
            silence_threshold=0.02,  # tunado olhando os spectrogramas
            remove_all=False,
        )
    ).unsqueeze(0)

    mel = transform(audiowave).squeeze()

    c, l = mel.shape
    mel = 10 * torch.log10(mel + 1e-10) - 10 * torch.log10(mel.max())
    limit = torch.ones_like(mel) * -80
    mel = torch.max(mel, limit)

    # ja limita entre 0 e 1 para salvar como imagem
    mel = (mel + 80) / 80
    return mel


def load_16k(
    audio_path,
    remove_noise: bool = False,
    limit: bool = False,
    limit_seconds: int = 5,
    min_silence_duration: float = 0.3,
    silence_threshold: float = 0.02,
    remove_all_noise: bool = False,
    limit_before: bool = False,
):
    try:
        audio, sr = torchaudio.load(audio_path, backend="ffmpeg", normalize=True)
    except:
        try:
            audio, sr = torchaudio.load(audio_path, backend="soundfile", normalize=True)
        except:
            print("AUDIO CAGADO")
            print(audio_path)
            raise FileNotFoundError("Nao foi possivel abrir o audio")
    if sr != 16000:
        resampler = torchaudio.transforms.Resample(sr, 16000)
        audio = resampler(audio)

    # se tiver mais de um canal ja deixa com um so
    if audio.shape[0] > 1:
        audio = audio[:1, :]

    if limit and limit_before:
        audio = audio[:, : int(limit_seconds * 16000)]

    if remove_noise:
        audio = torch.tensor(
            remove_silencio_igual_sox_2(
                audio.squeeze().detach().cpu().numpy(),
                sample_rate=16000,
                min_silence_duration=min_silence_duration,
                silence_threshold=silence_threshold,  # tunado olhando os spectrogramas
                remove_all=remove_all_noise,
            )
        ).unsqueeze(0)

    if limit:
        audio = audio[:, : int(limit_seconds * 16000)]

    return audio


if __name__ == "__main__":
    orig = "/home/luis/projetos/SGCTA/inferencias/teste_oficial/400k_basev5_hb_3600/0/1_audio.mp3"
    ref = (
        "/media/luis/BIGGER/datasets/projetos/sgcta_tests_oficial/xttsv2/0/0_audio.mp3"
    )
    out = "/home/luis/Pictures/teste_joogle/teste.mp3"
    normalize_loudness(orig, ref, out)
