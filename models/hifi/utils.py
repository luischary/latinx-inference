import torchaudio
import torch
import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def make_mel_old(
    audiowave: torch.Tensor,
    device,
    mel_length: int = 512,
    sr=16000,
    n_fft: int = 512,
    win_length: int = 512,
    hop_length: int = 128,
    center: bool = True,
):
    transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sr,
        n_fft=n_fft,
        win_length=win_length,
        hop_length=hop_length,
        n_mels=80,
        center=center,
    ).to(device)

    mel = transform(audiowave).squeeze()

    # o squeeze pode fuder se passar um batch de tamanho 1, vamos arrumar
    if len(mel.shape) < 2:
        mel = mel.unsqueeze(0)

    mel_correct_shape = mel[:, :, :mel_length]
    b, c, l = mel_correct_shape.shape
    # agora precisa passar para db
    refs = mel_correct_shape.reshape((b, -1)).max(dim=1)[0]
    # refs precisa ter as outras dimensoes
    refs = refs.reshape((b, 1, 1))
    mel_correct_shape = 10 * torch.log10(mel_correct_shape + 1e-10) - 10 * torch.log10(
        refs
    )
    limit = torch.ones_like(mel_correct_shape) * -80
    mel_correct_shape = torch.max(mel_correct_shape, limit)

    # agora normaliza tudo entre -1 e 1
    mel_norm = (mel_correct_shape + 40) / 40
    return mel_norm


import torchaudio
import torch


def make_mel(
    audiowave: torch.Tensor,
    device,
    mel_length: int = 512,
    sr: int = 16_000,
    n_fft: int = 512,
    win_length: int = 512,
    hop_length: int = 128,
    center: bool = True,
    eps: float = 1e-4,  # <- valor mínimo em escala linear
    n_mels: int = 80,
):
    """
    Retorna mel normalizado em [-1, 1] sem risco de gradientes Inf/NaN.
    """
    # ------------------------------------------------------------------
    # 1. Calculo inteiro em FP32 (desliga autocast se AMP estiver ativo)
    # ------------------------------------------------------------------
    with torch.cuda.amp.autocast(False):
        if audiowave.dtype != torch.float32:
            audiowave = audiowave.float()

        transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sr,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            n_mels=n_mels,
            center=center,
        ).to(device)

        # [B, 1, T] --> [B, 80, T]
        mel = transform(audiowave).squeeze(1)

        # ----------------------------------------------------------------
        # 2. Proteção numérica - clamp mínimo antes do log10
        # ----------------------------------------------------------------
        mel = torch.nan_to_num(mel, nan=0.0, posinf=0.0, neginf=0.0)
        mel = torch.clamp(mel, min=eps)  # evita grad ≫ 1e4

        mel = mel[:, :, :mel_length]  # corta ou completa
        b, c, l = mel.shape

        # referência por amostra (máximo global da faixa)
        refs = mel.reshape(b, -1).max(dim=1, keepdim=True)[0]
        refs = torch.nan_to_num(refs, nan=eps, posinf=eps, neginf=eps)
        refs = refs.clamp_min(eps).detach().view(b, 1, 1)

        # mel_db = 10.0 * torch.log10(mel) - 10.0 * torch.log10(refs)
        mel_db = 10 * (torch.log10(mel) - torch.log10(refs))

        # ----------------------------------------------------------------
        # 3. Limita a faixa dinâmica e normaliza para [-1, 1]
        # ----------------------------------------------------------------
        mel_db = torch.clamp(mel_db, min=-80.0)  # floor em –80 dB
        mel_norm = (mel_db + 40.0) / 40.0  # –40 dB → 0, 0 dB → 1
        # mel_norm varia entre –1 (= –80 dB) e +1 (= 0 dB)

    return mel_norm


def plot_spectrogram(spectrogram):
    fig, ax = plt.subplots(figsize=(10, 2))
    im = ax.imshow(spectrogram, aspect="auto", origin="lower", interpolation="none")
    plt.colorbar(im, ax=ax)

    fig.canvas.draw()
    plt.close()

    return fig
