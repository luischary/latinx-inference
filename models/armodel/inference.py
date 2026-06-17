import torch
import torch.nn as nn

from models.latinx.artifacts import resolve_artifact_path
from models.armodel.model import DecoderParams, FalttenMelDecoderV2


class ConditinedFlattenARCodecDecoder(nn.Module):
    def __init__(self, params: DecoderParams, device="cuda"):
        super().__init__()
        self.max_mel_tokens = (8192 - 256) // 2
        self.model = FalttenMelDecoderV2(params)
        self.model.codec_embeddings.weight = torch.nn.Parameter(
            torch.cat(
                (
                    self.model.codec_embeddings.weight,
                    torch.randn(2, params.codec_embed_dim),
                )
            )
        )
        self.load_model(device)

    def load_model(self, device):
        dados = torch.load(
            resolve_artifact_path("ar_decoder"),
            map_location="cpu",
        )
        if isinstance(dados, dict) and "model" in dados:
            # Backwards compatibility with the previous training checkpoint format.
            dados = dados["model"]
        self.model.load_state_dict(dados)
        self.model.to(device)
        self.model.eval()

        self.pos = 0

    def prepare_conditioned(self, c):
        c = torch.concat(
            [
                torch.tensor([4096 + 3], dtype=torch.int, device=c.device)
                .unsqueeze(0)
                .repeat(c.shape[0], 1),
                c,
                torch.tensor([4096 + 3 + 1], dtype=torch.int, device=c.device)
                .unsqueeze(0)
                .repeat(c.shape[0], 1),
            ],
            dim=1,
        )

        mel_len = c.shape[1]
        if mel_len > self.max_mel_tokens:
            c = c[:, : self.max_mel_tokens]
            c[:, -1] = 4096 + 3 + 1

        return c

    def prepare_text(self, phon_tokens):
        diff = 256 - phon_tokens.shape[1]
        if diff > 0:
            phon_tokens = torch.concat(
                [
                    phon_tokens,
                    torch.zeros(1, diff).int().to(phon_tokens.device),
                ],
                dim=1,
            )
        elif diff < 0:
            phon_tokens = torch.concat(
                [phon_tokens[:, :255], phon_tokens[:, -1:]], dim=1
            )
        return phon_tokens

    def forward(self, audio_tokens, text_tokens, conditioned=None):
        if self.pos == 0:
            text_tokens = self.prepare_text(text_tokens)
            text_tokens = text_tokens.to(audio_tokens.device)

            if conditioned is not None:
                c = self.prepare_conditioned(conditioned)
                if c.device != audio_tokens.device:
                    c = c.to(audio_tokens.device)

                logits = self.model.inference(
                    audio_tokens, text_tokens, conditioned=c, pos=self.pos
                )
                self.pos += audio_tokens.shape[1] + text_tokens.shape[1] + c.shape[1]
            else:
                logits = self.model.inference(audio_tokens, text_tokens, pos=self.pos)
                self.pos += audio_tokens.shape[1] + text_tokens.shape[1]
        else:
            logits = self.model.inference(audio_tokens[:, -1:], pos=self.pos)
            self.pos += 1
        return logits

    def reset_pos(self):
        self.pos = 0

    def clear_cache(self):
        self.reset_pos()
        self.model.clear_cache()

    def clear_batch_from_cache(self, n: int):
        self.model.clear_batch_from_cache(n)
