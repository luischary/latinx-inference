import torch.nn as nn
import torch

from models.latinx.artifacts import resolve_artifact_path
from models.armodel.model import (
    StackedMelDecoderV1,
    DecoderParams,
    StackedMelDecoderV2,
    FalttenMelDecoder,
    FalttenMelDecoderV2,
)


class ARCodecDecoder(nn.Module):
    def __init__(self, params: DecoderParams):
        super().__init__()
        self.model = StackedMelDecoderV1(params)
        self.load_model()

    def load_model(self):
        dados = torch.load(
            "/home/luis/projetos/SGCTA/modelos_treinados/auto-regressive/pre-train/v1_8l_512dim_32pos_alllang/last.pt",
            map_location="cpu",
        )
        self.model.load_state_dict(dados["model"])
        self.model.cuda()
        self.model.eval()

        self.pos = 0

    def prepare_text(self, phon_tokens):
        diff = 256 - phon_tokens.shape[1]
        if diff > 0:
            phon_tokens = torch.concat(
                [phon_tokens, torch.zeros(1, diff).int().to(phon_tokens.device)], dim=1
            )
        elif diff < 0:
            phon_tokens = torch.concat(
                [phon_tokens[:, :255], phon_tokens[:, -1:]], dim=1
            )
        return phon_tokens

    def forward(self, audio_tokens, text_tokens):
        if self.pos == 0:
            text_tokens = self.prepare_text(text_tokens)
            logits, _ = self.model(audio_tokens, text_tokens, pos=self.pos)
            self.pos += (audio_tokens.shape[1] // 10) + text_tokens.shape[1]
        else:
            logits, _ = self.model(audio_tokens[:, -10:], pos=self.pos)
            self.pos += 1
        return logits

    def reset_pos(self):
        self.pos = 0

    def clear_cache(self):
        self.reset_pos()
        self.model.clear_cache()


class ConditinedARCodecDecoder(nn.Module):
    def __init__(self, params: DecoderParams, device="cuda"):
        super().__init__()
        self.max_mel_tokens = 256
        self.model = StackedMelDecoderV2(params)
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
            # "/home/luis/projetos/SGCTA/modelos_treinados/auto-regressive/finetunning/v1_8l_512dim_32pos_alllang/models_2001.pt",
            # "/home/luis/projetos/SGCTA/modelos_treinados/auto-regressive/finetunning/v1_8l_512dim_32pos_alllang/last.pt",
            # "/home/luis/projetos/SGCTA/modelos_treinados/auto-regressive/finetunning/v2_12l_768dim_32pos_alllang/models_3001.pt",
            "/home/luis/projetos/SGCTA/modelos_treinados/auto-regressive/finetunning/v2_12l_768dim_32pos_alllang_newcond/models_7001.pt",
            map_location="cpu",
        )
        self.model.load_state_dict(dados["model"])
        self.model.to(device)
        self.model.eval()

        self.pos = 0

    def prepare_conditioned(self, c):
        c += 3
        # para poder adicionar BOS E EOS o vetor precisa ser flat ja
        if len(c.shape) > 2:  # se estiver com a dimensao de batch tira
            c = c[0]
        c = c.transpose(1, 0).reshape((-1,))
        mel_len = c.shape[0]
        # adiciona BOS
        # sao 10 pq o decoder trabalha em multiplos de 10
        c = torch.concat(
            [
                torch.tensor(
                    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=torch.int, device=c.device
                ),
                c,
            ]
        )

        # agora arruma o tamanho dele
        mel_len = c.shape[0]
        # regra de truncamento
        if mel_len // 10 > self.max_mel_tokens:
            c = c[: self.max_mel_tokens * 10]
        elif mel_len // 10 < self.max_mel_tokens:
            # adiciona o padding
            diff = self.max_mel_tokens * 10 - mel_len
            c = torch.concat(
                [c, torch.zeros((diff,), dtype=torch.int, device=c.device)]
            )

        # adiciona o EOS
        c[-10:] = torch.tensor([2, 2, 2, 2, 2, 2, 2, 2, 2, 2])

        return c.unsqueeze(0)

    def prepare_text(self, phon_tokens):
        diff = 256 - phon_tokens.shape[1]
        if diff > 0:
            phon_tokens = torch.concat(
                [phon_tokens, torch.zeros(1, diff).int().to(phon_tokens.device)], dim=1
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

                logits, _ = self.model(
                    audio_tokens, text_tokens, conditioned=c, pos=self.pos
                )
                self.pos += (
                    (audio_tokens.shape[1] // 10)
                    + text_tokens.shape[1]
                    + (c.shape[1] // 10)
                )
            else:
                logits, _ = self.model(audio_tokens, text_tokens, pos=self.pos)
                self.pos += (audio_tokens.shape[1] // 10) + text_tokens.shape[1]
        else:
            logits, _ = self.model(audio_tokens[:, -10:], pos=self.pos)
            self.pos += 1
        return logits

    def reset_pos(self):
        self.pos = 0

    def clear_cache(self):
        self.reset_pos()
        self.model.clear_cache()


class FlattenARCodecDecoder(nn.Module):
    def __init__(self, params: DecoderParams):
        super().__init__()
        # self.model = FalttenMelDecoder(params)
        self.params = params
        self.model = FalttenMelDecoderV2(params)

        # so para o teste com os pesos do conditioning
        # self.model.codec_embeddings.weight = torch.nn.Parameter(
        #     torch.cat(
        #         (
        #             self.model.codec_embeddings.weight,
        #             torch.randn(2, params.codec_embed_dim),
        #         )
        #     )
        # )
        self.load_model()
        self.pos = 0

    def load_model(self):
        dados = torch.load(
            # "/home/luis/projetos/SGCTA/modelos_treinados/auto-regressive/pre-train/v6_oficial_7_8k/last.pt",
            # "/home/luis/projetos/SGCTA/modelos_treinados/auto-regressive/pre-train/v6_oficial_8_8k_2/last.pt",
            "/home/luis/projetos/SGCTA/modelos_treinados/auto-regressive/finetunning/v6_oficial_8_8k_v2_quick_yeslang_full/last.pt",
            map_location="cpu",
        )
        self.model.load_state_dict(dados["model"])
        self.model.cuda()
        self.model.eval()

    def prepare_text(self, phon_tokens):
        diff = 256 - phon_tokens.shape[1]
        if diff > 0:
            phon_tokens = torch.concat(
                [phon_tokens, torch.zeros(1, diff).int().to(phon_tokens.device)], dim=1
            )
        elif diff < 0:
            phon_tokens = torch.concat(
                [phon_tokens[:, :255], phon_tokens[:, -1:]], dim=1
            )
        return phon_tokens

    def forward(self, audio_tokens, text_tokens):
        if self.pos == 0 or not self.params.use_cache:
            text_tokens = self.prepare_text(text_tokens)
            logits = self.model.inference(audio_tokens, text_tokens, pos=0)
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


class ConditinedFlattenARCodecDecoder(nn.Module):
    def __init__(self, params: DecoderParams, device="cuda"):
        super().__init__()
        self.max_mel_tokens = (8192 - 256) // 2
        # self.model = FalttenMelDecoder(params)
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
            # "/home/luis/projetos/SGCTA/modelos_treinados/auto-regressive/finetunning/v6_oficial_7_8k/models_5001.pt",
            # "/home/luis/projetos/SGCTA/modelos_treinados/auto-regressive/finetunning/v6_oficial_7_8k/models_11500.pt",
            # "/home/luis/projetos/SGCTA/modelos_treinados/auto-regressive/finetunning/v6_oficial_7_8k/last.pt",
            # "/home/luis/projetos/SGCTA/modelos_treinados/auto-regressive/finetunning/v6_oficial_7_8k_v3/last.pt",
            # "/home/luis/projetos/SGCTA/modelos_treinados/auto-regressive/finetunning/v6_oficial_7_8k_v4/last.pt", # esse foi o ultimo valido
            # "/home/luis/projetos/SGCTA/modelos_treinados/auto-regressive/finetunning/v6_oficial_7_8k_v5/last.pt",
            # "/home/luis/projetos/SGCTA/modelos_treinados/auto-regressive/finetunning/v6_oficial_8_8k_v3_basev4_schedulefree/models_6000.pt",
            # "/home/luis/projetos/SGCTA/modelos_treinados/auto-regressive/finetunning/v6_oficial_8_8k_v3_basev4_schedule_v2/models_3001.pt",
            # "/home/luis/projetos/SGCTA/modelos_treinados/auto-regressive/finetunning/v6_oficial_8_8k_v3_basev4_schedule_v3/last.pt",
            # "/home/luis/projetos/SGCTA/modelos_treinados/auto-regressive/finetunning/v6_oficial_8_8k_v3_basev5_schedule_v1/last.pt",
            # "/home/luis/projetos/SGCTA/modelos_treinados/auto-regressive/finetunning/v6_oficial_8_8k_v3_basev7_schedule_v4/last.pt",
            # "/home/luis/projetos/SGCTA/inferencias/validation/pesos_validacao.pt",
            # "/home/luis/projetos/SGCTA/modelos_treinados/auto-regressive/preference/new_v6_oficial_8_8k_highbeta_gamma000_lowlr/models_1601.pt",
            # "/home/luis/projetos/SGCTA/modelos_treinados/auto-regressive/preference/new_v6_oficial_8_8k_dpo_beta03_lr1e6_batch8/models_1601.pt",
            # "/home/luis/projetos/SGCTA/modelos_treinados/auto-regressive/finetunning/400k_basev8_schedule_v0/last.pt",
            # "/home/luis/projetos/SGCTA/modelos_treinados/auto-regressive/preference/400k_basev2_standard/models_2800.pt",
            # "/home/luis/projetos/SGCTA/modelos_treinados/auto-regressive/preference/400k_basev3_standard/last.pt",
            # "/home/luis/projetos/SGCTA/modelos_treinados/auto-regressive/preference/400k_basev4_standard/models_2000.pt",
            # "/home/luis/projetos/SGCTA/modelos_treinados/auto-regressive/preference/400k_basev5_hb/last.pt",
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
        # c += 3
        # para poder adicionar BOS E EOS o vetor precisa ser flat ja
        # if len(c.shape) > 1:  # se estiver com a dimensao de batch tira
        #     c = c[0]
        # c = c.transpose(1, 0).reshape((-1,))
        mel_len = c.shape[1]
        # adiciona BOS
        # sao 10 pq o decoder trabalha em multiplos de 10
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

        # agora arruma o tamanho dele
        mel_len = c.shape[1]
        # regra de truncamento
        if mel_len > self.max_mel_tokens:
            c = c[:, : self.max_mel_tokens]
            c[:, -1] = 4096 + 3 + 1  # garante que tem o final
        # elif mel_len < self.max_mel_tokens:
        #     # adiciona o padding
        #     diff = self.max_mel_tokens - mel_len
        #     c = torch.concat(
        #         [
        #             c,
        #             torch.zeros((c.shape[0], diff), dtype=torch.int, device=c.device),
        #         ],
        #         dim=1,
        #     )

        return c

    def prepare_text(self, phon_tokens):
        diff = 256 - phon_tokens.shape[1]
        if diff > 0:
            phon_tokens = torch.concat(
                [
                    phon_tokens,
                    torch.zeros(phon_tokens.shape[0], diff)
                    .int()
                    .to(phon_tokens.device),
                ],
                dim=1,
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
