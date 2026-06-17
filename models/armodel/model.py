from dataclasses import dataclass

import torch
import torch.nn as nn

from src.charylumodels.transformer.attention_blocks import RotaryMultiHeadFlashAttention
from src.charylumodels.transformer.transformer_blocks import FeedForwardSwiGLUBlock
from src.charylumodels.transformer.rotary import precompute_freqs_cis
from src.charylumodels.transformer.utils import TransformerCache


@dataclass
class DecoderParams:
    # transformer
    codec_embed_dim: int = 128
    pos_embed_dim: int = 32
    embed_dim: int = 512
    hidden_size: int = 2048
    num_heads: int = 8
    dropout: float = 0.1
    attention_window_size: int = -1
    max_tokens: int = 1024
    audio_vocab_size: int = 32768 + 3
    phon_vocab_size: int = 1052
    # texto
    text_embed_size: int = 768
    # modelo em si
    num_layers: int = 8
    # para inferencia
    use_cache: bool = False
    # para condicionamento
    boc_token_id = 4096 + 3
    eoc_token_id = 4096 + 3 + 1


class RotaryDecoderBlock(nn.Module):
    def __init__(self, params: DecoderParams):
        super().__init__()

        self.attention = RotaryMultiHeadFlashAttention(
            num_heads=params.num_heads,
            embed_dim=params.embed_dim,
            dropout=params.dropout,
            causal=True,
            window_size=params.attention_window_size,
        )

        self.feed_forward = FeedForwardSwiGLUBlock(
            embed_dim=params.embed_dim,
            hidden_size=params.hidden_size,
            dropout=params.dropout,
        )

        self.norm_1 = nn.LayerNorm(params.embed_dim)
        self.norm_2 = nn.LayerNorm(params.embed_dim)
        self.drop_skip_1 = nn.Dropout(params.dropout)
        self.drop_skip_2 = nn.Dropout(params.dropout)

        if params.use_cache:
            self.cache = TransformerCache(params.max_tokens)
        else:
            self.cache = None

    def forward(self, x, rotary):
        x = self.drop_skip_1(x) + self.attention(x, rotary, self.cache)
        x = self.norm_1(x)
        x = self.feed_forward(x) + self.drop_skip_2(x)
        x = self.norm_2(x)
        return x

    def clear_cache(self):
        if self.cache is not None:
            self.cache.clear_cache()

    def clear_batch_from_cache(self, n: int):
        if self.cache is not None:
            B = self.cache.k.shape[0]
            if B > 1:
                self.cache.k = torch.concat(
                    [self.cache.k[:n], self.cache.k[n + 1 :]], dim=0
                )
                self.cache.v = torch.concat(
                    [self.cache.v[:n], self.cache.v[n + 1 :]], dim=0
                )
            else:
                self.cache.clear_cache()


class FalttenMelDecoderV2(nn.Module):
    """
    [Texto] + [Audio flatten]
    """

    def __init__(self, params: DecoderParams):
        super().__init__()

        self.params = params
        self.audio_vocab_size = params.audio_vocab_size
        self.pos_emb = nn.Embedding(20, params.embed_dim)
        # positional encoding para os tokens
        self.rotary_freqs = precompute_freqs_cis(
            dim=params.embed_dim // params.num_heads,
            end=params.max_tokens,
            theta=20_000,
        )
        # embedding
        # vai ser um embedding diferente pq vou fazer o stack dos mels
        self.codec_embeddings = nn.Embedding(
            params.audio_vocab_size,
            embedding_dim=params.codec_embed_dim,  # params.embed_dim
        )

        # parte do texto
        self.text_embedding = nn.Embedding(
            num_embeddings=params.phon_vocab_size, embedding_dim=params.text_embed_size
        )

        # faz as camadas do decoder
        self.layers = nn.ModuleList()
        for _ in range(params.num_layers):
            self.layers.append(RotaryDecoderBlock(params))

        # projecao do token
        self.last_norm = nn.LayerNorm(params.embed_dim)
        self.proj = nn.Linear(params.embed_dim, params.audio_vocab_size)

        # para inferencia
        self.cond_len = 0
        self.text_len = 0

    def prepare_audio(self, x, pos: int = 0, is_cond: bool = False):
        """
        Faz o embedding e adiciona os embeddings verticais.

        Obs para adicionar os embeddings verticais vamos pular o primeiro token (BOS)
        """
        # x - [B, len]
        B, L = x.shape
        x = self.codec_embeddings(x)  # [B, LEN, EMBED]

        # faz o positional da altura do mel
        if L == 1 and pos > 0 and not self.training:  # estamos fazendo inferencia
            pos_vertical_atual = (
                pos - self.text_len - self.cond_len - 1  # retira BOS
            ) % 20  # precisa descontar o tamanho do texto
            pos_vertical = (
                torch.ones((B, 1), dtype=torch.int, device=x.device)
                * pos_vertical_atual
            )
            # pos_vertical = pos_vertical.int()
        else:
            quant = (L - 1) // 20 + 1
            pos_vertical = (
                torch.arange(20)
                .repeat(quant)[: L - 1]
                .unsqueeze(0)
                .repeat(B, 1)
                .to(x.device)
            )
        pos_emb = self.pos_emb(pos_vertical)
        if L > 1:
            if not is_cond:  # para os tokens gerados soma em tudo
                x[:, 1:] = x[:, 1:] + pos_emb
            else:  # para o condicionamento soma em tudo menos no start e end
                x[:, 1:-1] = x[:, 1:-1] + pos_emb[:, :-1]
        else:
            x = x + pos_emb
        return x

    def prepare_text(self, text_tokens):
        B = text_tokens.shape[0]

        text_embeddings = self.text_embedding(text_tokens)

        return text_embeddings

    def prepare_conditioned(self, c, device):
        """
        Pode ser que o cond ja tenha vindo com os tokens de BOC e EOC
        """
        if c[0, 0] != self.params.boc_token_id:
            c[:, 0] = torch.tensor(
                self.params.boc_token_id,
                dtype=torch.int,
                device=device,
            )
            c[:, -1] = torch.tensor(
                self.params.eoc_token_id,
                dtype=torch.int,
                device=device,
            )
        return c

    def prepare_data(self, x, text_tokens=None, conditioned=None, pos: int = 0):
        # encoding do audio
        x_ = self.prepare_audio(x, pos=pos)

        # encoding do texto
        if text_tokens is not None:
            text_embeddings = self.prepare_text(text_tokens)
            self.text_len = text_embeddings.shape[1]
        else:
            text_embeddings = None

        # por ultimo junta o texto com o audio (se for treino ne)
        if text_embeddings is not None:
            x_ = torch.concat([text_embeddings, x_], dim=1)

        # se tiver audio para servir de condicionamento
        if conditioned is not None:
            # c = self.prepare_conditioned(conditioned, x_.device) # NAO USA DURANTE O TREINAMENTO
            c = self.prepare_audio(conditioned, is_cond=True)
            self.cond_len = c.shape[1]
            x_ = torch.concat([c, x_], dim=1)

        return x_

    def run(self, x, pos=0):
        # separa as frequencias do rotary
        # rotary = self.rotary_freqs[pos : pos + audio_size + LL].to(x.device)
        rotary = self.rotary_freqs[pos : pos + x.shape[1]].to(x.device)
        # agora roda a parada
        for l in self.layers:
            x = l(x, rotary)

        # ultima coisa
        x = self.last_norm(x)  # [B, l // num_mels, embedding]
        return x

    def forward(self, x, text_tokens=None, conditioned=None, pos=0):
        """
        Recebe a entrada "flat" e devolve flat tambem
        """
        # caso tenha passado so um monte de paddings
        if conditioned is not None:
            if conditioned.sum() == 0:
                conditioned = None

        # prepara os dados juntando tudo numa unica matriz
        x_ = self.prepare_data(
            x, text_tokens=text_tokens, conditioned=conditioned, pos=pos
        )
        # roda o decoder maior (ao longo do tempo)
        embed = self.run(x_, pos=pos)
        return embed

    def inference(self, x, text_tokens=None, conditioned=None, pos=0):
        embed = self.forward(x, text_tokens, conditioned=conditioned, pos=pos)
        audio_size = x.shape[1]

        logits = self.proj(embed[:, -audio_size:])
        return logits

    def clear_cache(self):
        for l in self.layers:
            l.clear_cache()
        self.cond_len = 0
        self.text_len = 0

    def clear_batch_from_cache(self, n: int):
        for l in self.layers:
            l.clear_batch_from_cache(n)
