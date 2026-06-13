from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import einops

from src.charylumodels.transformer.attention_blocks import (
    MultiHeadFlashAttention,
    RotaryMultiHeadFlashAttention,
)
from src.charylumodels.transformer.transformer_blocks import (
    FeedForwardSwiGLUBlock,
)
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


def init_weights(m):
    if isinstance(m, nn.Linear):
        torch.nn.init.normal_(m.weight, 0, 0.01)
        m.bias.data.fill_(0.0)
    if isinstance(m, nn.Embedding):
        torch.nn.init.normal_(m.weight, 0, 0.01)


class StandardDecoderBlock(nn.Module):
    def __init__(self, params: DecoderParams):
        super().__init__()

        self.attention = MultiHeadFlashAttention(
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

    def forward(self, x):
        x = self.drop_skip_1(x) + self.attention(x, self.cache)
        x = self.norm_1(x)
        x = self.feed_forward(x) + self.drop_skip_2(x)
        x = self.norm_2(x)
        return x

    def clear_cache(self):
        if self.cache is not None:
            self.cache.clear_cache()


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


class StackedMelDecoderV1(nn.Module):
    """
    Vamos representar os tokens de forma estacada como

    [2, 5673, 98290, 123, 2903] => [[2, 657], [98230, 238784]]

    Para isso o embedding vai ser aplicado tambem a nivel de altura do vetor atraves dos indices

    [
        [0, 1, 2, 3, 4, 5, 6, 7, 8] + vocab_size * 0,
        [0, 1, 2, 3, 4, 5, 6, 7, 8] + vocab_size * 1,
        [0, 1, 2, 3, 4, 5, 6, 7, 8] + vocab_size * 2,
        [0, 1, 2, 3, 4, 5, 6, 7, 8] + vocab_size * 3
    ]

    junto no embedding vai o speaker concatenado.

    Alem disso vamos aplicar o mesmo positional encoding len dos indices nos textos que chegam para ver se
    facilita a interacao mais longa do modelo
    """

    def __init__(self, params: DecoderParams):
        super().__init__()

        self.params = params
        self.audio_vocab_size = params.audio_vocab_size
        # positional encoding para os tokens
        self.rotary_freqs = precompute_freqs_cis(
            dim=params.embed_dim // params.num_heads, end=params.max_tokens
        )
        self.pos_emb_len = nn.Embedding(
            params.max_tokens, embedding_dim=params.pos_embed_dim
        )
        self.pos_emb_height = nn.Embedding(10, embedding_dim=params.pos_embed_dim)
        # embedding
        # vai ser um embedding diferente pq vou fazer o stack dos mels
        self.codec_embeddings = nn.Embedding(
            params.audio_vocab_size,
            embedding_dim=params.codec_embed_dim,  # params.embed_dim
        )

        # precisa de alguma coisa para garantir a dimensao do embedding
        self.codec_embed_correct = nn.Sequential(
            nn.Linear(
                params.codec_embed_dim * 10 + 2 * 10 * params.pos_embed_dim,
                params.codec_embed_dim * 10 + 2 * 10 * params.pos_embed_dim,
            ),
            nn.SiLU(),
            nn.LayerNorm(params.codec_embed_dim * 10 + 2 * 10 * params.pos_embed_dim),
            nn.Linear(
                params.codec_embed_dim * 10 + 2 * 10 * params.pos_embed_dim,
                params.embed_dim,
            ),
            nn.LayerNorm(params.embed_dim),
        )

        # parte do texto
        self.text_embedding = nn.Embedding(
            num_embeddings=params.phon_vocab_size, embedding_dim=params.text_embed_size
        )
        self.text_pos_emb_len = nn.Embedding(
            params.max_tokens, embedding_dim=params.pos_embed_dim
        )
        self.align_text = nn.Sequential(
            nn.Linear(
                params.text_embed_size + params.pos_embed_dim,
                params.text_embed_size + params.pos_embed_dim,
            ),
            nn.SiLU(),
            nn.LayerNorm(params.text_embed_size + params.pos_embed_dim),
            nn.Linear(params.text_embed_size + params.pos_embed_dim, params.embed_dim),
            nn.LayerNorm(params.embed_dim),
        )

        # faz as camadas do decoder
        self.layers = nn.ModuleList()
        for _ in range(params.num_layers):
            self.layers.append(RotaryDecoderBlock(params))

        # projecao do token
        self.last_norm = nn.LayerNorm(params.embed_dim)
        self.projs = nn.ModuleList(
            [nn.Linear(params.embed_dim, params.audio_vocab_size) for _ in range(10)]
        )

    def prepare_audio(self, x, pos):
        # x - [B, len]
        B, L = x.shape

        # faz o stacking do x para agrupar os mels no tempo
        x = x.reshape((B, L // 10, 10))

        # positional encoding
        indices_posicoes_height = (
            torch.arange(x.shape[2])
            .unsqueeze(0)
            .repeat(x.shape[1], 1)
            .unsqueeze(0)
            .repeat(x.shape[0], 1, 1)
            .to(x.device)
        )

        indices_posicoes_len = (
            torch.arange(x.shape[1])
            .unsqueeze(0)
            .repeat(x.shape[2], 1)
            .unsqueeze(0)
            .repeat(x.shape[0], 1, 1)
            .transpose(-1, -2)
            .to(x.device)
        ) + pos

        # embedding
        embedding_len = self.pos_emb_len(indices_posicoes_len)  # [B, LEN // 10, 10, 32]
        embedding_height = self.pos_emb_height(
            indices_posicoes_height
        )  # [B, LEN // 10, 10, 32]
        embedding_phon = self.codec_embeddings(x)  # [B, LEN // 10, 10, EMBED]

        # empilha todo mundo
        x = torch.concat(
            [embedding_phon, embedding_height, embedding_len], dim=-1
        )  # [B, LEN // 10, 10, EMBED + 64]

        x = x.reshape((B, L // 10, -1))  # [B, LEN // 10, 10 * (EMBED + 64)]
        x = self.codec_embed_correct(x)  # [B, LEN // 10, EMBED]
        return x

    def prepare_text(self, text_tokens):
        B = text_tokens.shape[0]

        text_embeddings = self.text_embedding(text_tokens)

        indices_posicoes_texto = (
            torch.arange(text_embeddings.shape[1])
            .unsqueeze(0)
            .repeat(B, 1)
            .to(text_tokens.device)
        )
        pos_texto = self.pos_emb_len(indices_posicoes_texto)
        # ja arruma o texto
        text_embeddings = self.align_text(
            torch.concat([text_embeddings, pos_texto], dim=-1)
        )

        return text_embeddings

    def prepare_conditioned(self, c, device):
        c[:, :10] = torch.tensor(
            [
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
            ],
            dtype=torch.int,
            device=device,
        )
        c[:, -10:] = torch.tensor(
            [
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
            ],
            dtype=torch.int,
            device=device,
        )
        return c

    def forward(self, x, text_tokens=None, y=None, conditioned=None, pos=0):
        """
        Recebe a entrada "flat" e devolve flat tambem
        """
        # style - [B, 64, style_dim]
        # if text_tokens is not None:
        #     LL = text_tokens.shape[1]
        # else:
        #     LL = 0

        # encoding do audio
        x = self.prepare_audio(x, pos)
        audio_size = x.shape[1]  # precisa pro rotary e para label

        # encoding do texto
        if text_tokens is not None:
            text_embeddings = self.prepare_text(text_tokens)
        else:
            text_embeddings = None

        # por ultimo junta o texto com o audio (se for treino ne)
        if text_embeddings is not None:
            x = torch.concat([text_embeddings, x], dim=1)

        # se tiver audio para servir de condicionamento
        if conditioned is not None:
            c = self.prepare_conditioned(conditioned, x.device)
            c = self.prepare_audio(c, pos)
            x = torch.concat([c, x], dim=1)

        # separa as frequencias do rotary
        # rotary = self.rotary_freqs[pos : pos + audio_size + LL].to(x.device)
        rotary = self.rotary_freqs[pos : pos + x.shape[1]].to(x.device)
        # agora roda a parada
        for l in self.layers:
            x = l(x, rotary)

        # ultima coisa
        x = self.last_norm(x)
        # como texto e audio estao juntos eh bom separa antes de fazer as projecoes e loss
        x_audio = x[:, -audio_size:]
        predicted_logits = []
        for cls in self.projs:
            predicted_logits.append(
                cls(x_audio).unsqueeze(0)
            )  # [1, B, LEN, vocab_size]
        # precisa adicionar essa primeira dimensao ai pq o stack nao adiciona sozinho, somaria no batch

        logits = torch.vstack(predicted_logits)  # [10, B, LEN // 10, vocab_size]
        # precisa deixar bonitinho para fazer o flatten
        logits = einops.rearrange(logits, "h b l v -> b (l h) v")

        if y is not None:
            # y = self.reshape_image(y)
            x_logits_flat = logits.reshape((-1, logits.shape[-1]))
            y_flat = y.reshape((-1,))
            loss = F.cross_entropy(x_logits_flat, y_flat, ignore_index=0)
        else:
            loss = None
        return logits, loss

    def clear_cache(self):
        for l in self.layers:
            l.clear_cache()


class StackedMelDecoderV2(nn.Module):
    """
    Vamos representar os tokens de forma estacada como

    [2, 5673, 98290, 123, 2903] => [[2, 657], [98230, 238784]]

    Para isso o embedding vai ser aplicado tambem a nivel de altura do vetor atraves dos indices

    [
        [0, 1, 2, 3, 4, 5, 6, 7, 8] + vocab_size * 0,
        [0, 1, 2, 3, 4, 5, 6, 7, 8] + vocab_size * 1,
        [0, 1, 2, 3, 4, 5, 6, 7, 8] + vocab_size * 2,
        [0, 1, 2, 3, 4, 5, 6, 7, 8] + vocab_size * 3
    ]

    junto no embedding vai o speaker concatenado.

    Alem disso vamos aplicar o mesmo positional encoding len dos indices nos textos que chegam para ver se
    facilita a interacao mais longa do modelo
    """

    def __init__(self, params: DecoderParams):
        super().__init__()

        self.params = params
        self.audio_vocab_size = params.audio_vocab_size
        # positional encoding para os tokens
        self.rotary_freqs = precompute_freqs_cis(
            dim=params.embed_dim // params.num_heads, end=params.max_tokens
        )
        self.pos_emb_height = nn.Embedding(20, embedding_dim=params.pos_embed_dim)
        # embedding
        # vai ser um embedding diferente pq vou fazer o stack dos mels
        self.codec_embeddings = nn.Embedding(
            params.audio_vocab_size,
            embedding_dim=params.codec_embed_dim,  # params.embed_dim
        )

        # precisa de alguma coisa para garantir a dimensao do embedding
        self.codec_embed_correct = nn.Sequential(
            nn.Linear(
                params.codec_embed_dim * 20 + 1 * 20 * params.pos_embed_dim,
                params.codec_embed_dim * 20 + 1 * 20 * params.pos_embed_dim,
            ),
            nn.SiLU(),
            nn.LayerNorm(params.codec_embed_dim * 20 + 1 * 20 * params.pos_embed_dim),
            nn.Linear(
                params.codec_embed_dim * 20 + 1 * 20 * params.pos_embed_dim,
                params.embed_dim,
            ),
            nn.LayerNorm(params.embed_dim),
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
        self.projs = nn.ModuleList(
            [nn.Linear(params.embed_dim, params.audio_vocab_size) for _ in range(20)]
        )

        self.apply(init_weights)

    def prepare_audio(self, x):
        # x - [B, len]
        B, L = x.shape

        # faz o stacking do x para agrupar os mels no tempo
        x = x.reshape((B, L // 20, 20))

        # positional encoding
        indices_posicoes_height = (
            torch.arange(x.shape[2])
            .unsqueeze(0)
            .repeat(x.shape[1], 1)
            .unsqueeze(0)
            .repeat(x.shape[0], 1, 1)
            .to(x.device)
        )

        # embedding
        embedding_height = self.pos_emb_height(
            indices_posicoes_height
        )  # [B, LEN // 10, 10, 32]
        embedding_phon = self.codec_embeddings(x)  # [B, LEN // 10, 10, EMBED]

        # empilha todo mundo
        x = torch.concat(
            [embedding_phon, embedding_height], dim=-1
        )  # [B, LEN // 10, 10, EMBED + 32]

        x = x.reshape((B, L // 20, -1))  # [B, LEN // 10, 10 * (EMBED + 32)]
        x = self.codec_embed_correct(x)  # [B, LEN // 10, EMBED]
        return x

    def prepare_text(self, text_tokens):
        B = text_tokens.shape[0]

        text_embeddings = self.text_embedding(text_tokens)

        return text_embeddings

    def prepare_conditioned(self, c, device):
        c[:, :20] = torch.tensor(
            [
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
            ],
            dtype=torch.int,
            device=device,
        )
        c[:, -20:] = torch.tensor(
            [
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
            ],
            dtype=torch.int,
            device=device,
        )
        return c

    def forward(self, x, text_tokens=None, y=None, conditioned=None, pos=0):
        """
        Recebe a entrada "flat" e devolve flat tambem
        """
        # style - [B, 64, style_dim]
        # if text_tokens is not None:
        #     LL = text_tokens.shape[1]
        # else:
        #     LL = 0

        # encoding do audio
        x = self.prepare_audio(x)
        audio_size = x.shape[1]  # precisa pro rotary e para label

        # encoding do texto
        if text_tokens is not None:
            text_embeddings = self.prepare_text(text_tokens)
        else:
            text_embeddings = None

        # por ultimo junta o texto com o audio (se for treino ne)
        if text_embeddings is not None:
            x = torch.concat([text_embeddings, x], dim=1)

        # se tiver audio para servir de condicionamento
        if conditioned is not None:
            c = self.prepare_conditioned(conditioned, x.device)
            c = self.prepare_audio(c)
            x = torch.concat([c, x], dim=1)

        # separa as frequencias do rotary
        # rotary = self.rotary_freqs[pos : pos + audio_size + LL].to(x.device)
        rotary = self.rotary_freqs[pos : pos + x.shape[1]].to(x.device)
        # agora roda a parada
        for l in self.layers:
            x = l(x, rotary)

        # ultima coisa
        x = self.last_norm(x)
        # como texto e audio estao juntos eh bom separar antes de fazer as projecoes e loss
        x_audio = x[:, -audio_size:]
        predicted_logits = []
        for cls in self.projs:
            predicted_logits.append(
                cls(x_audio).unsqueeze(0)
            )  # [1, B, LEN, vocab_size]
        # precisa adicionar essa primeira dimensao ai pq o stack nao adiciona sozinho, somaria no batch

        logits = torch.vstack(predicted_logits)  # [10, B, LEN // 10, vocab_size]
        # precisa deixar bonitinho para fazer o flatten
        logits = einops.rearrange(logits, "h b l v -> b (l h) v")

        if y is not None:
            # y = self.reshape_image(y)
            x_logits_flat = logits.reshape((-1, logits.shape[-1]))
            y_flat = y.reshape((-1,))
            loss = F.cross_entropy(x_logits_flat, y_flat, ignore_index=0)
        else:
            loss = None
        return logits, loss

    def clear_cache(self):
        for l in self.layers:
            l.clear_cache()


class StackedMelDecoderV3(nn.Module):
    """
    Vamos representar os tokens de forma estacada como

    [2, 5673, 98290, 123, 2903] => [[2, 657], [98230, 238784]]

    Para isso o embedding vai ser aplicado tambem a nivel de altura do vetor atraves dos indices

    [
        [0, 1, 2, 3, 4, 5, 6, 7, 8] + vocab_size * 0,
        [0, 1, 2, 3, 4, 5, 6, 7, 8] + vocab_size * 1,
        [0, 1, 2, 3, 4, 5, 6, 7, 8] + vocab_size * 2,
        [0, 1, 2, 3, 4, 5, 6, 7, 8] + vocab_size * 3
    ]

    junto no embedding vai o speaker concatenado.
    """

    def __init__(self, params: DecoderParams, armel_params: DecoderParams):
        super().__init__()

        self.num_encoded_mels = 20  # quantidade de mels na vertical (encodado)
        self.params = params
        self.audio_vocab_size = params.audio_vocab_size
        # positional encoding para os tokens
        self.rotary_freqs = precompute_freqs_cis(
            dim=params.embed_dim // params.num_heads, end=params.max_tokens
        )
        self.pos_emb_height = nn.Embedding(
            self.num_encoded_mels, embedding_dim=params.pos_embed_dim
        )
        # embedding
        # vai ser um embedding diferente pq vou fazer o stack dos mels
        self.codec_embeddings = nn.Embedding(
            params.audio_vocab_size,
            embedding_dim=params.codec_embed_dim,  # params.embed_dim
        )

        # precisa de alguma coisa para garantir a dimensao do embedding
        self.codec_embed_correct = nn.Sequential(
            nn.Linear(
                params.codec_embed_dim * self.num_encoded_mels
                + 1 * self.num_encoded_mels * params.pos_embed_dim,
                params.codec_embed_dim * self.num_encoded_mels
                + 1 * self.num_encoded_mels * params.pos_embed_dim,
            ),
            nn.SiLU(),
            nn.LayerNorm(
                params.codec_embed_dim * self.num_encoded_mels
                + 1 * self.num_encoded_mels * params.pos_embed_dim
            ),
            nn.Linear(
                params.codec_embed_dim * self.num_encoded_mels
                + 1 * self.num_encoded_mels * params.pos_embed_dim,
                params.embed_dim,
            ),
            nn.LayerNorm(params.embed_dim),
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
        self.proj = ARMelProjection(num_mels=self.num_encoded_mels, params=armel_params)

    def prepare_audio(self, x):
        # x - [B, len]
        B, L = x.shape

        # faz o stacking do x para agrupar os mels no tempo
        x = x.reshape((B, L // self.num_encoded_mels, self.num_encoded_mels))

        # positional encoding
        indices_posicoes_height = (
            torch.arange(x.shape[2])
            .unsqueeze(0)
            .repeat(x.shape[1], 1)
            .unsqueeze(0)
            .repeat(x.shape[0], 1, 1)
            .to(x.device)
        )

        # embedding
        embedding_height = self.pos_emb_height(
            indices_posicoes_height
        )  # [B, LEN // 10, 10, 32]
        embedding_phon = self.codec_embeddings(x)  # [B, LEN // 10, 10, EMBED]

        # empilha todo mundo
        x = torch.concat(
            [embedding_phon, embedding_height], dim=-1
        )  # [B, LEN // 10, 10, EMBED + 32]

        x = x.reshape(
            (B, L // self.num_encoded_mels, -1)
        )  # [B, LEN // 10, 10 * (EMBED + 32)]
        x = self.codec_embed_correct(x)  # [B, LEN // 10, EMBED]
        return x

    def prepare_text(self, text_tokens):
        B = text_tokens.shape[0]

        text_embeddings = self.text_embedding(text_tokens)

        return text_embeddings

    def prepare_conditioned(self, c, device):
        c[:, : self.num_encoded_mels] = torch.tensor(
            [
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
                self.params.boc_token_id,
            ],
            dtype=torch.int,
            device=device,
        )
        c[:, -self.num_encoded_mels :] = torch.tensor(
            [
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
                self.params.eoc_token_id,
            ],
            dtype=torch.int,
            device=device,
        )
        return c

    def prepare_for_stage_1(self, x, text_tokens=None, conditioned=None):
        # encoding do audio
        x_ = self.prepare_audio(x)
        audio_size = x_.shape[1]  # precisa pro rotary e para label

        # encoding do texto
        if text_tokens is not None:
            text_embeddings = self.prepare_text(text_tokens)
        else:
            text_embeddings = None

        # por ultimo junta o texto com o audio (se for treino ne)
        if text_embeddings is not None:
            x_ = torch.concat([text_embeddings, x_], dim=1)

        # se tiver audio para servir de condicionamento
        if conditioned is not None:
            c = self.prepare_conditioned(conditioned, x_.device)
            c = self.prepare_audio(c)
            x_ = torch.concat([c, x_], dim=1)

        return x_

    def run_stage_1(self, x, pos=0):
        # separa as frequencias do rotary
        # rotary = self.rotary_freqs[pos : pos + audio_size + LL].to(x.device)
        rotary = self.rotary_freqs[pos : pos + x.shape[1]].to(x.device)
        # agora roda a parada
        for l in self.layers:
            x = l(x, rotary)

        # ultima coisa
        x = self.last_norm(x)  # [B, l // num_mels, embedding]
        return x

    def forward(self, x, text_tokens=None, y=None, conditioned=None, pos=0):
        """
        Recebe a entrada "flat" e devolve flat tambem
        """
        # prepara os dados juntando tudo numa unica matriz
        x_ = self.prepare_for_stage_1(
            x, text_tokens=text_tokens, conditioned=conditioned
        )
        # roda o decoder maior (ao longo do tempo)
        embed = self.run_stage_1(x_, pos=pos)
        return embed

    def train_step(self, x, text_tokens=None, y=None, conditioned=None, pos=0):
        """
        Recebe a entrada "flat" e devolve flat tambem
        """
        embed = self.forward(x, text_tokens, y, conditioned, pos)

        audio_size = x.shape[1] // self.num_encoded_mels
        # a projecao final vai ser feita de maneira autorregressiva
        logits = self.proj(embed[:, -audio_size:], x)

        if y is not None:
            # y = self.reshape_image(y)
            x_logits_flat = logits.reshape((-1, logits.shape[-1]))
            y_flat = y.reshape((-1,))
            loss = F.cross_entropy(x_logits_flat, y_flat, ignore_index=0)
        else:
            loss = None
        return logits, loss

    def clear_cache(self):
        for l in self.layers:
            l.clear_cache()


class ARMelProjection(nn.Module):
    def __init__(self, num_mels, params: DecoderParams):
        super().__init__()

        self.params = params
        self.num_mels = num_mels
        self.mel_emb = nn.Embedding(self.params.audio_vocab_size, params.embed_dim)

        self.input_proj = nn.Sequential(
            nn.Linear(params.codec_embed_dim, params.embed_dim),
            nn.SiLU(),
            nn.LayerNorm(params.embed_dim),
            nn.Linear(params.embed_dim, params.embed_dim),
            nn.LayerNorm(params.embed_dim),
        )

        # positional encoding para os tokens
        self.rotary_freqs = precompute_freqs_cis(
            dim=params.embed_dim // params.num_heads,
            end=self.num_mels + 1,  # +1 do embedding
        )

        self.layers = nn.ModuleList()
        for _ in range(params.num_layers):
            self.layers.append(RotaryDecoderBlock(params))

        self.norm = nn.LayerNorm(params.embed_dim)
        self.proj = nn.Linear(params.embed_dim, params.audio_vocab_size)

    def forward(self, audio_emb, x_tokens):
        """
        audio_emb - [B, L // num_mels, embed_dim]
        x_tokens - [B, L]
        y_tokens - [B, L]
        """
        # projeta o embedding para ficar desacoplado
        audio_emb = self.input_proj(audio_emb)

        # reshape do x que muda de [B, L] para [B, l, v]
        B, L = x_tokens.shape
        x = x_tokens.reshape((B, L // self.num_mels, self.num_mels))

        x = self.mel_emb(x)  # [B, l, v, embed_dim]
        # reshape do embedding para rodar
        # [B, l, embed] -> [B, l, 1, embed]
        # ja concatena no x
        x = torch.concat(
            [audio_emb.unsqueeze(2), x[:, :, :-1, :]], dim=2
        )  # [b, l, v + 1, embed]
        # o ultimo logit nao importa pq nao vamos preditar nada

        B, L, V, E = x.shape
        # junta l com batch
        x = x.reshape((-1, V, E))

        rotary = self.rotary_freqs[:V].to(x.device)
        for l in self.layers:
            x = l(x, rotary)

        logits = self.proj(self.norm(x))  # [BL, v, vocab_size]

        # retorna os logits ja na ordem correta
        logits = logits.reshape((B, -1, self.params.audio_vocab_size))
        # logits = einops.rearrange(logits, "(b l) m v -> b (l m) v")
        return logits


class FalttenMelDecoder(nn.Module):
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

    def prepare_audio(self, x, pos: int = 0):
        # x - [B, len]
        B, L = x.shape
        x = self.codec_embeddings(x)  # [B, LEN, EMBED]

        # faz o positional da altura do mel
        if L == 1 and pos > 0:  # estamos fazendo inferencia
            pos_vertical_atual = (
                pos - self.text_len - self.cond_len
            ) % 20  # precisa descontar o tamanho do texto
            pos_vertical = (
                torch.ones((B, 1), dtype=torch.int).to(x.device) * pos_vertical_atual
            )
            # pos_vertical = pos_vertical.int()
        else:
            quant = L // 20 + 1
            pos_vertical = (
                torch.arange(20)
                .repeat(quant)[:L]
                .unsqueeze(0)
                .repeat(B, 1)
                .to(x.device)
            )
        pos_emb = self.pos_emb(pos_vertical)
        return x + pos_emb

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
            c = self.prepare_conditioned(conditioned, x_.device)
            c = self.prepare_audio(c)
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

    def forward(self, x, text_tokens=None, y=None, conditioned=None, pos=0):
        """
        Recebe a entrada "flat" e devolve flat tambem
        """
        # prepara os dados juntando tudo numa unica matriz
        x_ = self.prepare_data(
            x, text_tokens=text_tokens, conditioned=conditioned, pos=pos
        )
        # roda o decoder maior (ao longo do tempo)
        embed = self.run(x_, pos=pos)
        return embed

    def train_step(self, x, text_tokens=None, y=None, conditioned=None, pos=0):
        """
        Recebe a entrada "flat" e devolve flat tambem
        """
        embed = self.forward(x, text_tokens, y, conditioned, pos)

        audio_size = x.shape[1]

        logits = self.proj(embed[:, -audio_size:])

        if y is not None:
            # y = self.reshape_image(y)
            x_logits_flat = logits.reshape((-1, logits.shape[-1]))
            y_flat = y.reshape((-1,))
            loss = F.cross_entropy(x_logits_flat, y_flat, ignore_index=0)
        else:
            loss = None
        return logits, loss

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

    def train_step(self, x, text_tokens=None, y=None, conditioned=None, pos=0):
        """
        Recebe a entrada "flat" e devolve flat tambem
        mudei o conditioned para ser uma mascara
        """

        embed = self.forward(x, text_tokens, conditioned, pos)  # mudei o conditioned

        # if conditioned is not None and y is not None:
        #     logits = self.proj(embed)
        #     conditioned = conditioned.reshape((-1,))
        #     indices_loss = conditioned.nonzero()
        #     x_logits_flat = logits.reshape((-1, logits.shape[-1]))[
        #         indices_loss
        #     ].squeeze()
        #     y_flat = y.reshape((-1,))[indices_loss].squeeze()
        #     loss = F.cross_entropy(x_logits_flat, y_flat, ignore_index=0)
        if y is not None:
            audio_size = x.shape[1]
            logits = self.proj(embed[:, -audio_size:])
            # y = self.reshape_image(y)
            x_logits_flat = logits.reshape((-1, logits.shape[-1]))
            y_flat = y.reshape((-1,))
            loss = F.cross_entropy(x_logits_flat, y_flat, ignore_index=0)
        else:
            loss = None
        return logits, loss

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

    def compute_log_probs(self, logits, labels, pad_token_id):
        """
        Calcula a media da probabilidade log
        """

        log_probs = F.log_softmax(logits, dim=-1)
        target_log_probs = log_probs[0, range(labels.shape[1]), labels.reshape((-1,))]

        mask = labels != pad_token_id
        masked_log_probs = target_log_probs[mask.squeeze()]

        mean_log_prob = masked_log_probs.mean()
        return mean_log_prob

    def simpo_loss(self, mlog_prob_w, mlog_prob_n, beta=20.0):
        gamma = 0.25 * beta
        gamma = 0.0
        diff = beta * (mlog_prob_w - mlog_prob_n - gamma)
        loss = -F.logsigmoid(diff)
        return loss

    def simpo_preference_step(
        self, x_w, y_w, x_n, y_n, text_tokens, conditioned, pos=0
    ):
        embed_w = self.forward(x_w, text_tokens, conditioned, pos)
        embed_n = self.forward(x_n, text_tokens, conditioned, pos)

        logits_w = self.proj(embed_w[:, -x_w.shape[1] :])
        logits_n = self.proj(embed_n[:, -x_n.shape[1] :])

        media_pos = self.compute_log_probs(logits_w, y_w, 0)
        media_neg = self.compute_log_probs(logits_n, y_n, 0)

        return self.simpo_loss(media_pos, media_neg), media_pos, media_neg

    def select_logprobs(
        self, logits: torch.Tensor, labels: torch.Tensor, pad_token_id: int
    ) -> torch.Tensor:
        """
        Selects and sums log probabilities for each sequence in the batch,
        ignoring padding tokens.

        Args:
            logits (torch.Tensor): [batch_size, seq_len, vocab_size]
            labels (torch.Tensor): [batch_size, seq_len] or [batch_size, seq_len, 1]
            pad_token_id (int): ID of the padding token

        Returns:
            torch.Tensor: [batch_size] sum of log-probs per sequence
        """
        # Flatten labels if they have a trailing singleton dimension
        if labels.dim() == 3:
            labels = labels.squeeze(-1)  # now [B, L]

        # Compute log-softmax over vocab
        log_probs = F.log_softmax(logits, dim=-1)  # [B, L, V]

        # Gather log-probs of the gold tokens
        # -> [B, L, 1] then squeeze → [B, L]
        token_log_probs = log_probs.gather(dim=2, index=labels.unsqueeze(-1)).squeeze(
            -1
        )

        # Build mask for non-pad tokens
        mask = (labels != pad_token_id).float()  # [B, L]

        # Zero out padding positions
        token_log_probs = token_log_probs * mask

        # Sum over sequence length
        sequence_log_probs = token_log_probs.sum(dim=1)  # [B]
        # retorna a media tambem para acompanhamento
        mean_log_probs = token_log_probs.mean()

        return sequence_log_probs, mean_log_probs

    def dpo_loss(self, slog_prob_w, slog_prob_n, ref_w, ref_n, beta=0.3):
        log_ratio_chosen = slog_prob_w - ref_w
        log_ratio_rejected = slog_prob_n - ref_n

        diff = beta * (log_ratio_chosen - log_ratio_rejected)
        loss = -F.logsigmoid(diff)

        return loss.mean()

    def calculate_log_probs(
        self, audio_tokens, audio_labels, text_tokens, conditioned, pos=0
    ):
        embed = self.forward(audio_tokens, text_tokens, conditioned, pos)
        logits = self.proj(embed[:, -audio_tokens.shape[1] :])
        sum_log_probs, mean_log_probs = self.select_logprobs(logits, audio_labels, 0)
        return sum_log_probs, mean_log_probs

    def dpo_preference_step(
        self, x_w, y_w, x_n, y_n, ref_w, ref_n, text_tokens, conditioned, pos=0
    ):
        sum_pos, mean_pos = self.calculate_log_probs(
            x_w, y_w, text_tokens, conditioned, pos
        )
        sum_neg, mean_neg = self.calculate_log_probs(
            x_n, y_n, text_tokens, conditioned, pos
        )

        return self.dpo_loss(sum_pos, sum_neg, ref_w, ref_n), mean_pos, mean_neg
