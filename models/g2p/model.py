from dataclasses import dataclass

import torch
import torch.nn as nn


from src.g2p_models.models.base_encoder.model import Encoder, ModelArgs as EncoderArgs
from src.g2p_models.models.base_decoder.model import Decoder, ModelArgs as DecoderArgs


@dataclass
class EncDecParams:
    embed_dim: int
    hidden_size: int
    num_heads: int
    dropout: float

    encoder_vocab: int
    encoder_layers: int
    max_encoder_len: int

    decoder_vocab: int
    decoder_layers: int
    max_decoder_len: int


class EncDec(nn.Module):
    def __init__(self, params: EncDecParams, inference: bool = False):
        super().__init__()

        self.is_inference = inference
        self.encoder = Encoder(
            EncoderArgs(
                vocab_size=params.encoder_vocab,
                num_layers=params.encoder_layers,
                embed_dim=params.embed_dim,
                hidden_size=params.hidden_size,
                num_heads=params.num_heads,
                dropout=params.dropout,
                max_seq_len=params.max_encoder_len,
            )
        )

        self.decoder = Decoder(
            DecoderArgs(
                vocab_size=params.decoder_vocab,
                num_layers=params.decoder_layers,
                embed_dim=params.embed_dim,
                hidden_size=params.hidden_size,
                num_heads=params.num_heads,
                dropout=params.dropout,
                max_seq_len=params.max_decoder_len,
                make_cross_attention=True,
                use_cache=inference,
            ),
        )

        self.lm_head = nn.Linear(params.embed_dim, params.decoder_vocab)

        # para inferencia
        self.encoded = None

    def forward(
        self,
        x_enc,
        x_dec,
        y_dec=None,
        index_to_ignore: int = None,
        balanceamento: torch.Tensor = None,
    ):
        encoded = self.encoder(x_enc)

        decoded = self.decoder(x_dec, encoded)
        decoded_logits = self.lm_head(decoded)

        if y_dec is not None:
            assert (
                index_to_ignore is not None
            ), "As index to ignore on loss must be passed"

            B, L, V = decoded_logits.shape
            loss = nn.functional.cross_entropy(
                decoded_logits.reshape((-1, V)),
                y_dec.reshape((-1,)),
                ignore_index=index_to_ignore,
                reduction="none",
            )
            if balanceamento is not None:
                loss = loss * balanceamento
            return loss.mean()
        else:
            return decoded_logits

    def inference(self, x_enc, x_dec, pos):
        if not self.is_inference:
            pos = 0

        if self.encoded is None:
            self.encoded = self.encoder(x_enc)

        decoded = self.decoder(x_dec, self.encoded, pos)
        decoded_logits = self.lm_head(decoded)

        return decoded_logits

    def reset_inference(self):
        self.encoded = None
        self.decoder.reset_cache()
