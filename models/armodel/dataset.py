from typing import List
from pathlib import Path
import random

import torch
from torch.nn.utils.rnn import pad_sequence
import numpy as np
import pandas as pd

from src.PhonTokenizer.tokenizer import PhonTokenizer


def collate_fn_mel(batch):
    mel_xs, mel_ys, phons_tokens = zip(*batch)

    # Padding dos espectrogramas
    mel_xs = pad_sequence(mel_xs, batch_first=True, padding_value=0)
    mel_ys = pad_sequence(mel_ys, batch_first=True, padding_value=0)

    # Phon tokens já vêm com padding fixo de 256 (pode deixar assim por enquanto)
    phons_tokens = torch.stack(phons_tokens)

    return mel_xs, mel_ys, phons_tokens


def pad_sequence_left(sequences, batch_first=True, padding_value=0):
    # Obtém os comprimentos de cada sequência
    lengths = [seq.size(0) for seq in sequences]
    max_len = max(lengths)

    # Verifica se as sequências são unidimensionais
    is_one_dim = sequences[0].dim() == 1

    if batch_first:
        # Define a forma do tensor padded
        if is_one_dim:
            out_shape = (len(sequences), max_len)
        else:
            out_shape = (len(sequences), max_len) + sequences[0].shape[1:]
        padded = sequences[0].new_full(out_shape, padding_value)
        # Copia cada sequência para o final da dimensão de tempo
        for i, seq in enumerate(sequences):
            seq_len = seq.size(0)
            padded[i, max_len - seq_len :] = seq
    else:
        if is_one_dim:
            out_shape = (max_len, len(sequences))
        else:
            out_shape = (max_len, len(sequences)) + sequences[0].shape[1:]
        padded = sequences[0].new_full(out_shape, padding_value)
        for i, seq in enumerate(sequences):
            seq_len = seq.size(0)
            padded[-seq_len:, i] = seq
    return padded


def collate_fn_mel_cond(batch):
    mel_xs, mel_ys, phons_tokens, mel_cond = zip(*batch)

    # Padding dos espectrogramas
    mel_xs = pad_sequence(mel_xs, batch_first=True, padding_value=0)
    mel_ys = pad_sequence(mel_ys, batch_first=True, padding_value=0)
    # cond_mask = pad_sequence(cond_mask, batch_first=True, padding_value=0)

    mel_cond = pad_sequence(mel_cond, batch_first=True, padding_value=0)
    # mel_cond = pad_sequence_left(mel_cond, batch_first=True, padding_value=0)

    # Phon tokens já vêm com padding fixo de 256 (pode deixar assim por enquanto)
    phons_tokens = torch.stack(phons_tokens)

    leng = mel_xs.shape[1] + phons_tokens.shape[1] + mel_cond.shape[1]
    if leng > 8192:
        diff = leng - 8192
        # if mel_cond.shape[1] > mel_x.shape[1]:
        mel_cond = mel_cond[:, :-diff]
        # mel_xs = mel_xs[:, :-diff]
        # mel_ys = mel_ys[:, :-diff]
        # else:
        #     mel_x = mel_x[:-diff]
        #     mel_y = mel_y[:-diff]

    return mel_xs, mel_ys, phons_tokens, mel_cond


def collate_fn_preference_train(batch):
    (
        mel_xs1,
        mel_ys1,
        mel_xs2,
        mel_ys2,
        phons_tokens,
        mel_cond,
        pos_logprob,
        neg_logprob,
    ) = zip(*batch)

    # Padding dos espectrogramas
    mel_xs1 = pad_sequence(mel_xs1, batch_first=True, padding_value=0)
    mel_ys1 = pad_sequence(mel_ys1, batch_first=True, padding_value=0)
    mel_xs2 = pad_sequence(mel_xs2, batch_first=True, padding_value=0)
    mel_ys2 = pad_sequence(mel_ys2, batch_first=True, padding_value=0)
    # cond_mask = pad_sequence(cond_mask, batch_first=True, padding_value=0)

    mel_cond = pad_sequence(mel_cond, batch_first=True, padding_value=0)
    # mel_cond = pad_sequence_left(mel_cond, batch_first=True, padding_value=0)

    # Phon tokens já vêm com padding fixo de 256 (pode deixar assim por enquanto)
    phons_tokens = torch.stack(phons_tokens)
    pos_logprob = torch.stack(pos_logprob)
    neg_logprob = torch.stack(neg_logprob)

    leng = (
        max(mel_xs1.shape[1], mel_xs2.shape[1])
        + phons_tokens.shape[1]
        + mel_cond.shape[1]
    )
    if leng > 8192:
        diff = leng - 8192
        # if mel_cond.shape[1] > mel_x.shape[1]:
        mel_cond = mel_cond[:, :-diff]
        # mel_xs = mel_xs[:, :-diff]
        # mel_ys = mel_ys[:, :-diff]
        # else:
        #     mel_x = mel_x[:-diff]
        #     mel_y = mel_y[:-diff]

    return (
        mel_xs1,
        mel_ys1,
        mel_xs2,
        mel_ys2,
        phons_tokens,
        mel_cond,
        pos_logprob,
        neg_logprob,
    )


def collate_fn_preference_valid(batch):
    phons_tokens, mel_cond, idxs = zip(*batch)

    mel_cond = pad_sequence(mel_cond, batch_first=True, padding_value=0)
    # mel_cond = pad_sequence_left(mel_cond, batch_first=True, padding_value=0)

    # Phon tokens já vêm com padding fixo de 256 (pode deixar assim por enquanto)
    phons_tokens = torch.stack(phons_tokens)
    idxs = torch.stack(idxs)

    return phons_tokens, mel_cond, idxs


class MelBucketBatchSampler(torch.utils.data.Sampler):
    def __init__(
        self, lengths, batch_size, bucket_size=100, shuffle=True, start_batch_idx=0
    ):
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.start_batch_idx = start_batch_idx

        self.sorted_indices = sorted(range(len(lengths)), key=lambda i: lengths[i])
        self.buckets = [
            self.sorted_indices[i : i + bucket_size]
            for i in range(0, len(self.sorted_indices), bucket_size)
        ]

    def __iter__(self):
        batches = []
        if self.shuffle:
            random.shuffle(self.buckets)
        for bucket in self.buckets:
            if self.shuffle:
                random.shuffle(bucket)
            for i in range(0, len(bucket), self.batch_size):
                batches.append(bucket[i : i + self.batch_size])

        # Pula até o batch desejado
        return iter(batches[self.start_batch_idx :])

    def __len__(self):
        return sum(
            (len(bucket) + self.batch_size - 1) // self.batch_size
            for bucket in self.buckets
        )


def create_paths(
    audio_path,
    indices_root_path=Path("/media/luis/BIGGER/datasets/projetos/sgcta_indices"),
):
    save_path = Path(audio_path).parent.stem + "_" + Path(audio_path).stem
    encoded_path = indices_root_path / f"{save_path}.npz"

    return encoded_path


class MelDecoderDataset(torch.utils.data.Dataset):
    """
    Os parametros de filtro foram feitos analisando os notebooks
    racional_tokenizer
    teste_qualidade
    """

    def __init__(
        self,
        metadata_path: str,
        max_mel_tokens: int = 512,
        max_phons_tokens: int = 256,
        split: str = None,
        limit: int = None,
        max_mel_len: int = 2048 + 512,
        min_mel_len: int = 32,
        lang: List[str] = None,
    ):
        self.max_mel_tokens = max_mel_tokens
        self.max_phons_tokens = max_phons_tokens

        self.phon_tokenizer = PhonTokenizer(
            tokenizer_path="/home/luis/projetos/SGCTA/src/PhonTokenizer/tokenizer_v3.json"
        )
        self.phon_tokenizer.load()

        self.metadata = pd.read_parquet(
            metadata_path,
            columns=[
                "split",
                "encoded_indices_path",
                "mel_len",
                "lang",
                "phonemes",
                # "audio_path",
                "cagado",
            ],
        )

        self.metadata = self.metadata[
            (self.metadata.cagado == 0)
            & (self.metadata.mel_len <= max_mel_len)
            & (self.metadata.mel_len > min_mel_len)
        ].reset_index(drop=True)

        if split is not None:
            self.metadata = self.metadata[self.metadata.split == split].reset_index(
                drop=True
            )

        if lang is not None:
            self.metadata = self.metadata[self.metadata.lang.isin(lang)].reset_index(
                drop=True
            )

        if limit is not None:
            # self.metadata = self.metadata.iloc[:limit]
            self.metadata = self.metadata.sample(limit).reset_index(drop=True)

    def __len__(self):
        return len(self.metadata)

    def get_phons_infos(self, idx: int):
        # tokens dos phonemas
        phon = self.metadata.loc[idx, "phonemes"]
        lang = self.metadata.loc[idx, "lang"]
        phon_tokens = np.array(
            self.phon_tokenizer.tokenize(f"<LANG_{lang.upper()}>" + phon)
        ).reshape((-1,))
        phon_tokens = torch.tensor(phon_tokens)

        if phon_tokens.shape[0] > self.max_phons_tokens:
            phon_tokens = phon_tokens[: self.max_phons_tokens]
        elif phon_tokens.shape[0] < self.max_phons_tokens:
            # padding
            diff = self.max_phons_tokens - phon_tokens.shape[0]
            phon_tokens = torch.concat([phon_tokens, torch.zeros((diff,))])

        return phon_tokens.int()

    def get_decoder_indices(self, idx):
        encoded_indices_path = self.metadata.loc[idx, "encoded_indices_path"]
        encoded_indices = np.load(encoded_indices_path).get("arr_0")

        mel_indices = torch.tensor(
            encoded_indices, dtype=torch.int
        )  # [altura, largura] - [10, 64]

        # trata o encoding do mel
        # precisa so adicionar 3 tokens (soma 3) e adicionar padding ou fazer truncation caso necessario
        mel_indices += 3
        # para poder adicionar BOS E EOS o vetor precisa ser flat ja
        mel_indices = mel_indices.transpose(1, 0).reshape((-1,))
        mel_len = mel_indices.shape[0]
        # adiciona BOS e EOS
        # sao 10 pq o decoder trabalha em multiplos de 20
        mel_indices = torch.concat(
            [
                torch.tensor(
                    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                    dtype=torch.int,
                ),
                mel_indices,
            ]
        )
        if mel_len // 10 <= self.max_mel_tokens:
            mel_indices = torch.concat(
                [
                    mel_indices,
                    torch.tensor(
                        [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
                        dtype=torch.int,
                    ),
                ]
            )

        # agora arruma o tamanho dele
        mel_len = mel_indices.shape[0]
        # regra de truncamento
        if (
            mel_len // 20 > self.max_mel_tokens + 1
        ):  # precisa do + 1 para quebrar em x e y depois
            mel_indices = mel_indices[: (self.max_mel_tokens + 1) * 20]
        elif mel_len // 20 < self.max_mel_tokens + 1:
            # adiciona o padding
            diff = (self.max_mel_tokens + 1) * 20 - mel_len
            mel_indices = torch.concat(
                [mel_indices, torch.zeros((diff,), dtype=torch.int)]
            )

        mel_x = mel_indices[:-20]
        mel_y = mel_indices[20:].to(torch.long)
        return mel_x, mel_y

    def __getitem__(self, idx):
        # primeiro a parte para o texto (phonemas)
        phons_tokens = self.get_phons_infos(idx)
        phons_len = phons_tokens.shape[0]
        # agora os indices do decoder
        mel_x, mel_y = self.get_decoder_indices(idx)

        return mel_x, mel_y, phons_tokens


class MelDecoderFinetunningDataset(torch.utils.data.Dataset):
    """
    Os parametros de filtro foram feitos analisando os notebooks
    racional_tokenizer
    teste_qualidade
    """

    def __init__(
        self,
        metadata_path: str,
        max_mel_tokens: int = 256,
        max_phons_tokens: int = 256,
        split: str = None,
        limit: int = None,
        max_mel_len: int = 2048 + 512,
        min_mel_len: int = 32,
        lang: List[str] = None,
        random_conditioning: bool = False,
        speaker_augmentation: bool = False,
    ):
        self.random_conditioning = random_conditioning
        self.max_mel_tokens = max_mel_tokens
        self.max_phons_tokens = max_phons_tokens
        self.speaker_augmentatino = speaker_augmentation

        self.phon_tokenizer = PhonTokenizer(
            tokenizer_path="/home/luis/projetos/SGCTA/src/PhonTokenizer/tokenizer_v2.json"
        )
        self.phon_tokenizer.load()

        self.metadata = pd.read_parquet(
            metadata_path,
            columns=[
                "split",
                "encoded_indices_path",
                "mel_len",
                "proba_quali",
                "lang",
                "phonemes",
                "client_id",
            ],
        )

        # self.metadata = self.metadata[
        #     (self.metadata.proba_quali >= 0.8)
        #     & (self.metadata.mel_len <= max_mel_len)
        #     & (self.metadata.mel_len > min_mel_len)
        # ].reset_index(drop=True)

        if split is not None:
            self.metadata = self.metadata[self.metadata.split == split].reset_index(
                drop=True
            )

        if lang is not None:
            self.metadata = self.metadata[self.metadata.lang.isin(lang)].reset_index(
                drop=True
            )

        # precisa ter apenas pares
        # df_clients = self.metadata.client_id.value_counts().reset_index()
        # df_clients = df_clients[df_clients["count"] > 1].reset_index(drop=True)
        # self.metadata = self.metadata[
        #     self.metadata.client_id.isin(df_clients.client_id.tolist())
        # ].reset_index(drop=True)

        # # nao pode ter demais de um client especifico (ficar muito desbalanceado)
        # novo_df = []
        # groups = self.metadata.groupby("client_id")
        # for c, df in groups:
        #     df = df.sort_values("mel_len", ascending=False).reset_index(drop=True)
        #     if len(df) > 10:  # limitando em 10 mas pegando os que falam mais
        #         df = df.iloc[:10]

        #     novo_df.append(df)
        # self.metadata = pd.concat(novo_df).reset_index(drop=True)

        if limit is not None:
            self.metadata = self.metadata.iloc[:limit]

    def __len__(self):
        return len(self.metadata)

    def get_conditioner(self, idx):
        """
        Pega os indices que vamos usar para condicionar a geracao (do mesmo client).
        Vamos pegar um outro aleatorio ou o proximo do mesmo client (orden pelo idx)
        """

        client_id = self.metadata.loc[idx, "client_id"]
        indexes = self.metadata[self.metadata.client_id == client_id].index.tolist()
        if self.random_conditioning:
            escolhido = indexes[0]
            while escolhido == idx:
                escolhido = np.random.choice(indexes)
        else:
            for escolhido in indexes:
                if escolhido <= idx:
                    continue
                else:
                    break
        return self.get_conditioning_decoder_indices(escolhido)

    def get_phons_infos(self, idx: int):
        # tokens dos phonemas
        phon = self.metadata.loc[idx, "phonemes"]
        lang = self.metadata.loc[idx, "lang"]
        phon_tokens = np.array(
            self.phon_tokenizer.tokenize(f"<LANG_{lang.upper()}>" + phon)
        ).reshape((-1,))
        phon_tokens = torch.tensor(phon_tokens)

        if phon_tokens.shape[0] > self.max_phons_tokens:
            phon_tokens = phon_tokens[: self.max_phons_tokens]
        elif phon_tokens.shape[0] < self.max_phons_tokens:
            # padding
            diff = self.max_phons_tokens - phon_tokens.shape[0]
            phon_tokens = torch.concat([phon_tokens, torch.zeros((diff,))])

        return phon_tokens.int()

    def get_conditioning_decoder_indices(self, idx):
        """
        Pega os indices para fazer o condicionamento.
        A diferenca dele para os indices que devem ser gerados eh que obrigatoriamente,
        no inicio e no final deles, devemos ter o BOS E EOS (padding fica por dentro e nao por fora)
        """
        encoded_indices_path = self.metadata.loc[idx, "encoded_indices_path"]
        encoded_indices = np.load(encoded_indices_path).get("arr_0")

        mel_indices = torch.tensor(
            encoded_indices, dtype=torch.int
        )  # [altura, largura] - [10, 64]

        # trata o encoding do mel
        # precisa so adicionar 3 tokens (soma 3) e adicionar padding ou fazer truncation caso necessario
        # na verdade vamos adicionar 5 tokens [PADDING, BOS, EOS, BOC, EOC] - begin of conditioning e end of conditioning
        mel_indices += 3
        # para poder adicionar BOS E EOS o vetor precisa ser flat ja
        mel_indices = mel_indices.transpose(1, 0).reshape((-1,))
        mel_len = mel_indices.shape[0]
        # adiciona BOS
        # sao 10 pq o decoder trabalha em multiplos de 10
        mel_indices = torch.concat(
            [torch.tensor([1, 1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=torch.int), mel_indices]
        )

        # agora arruma o tamanho dele
        mel_len = mel_indices.shape[0]
        # regra de truncamento
        if mel_len // 10 > self.max_mel_tokens:
            mel_indices = mel_indices[: self.max_mel_tokens * 10]
        elif mel_len // 10 < self.max_mel_tokens:
            # adiciona o padding
            diff = self.max_mel_tokens * 10 - mel_len
            mel_indices = torch.concat(
                [mel_indices, torch.zeros((diff,), dtype=torch.int)]
            )

        # adiciona o EOS
        mel_indices[-10:] = torch.tensor([2, 2, 2, 2, 2, 2, 2, 2, 2, 2])

        return mel_indices

    def get_decoder_indices(self, idx):
        encoded_indices_path = self.metadata.loc[idx, "encoded_indices_path"]
        encoded_indices = np.load(encoded_indices_path).get("arr_0")

        mel_indices = torch.tensor(
            encoded_indices, dtype=torch.int
        )  # [altura, largura] - [10, 64]

        # trata o encoding do mel
        # precisa so adicionar 3 tokens (soma 3) e adicionar padding ou fazer truncation caso necessario
        # na verdade vamos adicionar 5 tokens [PADDING, BOS, EOS, BOC, EOC] - begin of conditioning e end of conditioning
        mel_indices += 3
        # para poder adicionar BOS E EOS o vetor precisa ser flat ja
        mel_indices = mel_indices.transpose(1, 0).reshape((-1,))
        mel_len = mel_indices.shape[0]
        # adiciona BOS e EOS
        # sao 10 pq o decoder trabalha em multiplos de 10
        mel_indices = torch.concat(
            [torch.tensor([1, 1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=torch.int), mel_indices]
        )
        if mel_len // 10 <= self.max_mel_tokens:
            mel_indices = torch.concat(
                [
                    mel_indices,
                    torch.tensor([2, 2, 2, 2, 2, 2, 2, 2, 2, 2], dtype=torch.int),
                ]
            )

        # agora arruma o tamanho dele
        mel_len = mel_indices.shape[0]
        # regra de truncamento
        if (
            mel_len // 10 > self.max_mel_tokens + 1
        ):  # precisa do + 1 para quebrar em x e y depois
            mel_indices = mel_indices[: (self.max_mel_tokens + 1) * 10]
        elif mel_len // 10 < self.max_mel_tokens + 1:
            # adiciona o padding
            diff = (self.max_mel_tokens + 1) * 10 - mel_len
            mel_indices = torch.concat(
                [mel_indices, torch.zeros((diff,), dtype=torch.int)]
            )

        mel_x = mel_indices[:-10]
        mel_y = mel_indices[10:].to(torch.long)
        return mel_x, mel_y

    def __getitem__(self, idx):
        # primeiro a parte para o texto (phonemas)
        phons_tokens = self.get_phons_infos(idx)
        phons_len = phons_tokens.shape[0]
        # agora os indices do decoder
        mel_x, mel_y = self.get_decoder_indices(idx)

        # indices condicionantes do speaker
        mel_cond = self.get_conditioner(idx)

        return mel_x, mel_y, phons_tokens, mel_cond


class FlattenMelDecoderDataset(torch.utils.data.Dataset):
    """
    Os parametros de filtro foram feitos analisando os notebooks
    racional_tokenizer
    teste_qualidade
    """

    def __init__(
        self,
        metadata_path: str,
        max_mel_tokens: int = 8192 - 256,  # 8192 - 256,
        max_phons_tokens: int = 256,
        split: str = None,
        limit: int = None,
        min_mel_tokens: int = 630,  # 1 segundo
        lang: List[str] = None,
        do_pad: bool = True,
    ):
        self.max_mel_tokens = max_mel_tokens
        self.max_phons_tokens = max_phons_tokens
        self.do_pad = do_pad

        self.phon_tokenizer = PhonTokenizer(
            tokenizer_path="/home/luis/projetos/SGCTA/src/PhonTokenizer/tokenizer_v3.json"
        )
        self.phon_tokenizer.load()

        self.metadata = pd.read_parquet(
            metadata_path,
            columns=[
                "split",
                "encoded_indices_path",
                "mel_len",
                "lang",
                "phonemes",
                "cagado",
                "encoded_indices_len",
                # "audio_path",
                # "text",
            ],
        )

        self.metadata = self.metadata[
            (self.metadata.cagado == 0)
            & (self.metadata.encoded_indices_len <= max_mel_tokens)
            & (self.metadata.encoded_indices_len > min_mel_tokens)
        ].reset_index(drop=True)

        if split is not None:
            self.metadata = self.metadata[self.metadata.split == split].reset_index(
                drop=True
            )

        if lang is not None:
            self.metadata = self.metadata[self.metadata.lang.isin(lang)].reset_index(
                drop=True
            )

        if limit is not None:
            # self.metadata = self.metadata.iloc[:limit]
            self.metadata = self.metadata.sample(limit).reset_index(drop=True)

    def __len__(self):
        return len(self.metadata)

    def get_phons_infos(self, idx: int):
        # tokens dos phonemas
        phon = self.metadata.loc[idx, "phonemes"]
        lang = self.metadata.loc[idx, "lang"]
        phon_tokens = np.array(
            self.phon_tokenizer.tokenize(f"<LANG_{lang.upper()}>" + phon)
        ).reshape((-1,))
        phon_tokens = torch.tensor(phon_tokens)

        if phon_tokens.shape[0] > self.max_phons_tokens:
            phon_tokens = phon_tokens[: self.max_phons_tokens]
        elif phon_tokens.shape[0] < self.max_phons_tokens:
            # padding
            diff = self.max_phons_tokens - phon_tokens.shape[0]
            phon_tokens = torch.concat([phon_tokens, torch.zeros((diff,))])

        return phon_tokens.int()

    def get_decoder_indices(self, idx):
        encoded_indices_path = self.metadata.loc[idx, "encoded_indices_path"]
        encoded_indices = np.load(encoded_indices_path).get("arr_0")

        mel_indices = torch.tensor(
            encoded_indices, dtype=torch.int
        )  # [altura, largura] - [10, 64]

        # trata o encoding do mel
        # precisa so adicionar 3 tokens (soma 3) e adicionar padding ou fazer truncation caso necessario
        mel_indices += 3
        # para poder adicionar BOS E EOS o vetor precisa ser flat ja
        mel_indices = mel_indices.transpose(1, 0).reshape((-1,))
        mel_len = mel_indices.shape[0]
        # adiciona BOS e EOS
        # sao 10 pq o decoder trabalha em multiplos de 20
        mel_indices = torch.concat(
            [
                torch.tensor(
                    [1],
                    dtype=torch.int,
                ),
                mel_indices,
                torch.tensor(
                    [2],
                    dtype=torch.int,
                ),
            ]
        )
        # agora arruma o tamanho dele
        mel_len = mel_indices.shape[0]
        # regra de truncamento
        if (
            mel_len > self.max_mel_tokens + 1
        ):  # precisa do + 1 para quebrar em x e y depois
            mel_indices = mel_indices[: self.max_mel_tokens + 1]
        elif mel_len < self.max_mel_tokens + 1 and self.do_pad:
            # adiciona o padding
            diff = self.max_mel_tokens + 1 - mel_len
            mel_indices = torch.concat(
                [mel_indices, torch.zeros((diff,), dtype=torch.int)]
            )

        mel_x = mel_indices[:-1]
        mel_y = mel_indices[1:].to(torch.long)
        return mel_x, mel_y

    def __getitem__(self, idx):
        # primeiro a parte para o texto (phonemas)
        phons_tokens = self.get_phons_infos(idx)
        phons_len = phons_tokens.shape[0]
        # agora os indices do decoder
        mel_x, mel_y = self.get_decoder_indices(idx)

        return mel_x, mel_y, phons_tokens


class FlattenInferenceMelDecoderDataset(torch.utils.data.Dataset):
    """
    Os parametros de filtro foram feitos analisando os notebooks
    racional_tokenizer
    teste_qualidade
    """

    def __init__(
        self,
        metadata_path: str,
        max_mel_tokens: int = 8192 - 256,
        max_phons_tokens: int = 256,
        split: str = None,
        limit: int = None,
        min_mel_tokens: int = 630,
        lang: List[str] = None,
    ):
        self.max_mel_tokens = max_mel_tokens
        self.max_phons_tokens = max_phons_tokens

        self.phon_tokenizer = PhonTokenizer(
            tokenizer_path="/home/luis/projetos/SGCTA/src/PhonTokenizer/tokenizer_v3.json"
        )
        self.phon_tokenizer.load()

        self.metadata = pd.read_parquet(
            metadata_path,
            columns=[
                "split",
                "encoded_indices_path",
                "mel_len",
                "lang",
                "phonemes",
                "cagado",
                "audio_path",
                "text",
                "encoded_indices_len",
            ],
        )

        self.metadata = self.metadata[
            (self.metadata.cagado == 0)
            & (self.metadata.encoded_indices_len <= max_mel_tokens)
            & (self.metadata.encoded_indices_len > min_mel_tokens)
        ].reset_index(drop=True)

        if split is not None:
            self.metadata = self.metadata[self.metadata.split == split].reset_index(
                drop=True
            )

        if lang is not None:
            self.metadata = self.metadata[self.metadata.lang.isin(lang)].reset_index(
                drop=True
            )

        if limit is not None:
            self.metadata = self.metadata.iloc[:limit]

    def __len__(self):
        return len(self.metadata)

    def get_phons_infos(self, idx: int):
        # tokens dos phonemas
        phon = self.metadata.loc[idx, "phonemes"]
        lang = self.metadata.loc[idx, "lang"]
        phon_tokens = np.array(
            self.phon_tokenizer.tokenize(f"<LANG_{lang.upper()}>" + phon)
        ).reshape((-1,))
        phon_tokens = torch.tensor(phon_tokens)

        return phon_tokens.int()

    def get_decoder_indices(self, idx):
        encoded_indices_path = self.metadata.loc[idx, "encoded_indices_path"]
        encoded_indices = np.load(encoded_indices_path).get("arr_0")

        mel_indices = torch.tensor(
            encoded_indices, dtype=torch.int
        )  # [altura, largura] - [10, 64]

        # trata o encoding do mel
        # precisa so adicionar 3 tokens (soma 3) e adicionar padding ou fazer truncation caso necessario
        mel_indices += 3
        # para poder adicionar BOS E EOS o vetor precisa ser flat ja
        mel_indices = mel_indices.transpose(1, 0).reshape((-1,))
        mel_len = mel_indices.shape[0]
        # adiciona BOS e EOS
        # sao 10 pq o decoder trabalha em multiplos de 20
        mel_indices = torch.concat(
            [
                torch.tensor(
                    [1],
                    dtype=torch.int,
                ),
                mel_indices,
            ]
        )
        if mel_len <= self.max_mel_tokens:
            mel_indices = torch.concat(
                [
                    mel_indices,
                    torch.tensor(
                        [2],
                        dtype=torch.int,
                    ),
                ]
            )

        mel_x = mel_indices[:-1]
        mel_y = mel_indices[1:].to(torch.long)
        return mel_x, mel_y

    def __getitem__(self, idx):
        print(self.metadata.loc[idx, "text"])
        # primeiro a parte para o texto (phonemas)
        phons_tokens = self.get_phons_infos(idx)
        phons_len = phons_tokens.shape[0]
        # agora os indices do decoder
        mel_x, mel_y = self.get_decoder_indices(idx)

        return mel_x, mel_y, phons_tokens


class FlattenDecoderFinetunningDataset(torch.utils.data.Dataset):
    """
    Os parametros de filtro foram feitos analisando os notebooks
    racional_tokenizer
    teste_qualidade
    """

    def __init__(
        self,
        metadata_path: str,
        max_mel_tokens: int = (8192 - 256) // 2,  # either cond or gen
        max_phons_tokens: int = 256,
        max_total_len: int = 8192,
        split: str = None,
        limit: int = None,
        lang: List[str] = None,
        random_conditioning: bool = False,
        speaker_augmentation: bool = False,
    ):
        self.random_conditioning = random_conditioning
        self.max_mel_tokens = max_mel_tokens
        self.max_phons_tokens = max_phons_tokens
        self.speaker_augmentatino = speaker_augmentation
        self.max_total_len = max_total_len

        self.phon_tokenizer = PhonTokenizer(
            tokenizer_path="/home/luis/projetos/SGCTA/src/PhonTokenizer/tokenizer_v3.json"
        )
        self.phon_tokenizer.load()

        self.metadata = pd.read_parquet(
            metadata_path,
            columns=[
                "split",
                "encoded_indices_path",
                "mel_len",
                "lang",
                "phonemes",
                "client_id",
                "encoded_indices_len",
                "audio_path",
            ],
        )

        if split is not None:
            self.metadata = self.metadata[self.metadata.split == split].reset_index(
                drop=True
            )

        if lang is not None:
            self.metadata = self.metadata[self.metadata.lang.isin(lang)].reset_index(
                drop=True
            )

        if limit is not None:
            self.metadata = self.metadata.iloc[:limit]

    def __len__(self):
        return len(self.metadata)

    def get_conditioner(self, idx):
        """
        Pega os indices que vamos usar para condicionar a geracao (do mesmo client).
        Vamos pegar um outro aleatorio ou o proximo do mesmo client (orden pelo idx)
        """

        client_id = self.metadata.loc[idx, "client_id"]
        indexes = self.metadata[self.metadata.client_id == client_id].index.tolist()
        if self.random_conditioning:
            escolhido = idx
            while escolhido == idx:
                escolhido = np.random.choice(indexes)
        else:
            encontrou = False
            for escolhido in indexes:
                if escolhido <= idx:
                    continue
                else:
                    encontrou = True
                    break
            if not encontrou:  # edge case quando o indice for o ultimo do speaker
                escolhido = indexes[0]
        return self.get_conditioning_decoder_indices(escolhido)

    def get_phons_infos(self, idx: int):
        # tokens dos phonemas
        phon = self.metadata.loc[idx, "phonemes"]
        lang = self.metadata.loc[idx, "lang"]
        phon_tokens = np.array(
            self.phon_tokenizer.tokenize(f"<LANG_{lang.upper()}>" + phon)
        ).reshape((-1,))
        phon_tokens = torch.tensor(phon_tokens)

        if phon_tokens.shape[0] > self.max_phons_tokens:
            phon_tokens = phon_tokens[: self.max_phons_tokens]
        elif phon_tokens.shape[0] < self.max_phons_tokens:
            # padding
            diff = self.max_phons_tokens - phon_tokens.shape[0]
            phon_tokens = torch.concat([phon_tokens, torch.zeros((diff,))])

        return phon_tokens.int()

    def get_conditioning_decoder_indices(self, idx):
        """
        Pega os indices para fazer o condicionamento.
        A diferenca dele para os indices que devem ser gerados eh que obrigatoriamente,
        no inicio e no final deles, devemos ter o BOS E EOS (padding fica por dentro e nao por fora)
        """
        encoded_indices_path = self.metadata.loc[idx, "encoded_indices_path"]
        encoded_indices = np.load(encoded_indices_path).get("arr_0")

        mel_indices = torch.tensor(
            encoded_indices, dtype=torch.int
        )  # [altura, largura] - [10, 64]

        # trata o encoding do mel
        # precisa so adicionar 3 tokens (soma 3) e adicionar padding ou fazer truncation caso necessario
        # na verdade vamos adicionar 5 tokens [PADDING, BOS, EOS, BOC, EOC] - begin of conditioning e end of conditioning
        mel_indices += 3
        # para poder adicionar BOS E EOS o vetor precisa ser flat ja
        mel_indices = mel_indices.transpose(1, 0).reshape((-1,))
        mel_len = mel_indices.shape[0]
        # adiciona BOS E EOS
        mel_indices = torch.concat(
            [
                torch.tensor([4096 + 3], dtype=torch.int),
                mel_indices,
                torch.tensor([4096 + 3 + 1], dtype=torch.int),
            ]
        )

        # agora arruma o tamanho dele
        mel_len = mel_indices.shape[0]
        # regra de truncamento
        if mel_len > self.max_mel_tokens:
            mel_indices = mel_indices[: self.max_mel_tokens]
            # adiciona o EOS OBRIGATORIAMENTE
            mel_indices[-1] = 4096 + 3 + 1
        elif mel_len < self.max_mel_tokens:
            # adiciona o padding
            diff = self.max_mel_tokens - mel_len
            mel_indices = torch.concat(
                [mel_indices, torch.zeros((diff,), dtype=torch.int)]
            )

        return mel_indices

    def get_decoder_indices(self, idx, phons_len: int, cond_len: int):
        encoded_indices_path = self.metadata.loc[idx, "encoded_indices_path"]
        encoded_indices = np.load(encoded_indices_path).get("arr_0")

        mel_indices = torch.tensor(
            encoded_indices, dtype=torch.int
        )  # [altura, largura] - [10, 64]

        # trata o encoding do mel
        # precisa so adicionar 3 tokens (soma 3) e adicionar padding ou fazer truncation caso necessario
        # na verdade vamos adicionar 5 tokens [PADDING, BOS, EOS, BOC, EOC] - begin of conditioning e end of conditioning
        mel_indices += 3
        # para poder adicionar BOS E EOS o vetor precisa ser flat ja
        mel_indices = mel_indices.transpose(1, 0).reshape((-1,))
        mel_len = mel_indices.shape[0]
        # adiciona BOS e EOS
        mel_indices = torch.concat(
            [
                torch.tensor([1], dtype=torch.int),
                mel_indices,
                torch.tensor([2], dtype=torch.int),
            ]
        )

        # agora arruma o tamanho dele
        mel_len = mel_indices.shape[0]
        tamanho_total = mel_len + phons_len + cond_len
        # regra de truncamento
        if (
            tamanho_total > self.max_total_len + 1
        ):  # precisa do + 1 para quebrar em x e y depois
            retira = tamanho_total - (self.max_total_len + 1)
            mel_indices = mel_indices[:-retira]
        elif tamanho_total < self.max_total_len + 1:
            # adiciona o padding
            diff = self.max_total_len + 1 - tamanho_total
            mel_indices = torch.concat(
                [mel_indices, torch.zeros((diff,), dtype=torch.int)]
            )

        mel_x = mel_indices[:-1]
        mel_y = mel_indices[1:].to(torch.long)
        return mel_x, mel_y

    def __getitem__(self, idx):
        # primeiro a parte para o texto (phonemas)
        phons_tokens = self.get_phons_infos(idx)
        phons_len = phons_tokens.shape[0]
        # indices condicionantes do speaker
        mel_cond = self.get_conditioner(idx)
        cond_len = mel_cond.shape[0]
        # agora os indices do decoder
        mel_x, mel_y = self.get_decoder_indices(idx, phons_len, cond_len)

        assert mel_x.shape[0] + phons_len + cond_len == self.max_total_len

        # precisa deixar os tamanhos de todos padronizados
        # diff_cond = 4096 - cond_len
        # mel_cond = torch.concat([mel_cond, torch.zeros((diff_cond,))])

        # diff_phon = 512 - phons_len
        # phons_tokens = torch.concat([phons_tokens, torch.zeros((diff_phon,))])

        # diff_xy = 4096 - mel_x.shape[0]
        # mel_x = torch.concat([mel_x, torch.zeros((diff_xy,))])
        # mel_y = torch.concat([mel_x, torch.zeros((diff_xy,))])
        return mel_x, mel_y, phons_tokens, mel_cond


class FlattenDecoderFinetunningSimialrityDataset(torch.utils.data.Dataset):
    """
    Os parametros de filtro foram feitos analisando os notebooks
    racional_tokenizer
    teste_qualidade
    """

    def __init__(
        self,
        metadata_path: str,
        max_mel_tokens: int = (8192 - 256) // 2,  # either cond or gen
        max_phons_tokens: int = 256,
        max_total_len: int = 8192,
        split: str = None,
        limit: int = None,
        lang: List[str] = None,
        random_conditioning: bool = False,
        speaker_augmentation: bool = False,
        do_pad: bool = True,
    ):
        self.random_conditioning = random_conditioning
        self.max_mel_tokens = max_mel_tokens
        self.max_phons_tokens = max_phons_tokens
        self.speaker_augmentatino = speaker_augmentation
        self.max_total_len = max_total_len
        self.do_pad = do_pad

        self.phon_tokenizer = PhonTokenizer(
            tokenizer_path="/home/luis/projetos/SGCTA/src/PhonTokenizer/tokenizer_v3.json"
        )
        self.phon_tokenizer.load()

        self.metadata = pd.read_parquet(
            metadata_path,
            columns=[
                "split_1",
                "encoded_indices_path_1",
                "encoded_indices_path_2",
                "lang_2",
                "phonemes_2",
                "cond_gen_len",
                "encoded_indices_len_1",
                "encoded_indices_len_2",
            ],
        )

        if split is not None:
            self.metadata = self.metadata[self.metadata.split_1 == split].reset_index(
                drop=True
            )

        if lang is not None:
            self.metadata = self.metadata[self.metadata.lang_2.isin(lang)].reset_index(
                drop=True
            )

        if limit is not None:
            # self.metadata = self.metadata.iloc[:limit]
            self.metadata = pd.concat(
                [
                    self.metadata[self.metadata.lang_2 == l].sample(
                        min(limit, len(self.metadata[self.metadata.lang_2 == l])),
                        replace=False,
                        random_state=60,
                    )
                    for l in self.metadata.lang_2.unique()
                ]
            ).reset_index(drop=True)

    def __len__(self):
        return len(self.metadata)

    def get_phons_infos(self, idx: int):
        # tokens dos phonemas
        phon = self.metadata.loc[idx, "phonemes_2"]
        lang = self.metadata.loc[idx, "lang_2"]
        phon_tokens = np.array(
            self.phon_tokenizer.tokenize(f"<LANG_{lang.upper()}>" + phon)
        ).reshape((-1,))
        phon_tokens = torch.tensor(phon_tokens)

        if phon_tokens.shape[0] > self.max_phons_tokens:
            phon_tokens = phon_tokens[: self.max_phons_tokens]
        elif phon_tokens.shape[0] < self.max_phons_tokens:
            # padding
            diff = self.max_phons_tokens - phon_tokens.shape[0]
            phon_tokens = torch.concat([phon_tokens, torch.zeros((diff,))])

        return phon_tokens.int()

    def get_conditioning_decoder_indices(self, idx):
        """
        Pega os indices para fazer o condicionamento.
        A diferenca dele para os indices que devem ser gerados eh que obrigatoriamente,
        no inicio e no final deles, devemos ter o BOS E EOS (padding fica por dentro e nao por fora)
        """
        encoded_indices_path = self.metadata.loc[idx, "encoded_indices_path_1"]
        if encoded_indices_path == "":  # pode nao ter
            return torch.zeros((1,)).int()

        encoded_indices = np.load(encoded_indices_path).get("arr_0")

        mel_indices = torch.tensor(
            encoded_indices, dtype=torch.int
        )  # [altura, largura] - [10, 64]

        # trata o encoding do mel
        # precisa so adicionar 3 tokens (soma 3) e adicionar padding ou fazer truncation caso necessario
        # na verdade vamos adicionar 5 tokens [PADDING, BOS, EOS, BOC, EOC] - begin of conditioning e end of conditioning
        mel_indices += 3
        # para poder adicionar BOS E EOS o vetor precisa ser flat ja
        mel_indices = mel_indices.transpose(1, 0).reshape((-1,))
        mel_len = mel_indices.shape[0]
        # adiciona BOS E EOS
        mel_indices = torch.concat(
            [
                torch.tensor([4096 + 3], dtype=torch.int),
                mel_indices,
                torch.tensor([4096 + 3 + 1], dtype=torch.int),
            ]
        )

        # agora arruma o tamanho dele
        mel_len = mel_indices.shape[0]
        # regra de truncamento
        if mel_len > self.max_mel_tokens:  # com a base v5 nao precisa
            mel_indices = mel_indices[: self.max_mel_tokens]
            # adiciona o EOS OBRIGATORIAMENTE
            mel_indices[-1] = 4096 + 3 + 1
        elif mel_len < self.max_mel_tokens and self.do_pad:
            # adiciona o padding
            diff = self.max_mel_tokens - mel_len
            mel_indices = torch.concat(
                [mel_indices, torch.zeros((diff,), dtype=torch.int)]
            )

        return mel_indices

    def get_decoder_indices(self, idx, phons_len: int, cond_len: int):
        encoded_indices_path = self.metadata.loc[idx, "encoded_indices_path_2"]
        encoded_indices = np.load(encoded_indices_path).get("arr_0")

        mel_indices = torch.tensor(
            encoded_indices, dtype=torch.int
        )  # [altura, largura] - [10, 64]

        # trata o encoding do mel
        # precisa so adicionar 3 tokens (soma 3) e adicionar padding ou fazer truncation caso necessario
        # na verdade vamos adicionar 5 tokens [PADDING, BOS, EOS, BOC, EOC] - begin of conditioning e end of conditioning
        mel_indices += 3
        # para poder adicionar BOS E EOS o vetor precisa ser flat ja
        mel_indices = mel_indices.transpose(1, 0).reshape((-1,))
        mel_len = mel_indices.shape[0]
        # adiciona BOS e EOS
        mel_indices = torch.concat(
            [
                torch.tensor([1], dtype=torch.int),
                mel_indices,
                torch.tensor([2], dtype=torch.int),
            ]
        )

        # agora arruma o tamanho dele
        mel_len = mel_indices.shape[0]
        limite = 8192 - 256 - cond_len
        # tamanho_total = mel_len + phons_len + cond_len
        # regra de truncamento
        if (
            # tamanho_total > self.max_total_len + 1
            mel_len
            > limite  # com a base v5 nao precisa
        ):  # precisa do + 1 para quebrar em x e y depois
            retira = mel_len - (limite + 1)
            mel_indices = mel_indices[:-retira]
        elif mel_len < limite + 1 and self.do_pad:
            # adiciona o padding
            diff = limite + 1 - mel_len
            mel_indices = torch.concat(
                [mel_indices, torch.zeros((diff,), dtype=torch.int)]
            )

        mel_x = mel_indices[:-1]
        mel_y = mel_indices[1:].to(torch.long)
        return mel_x, mel_y

    def __getitem__(self, idx):
        # primeiro a parte para o texto (phonemas)
        phons_tokens = self.get_phons_infos(idx)
        phons_len = phons_tokens.shape[0]
        # indices condicionantes do speaker
        mel_cond = self.get_conditioning_decoder_indices(idx)
        cond_len = mel_cond.shape[0]
        # agora os indices do decoder
        mel_x, mel_y = self.get_decoder_indices(idx, phons_len, cond_len)
        # assert mel_x.shape[0] + phons_len + cond_len == self.max_total_len

        return mel_x, mel_y, phons_tokens, mel_cond


class FlattenDecoderFinetunningSimialrityDatasetV2(torch.utils.data.Dataset):
    """
    Para fazer o finetunning do caso continuo
    [LANG BOT T T T EOT LANG BOT T T T EOT BOA A A A A A A EOA]
    dois textos + dois audios em sequencia
    """

    def __init__(
        self,
        metadata_path: str,
        max_mel_tokens: int = (8192 - 256) // 2,  # either cond or gen
        max_phons_tokens: int = 512,  # 99% do dataset
        max_total_len: int = 8192,
        split: List[str] = None,
        limit: int = None,
        lang: List[str] = None,
        random_conditioning: bool = False,
        speaker_augmentation: bool = False,
        do_pad: bool = True,
    ):
        self.random_conditioning = random_conditioning
        self.max_mel_tokens = max_mel_tokens
        self.max_phons_tokens = max_phons_tokens
        self.speaker_augmentatino = speaker_augmentation
        self.max_total_len = max_total_len
        self.do_pad = do_pad

        self.tokenizer = PhonTokenizer(
            tokenizer_path="/home/luis/projetos/SGCTA/src/PhonTokenizer/tokenizer_v3.json"
        )
        self.phon_tokenizer.load()

        self.metadata = pd.read_parquet(
            metadata_path,
            columns=[
                "split_1",
                "encoded_indices_path_1",
                "encoded_indices_path_2",
                "lang_1",
                "lang_2",
                "phonemes_1",
                "phonemes_2",
                "cond_gen_len",
                "num_phon_tokens_1",
                "num_phon_tokens_2",
            ],
        )

        self.metadata = self.metadata[
            self.metadata.num_phon_tokens_1 + self.metadata.num_phon_tokens_2
            <= max_phons_tokens
        ].reset_index(drop=True)

        if split is not None:
            self.metadata = self.metadata[
                self.metadata.split_1.isin(split)
            ].reset_index(drop=True)

        if lang is not None:
            self.metadata = self.metadata[self.metadata.lang_2.isin(lang)].reset_index(
                drop=True
            )

        if limit is not None:
            novo = []
            for _, l in self.metadata.groupby("lang_1"):
                novo.append(l.iloc[:limit])
            # self.metadata = self.metadata.iloc[:limit]
            # self.metadata = self.metadata.sample(limit, replace=False).reset_index(
            #     drop=True
            # )
            self.metadata = pd.concat(novo).reset_index(drop=True)

    def __len__(self):
        return len(self.metadata)

    def get_phons_infos(self, idx: int):
        # tokens dos phonemas de condicioanmento
        phon = self.metadata.loc[idx, "phonemes_1"]
        # para ter uma continuacao mais fluida
        if phon[-1] not in ["."]:
            phon += "... "
        else:
            phon += ".. "

        lang = self.metadata.loc[idx, "lang_1"]
        phon_tokens = np.array(
            self.phon_tokenizer.tokenize(f"<LANG_{lang.upper()}>" + phon)
        ).reshape((-1,))
        phon_tokens_1 = torch.tensor(phon_tokens)
        # vou retirar do condicionamento o token de lingua e o END
        phon_tokens_1 = phon_tokens_1[1:-1]
        # so o token de END
        # phon_tokens_1 = phon_tokens_1[:-1]

        # tokens dos phonemas para geracao
        phon = self.metadata.loc[idx, "phonemes_2"]
        lang = self.metadata.loc[idx, "lang_2"]
        phon_tokens = np.array(
            self.phon_tokenizer.tokenize(f"<LANG_{lang.upper()}>" + phon)
        ).reshape((-1,))
        phon_tokens_2 = torch.tensor(phon_tokens)
        # para a geracao vamos manter o token de lingua (tira o BEGIN)
        phon_tokens_2 = torch.concat([phon_tokens_2[:1], phon_tokens_2[2:]])

        # agora junta
        phon_tokens = torch.concat([phon_tokens_1, phon_tokens_2])

        if phon_tokens.shape[0] > self.max_phons_tokens:
            phon_tokens = phon_tokens[: self.max_phons_tokens]
            # precisa ter um final
            phon_tokens[-1] = 9  # EOS
        elif phon_tokens.shape[0] < self.max_phons_tokens:
            # padding
            diff = self.max_phons_tokens - phon_tokens.shape[0]
            phon_tokens = torch.concat([phon_tokens, torch.zeros((diff,))])

        return phon_tokens.int()

    def get_conditioning_decoder_indices(self, idx):
        """
        Pega os indices para fazer o condicionamento.
        A diferenca dele para os indices que devem ser gerados eh que obrigatoriamente,
        no inicio e no final deles, devemos ter o BOS E EOS (padding fica por dentro e nao por fora)
        """
        encoded_indices_path = self.metadata.loc[idx, "encoded_indices_path_1"]
        encoded_indices = np.load(encoded_indices_path).get("arr_0")

        mel_indices = torch.tensor(
            encoded_indices, dtype=torch.int
        )  # [altura, largura] - [10, 64]

        # trata o encoding do mel
        # precisa so adicionar 3 tokens (soma 3) e adicionar padding ou fazer truncation caso necessario
        mel_indices += 3
        # para poder adicionar BOS E EOS o vetor precisa ser flat ja
        mel_indices = mel_indices.transpose(1, 0).reshape((-1,))
        mel_len = mel_indices.shape[0]
        # adiciona BOS E EOS
        mel_indices = torch.concat(
            [
                torch.tensor(
                    [1], dtype=torch.int
                ),  # adiciona so begin pq o end vai ficar na parte de geracao
                mel_indices,
            ]
        )

        # agora arruma o tamanho dele
        mel_len = mel_indices.shape[0]
        # regra de truncamento
        if mel_len > self.max_mel_tokens:
            mel_indices = mel_indices[: self.max_mel_tokens]
        elif mel_len < self.max_mel_tokens and self.do_pad:
            # adiciona o padding
            diff = self.max_mel_tokens - mel_len
            mel_indices = torch.concat(
                [mel_indices, torch.zeros((diff,), dtype=torch.int)]
            )

        return mel_indices

    def get_decoder_indices(self, idx, phons_len: int, cond_len: int):
        encoded_indices_path = self.metadata.loc[idx, "encoded_indices_path_2"]
        encoded_indices = np.load(encoded_indices_path).get("arr_0")

        mel_indices = torch.tensor(
            encoded_indices, dtype=torch.int
        )  # [altura, largura] - [10, 64]

        # trata o encoding do mel
        # precisa so adicionar 3 tokens (soma 3) e adicionar padding ou fazer truncation caso necessario
        mel_indices += 3
        # para poder adicionar BOS E EOS o vetor precisa ser flat ja
        mel_indices = mel_indices.transpose(1, 0).reshape((-1,))
        mel_len = mel_indices.shape[0]
        # adiciona BOS e EOS
        mel_indices = torch.concat(
            [
                mel_indices,
                torch.tensor(
                    [2], dtype=torch.int
                ),  # adiciona so o end pq o begin ficou no condicionamento
            ]
        )

        # agora arruma o tamanho dele
        mel_len = mel_indices.shape[0]
        # regra de truncamento
        if mel_len > self.max_total_len:  # precisa do + 1 para quebrar em x e y depois
            retira = mel_len - self.max_total_len
            mel_indices = mel_indices[:-retira]
        elif mel_len < self.max_total_len and self.do_pad:
            # adiciona o padding
            diff = self.max_total_len - mel_len
            mel_indices = torch.concat(
                [mel_indices, torch.zeros((diff,), dtype=torch.int)]
            )

        return mel_indices

    def __getitem__(self, idx):
        # primeiro a parte para o texto (phonemas)
        phons_tokens = self.get_phons_infos(idx)
        phons_len = phons_tokens.shape[0]
        # indices condicionantes do speaker
        mel_cond = self.get_conditioning_decoder_indices(idx)
        cond_len = mel_cond.shape[0]
        # agora os indices do decoder
        mel_gen = self.get_decoder_indices(idx, phons_len, cond_len)

        cond_mask = torch.concat(
            [torch.zeros_like(mel_cond), torch.ones_like(mel_gen)]
        )[:-1]

        mel_full = torch.concat([mel_cond, mel_gen])
        mel_x = mel_full[:-1]
        mel_y = mel_full[1:].long()

        return (
            mel_x,
            mel_y,
            phons_tokens,
            cond_mask.int(),
        )


class FlattenDecoderPreferenceDataset(torch.utils.data.Dataset):
    """
    Os parametros de filtro foram feitos analisando os notebooks
    racional_tokenizer
    teste_qualidade
    """

    def __init__(
        self,
        metadata_path: str,
        max_mel_tokens: int = (8192 - 256) // 2,  # either cond or gen
        max_phons_tokens: int = 256,
        max_total_len: int = 8192,
        split: str = None,
        limit: int = None,
        lang: List[str] = None,
        random_conditioning: bool = False,
        speaker_augmentation: bool = False,
        do_pad: bool = True,
    ):
        self.random_conditioning = random_conditioning
        self.max_mel_tokens = max_mel_tokens
        self.max_phons_tokens = max_phons_tokens
        self.speaker_augmentatino = speaker_augmentation
        self.max_total_len = max_total_len
        self.do_pad = do_pad

        self.phon_tokenizer = PhonTokenizer(
            tokenizer_path="/home/luis/projetos/SGCTA/src/PhonTokenizer/tokenizer_v3.json"
        )
        self.phon_tokenizer.load()

        self.metadata = pd.read_parquet(
            metadata_path,
            columns=[
                "cond_indices_path",
                "p_generated_indices_path",
                "n_generated_indices_path",
                "lang_trgt",
                "split",
                "cond_gen_len",
                "target_phons",
                "ref_pos_logprob",
                "ref_neg_logprob",
            ],
        )

        if split is not None:
            self.metadata = self.metadata[self.metadata.split == split].reset_index(
                drop=True
            )

        if limit is not None:
            self.metadata = self.metadata.iloc[:limit]

    def __len__(self):
        return len(self.metadata)

    def get_phons_infos(self, idx: int):
        # tokens dos phonemas
        phon = self.metadata.loc[idx, f"target_phons"]
        lang = self.metadata.loc[idx, "lang_trgt"]
        phon_tokens = np.array(
            self.phon_tokenizer.tokenize(f"<LANG_{lang.upper()}>" + phon)
        ).reshape((-1,))
        phon_tokens = torch.tensor(phon_tokens)

        if phon_tokens.shape[0] > self.max_phons_tokens:
            phon_tokens = phon_tokens[: self.max_phons_tokens]
        elif phon_tokens.shape[0] < self.max_phons_tokens:
            # padding
            diff = self.max_phons_tokens - phon_tokens.shape[0]
            phon_tokens = torch.concat([phon_tokens, torch.zeros((diff,))])

        return phon_tokens.int()

    def get_conditioning_decoder_indices(self, idx):
        """
        Pega os indices para fazer o condicionamento.
        A diferenca dele para os indices que devem ser gerados eh que obrigatoriamente,
        no inicio e no final deles, devemos ter o BOS E EOS (padding fica por dentro e nao por fora)
        """
        encoded_indices_path = self.metadata.loc[idx, "cond_indices_path"]
        if encoded_indices_path == "":  # pode nao ter
            return torch.zeros((1,)).int()

        encoded_indices = np.load(encoded_indices_path).get("arr_0")

        mel_indices = torch.tensor(encoded_indices, dtype=torch.int)
        mel_len = mel_indices.shape[0]
        # adiciona BOS E EOS
        mel_indices = torch.concat(
            [
                torch.tensor([4096 + 3], dtype=torch.int),
                mel_indices,
                torch.tensor([4096 + 3 + 1], dtype=torch.int),
            ]
        )

        # agora arruma o tamanho dele
        mel_len = mel_indices.shape[0]
        # regra de truncamento
        if mel_len > self.max_mel_tokens:  # com a base v5 nao precisa
            mel_indices = mel_indices[: self.max_mel_tokens]
            # adiciona o EOS OBRIGATORIAMENTE
            mel_indices[-1] = 4096 + 3 + 1
        elif mel_len < self.max_mel_tokens and self.do_pad:
            # adiciona o padding
            diff = self.max_mel_tokens - mel_len
            mel_indices = torch.concat(
                [mel_indices, torch.zeros((diff,), dtype=torch.int)]
            )

        return mel_indices

    def get_decoder_indices(self, idx, cond_len: int, prefered: str):
        encoded_indices_path = self.metadata.loc[
            idx, f"{prefered}_generated_indices_path"
        ]
        encoded_indices = np.load(encoded_indices_path).get("arr_0")

        mel_indices = torch.tensor(encoded_indices, dtype=torch.int)
        mel_indices[1:] += 3
        # adiciona BOS e EOS
        mel_indices = torch.concat(
            [
                # torch.tensor([1], dtype=torch.int), ja tem
                mel_indices,
                torch.tensor([2], dtype=torch.int),
            ]
        )

        # agora arruma o tamanho dele
        mel_len = mel_indices.shape[0]
        limite = 8192 - 256 - cond_len
        # tamanho_total = mel_len + phons_len + cond_len
        # regra de truncamento
        if (
            # tamanho_total > self.max_total_len + 1
            mel_len
            > limite  # com a base v5 nao precisa
        ):  # precisa do + 1 para quebrar em x e y depois
            retira = mel_len - (limite + 1)
            mel_indices = mel_indices[:-retira]
        elif mel_len < limite + 1 and self.do_pad:
            # adiciona o padding
            diff = limite + 1 - mel_len
            mel_indices = torch.concat(
                [mel_indices, torch.zeros((diff,), dtype=torch.int)]
            )

        mel_x = mel_indices[:-1]
        mel_y = mel_indices[1:].to(torch.long)
        return mel_x, mel_y

    def __getitem__(self, idx):
        # primeiro a parte para o texto (phonemas)
        phons_tokens = self.get_phons_infos(idx)
        phons_len = phons_tokens.shape[0]
        # indices condicionantes do speaker
        mel_cond = self.get_conditioning_decoder_indices(idx)
        cond_len = mel_cond.shape[0]
        # agora os indices do decoder
        p_mel_x, p_mel_y = self.get_decoder_indices(idx, cond_len, "p")
        n_mel_x, n_mel_y = self.get_decoder_indices(idx, cond_len, "n")
        # assert mel_x.shape[0] + phons_len + cond_len == self.max_total_len

        pos_ref_logprob = torch.tensor(
            self.metadata.loc[idx, "ref_pos_logprob"]
        ).reshape((-1,))
        neg_ref_logprob = torch.tensor(
            self.metadata.loc[idx, "ref_neg_logprob"]
        ).reshape((-1,))

        return (
            p_mel_x,
            p_mel_y,
            n_mel_x,
            n_mel_y,
            phons_tokens,
            mel_cond,
            pos_ref_logprob,
            neg_ref_logprob,
        )


class FlattenDecoderPreferenceValidationDataset(torch.utils.data.Dataset):
    """
    Os parametros de filtro foram feitos analisando os notebooks
    racional_tokenizer
    teste_qualidade
    """

    def __init__(
        self,
        metadata_path: str,
        max_mel_tokens: int = (8192 - 256) // 2,  # either cond or gen
        max_phons_tokens: int = 256,
        max_total_len: int = 8192,
        split: str = None,
        limit: int = None,
        lang: List[str] = None,
        random_conditioning: bool = False,
        speaker_augmentation: bool = False,
        do_pad: bool = True,
    ):
        self.random_conditioning = random_conditioning
        self.max_mel_tokens = max_mel_tokens
        self.max_phons_tokens = max_phons_tokens
        self.speaker_augmentatino = speaker_augmentation
        self.max_total_len = max_total_len
        self.do_pad = do_pad

        self.phon_tokenizer = PhonTokenizer(
            tokenizer_path="/home/luis/projetos/SGCTA/src/PhonTokenizer/tokenizer_v3.json"
        )
        self.phon_tokenizer.load()

        self.metadata = pd.read_parquet(
            metadata_path,
            columns=[
                "cond_indices_path",
                "p_generated_indices_path",
                "n_generated_indices_path",
                "lang_trgt",
                "split",
                "valid_gen_len",
                "target_phons",
                "text_trgt",
                "lang_orig",
            ],
        )

        if split is not None:
            self.metadata = self.metadata[self.metadata.split == split].reset_index(
                drop=True
            )

        if limit is not None:
            novo = []
            for _, d in self.metadata.groupby(["lang_orig", "lang_trgt"]):
                tamanho = len(d)
                # novo.append(d.sample(min(tamanho, limit), replace=False))
                novo.append(d.reset_index(drop=True).iloc[:limit])
            # self.metadata = self.metadata.iloc[:limit]
            self.metadata = pd.concat(novo).reset_index(drop=True)

    def __len__(self):
        return len(self.metadata)

    def get_phons_infos(self, idx: int):
        # tokens dos phonemas
        phon = self.metadata.loc[idx, f"target_phons"]
        lang = self.metadata.loc[idx, "lang_trgt"]
        phon_tokens = np.array(
            self.phon_tokenizer.tokenize(f"<LANG_{lang.upper()}>" + phon)
        ).reshape((-1,))
        phon_tokens = torch.tensor(phon_tokens)

        if phon_tokens.shape[0] > self.max_phons_tokens:
            phon_tokens = phon_tokens[: self.max_phons_tokens]
        elif phon_tokens.shape[0] < self.max_phons_tokens:
            # padding
            diff = self.max_phons_tokens - phon_tokens.shape[0]
            phon_tokens = torch.concat([phon_tokens, torch.zeros((diff,))])

        return phon_tokens.int()

    def get_conditioning_decoder_indices(self, idx):
        """
        Pega os indices para fazer o condicionamento.
        A diferenca dele para os indices que devem ser gerados eh que obrigatoriamente,
        no inicio e no final deles, devemos ter o BOS E EOS (padding fica por dentro e nao por fora)
        """
        encoded_indices_path = self.metadata.loc[idx, "cond_indices_path"]
        if encoded_indices_path == "":  # pode nao ter
            return torch.zeros((1,)).int()

        encoded_indices = np.load(encoded_indices_path).get("arr_0")

        mel_indices = torch.tensor(encoded_indices, dtype=torch.int)
        mel_len = mel_indices.shape[0]
        # adiciona BOS E EOS, o modelo de inferencia ja adiciona
        # mel_indices = torch.concat(
        #     [
        #         torch.tensor([4096 + 3], dtype=torch.int),
        #         mel_indices,
        #         torch.tensor([4096 + 3 + 1], dtype=torch.int),
        #     ]
        # )

        # agora arruma o tamanho dele
        mel_len = mel_indices.shape[0]
        # regra de truncamento
        if mel_len > self.max_mel_tokens:  # com a base v5 nao precisa
            mel_indices = mel_indices[: self.max_mel_tokens]
            # adiciona o EOS OBRIGATORIAMENTE
            # mel_indices[-1] = 4096 + 3 + 1
        elif mel_len < self.max_mel_tokens and self.do_pad:
            # adiciona o padding
            diff = self.max_mel_tokens - mel_len
            mel_indices = torch.concat(
                [mel_indices, torch.zeros((diff,), dtype=torch.int)]
            )

        return mel_indices

    def __getitem__(self, idx):
        # primeiro a parte para o texto (phonemas)
        phons_tokens = self.get_phons_infos(idx)
        # indices condicionantes do speaker
        mel_cond = self.get_conditioning_decoder_indices(idx)

        return phons_tokens, mel_cond, torch.tensor(idx, dtype=torch.int).reshape((-1,))


# esse cara aqui serve so pra adicionar os ref logprobs na base
class FlattenDecoderHelperPreferenceDataset(torch.utils.data.Dataset):
    """
    Os parametros de filtro foram feitos analisando os notebooks
    racional_tokenizer
    teste_qualidade
    """

    def __init__(
        self,
        metadata_path: str,
        max_mel_tokens: int = (8192 - 256) // 2,  # either cond or gen
        max_phons_tokens: int = 256,
        max_total_len: int = 8192,
        split: str = None,
        limit: int = None,
        lang: List[str] = None,
        random_conditioning: bool = False,
        speaker_augmentation: bool = False,
        do_pad: bool = True,
    ):
        self.random_conditioning = random_conditioning
        self.max_mel_tokens = max_mel_tokens
        self.max_phons_tokens = max_phons_tokens
        self.speaker_augmentatino = speaker_augmentation
        self.max_total_len = max_total_len
        self.do_pad = do_pad

        self.phon_tokenizer = PhonTokenizer(
            tokenizer_path="/home/luis/projetos/SGCTA/src/PhonTokenizer/tokenizer_v3.json"
        )
        self.phon_tokenizer.load()

        self.metadata = pd.read_parquet(metadata_path)

        if split is not None:
            self.metadata = self.metadata[self.metadata.split == split].reset_index(
                drop=True
            )

        if limit is not None:
            self.metadata = self.metadata.iloc[:limit]

    def __len__(self):
        return len(self.metadata)

    def get_phons_infos(self, idx: int):
        # tokens dos phonemas
        phon = self.metadata.loc[idx, f"target_phons"]
        lang = self.metadata.loc[idx, "lang_trgt"]
        phon_tokens = np.array(
            self.phon_tokenizer.tokenize(f"<LANG_{lang.upper()}>" + phon)
        ).reshape((-1,))
        phon_tokens = torch.tensor(phon_tokens)

        if phon_tokens.shape[0] > self.max_phons_tokens:
            phon_tokens = phon_tokens[: self.max_phons_tokens]
        elif phon_tokens.shape[0] < self.max_phons_tokens:
            # padding
            diff = self.max_phons_tokens - phon_tokens.shape[0]
            phon_tokens = torch.concat([phon_tokens, torch.zeros((diff,))])

        return phon_tokens.int()

    def get_conditioning_decoder_indices(self, idx):
        """
        Pega os indices para fazer o condicionamento.
        A diferenca dele para os indices que devem ser gerados eh que obrigatoriamente,
        no inicio e no final deles, devemos ter o BOS E EOS (padding fica por dentro e nao por fora)
        """
        encoded_indices_path = self.metadata.loc[idx, "cond_indices_path"]
        if encoded_indices_path == "":  # pode nao ter
            return torch.zeros((1,)).int()

        encoded_indices = np.load(encoded_indices_path).get("arr_0")

        mel_indices = torch.tensor(encoded_indices, dtype=torch.int)
        mel_len = mel_indices.shape[0]
        # adiciona BOS E EOS
        mel_indices = torch.concat(
            [
                torch.tensor([4096 + 3], dtype=torch.int),
                mel_indices,
                torch.tensor([4096 + 3 + 1], dtype=torch.int),
            ]
        )

        # agora arruma o tamanho dele
        mel_len = mel_indices.shape[0]
        # regra de truncamento
        if mel_len > self.max_mel_tokens:  # com a base v5 nao precisa
            mel_indices = mel_indices[: self.max_mel_tokens]
            # adiciona o EOS OBRIGATORIAMENTE
            mel_indices[-1] = 4096 + 3 + 1
        elif mel_len < self.max_mel_tokens and self.do_pad:
            # adiciona o padding
            diff = self.max_mel_tokens - mel_len
            mel_indices = torch.concat(
                [mel_indices, torch.zeros((diff,), dtype=torch.int)]
            )

        return mel_indices

    def get_decoder_indices(self, idx, cond_len: int, prefered: str):
        encoded_indices_path = self.metadata.loc[
            idx, f"{prefered}_generated_indices_path"
        ]
        encoded_indices = np.load(encoded_indices_path).get("arr_0")

        mel_indices = torch.tensor(encoded_indices, dtype=torch.int)
        mel_indices[1:] += 3
        # adiciona BOS e EOS
        mel_indices = torch.concat(
            [
                # torch.tensor([1], dtype=torch.int), ja tem
                mel_indices,
                torch.tensor([2], dtype=torch.int),
            ]
        )

        # agora arruma o tamanho dele
        mel_len = mel_indices.shape[0]
        limite = 8192 - 256 - cond_len
        # tamanho_total = mel_len + phons_len + cond_len
        # regra de truncamento
        if (
            # tamanho_total > self.max_total_len + 1
            mel_len
            > limite  # com a base v5 nao precisa
        ):  # precisa do + 1 para quebrar em x e y depois
            retira = mel_len - (limite + 1)
            mel_indices = mel_indices[:-retira]
        elif mel_len < limite + 1 and self.do_pad:
            # adiciona o padding
            diff = limite + 1 - mel_len
            mel_indices = torch.concat(
                [mel_indices, torch.zeros((diff,), dtype=torch.int)]
            )

        mel_x = mel_indices[:-1]
        mel_y = mel_indices[1:].to(torch.long)
        return mel_x, mel_y

    def __getitem__(self, idx):
        # primeiro a parte para o texto (phonemas)
        phons_tokens = self.get_phons_infos(idx)
        phons_len = phons_tokens.shape[0]
        # indices condicionantes do speaker
        mel_cond = self.get_conditioning_decoder_indices(idx)
        cond_len = mel_cond.shape[0]
        # agora os indices do decoder
        p_mel_x, p_mel_y = self.get_decoder_indices(idx, cond_len, "p")
        n_mel_x, n_mel_y = self.get_decoder_indices(idx, cond_len, "n")
        # assert mel_x.shape[0] + phons_len + cond_len == self.max_total_len

        return (p_mel_x, p_mel_y, n_mel_x, n_mel_y, phons_tokens, mel_cond)
