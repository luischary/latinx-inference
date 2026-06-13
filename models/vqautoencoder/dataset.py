import pickle
from typing import List

from tqdm import tqdm
from torch.utils.data import Dataset
from torchvision.io import read_image
import torch
import numpy as np
import pandas as pd
import h5py


class VQDataset(Dataset):
    def __init__(
        self,
        metadata_path: str,
        split: str,
        max_len: int = 512,
        random_sample: bool = False,
        limit: int = None,
    ):
        self.metadata = pd.read_parquet(metadata_path).reset_index(drop=True)
        if split is not None:
            self.metadata = self.metadata[self.metadata.split == split].reset_index(
                drop=True
            )
        self.max_len = max_len
        self.random_sample = random_sample
        if limit is not None:
            self.metadata = self.metadata.iloc[:limit].reset_index(drop=True)

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, index):
        mel_path = self.metadata.loc[index, "mel_path"]

        # mel = read_image(mel_path)[0].transpose(0, 1)
        mel = torch.tensor(np.load(mel_path)["arr_0"]).transpose(0, 1)

        mel_len, mel_dim = mel.shape

        # o mel tem que valer de 0.1 a 0.9 seguindo https://arxiv.org/pdf/2406.06525
        mel = mel / 255.0  # 0 a 1
        mel = mel * 2.0 - 1.0  # mudei de ideia, vai ser de -1 a 1

        if mel_len > self.max_len:
            if self.random_sample:
                sorteio = np.random.randint(mel_len - self.max_len)
                mel = mel[sorteio : sorteio + self.max_len, :]
            else:
                mel = mel[: self.max_len, :]
        elif mel_len < self.max_len:
            diff = self.max_len - mel_len
            mel = torch.concat([mel, torch.zeros((diff, mel_dim)) - 1.0], dim=0)

        return mel


class VQDatasetInference(Dataset):
    def __init__(
        self,
        metadata_path: str = None,
        metadata: pd.DataFrame = None,
        split: str = None,
        max_len: int = 512,
        random_sample: bool = False,
        limit: int = None,
    ):
        if metadata is not None:
            self.metadata = metadata
        elif metadata_path is not None:
            self.metadata = pd.read_parquet(metadata_path).reset_index(drop=True)
        else:
            raise NotImplementedError(
                "Nao foi passado nem metadados nem path para metadados"
            )

        if split is not None:
            self.metadata = self.metadata[self.metadata.split == split].reset_index(
                drop=True
            )
        self.max_len = max_len
        self.random_sample = random_sample
        if limit is not None:
            self.metadata = self.metadata.iloc[:limit].reset_index(drop=True)

        self.metadata = self.metadata[self.metadata.mel_len > 0].reset_index(drop=True)
        # if "mel_zuado" in self.metadata.columns:
        #     self.zuados = self.metadata.apply(lambda x: x.mel_path if x.mel_zuado == 1 else "", axis=1)
        #     self.zuados = set(self.zuados)
        # else:
        #     zuados = []
        #     for row in tqdm(self.metadata.itertuples(), total=len(self.metadata)):
        #         try:
        #             read_image(row.mel_path)[0].transpose(0, 1)
        #             zuados.append(0)
        #         except Exception as e:
        #             print("mel zuado - ", row.mel_path)
        #             zuados.append(1)
        #     self.metadata["mel_zuado"] = zuados
        #     self.metadata.to_parquet(metadata_path)
        #     self.zuados = self.metadata.apply(lambda x: x.mel_path if x.mel_zuado == 1 else "", axis=1)
        #     self.zuados = set(self.zuados)

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, index):
        mel_path = self.metadata.loc[index, "mel_path"]
        # if mel_path in self.zuados:
        #     return self.__getitem__(index + 1)

        # mel = read_image(mel_path)[0].transpose(0, 1)
        mel = torch.tensor(np.load(mel_path)).T
        mel_len, mel_dim = mel.shape

        # o mel tem que valer de 0.1 a 0.9 seguindo https://arxiv.org/pdf/2406.06525
        # mel = mel / 255.0  # 0 a 1
        # mel = mel * 2.0 - 1.0  # mudei de ideia, vai ser de -1 a 1

        if mel_len > self.max_len:
            if self.random_sample:
                sorteio = np.random.randint(mel_len - self.max_len)
                mel = mel[sorteio : sorteio + self.max_len, :]
            else:
                mel = mel[: self.max_len, :]
        elif mel_len < self.max_len:
            diff = self.max_len - mel_len
            mel = torch.concat([mel, torch.zeros((diff, mel_dim)) - 1.0], dim=0)

        return mel, torch.tensor(index), torch.tensor(mel_len)


class VQH5Dataset(Dataset):
    def __init__(
        self,
        metadata_path: str,
        split: str,
        max_len: int = 512,
        random_sample: bool = False,
        limit: int = None,
        h5_files=List[str],
    ):
        self.metadata = pd.read_parquet(metadata_path).reset_index(drop=True)
        if split is not None:
            self.metadata = self.metadata[self.metadata.split == split].reset_index(
                drop=True
            )
        self.max_len = max_len
        self.random_sample = random_sample
        if limit is not None:
            self.metadata = self.metadata.iloc[:limit].reset_index(drop=True)

        self.current_h5 = h5py.File(h5_files[0], "r")
        self.h5_files = h5_files

    def __len__(self):
        return len(self.metadata)

    def update_h5(self, idx):
        for h in self.h5_files:
            f = h5py.File(h, "r", libver="latest", swmr=True)
            if str(idx) in f:
                self.current_h5.close()
                self.current_h5 = f
                return

    def __del__(self):
        if self.current_h5 is not None:
            self.current_h5.close()

    def __getitem__(self, index):
        idx = self.metadata.loc[index, "idx"]
        if not str(idx) in self.current_h5:
            self.update_h5(idx)

        # mel = read_image(mel_path)[0].transpose(0, 1)
        mel = torch.tensor(self.current_h5[str(idx)][:]).transpose(0, 1)

        mel_len, mel_dim = mel.shape

        # o mel tem que valer de 0.1 a 0.9 seguindo https://arxiv.org/pdf/2406.06525
        # mel ja esta limitado com valores entre -1 e 1

        if mel_len > self.max_len:
            if self.random_sample:
                sorteio = np.random.randint(mel_len - self.max_len)
                mel = mel[sorteio : sorteio + self.max_len, :]
            else:
                mel = mel[: self.max_len, :]
        elif mel_len < self.max_len:
            diff = self.max_len - mel_len
            mel = torch.concat([mel, torch.zeros((diff, mel_dim)) - 1.0], dim=0)

        return mel


class NpyDataset(Dataset):
    def __init__(
        self,
        metadata_path: str,
        split: str,
        max_len: int = 512,
        random_sample: bool = False,
        limit: int = None,
    ):
        self.metadata = pd.read_parquet(metadata_path).reset_index(drop=True)
        if split is not None:
            self.metadata = self.metadata[self.metadata.split == split].reset_index(
                drop=True
            )
        self.max_len = max_len
        self.random_sample = random_sample
        if limit is not None:
            self.metadata = self.metadata.iloc[:limit].reset_index(drop=True)

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, index):
        idx = self.metadata.loc[index, "idx"]
        # npy_path = f"/media/luis/BIGEST/datasets/projetos/mels_npy/{idx}.npy"
        npy_path = f"/media/luis/BIGEST/datasets/projetos/mels_npy_1024/{idx}.npy"

        # mel = read_image(mel_path)[0].transpose(0, 1)
        mel = torch.tensor(
            np.load(npy_path, mmap_mode="r"), dtype=torch.float32
        ).transpose(0, 1)

        mel_len, mel_dim = mel.shape

        # o mel tem que valer de 0.1 a 0.9 seguindo https://arxiv.org/pdf/2406.06525
        # mel ja esta limitado com valores entre -1 e 1

        if mel_len > self.max_len:
            if self.random_sample:
                sorteio = np.random.randint(mel_len - self.max_len)
                mel = mel[sorteio : sorteio + self.max_len, :]
            else:
                mel = mel[: self.max_len, :]
        elif mel_len < self.max_len:
            diff = self.max_len - mel_len
            mel = torch.concat([mel, torch.zeros((diff, mel_dim)) - 1.0], dim=0)

        return mel
