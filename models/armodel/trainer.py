from pathlib import Path
import os
import json
from typing import List

import bitsandbytes as bnb
from schedulefree import AdamWScheduleFree
from galore_torch import GaLoreAdamW8bit
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np

from src.schedulers import CosineWarmupScheduler, LinearWarmupScheduler
from src.utils import CheckpointHandler, EarlyStopper, count_parameters
from models.armodel.model import (
    DecoderParams,
    StackedMelDecoderV1,
    StackedMelDecoderV2,
    StackedMelDecoderV3,
    FalttenMelDecoder,
    FalttenMelDecoderV2,
)
from models.armodel.dataset import (
    collate_fn_mel,
    MelBucketBatchSampler,
    collate_fn_mel_cond,
    collate_fn_preference_train,
    collate_fn_preference_valid,
)
from preference_training_inference import (
    run_batched_inference,
    apaga_arquivos_inferencia,
    save_ground_truth_text,
)

inferencia_path = "/home/luis/projetos/SGCTA/inferencias/validation"

torch.backends.cudnn.benchmark = True
device = "cuda"
max_tokens = 2048


def apaga_anterior(path):
    para_apagar = []
    for p in Path(path).iterdir():
        if p.is_dir():
            apaga_anterior(p.as_posix())
        else:
            para_apagar.append(p.as_posix())

    for p in para_apagar:
        os.remove(p)
    os.rmdir(path)


def create_optimizer(
    lr: float,
    betas: tuple,
    weight_decay: float,
    model: nn.Module,
    not_decay: List[str] = ["bias"],
):
    decay_parameters = [n for n, p in model.named_parameters()]
    # nao faz decay
    for nao_cai in not_decay:
        decay_parameters = [name for name in decay_parameters if nao_cai not in name]

    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if n in decay_parameters],
            "weight_decay": weight_decay,
        },
        {
            "params": [
                p for n, p in model.named_parameters() if n not in decay_parameters
            ],
            "weight_decay": 0.0,
        },
    ]
    # optimizer = bnb.optim.AdamW8bit(optimizer_grouped_parameters, lr=lr, betas=betas)
    optimizer = AdamWScheduleFree(optimizer_grouped_parameters, lr=lr, betas=betas)
    return optimizer


def create_optimizer_cond(
    lr: float,
    betas: tuple,
    weight_decay: float,
    model: nn.Module,
    not_decay: List[str] = ["bias"],
):
    decay_parameters = [n for n, p in model.named_parameters()]
    # nao faz decay
    for nao_cai in not_decay:
        decay_parameters = [name for name in decay_parameters if nao_cai not in name]

    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if n in decay_parameters],
            "weight_decay": weight_decay,
        },
        {
            "params": [
                p for n, p in model.named_parameters() if n not in decay_parameters
            ],
            "weight_decay": 0.0,
        },
    ]
    optimizer = bnb.optim.AdamW8bit(optimizer_grouped_parameters, lr=lr, betas=betas)
    # optimizer = AdamWScheduleFree(optimizer_grouped_parameters, lr=lr, betas=betas)
    return optimizer


def log_parameters_gradients(model, step, writer):
    for name, param in model.named_parameters():
        if param.grad is not None:
            writer.add_histogram(f"{name}/grad", param.grad.cpu(), step)


def log_parameters_gradients_norm(model, step, writer):
    for name, param in model.named_parameters():
        if param.grad is not None:
            writer.add_scalar(f"grad_norm/{name}", param.grad.data.norm(2).item(), step)


def calculate_grad_norm(model, verbose: bool = False):
    total_norm = 0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    total_norm = total_norm**0.5
    if verbose:
        print(f"Total Gradient Norm: {total_norm}")
    return total_norm


class Trainer:
    def __init__(
        self,
        configs,
        from_last: bool = False,
        load_optimizers: bool = False,
        load_from: str = "last.pt",
    ):
        self.config = configs
        self.stop_training_signal = False
        self.from_last = from_last

        if Path(configs.checkpoint_path).exists() and not from_last:
            apaga_anterior(configs.checkpoint_path)

        # cria os modelos
        decoder_params = DecoderParams(**configs.decoder_params)
        # ar_params = DecoderParams(**configs.mel_decoder_params)
        # self.model = StackedMelDecoderV2(decoder_params)
        # self.model = StackedMelDecoderV3(decoder_params, ar_params)
        self.model = FalttenMelDecoderV2(decoder_params)
        self.model.to(device)
        print("Parametros modelo: ", count_parameters(self.model) / 1_000_000)

        # faz os optimizers
        self.model_opt = create_optimizer(
            lr=configs.lr,
            betas=configs.betas,
            weight_decay=configs.weight_decay,
            model=self.model,
            not_decay=[
                "bias",
                "pos_emb_height",
                "codec_embeddings",
                "text_embedding",
                "mel_emb",
            ],
        )
        # self.model_opt = bnb.optim.AdamW8bit(
        #     self.model.parameters(),
        #     lr=configs.lr,
        #     betas=configs.betas,
        #     weight_decay=configs.weight_decay,
        # )
        # self.model_scheduler = CosineWarmupScheduler(
        #     self.model_opt,
        #     warmup=configs.warmup_steps,
        #     max_iters=configs.max_training_steps,
        #     min_percent=configs.min_lr_percent,
        # )

        # mixed precision
        self.scaler = torch.cuda.amp.GradScaler(
            init_scale=configs.grad_scaler_init_scale
        )

        # checkpoint = torch.load(
        #     # f"{configs.checkpoint_path}/{load_from}",
        #     load_from,
        #     # map_location="cpu",
        # )
        # self.model.load_state_dict(checkpoint["model"])
        # self.model_opt.eval()
        # self.model_opt.load_state_dict(checkpoint["model_opt"])
        # self.model.load_state_dict(checkpoint["model"], strict=False)
        # for n, m in self.model.named_parameters():
        #     if not n.startswith("proj"):
        #         m.requires_grad_(False)

        if from_last:
            checkpoint = torch.load(
                f"{configs.checkpoint_path}/{load_from}",
                map_location="cpu",
            )
            self.model.load_state_dict(checkpoint["model"], strict=False)
            if load_optimizers:
                self.model_opt.load_state_dict(checkpoint["model_opt"])
                # self.model_scheduler.load_state_dict(checkpoint["model_scheduler"])

            self.update_steps = checkpoint["step"]
            self.training_steps = self.update_steps * configs.accum_grad_steps + 1
            self.ckp_handler = checkpoint["ckp_handler"]
            # self.ckp_handler = CheckpointHandler(max_saves=5, mode="min")
            self.stopper = EarlyStopper(mode="min", patience=50)
        else:
            # para logar as paradas
            self.ckp_handler = CheckpointHandler(max_saves=5, mode="min")
            self.stopper = EarlyStopper(mode="min", patience=50)
            self.training_steps = 0
            self.update_steps = 0

        self.model.train()
        self.model_opt.train()

        # para logar
        self.sw = SummaryWriter(configs.checkpoint_path + "/logs")

    def train_step(self, batch):
        batch = [b.to(device) for b in batch]

        x, y, phons_tokens = batch
        with torch.autocast(dtype=torch.float16, device_type=device):
            # _, loss = self.model(x, phons_tokens, y)
            _, loss = self.model.train_step(x, phons_tokens, y)
            scaled_loss = loss / self.config.accum_grad_steps
        self.scaler.scale(scaled_loss).backward()
        return loss

    def update_step(self):
        # clip grad
        self.scaler.unscale_(self.model_opt)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)

        # step
        self.scaler.step(self.model_opt)
        self.scaler.update()
        # self.model_scheduler.step()
        self.model_opt.zero_grad(set_to_none=True)

        self.update_steps += 1

    def log_step(self, loss):
        self.sw.add_scalar("training/loss", loss, self.update_steps)
        # self.sw.add_scalar(
        #     "training/lr", self.model_scheduler.get_last_lr()[0], self.update_steps
        # )

    def validation(self, valid_dataset):
        valid_sampler = MelBucketBatchSampler(
            lengths=valid_dataset.metadata.encoded_indices_len.tolist(),
            batch_size=self.config.validation_batch_size,
            bucket_size=self.config.validation_batch_size,
            shuffle=False,
        )
        valid_dataloader = torch.utils.data.DataLoader(
            valid_dataset,
            num_workers=self.config.dataloader_workers,
            batch_sampler=valid_sampler,
            collate_fn=collate_fn_mel,
        )
        losses = []
        self.model.eval()
        self.model_opt.eval()
        torch.cuda.empty_cache()
        with torch.no_grad():
            for i, batch in tqdm(
                enumerate(valid_dataloader), total=len(valid_dataloader)
            ):
                batch = [b.to(device) for b in batch]

                x, y, phons_tokens = batch
                # _, loss = self.model(x, phons_tokens, y)
                _, loss = self.model.train_step(x, phons_tokens, y)
                losses.append(loss.detach().cpu())

            val_error = torch.mean(torch.vstack(losses))
            self.sw.add_scalar(
                "validation/loss", val_error, global_step=self.update_steps
            )

        self.model.train()
        self.model_opt.train()
        return val_error

    def save_checkpoint(self, val_error):
        # salva checkpoint
        self.model_opt.eval()
        state_dict = {
            "model": self.model.state_dict(),
            "model_opt": self.model_opt.state_dict(),
            # "model_scheduler": self.model_scheduler.state_dict(),
            "step": self.update_steps,
            "ckp_handler": self.ckp_handler,
        }
        self.ckp_handler.save_checkpoint(
            state_dict=state_dict,
            ckp_path=self.config.checkpoint_path + f"/models_{self.update_steps}.pt",
            metric=val_error,
        )
        # salva o ultimo tambem
        self.ckp_handler.save_last(
            state_dict=state_dict,
            ckp_path=self.config.checkpoint_path + f"/last.pt",
        )
        self.model_opt.train()

    def train(self, train_dataset, valid_dataset):
        self.model_opt.zero_grad(set_to_none=True)
        # para se posicionar no dataset caso tenha que continuar o treinamento
        if self.from_last:
            real_steps = self.update_steps * self.config.accum_grad_steps
            real_epochs = real_steps // (len(train_dataset) // self.config.batch_size)
            real_steps = real_steps - real_epochs * (
                len(train_dataset) // self.config.batch_size
            )
        else:
            real_steps = 0
            real_epochs = 0

        for epoch in range(self.config.epochs):
            train_sampler = MelBucketBatchSampler(
                lengths=train_dataset.metadata.encoded_indices_len.tolist(),
                batch_size=self.config.batch_size,
                bucket_size=self.config.batch_size,
                shuffle=True,
                start_batch_idx=real_steps,  # real_steps,
            )
            train_dataloader = torch.utils.data.DataLoader(
                train_dataset,
                num_workers=self.config.dataloader_workers,
                batch_sampler=train_sampler,
                collate_fn=collate_fn_mel,
            )
            # if real_epochs > 0:
            #     real_epochs -= 1
            #     continue

            for idx, batch in tqdm(
                enumerate(train_dataloader),
                total=len(train_dataloader),
                initial=real_steps,
            ):
                # if real_steps > 0:
                #     real_steps -= 1
                #     continue

                loss = self.train_step(batch)

                if self.training_steps % self.config.accum_grad_steps == 0:
                    self.update_step()

                if self.training_steps % self.config.log_steps == 0:
                    self.log_step(loss)

                if (
                    self.training_steps % self.config.eval_steps == 0
                    and self.training_steps > 1
                ):
                    val_error = self.validation(valid_dataset)
                    self.save_checkpoint(val_error)

                    if self.update_steps > self.config.warmup_steps:
                        self.stopper.update(val_error)
                    if (
                        self.stopper.stop
                        or self.update_steps >= self.config.max_training_steps
                    ):
                        self.stop_training_signal = True
                        break

                self.training_steps += 1

            # acabou uma epoca, volta o real steps para 0
            real_steps = 0
            if self.stop_training_signal:
                break


class ConditionedTrainer:
    def __init__(
        self,
        configs,
        model,
        from_last: bool = False,
        load_optimizers: bool = False,
        load_from: str = "last.pt",
    ):
        self.config = configs
        self.stop_training_signal = False
        self.from_last = from_last

        if Path(configs.checkpoint_path).exists() and not from_last:
            apaga_anterior(configs.checkpoint_path)

        self.model = model
        # self.model.to(device)
        print("Parametros modelo: ", count_parameters(self.model) / 1_000_000)

        # faz os optimizers
        self.model_opt = create_optimizer_cond(
            lr=configs.lr,
            betas=configs.betas,
            weight_decay=configs.weight_decay,
            model=self.model,
            not_decay=[
                "bias",
                "pos_emb_height",
                "codec_embeddings",
                "text_embedding",
                "mel_emb",
            ],
        )
        self.model_scheduler = LinearWarmupScheduler(
            self.model_opt,
            warmup=configs.warmup_steps,
            max_iters=configs.max_training_steps,
            min_percent=configs.min_lr_percent,
        )
        # self.model_opt = create_optimizer(
        #     lr=configs.lr,
        #     betas=configs.betas,
        #     weight_decay=configs.weight_decay,
        #     model=self.model,
        #     not_decay=[
        #         "bias",
        #         "pos_emb_height",
        #         "codec_embeddings",
        #         "text_embedding",
        #         "mel_emb",
        #     ],
        # )

        # mixed precision
        self.scaler = torch.cuda.amp.GradScaler(
            init_scale=configs.grad_scaler_init_scale
        )

        if from_last:
            checkpoint = torch.load(
                f"{configs.checkpoint_path}/{load_from}",
                map_location="cpu",
            )
            self.model.load_state_dict(checkpoint["model"])
            if load_optimizers:
                self.model_opt.load_state_dict(checkpoint["model_opt"])
                self.model_scheduler.load_state_dict(checkpoint["model_scheduler"])

            self.update_steps = checkpoint["step"]
            self.training_steps = self.update_steps * configs.accum_grad_steps + 1
            self.ckp_handler = checkpoint["ckp_handler"]
            # self.ckp_handler = CheckpointHandler(max_saves=5, mode="min")
            self.stopper = EarlyStopper(mode="min", patience=50)
        else:
            # para logar as paradas
            self.ckp_handler = CheckpointHandler(max_saves=5, mode="min")
            self.stopper = EarlyStopper(mode="min", patience=50)
            self.training_steps = 0
            self.update_steps = 0

        self.model.to(device)
        self.model.train()
        # self.model_opt.train()

        # para logar
        self.sw = SummaryWriter(configs.checkpoint_path + "/logs")

    def train_step(self, batch):
        batch = [b.to(device) for b in batch]

        x, y, phons_tokens, cond = batch
        with torch.autocast(dtype=torch.float16, device_type=device):
            _, loss = self.model.train_step(x, phons_tokens, y, cond)
            # _, loss = self.model.train_step(x, phons_tokens, y, None)
            scaled_loss = loss / self.config.accum_grad_steps
        self.scaler.scale(scaled_loss).backward()
        return loss

    def update_step(self):
        # clip grad
        self.scaler.unscale_(self.model_opt)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 100.0)

        # step
        self.scaler.step(self.model_opt)
        self.scaler.update()
        self.model_scheduler.step()
        self.model_opt.zero_grad(set_to_none=True)

        self.update_steps += 1

    def log_step(self, loss):
        self.sw.add_scalar("training/loss", loss, self.update_steps)
        self.sw.add_scalar(
            "training/lr", self.model_scheduler.get_last_lr()[0], self.update_steps
        )
        # log_parameters_gradients(self.model, self.update_steps, self.sw)
        log_parameters_gradients_norm(self.model, self.update_steps, self.sw)
        full_grad_norm = calculate_grad_norm(self.model)
        if full_grad_norm is not None:
            self.sw.add_scalar("training/grad_norm", full_grad_norm, self.update_steps)

    def validation(self, valid_dataset):
        valid_sampler = MelBucketBatchSampler(
            lengths=valid_dataset.metadata.cond_gen_len.tolist(),
            batch_size=self.config.validation_batch_size,
            bucket_size=self.config.validation_batch_size,
            shuffle=False,
        )
        valid_dataloader = torch.utils.data.DataLoader(
            valid_dataset,
            num_workers=self.config.dataloader_workers,
            batch_sampler=valid_sampler,
            collate_fn=collate_fn_mel_cond,
        )
        losses = []
        self.model.eval()
        # self.model_opt.eval()
        torch.cuda.empty_cache()
        with torch.no_grad():
            for i, batch in tqdm(
                enumerate(valid_dataloader), total=len(valid_dataloader)
            ):
                batch = [b.to(device) for b in batch]

                x, y, phons_tokens, cond = batch
                _, loss = self.model.train_step(x, phons_tokens, y, cond)
                # _, loss = self.model.train_step(x, phons_tokens, y, None)
                losses.append(loss.detach().cpu())

            val_error = torch.mean(torch.vstack(losses))
            self.sw.add_scalar(
                "validation/loss", val_error, global_step=self.update_steps
            )

        self.model.train()
        # self.model_opt.train()
        return val_error

    def save_checkpoint(self, val_error):
        # salva checkpoint
        state_dict = {
            "model": self.model.state_dict(),
            "model_opt": self.model_opt.state_dict(),
            "model_scheduler": self.model_scheduler.state_dict(),
            "step": self.update_steps,
            "ckp_handler": self.ckp_handler,
        }
        self.ckp_handler.save_checkpoint(
            state_dict=state_dict,
            ckp_path=self.config.checkpoint_path + f"/models_{self.update_steps}.pt",
            metric=val_error,
        )
        # salva o ultimo tambem
        self.ckp_handler.save_last(
            state_dict=state_dict,
            ckp_path=self.config.checkpoint_path + f"/last.pt",
        )

    def train(self, train_dataset, valid_dataset):
        self.model_opt.zero_grad(set_to_none=True)
        # para se posicionar no dataset caso tenha que continuar o treinamento
        if self.from_last:
            real_steps = self.update_steps * self.config.accum_grad_steps
            real_epochs = real_steps // (len(train_dataset) // self.config.batch_size)
            real_steps = real_steps - real_epochs * (
                len(train_dataset) // self.config.batch_size
            )
        else:
            real_steps = 0
            real_epochs = 0

        for epoch in range(self.config.epochs):
            train_sampler = MelBucketBatchSampler(
                lengths=train_dataset.metadata.cond_gen_len.tolist(),
                batch_size=self.config.batch_size,
                bucket_size=self.config.batch_size,
                shuffle=True,
                start_batch_idx=real_steps,  # real_steps,
            )
            train_dataloader = torch.utils.data.DataLoader(
                train_dataset,
                num_workers=self.config.dataloader_workers,
                batch_sampler=train_sampler,
                collate_fn=collate_fn_mel_cond,
            )
            # if real_epochs > 0:
            #     real_epochs -= 1
            #     continue

            for idx, batch in tqdm(
                enumerate(train_dataloader),
                total=len(train_dataloader),
                initial=real_steps,
            ):
                # if real_steps > 0:
                #     real_steps -= 1
                #     continue

                loss = self.train_step(batch)

                if self.training_steps % self.config.log_steps == 0:
                    self.log_step(loss)

                if self.training_steps % self.config.accum_grad_steps == 0:
                    self.update_step()

                if self.training_steps % self.config.eval_steps == 0:
                    val_error = self.validation(valid_dataset)
                    self.save_checkpoint(val_error)

                    if self.update_steps > self.config.warmup_steps:
                        self.stopper.update(val_error)
                    if (
                        self.stopper.stop
                        or self.update_steps >= self.config.max_training_steps
                    ):
                        self.stop_training_signal = True
                        break

                self.training_steps += 1
            # acabou uma epoca, volta o real steps para 0
            real_steps = 0
            if self.stop_training_signal:
                break


class PreferenceTrainer:
    def __init__(
        self,
        configs,
        model,
        from_last: bool = False,
        load_optimizers: bool = False,
        load_from: str = "last.pt",
    ):
        self.config = configs
        self.stop_training_signal = False
        self.from_last = from_last

        if Path(configs.checkpoint_path).exists() and not from_last:
            apaga_anterior(configs.checkpoint_path)

        self.model = model
        # self.model.to(device)
        print("Parametros modelo: ", count_parameters(self.model) / 1_000_000)

        # faz os optimizers
        self.model_opt = create_optimizer_cond(
            lr=configs.lr,
            betas=configs.betas,
            weight_decay=configs.weight_decay,
            model=self.model,
            not_decay=[
                "bias",
                "pos_emb_height",
                "codec_embeddings",
                "text_embedding",
                "mel_emb",
            ],
        )
        self.model_scheduler = LinearWarmupScheduler(
            self.model_opt,
            warmup=configs.warmup_steps,
            max_iters=configs.max_training_steps,
            min_percent=configs.min_lr_percent,
        )
        # self.model_opt = create_optimizer(
        #     lr=configs.lr,
        #     betas=configs.betas,
        #     weight_decay=configs.weight_decay,
        #     model=self.model,
        #     not_decay=[
        #         "bias",
        #         "pos_emb_height",
        #         "codec_embeddings",
        #         "text_embedding",
        #         "mel_emb",
        #     ],
        # )

        # mixed precision
        self.scaler = torch.cuda.amp.GradScaler(
            init_scale=configs.grad_scaler_init_scale
        )

        if from_last:
            checkpoint = torch.load(
                f"{configs.checkpoint_path}/{load_from}",
                map_location="cpu",
            )
            self.model.load_state_dict(checkpoint["model"])
            if load_optimizers:
                self.model_opt.load_state_dict(checkpoint["model_opt"])
                self.model_scheduler.load_state_dict(checkpoint["model_scheduler"])

            self.update_steps = checkpoint["step"]
            self.training_steps = self.update_steps * configs.accum_grad_steps + 1
            self.ckp_handler = checkpoint["ckp_handler"]
            # self.ckp_handler = CheckpointHandler(max_saves=5, mode="min")
            self.stopper = EarlyStopper(mode="min", patience=50)
        else:
            # para logar as paradas
            self.ckp_handler = CheckpointHandler(max_saves=5, mode="max")
            self.stopper = EarlyStopper(mode="max", patience=50)
            self.training_steps = 0
            self.update_steps = 0

        self.model.to(device)
        self.model.train()
        # self.model_opt.train()

        # para logar
        self.sw = SummaryWriter(configs.checkpoint_path + "/logs")

    def train_step(self, batch):
        batch = [b.to(device) for b in batch]

        x_w, y_w, x_n, y_n, phons_tokens, cond, pos_logprob, neg_logprob = batch
        # print(x_w.shape, x_n.shape, phons_tokens.shape, cond.shape)
        with torch.autocast(dtype=torch.float16, device_type=device):
            # loss, media_pos, media_neg = self.model.preference_step(
            #     x_w, y_w, x_n, y_n, phons_tokens, cond
            # )
            loss, media_pos, media_neg = self.model.dpo_preference_step(
                x_w, y_w, x_n, y_n, pos_logprob, neg_logprob, phons_tokens, cond
            )
            scaled_loss = loss / self.config.accum_grad_steps
        self.scaler.scale(scaled_loss).backward()
        return loss, media_pos, media_neg

    def update_step(self):
        # clip grad
        self.scaler.unscale_(self.model_opt)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 100.0)

        # step
        self.scaler.step(self.model_opt)
        self.scaler.update()
        self.model_scheduler.step()
        self.model_opt.zero_grad(set_to_none=True)

        self.update_steps += 1

    def log_step(self, loss, media_pos, media_neg):
        self.sw.add_scalar("training/loss", loss, self.update_steps)
        self.sw.add_scalar("training/media_pos", media_pos, self.update_steps)
        self.sw.add_scalar("training/media_neg", media_neg, self.update_steps)
        self.sw.add_scalar(
            "training/lr", self.model_scheduler.get_last_lr()[0], self.update_steps
        )
        # log_parameters_gradients(self.model, self.update_steps, self.sw)
        log_parameters_gradients_norm(self.model, self.update_steps, self.sw)
        full_grad_norm = calculate_grad_norm(self.model)
        if full_grad_norm is not None:
            self.sw.add_scalar("training/grad_norm", full_grad_norm, self.update_steps)

    def validation(self, valid_dataset):
        valid_sampler = MelBucketBatchSampler(
            lengths=valid_dataset.metadata.valid_gen_len.tolist(),
            batch_size=self.config.validation_batch_size,
            bucket_size=self.config.validation_batch_size,
            shuffle=False,
        )
        valid_dataloader = torch.utils.data.DataLoader(
            valid_dataset,
            num_workers=self.config.dataloader_workers,
            batch_sampler=valid_sampler,
            collate_fn=collate_fn_preference_valid,
        )
        losses = []
        # apaga tudo que tem no repo de inferencia
        apaga_arquivos_inferencia(inferencia_path)
        # salva o state dict para o cara poder fazer a inferencia
        path_peso = Path(inferencia_path) / "pesos_validacao.pt"
        torch.save({"model": self.model.state_dict()}, path_peso.as_posix())
        # self.model_opt.eval()
        self.model.eval()
        torch.cuda.empty_cache()
        with torch.no_grad():
            for i, batch in tqdm(
                enumerate(valid_dataloader), total=len(valid_dataloader)
            ):
                batch = [b.to(device) for b in batch]

                phons_tokens, cond, idxs = batch
                run_batched_inference(cond, phons_tokens)

                # precisa salvar o GT de cada audio, vai ter que pegar do dataset
                for idx in idxs.detach().cpu().numpy():
                    gt = valid_dataset.metadata.loc[idx[0], "text_trgt"]
                    save_ground_truth_text(gt)
            # agora roda o transcript
            os.system(
                "/home/luis/projetos/SGCTA/venv/bin/python /home/luis/projetos/SGCTA/transcript.py"
            )
            # roda o wer e sim
            os.system(
                "/home/luis/projetos/SGCTA/venv_novo/bin/python /home/luis/projetos/SGCTA/data/preference/validation.py"
            )
            # pega o resultado
            resultados_path = Path(inferencia_path) / "metricas.txt"
            resultados = resultados_path.read_text(encoding="utf8")
            resultados_j = json.loads(resultados)
            valid_sim = resultados_j["sim"]
            valid_wer = resultados_j["wer"]
            valid_error = valid_sim - valid_wer / 100
            self.sw.add_scalar(
                "validation/loss", valid_error, global_step=self.update_steps
            )
            self.sw.add_scalar(
                "validation/sim", valid_sim, global_step=self.update_steps
            )
            self.sw.add_scalar(
                "validation/WER", valid_wer, global_step=self.update_steps
            )

        self.model.train()
        # self.model_opt.train()
        return valid_error

    def save_checkpoint(self, val_error):
        # salva checkpoint
        state_dict = {
            "model": self.model.state_dict(),
            "model_opt": self.model_opt.state_dict(),
            "model_scheduler": self.model_scheduler.state_dict(),
            "step": self.update_steps,
            "ckp_handler": self.ckp_handler,
        }
        self.ckp_handler.save_checkpoint(
            state_dict=state_dict,
            ckp_path=self.config.checkpoint_path + f"/models_{self.update_steps}.pt",
            metric=val_error,
        )
        # salva o ultimo tambem
        self.ckp_handler.save_last(
            state_dict=state_dict,
            ckp_path=self.config.checkpoint_path + f"/last.pt",
        )

    def train(self, train_dataset, valid_dataset):
        self.model_opt.zero_grad(set_to_none=True)
        # para se posicionar no dataset caso tenha que continuar o treinamento
        if self.from_last:
            real_steps = self.update_steps * self.config.accum_grad_steps
            real_epochs = real_steps // (len(train_dataset) // self.config.batch_size)
            real_steps = real_steps - real_epochs * (
                len(train_dataset) // self.config.batch_size
            )
        else:
            real_steps = 0
            real_epochs = 0

        for epoch in range(self.config.epochs):
            train_sampler = MelBucketBatchSampler(
                lengths=train_dataset.metadata.cond_gen_len.tolist(),
                batch_size=self.config.batch_size,
                bucket_size=self.config.batch_size,
                shuffle=True,
                start_batch_idx=real_steps,  # real_steps,
            )
            train_dataloader = torch.utils.data.DataLoader(
                train_dataset,
                num_workers=self.config.dataloader_workers,
                batch_sampler=train_sampler,
                collate_fn=collate_fn_preference_train,
            )
            # if real_epochs > 0:
            #     real_epochs -= 1
            #     continue

            for idx, batch in tqdm(
                enumerate(train_dataloader),
                total=len(train_dataloader),
                initial=real_steps,
            ):
                # if real_steps > 0:
                #     real_steps -= 1
                #     continue

                loss, media_pos, media_neg = self.train_step(batch)

                if self.training_steps % self.config.log_steps == 0:
                    self.log_step(loss, media_pos, media_neg)

                if self.training_steps % self.config.accum_grad_steps == 0:
                    self.update_step()

                if self.training_steps % self.config.eval_steps == 0:
                    val_error = self.validation(valid_dataset)
                    self.save_checkpoint(val_error)

                    if self.update_steps > self.config.warmup_steps:
                        self.stopper.update(val_error)
                    if (
                        self.stopper.stop
                        or self.update_steps >= self.config.max_training_steps
                    ):
                        self.stop_training_signal = True
                        break

                self.training_steps += 1
            # acabou uma epoca, volta o real steps para 0
            real_steps = 0
            if self.stop_training_signal:
                break
