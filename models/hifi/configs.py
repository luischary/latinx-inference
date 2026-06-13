model_dim = 512  # 256  # 512  # 256
n_mels = 80
lr = 1e-5  # 1e-5  # 2e-4
betas = (0.95, 0.98)
weight_decay = 1e-2

batch_size = 16  # 32
eval_steps = 2_500
log_steps = 10
max_training_steps = 30_000  # 2_500_000  # 1_000_000
warmup_steps = 2_500  # 2_500
accum_steps = 2

max_mel_train = 128
max_mel_valid = 512

max_grad_norm_d = None
max_grad_norm_g = None
amp_warmup_steps = 1_300_000  # 30_000

checkpoint_path = (
    "/home/luis/projetos/SGCTA/modelos_treinados/hifi/hifi_novo_big_v3_finetuned"
)

generator_configs = [
    {
        "in_channels": model_dim,
        "out_channels": int(model_dim / 2),
        "upsample_kernel_size": 16,
        "upsample_stride": 4,
        "upsample_padding": 6,
    },
    {
        "in_channels": int(model_dim / 2),
        "out_channels": int(model_dim / 4),
        "upsample_kernel_size": 16,
        "upsample_stride": 4,
        "upsample_padding": 6,
    },
    {
        "in_channels": int(model_dim / 4),
        "out_channels": int(model_dim / 8),
        "upsample_kernel_size": 4,
        "upsample_stride": 4,
        "upsample_padding": 0,
    },
    {
        "in_channels": int(model_dim / 8),
        "out_channels": int(model_dim / 16),
        "upsample_kernel_size": 4,
        "upsample_stride": 2,
        "upsample_padding": 1,
    },
]

MPD2_configs = {
    "period": 2,
    "n_layers": 5,
    "strides": [3, 3, 3, 3, 3],
    "paddings": [2, 1, 2, 2, 1],
    "kernels": [5, 5, 5, 5, 5],
    "channels": [32, 128, 512, 1024, 1024],
}

MPD3_configs = {
    "period": 3,
    "n_layers": 5,
    "strides": [3, 3, 3, 3, 3],
    "paddings": [1, 2, 2, 1, 1],
    "kernels": [5, 5, 5, 5, 5],
    "channels": [32, 128, 512, 1024, 1024],
}

MPD5_configs = {
    "period": 5,
    "n_layers": 5,
    "strides": [3, 3, 3, 3, 3],
    "paddings": [2, 3, 1, 1, 1],
    "kernels": [5, 5, 5, 5, 5],
    "channels": [32, 128, 512, 1024, 1024],
}

MPD7_configs = {
    "period": 7,
    "n_layers": 5,
    "strides": [3, 3, 3, 3, 3],
    "paddings": [1, 2, 1, 0, 2],
    "kernels": [5, 5, 5, 5, 5],
    "channels": [32, 128, 512, 1024, 1024],
}

MPD11_configs = {
    "period": 11,
    "n_layers": 5,
    "strides": [3, 3, 3, 3, 3],
    "paddings": [1, 1, 0, 2, 0],
    "kernels": [5, 5, 5, 5, 5],
    "channels": [32, 128, 512, 1024, 1024],
}

changelog = {
    "img_hifi_v0": {
        "parameters": [
            {
                "in_channels": model_dim,
                "out_channels": 64,
                "upsample_kernel_size": 16,
                "upsample_stride": 4,
                "upsample_padding": 6,
            },
            {
                "in_channels": 64,
                "out_channels": 32,
                "upsample_kernel_size": 16,
                "upsample_stride": 4,
                "upsample_padding": 6,
            },
            {
                "in_channels": 32,
                "out_channels": 16,
                "upsample_kernel_size": 4,
                "upsample_stride": 4,
                "upsample_padding": 0,
            },
            {
                "in_channels": 16,
                "out_channels": 8,
                "upsample_kernel_size": 4,
                "upsample_stride": 2,
                "upsample_padding": 1,
            },
        ],
        "training": {
            "model_dim": 128,
            "n_mels": 80,
            "lr": 2e-4,
            "betas": (0.95, 0.98),
            "weight_decay": 1e-2,
            "batch_size": 32,
            "eval_steps": 2_500,
            "log_steps": 10,
            "max_training_steps": 1_000_000,
            "warmup_steps": 2_500,
            "max_mel_train": 128,
            "max_mel_valid": 512,
        },
    },
    "hifi_novo_v1": "modelo treinado com o pipeline mais correto, os input mels sao gerados online pelo autoencoder, arrumando o problema de sincronizacao. Modelo treinado apenas com os audios ja filtrados pela qualidade",
}
