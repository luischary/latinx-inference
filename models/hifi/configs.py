model_dim = 512
n_mels = 80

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
