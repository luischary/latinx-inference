model_5_params = {
    "codebook_params": {
        "num_codebook_vectors": 4096,
        "latent_dim": 8,
        "embed_dim": 512,
        "beta": 0.25,
    },
    "encoder_params": {
        "img_channels": 1,
        "image_size": 64,
        "latent_channels": 512,
        "intermediate_channels": [
            128,
            256,
            512,
        ],
        "num_residual_blocks": 2,
        "dropout": 0.0,
        "attention_resolution": [],
    },
    "decoder_params": {
        "img_channels": 1,
        "latent_channels": 512,
        "latent_size": 8,
        "intermediate_channels": [128, 384, 768],
        "num_residual_blocks": 2,
        "dropout": 0.0,
        "attention_resolution": [],
    },
}
