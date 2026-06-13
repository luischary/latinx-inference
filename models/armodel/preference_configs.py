lr = 1e-6  # 5e-5  # 2e-4  # 1e-4
min_lr_percent = 0.001
betas = (0.9, 0.95)
weight_decay = 1e-2  # 0.01
warmup_steps = 200  # 10_000  # 10_000
max_training_steps = 4_000  # 100_000  # 300_000
batch_size = 1  # 8  # 64  # 8
validation_batch_size = 8  # 8
accum_grad_steps = 16  # 8  # 32  # 64  # 32  # 13  # 1
log_steps = 10 * accum_grad_steps
eval_steps = 400 * accum_grad_steps
dataloader_workers = 4
grad_scaler_init_scale = 2**10  # 2**13
epochs = 15


decoder_params = {
    "codec_embed_dim": 128,
    "pos_embed_dim": 32,
    "embed_dim": 768,
    "hidden_size": 768 * 4,
    "text_embed_size": 768,
    "num_layers": 8,
    "num_heads": 12,
    "dropout": 0.05,
    "attention_window_size": -1,
    "max_tokens": 2048,
    "audio_vocab_size": 32768 + 3,
    "phon_vocab_size": 1052,
}

# v7
decoder_params = {
    "codec_embed_dim": 768,
    "pos_embed_dim": 16,  # deixa dois tercos pelo menos para o codec
    "embed_dim": 768,
    "hidden_size": 768 * 4,
    "text_embed_size": 768,
    "num_layers": 8,
    "num_heads": 12,
    "dropout": 0.05,
    "attention_window_size": -1,
    "max_tokens": 8192,
    "audio_vocab_size": 4096 + 3,
    "phon_vocab_size": 860,
}

# v8
decoder_params = {
    "codec_embed_dim": 1024,
    "pos_embed_dim": 16,  # deixa dois tercos pelo menos para o codec
    "embed_dim": 1024,
    "hidden_size": 1024 * 4,
    "text_embed_size": 1024,
    "num_layers": 12,
    "num_heads": 16,
    "dropout": 0.05,
    "attention_window_size": -1,
    "max_tokens": 8192 + 4096,  # margem de seguranca
    "audio_vocab_size": 4096 + 3,
    "phon_vocab_size": 860,
}

finetuned_decoder_params = {
    "codec_embed_dim": 1024,
    "pos_embed_dim": 16,  # deixa dois tercos pelo menos para o codec
    "embed_dim": 1024,
    "hidden_size": 1024 * 4,
    "text_embed_size": 1024,
    "num_layers": 12,
    "num_heads": 16,
    "dropout": 0.05,
    "attention_window_size": -1,
    "max_tokens": 8192 + 4096,  # margem de seguranca
    "audio_vocab_size": 4096 + 3 + 2,
    "phon_vocab_size": 860,
}

# v1
# decoder_params = {
#     "codec_embed_dim": 128,
#     "pos_embed_dim": 32,
#     "embed_dim": 512,
#     "hidden_size": 512 * 4,
#     "text_embed_size": 512,
#     "num_layers": 8,
#     "num_heads": 16,
#     "dropout": 0.05,
#     "attention_window_size": -1,
#     "max_tokens": 2048,
#     "audio_vocab_size": 32768 + 3,
#     "phon_vocab_size": 1052,
# }

# standard = total batch = 8
# hb = total batch = 16

checkpoint_path = "modelos_treinados/auto-regressive/preference/400k_basev5_hb"
# checkpoint_path = "modelos_treinados/auto-regressive/finetunning/teste"

changelog = {
    "v1": "treinando com os parametros padrao",
    "v2": "finetunning do modelo maior, stackedmeldecoder v2",
    "v6": "nova arquitetura, mudei a ordem dos paddings para virem antes do texto e do condicionamento.",
    "v6_v2": "Mudei para remover os paddings tanto do texto como do condicionamento e deixar so na geracao. Nao ficou muito bom. Tiver que treinar com batch 1 por conta das diferencas de shape",
    "v6_v3": "Voltando a ter paddings a direita, tanto do texto como do condicionamento, porem, os tokens de BOS e EOS do condicionamento ja sao os tokens especificos. FICOU BEM MELHOR",
    "v6_v4": "Modelo treinado com a base de speakers feita por similaridade e com os parametros que eu estava usando ate entao. Treinou em apenas 25% da base. grad accum = 16 e batch = 4",
    "v6_8_v1": "Arquitetura v8 (maior). Pre treinado com 315k steps. COND + PHONS + AUDIO todos com padding a direita e com a base v2 (mais balanceada e mais similaridade de speakers). Total = 1.4 epocas.",
    "v6_8_v2": "Mais no estilo do vall e X. PHONS + PHONS + AUDIO + AUDIO",
    "v6_8_v3": "Base com sampling aleatorio mas com todos os filtros novos para maior qualidade. COND + PHONS + AUDIO",
    "basev4": "base como eu fazia antes, fazendo o sampling na mao mesmo para balancear",
    "basev5": "base com o sampling dependendo da similaridade, nao deu muito certo",
    "basev6": "base com o balanceamento levando em consideracao inclusive o f0 e nao a contagem de videos, ficou menor a mais diversa, parece bom",
    "basev7": "como o anterior divergiu, coloquei um terco da base para ser a geracao normal, vamos ver se funciona. v1. grad clip 1, v2 grad clip 100, v3 grad_clip 200, v4 lr 1e-5 grad clip 100",
}
