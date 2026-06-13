lr = 2e-4  # 2e-4  # 1e-4
min_lr_percent = 0.01
betas = (0.9, 0.95)
weight_decay = 1e-3  # 0.01
warmup_steps = 5_000  # 10_000  # 10_000
max_training_steps = 400_000  # 100_000  # 300_000
batch_size = 2  # 4  # 8  # 12  # 8  # 64  # 8
validation_batch_size = 4  # 8
accum_grad_steps = 16  # 16  # 21  # 32 # 13  # 1
log_steps = 10 * accum_grad_steps
eval_steps = 1000 * accum_grad_steps
dataloader_workers = 4
grad_scaler_init_scale = 2**10  # 2**13
epochs = 10

# Arquiteturas v2 e v3
decoder_params = {
    "codec_embed_dim": 128,  # racional do total de embeddings
    "pos_embed_dim": 16,  # deixa dois tercos pelo menos para o codec
    "embed_dim": 768,
    "hidden_size": 768 * 4,
    "text_embed_size": 768,
    "num_layers": 12,
    "num_heads": 12,
    "dropout": 0.05,
    "attention_window_size": -1,
    "max_tokens": 2048,
    "audio_vocab_size": 4096 + 3,
    "phon_vocab_size": 860,
}

mel_decoder_params = {
    "codec_embed_dim": 768,  # mesmo embed dim do decoder para desacoplar
    "embed_dim": 768,
    "hidden_size": 768 * 4,
    "num_layers": 1,
    "num_heads": 12,
    "dropout": 0.05,
    "max_tokens": 2048,
    "audio_vocab_size": 4096 + 3,
}

# arquitetura flatten
decoder_params = {
    "codec_embed_dim": 512,
    "pos_embed_dim": 16,  # deixa dois tercos pelo menos para o codec
    "embed_dim": 512,
    "hidden_size": 512 * 4,
    "text_embed_size": 512,
    "num_layers": 12,
    "num_heads": 8,
    "dropout": 0.05,
    "attention_window_size": -1,
    "max_tokens": 8192,
    "audio_vocab_size": 4096 + 3,
    "phon_vocab_size": 860,
}

# v4
decoder_params = {
    "codec_embed_dim": 128,
    "pos_embed_dim": 16,  # deixa dois tercos pelo menos para o codec
    "embed_dim": 128,
    "hidden_size": 128 * 4,
    "text_embed_size": 128,
    "num_layers": 24,
    "num_heads": 4,
    "dropout": 0.05,
    "attention_window_size": -1,
    "max_tokens": 8192,
    "audio_vocab_size": 4096 + 3,
    "phon_vocab_size": 860,
}

# v5
# decoder_params = {
#     "codec_embed_dim": 1536,
#     "pos_embed_dim": 16,  # deixa dois tercos pelo menos para o codec
#     "embed_dim": 1536,
#     "hidden_size": 1536 * 4,
#     "text_embed_size": 1536,
#     "num_layers": 4,
#     "num_heads": 12,
#     "dropout": 0.05,
#     "attention_window_size": -1,
#     "max_tokens": 8192,
#     "audio_vocab_size": 4096 + 3,
#     "phon_vocab_size": 860,
# }

# v6
decoder_params = {
    "codec_embed_dim": 256,
    "pos_embed_dim": 16,  # deixa dois tercos pelo menos para o codec
    "embed_dim": 256,
    "hidden_size": 256 * 4,
    "text_embed_size": 256,
    "num_layers": 24,
    "num_heads": 4,
    "dropout": 0.05,
    "attention_window_size": -1,
    "max_tokens": 8192,
    "audio_vocab_size": 4096 + 3,
    "phon_vocab_size": 860,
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
    "max_tokens": 8192,
    "audio_vocab_size": 4096 + 3,
    "phon_vocab_size": 860,
}

# v2
# decoder_params = {
#     "codec_embed_dim": 128,
#     "pos_embed_dim": 32,
#     "embed_dim": 768,
#     "hidden_size": 768 * 4,
#     "text_embed_size": 768,
#     "num_layers": 8,
#     "num_heads": 12,
#     "dropout": 0.05,
#     "attention_window_size": -1,
#     "max_tokens": 2048,
#     "audio_vocab_size": 32768 + 3,
#     "phon_vocab_size": 1052,
# }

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

checkpoint_path = "modelos_treinados/auto-regressive/pre-train/v6_oficial_8_8k_2"

# checkpoint_path = (
#     "modelos_treinados/auto-regressive/pre-train/v3_8l_512dim_32pos_alllang"
# )

changelog = {
    "v1": "treinando com os parametros padrao",
    "v2": "fazendo um modelo um pouco maior",
    "v3": "modelo menor, mas sem positional encoding absoluto do texto e do audio (stackedmeldecoderv2)",
    "v4": "versao maior do v3",
    "v5_teste_1": "Teste pequeno com a arquitetura V2 mas dados novos (v2). Modelo com 25MM de parametros",
    "v5_teste_1_1": "Teste pequeno com a arquitetura V3 mas dados novos (v2).Apenas uma camada de projecao com o mesmo tamanho de embedding. Modelo com 7.7MM de parametros",
    "v5_teste_1_2": "Desacoplando o cara da arquitetura v3 que faz a projecao, sem ganho nenhum",
    "v5_teste_1_3": "Aumentando o embedding e heads para o dobro do cara que faz a projecao da v3 (ainda uma camada)",
    "v5_teste_1_4": "Aumentando a quantidade de camadas de projecao para 2. Nao teve efeito relevante",
    "v5_oficial_1": "Arquitetura v3",
    "v5_oficial_2": "Arquitetura v2. Aumentando o embedding do codec de 32 para 128",
    "v5_oficial_3": "igual o anterior mas com o controle do decay e inicializacao da rede corretos",
    "v5_oficial_4": "Continuacao do treinamento do anterior, mas substituindo a arqutietura v2 pela v3 e congelando a v2. Apenas uma camada",
    "v5_teste_2_1": "Testando uma variavao do oficial 4. Reduzindo a projecao pela metade",
    "v5_teste_2_2": "Testando uma variavao do oficial 4. Reduzindo a projecao pela metade e dobrando a quantidade de camadas",
    "v5_teste_2_3": "Testando uma variavao do oficial 4. Reduzindo a projecao pela metade, 1 camada e treinando full",
    "v5_teste_2_4": "Testando uma variavao do oficial 4. Reduzindo a projecao pela metade, 2 camadas e treinando full",
    "v6_teste_0_1": "Arquitetura flatten.",
    "v6_teste_0_2": "Arquitetura flatten. Com positional encoding",
    "v6_teste_0_3": "Arquitetura flatten. Com positional encoding. Com sequencia de 8k",
    "v6_teste_0_4": "Arquitetura flatten. Com positional encoding. Com sequencia de 8k. Modelo pequenino com 128 emb e 24 layers",
    "v6_teste_0_5": "Arquitetura flatten. Com positional encoding. Com sequencia de 8k. Modelo grande com 1536 emb e 4 layers",
}

# V12
# transfer learning from speaker verification to multispeaker text-to-speech synthesis
# fazer o embedding do speaker com uma quantidade menor de audio (um paper usou 1.6 segundos)
# o mesmo paper comparou esses trechinhos ja pre-selecionados igualzinho eu fiz.
# para usar na inferencia ele rodou o mesmo modelo no audio (0.8s) de maneira janelada, com overlap de 50%
# e no final usou o embedding medio de tudo como o embedding condicionante. Este ele concatenou na entrada do decoder
# para obter as representacoes fieis a voz da pessoa.
# no paper o embedding dele tinha tamanho 256

# vamos concatenar o embedding do speaker no embedding do decoder. De repente da ate para finetunar o embedder
# junto com o modelo completo

# outra coisa... o modelo esta perdendo a ordem do que falar quando a entrada de texto fica maior.
# para resolver isso, acho que eh questao de ter um encoding absoluto de posicao no decoder para aplicar no que vem
# do encoder. De repente pode ser ate o mesmo que eu uso ja no decoder
