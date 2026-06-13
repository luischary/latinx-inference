lr = 3e-4
min_lr_percent = 0.3  # 0.8
betas = (0.9, 0.95)
weight_decay = 0.01
warmup_steps = 1_000  # 5_000
max_training_steps = 100_000  # 250_000  # 500_000
batch_size = 64  # 192
accum_grad_steps = 1  # 4  # 2
log_steps = 10 * accum_grad_steps
eval_steps = 1000 * accum_grad_steps  # 5000
start_discriminator = 20_000

discriminator_configs = {"patch_len": 16}

autoencoder_configs = {
    "num_layers": 6,
    "embed_dim": 512,
    "hidden_size": 2048,
    "num_heads": 8,
    "input_dim": 80,
    "codebook_size": 16384,
    "codebook_dim": 4,
    "patch_size": 16,
}

model_2_params = {
    "codebook_params": {
        "num_codebook_vectors": 32768,  # 16384,
        "latent_dim": 8,
        "embed_dim": 512,
        "beta": 0.25,
    },
    "encoder_params": {
        "img_channels": 1,
        "image_size": 64,
        "latent_channels": 512,
        "intermediate_channels": [64, 128, 256, 512],  # [64, 128, 128, 256, 512],
        "num_residual_blocks": 2,
        "dropout": 0.0,
        "attention_resolution": [],  # Atencao ja eh aplicada ao final  # [4],  # [16],
    },
    "decoder_params": {
        "img_channels": 1,
        "latent_channels": 512,
        "latent_size": 4,
        "intermediate_channels": [64, 128, 256, 512],  # [64, 128, 128, 256, 512],
        "num_residual_blocks": 2,
        "dropout": 0.0,
        "attention_resolution": [],  # atencao ja eh aplicada no comeco  # [4],  # [16],
    },
}

model_3_params = {
    "codebook_params": {
        "num_codebook_vectors": 4096,  # 16384,
        "latent_dim": 8,
        "embed_dim": 512,
        "beta": 0.25,
    },
    "encoder_params": {
        "img_channels": 1,
        "image_size": 64,
        "latent_channels": 512,
        "intermediate_channels": [64, 128, 256, 512],  # [64, 128, 128, 256, 512],
        "num_residual_blocks": 2,
        "dropout": 0.0,
        "attention_resolution": [],  # Atencao ja eh aplicada ao final  # [4],  # [16],
    },
    "decoder_params": {
        "img_channels": 1,
        "latent_channels": 512,
        "latent_size": 4,
        "intermediate_channels": [64, 128, 256, 512],  # [64, 128, 128, 256, 512],
        "num_residual_blocks": 2,
        "dropout": 0.0,
        "attention_resolution": [],  # atencao ja eh aplicada no comeco  # [4],  # [16],
    },
}

model_4_params = {
    "codebook_params": {
        "num_codebook_vectors": 4096,  # 16384,
        "latent_dim": 8,
        "embed_dim": 512,  # 512
        "beta": 0.25,
    },
    "encoder_params": {
        "img_channels": 1,
        "image_size": 64,
        "latent_channels": 512,  # precisa ser igual ao embed_dim do encoder
        "intermediate_channels": [
            8,
            64,
            128,
            512,
        ],  # [64, 128, 256, 512],  # [64, 128, 128, 256, 512],
        "num_residual_blocks": 2,
        "dropout": 0.0,
        "attention_resolution": [],  # Atencao ja eh aplicada ao final  # [4],  # [16],
    },
    "decoder_params": {
        "img_channels": 1,
        "latent_channels": 512,
        "latent_size": 8,  # serve para controlar onde vamos aplicar atencao
        "intermediate_channels": [64, 128, 384, 768],  # [64, 128, 128, 256, 512],
        "num_residual_blocks": 2,
        "dropout": 0.0,
        "attention_resolution": [],  # atencao ja eh aplicada no comeco  # [4],  # [16],
    },
}

# MODELO DO FINAL DO MESTRADO
model_5_params = {
    "codebook_params": {
        "num_codebook_vectors": 4096,  # 16384,
        "latent_dim": 8,
        "embed_dim": 512,  # 512
        "beta": 0.25,
    },
    "encoder_params": {
        "img_channels": 1,
        "image_size": 64,
        "latent_channels": 512,  # precisa ser igual ao embed_dim do encoder
        "intermediate_channels": [
            128,
            256,
            512,
        ],  # [64, 128, 256, 512],  # [64, 128, 128, 256, 512],
        "num_residual_blocks": 2,
        "dropout": 0.0,
        "attention_resolution": [],  # Atencao ja eh aplicada ao final  # [4],  # [16],
    },
    "decoder_params": {
        "img_channels": 1,
        "latent_channels": 512,
        "latent_size": 8,  # serve para controlar onde vamos aplicar atencao
        "intermediate_channels": [128, 384, 768],  # [64, 128, 128, 256, 512],
        "num_residual_blocks": 2,
        "dropout": 0.0,
        "attention_resolution": [],  # atencao ja eh aplicada no comeco  # [4],  # [16],
    },
}
# checkpoint_path = "modelos_treinados/vq_autoencoder/vq_autoencoder_v43"

model_6_params = {
    "codebook_params": {
        "num_codebook_vectors": 4096,  # 16384,
        "latent_dim": 8,
        "embed_dim": 512,  # 512
        "beta": 0.25,
    },
    "encoder_params": {
        "img_channels": 1,
        "image_size": 64,
        "latent_channels": 512,  # precisa ser igual ao embed_dim do encoder
        "intermediate_channels": [
            128,
            256,
            512,
            512,
        ],  # [64, 128, 256, 512],  # [64, 128, 128, 256, 512],
        "num_residual_blocks": 2,
        "dropout": 0.0,
        "attention_resolution": [],  # Atencao ja eh aplicada ao final  # [4],  # [16],
    },
    "decoder_params": {
        "img_channels": 1,
        "latent_channels": 512,
        "latent_size": 8,  # serve para controlar onde vamos aplicar atencao
        "intermediate_channels": [128, 256, 512, 512],  # [64, 128, 128, 256, 512],
        "num_residual_blocks": 2,
        "dropout": 0.0,
        "attention_resolution": [],  # atencao ja eh aplicada no comeco  # [4],  # [16],
    },
}

# checkpoint_path = "modelos_treinados/vq_autoencoder/vq_autoencoder_v44_1024"
checkpoint_path = "modelos_treinados/vq_autoencoder/ablation_vq_autoencoder_v43_disc"

changelog = {
    "v1": "treinado com l2_loss, 1 so camanda de projecao do decoder, discriminator start em 8k",
    "v2": "treinado com l1_loss, 2 camadas de projecao do decoder, discriminator start em 3k (mesmo que o warmup)",
    "V3": "treinando o discriminator junto desde o comeco",
    "v4": "mudando a parada para usar patches de 4 * 4 para encodar as imagens",
    "v5": "adicionando l2 e l1 losses, mudando o escalonamento das imagens, mudando a saida do decoder, normalizando o vetor do codebook",
    "v6": "voltando os patches para serem as colunas do spectrograma",
    "v7": "voltando a usar patches, mas verticalmente, tamanho 16. Aplicando tanh na saida do decoder.",
    "v8": "dando uma chance para um modelo baseado em convolucao para ver o que acontece",
    "v9": "convnet com lr 1e-4 ao inves de 1e-5",
    "v10": "convnet, dobro dos canais no discriminator, quadruplo do batch geral",
    "v11": "diminuindo o lr para 5e-5",
    "v12": "aumentando a quantidade de grupos para no maximo 4 canais por grupo na normalizacao. Reduzindo o batch para igual ao v9. Troquei tambem a forma de fazer o patch do discriminator",
    "v13": "adicionando dropout no resblock (0.1). Discriminator loss = media do fake e real",
    "v14": "aumentando o weight decay de 1e-4 para 0.05",
    "v15": "lr 1e-4, reduzindo a quantidade de blocos do modelo de 2 para 1 e weight decay de 0.05 para 0.01. Mudei o discriminator seguindo o paper mais fielmente",
    "v16": "removendo o discriminator",
    "v17": "colocando de volta o discriminator, mas so depois de 2k steps. Mexi tambem na proporcao das losses",
    "v18": "diminuindo os canais do discriminator (que tinha dobrado antes)",
    "v19": "diminuindo mais ainda os canais do discriminator (metade do paper agora)",  # ficou top
    "v20": "dobrando o numero de canais do modelo de 128 para 256 e as dimensoes do codebook de 4 para 8",
    "v21": "voltando os canais para 128, mantendo as dimensoes do codebook em 8 e mudando a saida e entrada do encoder e decoder para normalizacao por canal e kernel 1 na ultima e primeira convolucao. Decoder nao tinha normalizacao no comeco, estou adicionando tambem. Tambem inclui um batch norm na entrada do encoder pq o dado nao esta normalizado",
    "v22": "efficient net com equalizacao de parametros para v21",
    "v23": "efficient net anterior, mas com peso de 0.5 no adv loss",  # pessimo
    "v24": "reduzindo canais da efficient net de 64 para 32",  # efficient eh uma merda pra isso
    "v25": "volta para o modelo vqautoencoder. Mudando a loss do discriminator para hinge loss",
    "v26": "model_2 com parametros padrao",
    "v27": "mesmo modelo anterior mas aumentei os canais do discriminator para 64 ao inves de 16",
    "v28": "adicionando perceptual loss",
    "v29": "colocando perceptual como validacao, treinando o discriminator so tardiamente mesmo. Dropout para 0",
    "v30": "voltando o discriminator a treinar desde o inicio. Colocando o peso dele (estava sem) em 0.5",  # VENCEDOR, vamos treinar mais
    "v31": "trocando a saida do decoder por conv com kernel 1 ao inves de 3",
    "vfinal": "igual a v30 mas com batch size de 256 e por 500k steps (aprox. 10 epocas). Treinando no tamanho 64 e validando em 128. validando a cada 5k ao inves de 1k",
    "v32": "percebi que o parametro que determinava a atencao estava errado, com camadas de atencao extras e no lugar errado. Vamos remover todas as atencoes extras e deixar so no final do encoder e comeco do decoder para testar. Alem disso vamos dobrar o tamanho do codebook para 32k. Testar com batch 64 pra ser rapido.",
    "v33": "testando uma reducao de 8 vezes ao inves de 16. Ja sei que vai dar bom entao vou limitar o LR para quase nao cair (ficou muito pequeno nos anteriores) e dobrar o batch size pq vai ser AGORA",
    "v34": "continuando o treino do 33 mas com a base nova que os mels estavam meio cagados. Discriminator vai comecar antes em 2.5k ao inves de 5k. Warmpup tambem baixa de 5k para 2.5k",
    "v35": "testando sem lpips. Com batch maior (180 * 2 ao inves de 128)",
    "v36": "voltando o lpips pq ficou horrivel. Consertei o discriminator que tava com uma relu zuada no final fudendo tudo",
    "v37": "Mudando o dataser para utilizar mels raw ao inves de suas versoes transformadas em imagens para termos compatibilidade com o novo dataset criado",
    "v38": "Treinando o cara novo (20250131) com mels puros e a partir do checkpoint da versao 36",
    "v41": "continuacao do 40 pq eu vi que tava com a dimensao do codebook errada",
    "v42": "diminui os parametros da rede pra treinar mais rapido mas ficou meio merda",
    "v43": "Modelo final do mestrado comprimindo 4x o mel",
}


# adicionar dropout no resblock
# usar um normalizador de losses para normalizarmos e controlar melhor os pesos
# Mudar a quantidade de grupos para um numero igual a quantidade de canais (totalmente normalizado por canal)
# reduzir o tramanho da rede que esta maior que a do lecun
