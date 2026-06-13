from typing import List

import torch
import torch.nn as nn
from tqdm import tqdm


class Codebook(nn.Module):
    def __init__(self, num_codebook_vectors, latent_dim, beta):
        super(Codebook, self).__init__()
        self.num_codebook_vectors = num_codebook_vectors
        self.latent_dim = latent_dim
        self.beta = beta

        self.embedding = nn.Embedding(self.num_codebook_vectors, self.latent_dim)
        self.embedding.weight.data.uniform_(
            -1.0 / self.num_codebook_vectors, 1.0 / self.num_codebook_vectors
        )

    def forward(self, z):
        z = z.permute(0, 2, 3, 1).contiguous()
        z_flattened = z.view(-1, self.latent_dim)

        d = (
            torch.sum(z_flattened**2, dim=1, keepdim=True)
            + torch.sum(self.embedding.weight**2, dim=1)
            - 2 * (torch.matmul(z_flattened, self.embedding.weight.t()))
        )

        min_encoding_indices = torch.argmin(d, dim=1)
        z_q = self.embedding(min_encoding_indices).view(z.shape)

        loss = torch.mean((z_q.detach() - z) ** 2) + self.beta * torch.mean(
            (z_q - z.detach()) ** 2
        )

        z_q = z + (z_q - z).detach()

        z_q = z_q.permute(0, 3, 1, 2)

        return z_q, min_encoding_indices, loss


class ProjectionCodebook(nn.Module):
    def __init__(self, num_codebook_vectors, latent_dim, beta, embed_dim):
        super(ProjectionCodebook, self).__init__()
        self.num_codebook_vectors = num_codebook_vectors
        self.latent_dim = latent_dim
        self.beta = beta
        self.embed_dim = embed_dim

        self.embedding = nn.Embedding(self.num_codebook_vectors, self.latent_dim)
        self.embedding.weight.data.normal_(mean=0, std=1 / self.latent_dim)

        self.proj_in = nn.Linear(embed_dim, latent_dim)
        self.proj_out = nn.Linear(latent_dim, embed_dim)
        self.latent_norm = nn.LayerNorm(latent_dim)

        # self.initialize()

    @torch.no_grad()
    def initialize(self):
        # so para tentar deixar os vetores mais distantes uns dos outros
        for _ in tqdm(range(self.num_codebook_vectors)):
            m = self.embedding.weight @ self.embedding.weight.T
            indice_mais_parecido = m.sum(dim=1).abs().argmax()
            self.embedding.weight.data[indice_mais_parecido, :] = (
                torch.randn((self.latent_dim,)) / self.latent_dim
            )

    def forward(self, z):
        # z shape on transformer = [batch, len, embed_dim]
        z_flattened = z.view(-1, self.embed_dim)
        z_flattened = self.proj_in(z_flattened)
        z_flattened = self.latent_norm(z_flattened)

        d = (
            torch.sum(z_flattened**2, dim=1, keepdim=True)
            + torch.sum(self.embedding.weight**2, dim=1)
            - 2 * (torch.matmul(z_flattened, self.embedding.weight.t()))
        )

        min_encoding_indices = torch.argmin(d, dim=1)
        z_q = self.proj_out(self.embedding(min_encoding_indices)).view(z.shape)

        loss = torch.mean((z_q.detach() - z) ** 2) + self.beta * torch.mean(
            (z_q - z.detach()) ** 2
        )

        z_q = z + (z_q - z).detach()

        return z_q, min_encoding_indices, loss


# do paper "Adressing Representation Collapse in Vector Quantized models with one Linear Layer"
class SimProjectionCodebook(nn.Module):
    def __init__(self, num_codebook_vectors, latent_dim, beta, embed_dim):
        super(SimProjectionCodebook, self).__init__()
        self.num_codebook_vectors = num_codebook_vectors
        self.latent_dim = latent_dim
        self.beta = beta
        self.embed_dim = embed_dim

        self.embedding = nn.Embedding(self.num_codebook_vectors, self.latent_dim)
        self.embedding.weight.data.normal_(mean=0, std=1 / self.latent_dim)
        # self.embedding.requires_grad_(False)

        self.proj_in = nn.Linear(embed_dim, latent_dim)
        self.proj_out = nn.Linear(latent_dim, embed_dim)
        self.latent_norm = nn.LayerNorm(latent_dim)
        self.W = nn.Linear(latent_dim, latent_dim)  # proposto pelo paper

        self.initialize()

    @torch.no_grad()
    def initialize(self):
        # so para tentar deixar os vetores mais distantes uns dos outros
        # for i in tqdm(range(self.num_codebook_vectors)):
        #     m = self.embedding.weight[i, :] @ self.embedding.weight.T
        #     # indice_mais_parecido = m.sum(dim=1).abs().argmax()
        #     indice_mais_parecido = m.argmax()
        #     melhor = False
        #     while not melhor:
        #         novo = (
        #             torch.randn((self.latent_dim,), device=m.device) / self.latent_dim
        #         )
        #         d_nova = torch.dot(self.embedding.weight[i, :], novo)
        #         if d_nova < m[indice_mais_parecido]:
        #             melhor = True
        #     self.embedding.weight.data[indice_mais_parecido, :] = novo
        with torch.no_grad():
            w = self.embedding.weight
            self.embedding.weight[:] = w / (w.norm(dim=1, keepdim=True) + 1e-6)

    def forward(self, z):
        # z shape on transformer = [batch, len, embed_dim]
        with torch.cuda.amp.autocast(enabled=False):
            z_flattened = z.view(-1, self.embed_dim)
            z_flattened = self.proj_in(z_flattened)
            z_flattened = self.latent_norm(z_flattened)

            w_weight = self.W(self.embedding.weight)

            d = (
                torch.sum(z_flattened**2, dim=1, keepdim=True)
                + torch.sum(w_weight**2, dim=1)
                - 2 * (torch.matmul(z_flattened, w_weight.t()))
            )

            min_encoding_indices = torch.argmin(d, dim=1)
            z_q = self.proj_out(self.W(self.embedding(min_encoding_indices))).view(
                z.shape
            )

            loss = torch.mean((z_q.detach() - z) ** 2) + self.beta * torch.mean(
                (z_q - z.detach()) ** 2
            )

            z_q = z + (z_q - z).detach()

        return z_q, min_encoding_indices, loss


class HCodebook(nn.Module):
    def __init__(
        self,
        num_codebooks,
        num_codebook_vectors,
        latent_dim,
        beta,
        codebooks_vectors: List = None,
    ):
        super().__init__()

        self.num_codebooks = num_codebooks
        self.num_codebook_vectors = num_codebook_vectors
        self.latent_dim = latent_dim
        self.beta = beta
        self.codebooks = nn.ModuleList()

        if codebooks_vectors is not None:
            for num_codebook_vectors in codebooks_vectors:
                self.codebooks.append(
                    Codebook(
                        num_codebook_vectors=num_codebook_vectors,
                        latent_dim=latent_dim,
                        beta=beta,
                    )
                )
        else:
            for _ in range(num_codebooks):
                self.codebooks.append(
                    Codebook(
                        num_codebook_vectors=num_codebook_vectors,
                        latent_dim=latent_dim,
                        beta=beta,
                    )
                )

    def forward(self, z):
        overall_loss = torch.zeros((1,)).to(z.device)
        final_z_q = torch.zeros_like(z)
        encoding_indices = []

        for book in self.codebooks:
            z_q, min_encoding_indices, loss = book(z)

            encoding_indices.append(min_encoding_indices)
            final_z_q += z_q
            overall_loss += loss
            z = z - z_q  # residual

        return final_z_q, torch.stack(encoding_indices, dim=-1), overall_loss
