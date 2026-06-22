import torch
import torch.nn as nn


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

    def forward(self, z):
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
