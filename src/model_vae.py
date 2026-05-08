import torch
import torch.nn as nn

from config import N_PITCHES, PIANOROLL_SEQ_LEN, VAE_HIDDEN_DIM, VAE_LATENT_DIM


class MusicVAE(nn.Module):
    def __init__(
        self,
        input_dim=N_PITCHES,
        hidden_dim=VAE_HIDDEN_DIM,
        latent_dim=VAE_LATENT_DIM,
        seq_len=PIANOROLL_SEQ_LEN,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.latent_dim = latent_dim

        # Encoder compresses the input piano-roll sequence into a hidden state.
        self.encoder_lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)

        # The VAE latent space is represented by a mean and log-variance.
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        # Decoder reconstructs a piano-roll sequence from a sampled latent vector.
        self.latent_to_hidden = nn.Linear(latent_dim, hidden_dim)
        self.decoder_lstm = nn.LSTM(latent_dim, hidden_dim, batch_first=True)
        self.output_layer = nn.Linear(hidden_dim, input_dim)

    def encode(self, x):
        # Use the final encoder hidden state to estimate the latent distribution.
        _, (h, _) = self.encoder_lstm(x)
        h = h[-1]

        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)

        return mu, logvar

    def reparameterize(self, mu, logvar):
        # Reparameterization allows sampling while keeping the model differentiable.
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)

        return mu + eps * std

    def decode(self, z):
        # Repeat the latent vector across all time steps for sequence decoding.
        decoder_input = z.unsqueeze(1).repeat(1, self.seq_len, 1)

        # Initialize decoder hidden state from the latent vector.
        h0 = torch.tanh(self.latent_to_hidden(z)).unsqueeze(0)
        c0 = torch.zeros_like(h0)

        out, _ = self.decoder_lstm(decoder_input, (h0, c0))
        logits = self.output_layer(out)

        # Sigmoid converts logits into piano-roll activation probabilities.
        return torch.sigmoid(logits)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)

        return recon, mu, logvar, z