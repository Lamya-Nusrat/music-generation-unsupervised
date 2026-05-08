import torch
import torch.nn as nn

from config import N_PITCHES, PIANOROLL_SEQ_LEN, AE_HIDDEN_DIM, AE_LATENT_DIM


class LSTMAutoencoder(nn.Module):
    def __init__(
        self,
        input_dim=N_PITCHES,
        hidden_dim=AE_HIDDEN_DIM,
        latent_dim=AE_LATENT_DIM,
        seq_len=PIANOROLL_SEQ_LEN,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.latent_dim = latent_dim

        # Encoder compresses the input piano-roll sequence into one hidden state.
        self.encoder_lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.to_latent = nn.Linear(hidden_dim, latent_dim)

        # Decoder expands the latent vector back into a full piano-roll sequence.
        self.latent_to_hidden = nn.Linear(latent_dim, hidden_dim)
        self.decoder_lstm = nn.LSTM(latent_dim, hidden_dim, batch_first=True)
        self.output_layer = nn.Linear(hidden_dim, input_dim)

    def encode(self, x):
        # Use the final encoder hidden state as the sequence representation.
        _, (h, _) = self.encoder_lstm(x)
        h = h[-1]
        z = self.to_latent(h)
        return z

    def decode(self, z):
        batch_size = z.size(0)

        # Repeat the latent vector across all time steps for the decoder input.
        decoder_input = z.unsqueeze(1).repeat(1, self.seq_len, 1)

        # Initialize decoder hidden state from the latent vector.
        h0 = torch.tanh(self.latent_to_hidden(z)).unsqueeze(0)
        c0 = torch.zeros_like(h0)

        out, _ = self.decoder_lstm(decoder_input, (h0, c0))
        logits = self.output_layer(out)

        # Sigmoid converts logits into piano-roll activation probabilities.
        return torch.sigmoid(logits)

    def forward(self, x):
        z = self.encode(x)
        recon = self.decode(z)
        return recon, z