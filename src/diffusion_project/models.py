import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionLayer(nn.Module):
    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.attention = nn.MultiheadAttention(dim, num_heads=num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.Mish(),
            nn.Linear(4 * dim, dim),
        )

    def forward(self, x):
        attn_output, _ = self.attention(x, x, x)
        x = self.norm1(x + attn_output)
        ff_output = self.ff(x)
        x = self.norm2(x + ff_output)
        return x


class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.Mish(),
            nn.Linear(dim, dim),
        )

    def forward(self, x):
        return x + self.block(x)


class DiffusionModel(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        hidden_dim=256,
        time_dim=256,
        seq_length=30,
        num_numeric_features=0,
        alphas_cumprod=None,
        alphas=None,
        betas=None,
        num_classes=1000,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.time_dim = time_dim
        self.seq_length = seq_length
        self.num_numeric_features = num_numeric_features
        self.num_classes = num_classes

        if alphas_cumprod is not None:
            self.register_buffer("alphas_cumprod", torch.tensor(alphas_cumprod, dtype=torch.float32))
        if alphas is not None:
            self.register_buffer("alphas", torch.tensor(alphas, dtype=torch.float32))
        if betas is not None:
            self.register_buffer("betas", torch.tensor(betas, dtype=torch.float32))

        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        self.input_upscale = nn.Linear(input_dim, hidden_dim)
        self.rnn = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        self.attention = AttentionLayer(hidden_dim)

        self.output_layer = nn.Sequential(
            nn.Linear(hidden_dim + time_dim, hidden_dim),
            nn.SiLU(),
            ResidualBlock(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            ResidualBlock(hidden_dim),
            nn.Linear(hidden_dim, output_dim),
        )

        self.class_embedding = nn.Embedding(num_classes + 1, hidden_dim)

    def to(self, device):
        super().to(device)
        self.alphas_cumprod = self.alphas_cumprod.to(device)
        self.alphas = self.alphas.to(device)
        self.betas = self.betas.to(device)
        return self

    def forward(self, x, t, c=None):
        batch_size, seq_len, _ = x.shape

        t_emb = self.time_mlp(t)
        t_emb = t_emb.unsqueeze(1).expand(-1, seq_len, -1)

        x = self.input_upscale(x)
        x, _ = self.rnn(x)
        x = self.attention(x)

        if c is None:
            c = torch.full((x.shape[0],), self.num_classes, device=x.device)
        else:
            c = torch.where(c == -1, self.num_classes, c)

        if c.dim() == 1:
            c = c.unsqueeze(1).expand(-1, x.size(1))

        class_emb = self.class_embedding(c)
        x = x + class_emb

        x = torch.cat([x, t_emb], dim=-1)

        output = self.output_layer(x)
        output_cont = output[:, :, : self.num_numeric_features]
        output_disc = output[:, :, self.num_numeric_features :]

        output_disc = F.gumbel_softmax(output_disc, tau=1.0, hard=False, dim=-1)

        return output_cont, output_disc

    def compute_score(self, x, t, c=None):
        x_cont, x_disc = x[:, :, : self.num_numeric_features], x[:, :, self.num_numeric_features :]

        output_cont, output_disc = self.model(x, t, c)

        lambda_t = self.interpolate_alphas_cumprod(t).unsqueeze(1).unsqueeze(1)

        score_cont = (1 / torch.sqrt(lambda_t)) * (output_cont - x_cont / torch.sqrt(lambda_t))
        score_disc = (1 / torch.sqrt(lambda_t)) * (output_disc - x_disc / torch.sqrt(lambda_t))

        return torch.cat([score_cont, score_disc], dim=-1).float()

    def compute_loss(self, x_0, x_t, t):
        predicted_noise = self(x_t, t)

        loss = 0
        for i, feat_type in enumerate(self.feature_types):
            if feat_type == "continuous":
                loss += F.mse_loss(predicted_noise[:, :, i], x_0[:, :, i] - x_t[:, :, i])
            else:
                loss += F.cross_entropy(
                    predicted_noise[:, :, i].view(-1, predicted_noise.shape[-1]),
                    x_0[:, :, i].long().view(-1),
                )

        return loss

    def interpolate_alphas_cumprod(self, t):
        low = torch.floor(t).long()
        high = torch.ceil(t).long()
        w = t - low.float()
        return (1 - w) * self.alphas_cumprod[low] + w * self.alphas_cumprod[high]

    def interpolate_alphas(self, t):
        return self._interpolate_tensor(self.alphas, t)

    def interpolate_betas(self, t):
        return self._interpolate_tensor(self.betas, t)

    def _interpolate_tensor(self, tensor, t):
        low = torch.floor(t).long()
        high = torch.ceil(t).long()
        w = t - low.float()
        return (1 - w) * tensor[low] + w * tensor[high]

    @staticmethod
    def get_timestep_embedding(timesteps, embedding_dim):
        assert len(timesteps.shape) == 1, "Timesteps should be a 1-D tensor"
        half_dim = embedding_dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, dtype=torch.float32) * -emb)
        emb = emb.to(device=timesteps.device)
        emb = timesteps.float()[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        if embedding_dim % 2 == 1:
            emb = torch.nn.functional.pad(emb, (0, 1, 0, 0))
        return emb


class EnhancedDiffusionModel(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        hidden_dim=128,
        time_dim=128,
        seq_length=10,
        num_layers=4,
        num_heads=8,
        num_numeric_features=0,
        alphas_cumprod=None,
        alphas=None,
        betas=None,
        num_classes=1000,
        feature_types=None,
        feature_dims=None,
        feature_specific_params=None,
        dynamic_thresholding_ratio=0.995,
        interval_min=-1,
        interval_max=1,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.time_dim = time_dim
        self.seq_length = seq_length
        self.num_numeric_features = num_numeric_features
        self.num_classes = num_classes
        self.feature_types = feature_types or ["continuous"] * input_dim
        self.feature_dims = feature_dims or [1] * input_dim
        assert len(self.feature_types) == len(
            self.feature_dims
        ), "feature_types and feature_dims must have the same length"
        assert sum(self.feature_dims) == input_dim, f"Sum of feature_dims ({sum(self.feature_dims)}) must equal input_dim ({input_dim})"

        self.dynamic_thresholding_ratio = dynamic_thresholding_ratio
        self.interval_min = interval_min
        self.interval_max = interval_max
        self.dynamic_thresholding_ratio = 0.995

        self.default_interval_min = interval_min
        self.default_interval_max = interval_max
        self.default_dynamic_thresholding_ratio = dynamic_thresholding_ratio

        self.feature_specific_params = feature_specific_params or {}

        if alphas_cumprod is not None:
            self.register_buffer("alphas_cumprod", torch.tensor(alphas_cumprod, dtype=torch.float32))
        if alphas is not None:
            self.register_buffer("alphas", torch.tensor(alphas, dtype=torch.float32))
        if betas is not None:
            self.register_buffer("betas", torch.tensor(betas, dtype=torch.float32))

        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.Mish(),
            nn.LayerNorm(time_dim),
            nn.Linear(time_dim, time_dim),
        )

        self.input_upscale = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Mish(),
        )

        self.rnn = nn.LSTM(hidden_dim, hidden_dim, num_layers=2, batch_first=True)

        self.layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_dim + time_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.Mish(),
                    ResidualBlock(hidden_dim),
                )
                for _ in range(num_layers)
            ]
        )

        self.attention_layers = nn.ModuleList(
            [AttentionLayer(hidden_dim, num_heads=num_heads) for _ in range(num_layers)]
        )

        self.output_layer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, output_dim),
        )

        self.class_embedding = nn.Embedding(num_classes + 1, hidden_dim)

        print(f"Model initialized with input_dim: {input_dim}, output_dim: {output_dim}")
        print(f"Feature types: {feature_types}")
        print(f"Feature dimensions: {feature_dims}")

    def forward(self, x, t, c=None):
        if isinstance(x, tuple):
            x_cont, x_disc = x
            print(f"Forward input - cont shape: {x_cont.shape}, disc shape: {x_disc.shape}")
            x = torch.cat([x_cont, x_disc], dim=-1)

        batch_size, seq_len, _ = x.shape

        t_emb = self.time_mlp(t)
        t_emb = t_emb.unsqueeze(1).expand(-1, seq_len, -1)

        x = self.input_upscale(x)
        x, _ = self.rnn(x)

        for layer, attention in zip(self.layers, self.attention_layers):
            x = layer(torch.cat([x, t_emb], dim=-1))
            x = attention(x)

        if c is None:
            c = torch.full((x.shape[0],), self.num_classes, device=x.device)
        else:
            c = torch.where(c == -1, self.num_classes, c)

        if c.dim() == 1:
            c = c.unsqueeze(1).expand(-1, x.size(1))

        class_emb = self.class_embedding(c)
        x = x + class_emb

        output = self.output_layer(x)
        output_cont = output[:, :, : self.num_numeric_features]
        output_disc = output[:, :, self.num_numeric_features :]

        for i in range(self.num_numeric_features):
            feature = f"numeric_{i}"
            params = self.feature_specific_params.get(feature, {})
            interval_min = params.get("interval_min", self.default_interval_min)
            interval_max = params.get("interval_max", self.default_interval_max)
            dt_ratio = params.get("dynamic_thresholding_ratio", self.default_dynamic_thresholding_ratio)

            output_cont_i = torch.clamp(output_cont[:, :, i : i + 1], interval_min, interval_max)
            output_cont_i = self.dynamic_thresholding(output_cont_i, dt_ratio)
            output_cont = torch.cat(
                [output_cont[:, :, :i], output_cont_i, output_cont[:, :, i + 1 :]], dim=2
            )

        output_cont = torch.clamp(output_cont, self.interval_min, self.interval_max)
        output_cont = self.dynamic_thresholding(output_cont, self.dynamic_thresholding_ratio)

        output_disc_list = []
        start_idx = 0
        for feat_dim in self.feature_dims[self.num_numeric_features :]:
            end_idx = start_idx + feat_dim
            feat_output = output_disc[:, :, start_idx:end_idx]
            if feat_output.shape[-1] != feat_dim:
                print(f"Adjusting output for discrete feature with dim {feat_dim}")
                feat_output = F.pad(feat_output, (0, feat_dim - feat_output.shape[-1]))
            output_disc_list.append(feat_output)
            start_idx = end_idx
        output_disc = torch.cat(output_disc_list, dim=-1)

        print(f"Forward method output shapes - cont: {output_cont.shape}, disc: {output_disc.shape}")
        return output_cont, output_disc

    def dynamic_thresholding(self, x, p):
        batch_size, seq_len, feature_dim = x.shape
        x_flat = x.reshape(batch_size * seq_len, feature_dim)

        s = torch.quantile(torch.abs(x_flat), p, dim=1)
        s = torch.clamp(s, min=1.0).unsqueeze(1)

        x_thresholded = torch.clamp(x_flat, -s, s) / s

        return x_thresholded.reshape(batch_size, seq_len, feature_dim)

    def to(self, device):
        super().to(device)
        if hasattr(self, "alphas_cumprod"):
            self.alphas_cumprod = self.alphas_cumprod.to(device)
        if hasattr(self, "alphas"):
            self.alphas = self.alphas.to(device)
        if hasattr(self, "betas"):
            self.betas = self.betas.to(device)
        return self

    def compute_score(self, x, t, c=None):
        x_cont, x_disc = x[:, :, : self.num_numeric_features], x[:, :, self.num_numeric_features :]

        output_cont, output_disc = self(x, t, c)

        lambda_t = self.interpolate_alphas_cumprod(t).unsqueeze(1).unsqueeze(1)

        score_cont = (1 / torch.sqrt(lambda_t)) * (output_cont - x_cont / torch.sqrt(lambda_t))
        score_disc = (1 / torch.sqrt(lambda_t)) * (output_disc - x_disc / torch.sqrt(lambda_t))

        return torch.cat([score_cont, score_disc], dim=-1).float()

    def compute_loss(self, x_0, x_t, t):
        print(f"Compute loss input shapes - x_0: {x_0.shape}, x_t: {type(x_t)}, t: {t.shape}")
        predicted_noise_cont, predicted_noise_disc = self(x_t, t)
        print(f"Predicted noise shapes - cont: {predicted_noise_cont.shape}, disc: {predicted_noise_disc.shape}")

        if isinstance(x_t, tuple):
            x_t_cont, x_t_disc = x_t
        else:
            x_t_cont = x_t[:, :, : self.num_numeric_features]
            x_t_disc = x_t[:, :, self.num_numeric_features :]

        total_loss = 0
        start_idx = 0
        for i, (feat_type, feat_dim) in enumerate(zip(self.feature_types, self.feature_dims)):
            end_idx = start_idx + feat_dim
            if feat_type == "continuous":
                pred = predicted_noise_cont[:, :, start_idx:end_idx]
                target = x_0[:, :, start_idx:end_idx] - x_t_cont[:, :, start_idx:end_idx]
                total_loss = total_loss + F.mse_loss(pred, target)
            else:
                pred = predicted_noise_disc[:, :, start_idx:end_idx]
                target = x_0[:, :, start_idx:end_idx].long()
                print(f"Before reshape - Discrete feature {i}:")
                print(f"  pred shape: {pred.shape}, pred size: {pred.numel()}")
                print(f"  target shape: {target.shape}, target size: {target.numel()}")
                print(f"  feat_dim: {feat_dim}")

                batch_size, seq_len, pred_classes = pred.shape
                pred_reshaped = pred.reshape(-1, pred_classes)
                target_reshaped = target.reshape(-1)
                print(f"After reshape - Discrete feature {i}:")
                print(f"  pred_reshaped shape: {pred_reshaped.shape}, pred_reshaped size: {pred_reshaped.numel()}")
                print(f"  target_reshaped shape: {target_reshaped.shape}, target_reshaped size: {target_reshaped.numel()}")

                min_size = min(pred_reshaped.shape[0], target_reshaped.shape[0])
                pred_reshaped = pred_reshaped[:min_size]
                target_reshaped = target_reshaped[:min_size]

                if pred_classes != feat_dim:
                    print(
                        f"Warning: Mismatch in number of classes for feature {i}. Pred: {pred_classes}, Expected: {feat_dim}"
                    )
                    if pred_classes < feat_dim:
                        pred_reshaped = F.pad(pred_reshaped, (0, feat_dim - pred_classes))
                    else:
                        pred_reshaped = pred_reshaped[:, :feat_dim]

                print(f"Final - Discrete feature {i}:")
                print(f"  pred_reshaped shape: {pred_reshaped.shape}, pred_reshaped size: {pred_reshaped.numel()}")
                print(f"  target_reshaped shape: {target_reshaped.shape}, target_reshaped size: {target_reshaped.numel()}")

                total_loss = total_loss + F.cross_entropy(pred_reshaped, target_reshaped)
            start_idx = end_idx

        print(f"Computed loss: {total_loss.item()}")
        return total_loss

    def interpolate_alphas_cumprod(self, t):
        return self._interpolate_tensor(self.alphas_cumprod, t)

    def interpolate_alphas(self, t):
        return self._interpolate_tensor(self.alphas, t)

    def interpolate_betas(self, t):
        return self._interpolate_tensor(self.betas, t)

    def _interpolate_tensor(self, tensor, t):
        low = torch.floor(t).long()
        high = torch.ceil(t).long()
        w = t - low.float()
        return (1 - w) * tensor[low] + w * tensor[high]

    @staticmethod
    def get_timestep_embedding(timesteps, embedding_dim):
        assert len(timesteps.shape) == 1, "Timesteps should be a 1-D tensor"
        half_dim = embedding_dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, dtype=torch.float32) * -emb)
        emb = emb.to(device=timesteps.device)
        emb = timesteps.float()[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        if embedding_dim % 2 == 1:
            emb = torch.nn.functional.pad(emb, (0, 1, 0, 0))
        return emb


class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


def gumbel_softmax(logits, tau=1, hard=False, eps=1e-10, dim=-1):
    def sample_gumbel(shape, eps=1e-10, device=None):
        U = torch.rand(shape, device=device)
        return -torch.log(-torch.log(U + eps) + eps)

    device = logits.device
    gumbels = sample_gumbel(logits.shape, eps=eps, device=device)
    gumbels = (logits + gumbels) / tau
    y_soft = gumbels.softmax(dim)

    if hard:
        index = y_soft.max(dim, keepdim=True)[1]
        y_hard = torch.zeros_like(logits, device=device).scatter_(dim, index, 1.0)
        ret = y_hard - y_soft.detach() + y_soft
    else:
        ret = y_soft
    return ret


