import math
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import seaborn as sns
import torch
import torch.nn.functional as F
import torch.optim as optim
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, chi2_contingency, wasserstein_distance
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .models import DiffusionModel, EnhancedDiffusionModel


class FinDiffusionPlus:

    def __init__(self, n_timesteps=200, n_noise=200, learning_rate=0.001, seq_length=30, epsilon=1e-8, p_uncond=0.1):
        self.n_timesteps = n_timesteps
        self.n_noise = n_noise
        self.learning_rate = learning_rate
        self.seq_length = seq_length
        self.epsilon = epsilon
        self.p_uncond = p_uncond
        self.feature_types = None
        self.target_column = 'target'

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")

        self.betas = self.cosine_beta_schedule(n_timesteps).to(self.device)
        self.alphas = (1. - self.betas).to(self.device)
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0).to(self.device)

        try:
            self.betas = self.betas.to(self.device)
            self.alphas = self.alphas.to(self.device)
            self.alphas_cumprod = self.alphas_cumprod.to(self.device)
            print("Successfully moved tensors to GPU")
        except RuntimeError as e:
            print(f"Error moving tensors to GPU: {e}")
            print("Falling back to CPU")
            self.device = torch.device('cpu')

        self.noise_schedule = torch.linspace(1, 0.01, n_timesteps).to(self.device)

        print(f"alphas_cumprod shape: {self.alphas_cumprod.shape}")

        self.model = None
        self.numeric_features = None
        self.categorical_features = None
        self.input_dim = None

    def cosine_beta_schedule(self, timesteps, s=0.008):
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)

    def preprocess_data(self, data_path):
        df = pd.read_csv(data_path)
        X = df.drop([self.target_column], axis=1)
        y = df[self.target_column]

        self.numeric_features = X.select_dtypes(include=['int64', 'float64']).columns
        self.categorical_features = X.select_dtypes(include=['object']).columns

        self.numeric_scaler = StandardScaler()
        X[self.numeric_features] = self.numeric_scaler.fit_transform(X[self.numeric_features])

        self.categorical_encoders = {}
        for cat_feature in self.categorical_features:
            encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
            encoded = encoder.fit_transform(X[[cat_feature]])
            encoded_df = pd.DataFrame(encoded, columns=[f"{cat_feature}_{cat}" for cat in encoder.categories_[0]])
            X = pd.concat([X.drop(columns=[cat_feature]), encoded_df], axis=1)
            self.categorical_encoders[cat_feature] = encoder

        self.feature_types = ['continuous'] * len(self.numeric_features)
        self.feature_dims = [1] * len(self.numeric_features)
        for encoder in self.categorical_encoders.values():
            self.feature_types.append('discrete')
            self.feature_dims.append(len(encoder.categories_[0]))

        self.input_dim = sum(self.feature_dims)

        X_seq = self.create_sequences(X.values, self.seq_length)
        y_encoded = pd.factorize(y)[0]

        self.num_numeric_features = len(self.numeric_features)

        if X_seq.shape[1] < self.seq_length:
            pad_width = ((0, 0), (0, self.seq_length - X_seq.shape[1]), (0, 0))
            X_seq = np.pad(X_seq, pad_width, mode='constant')
        elif X_seq.shape[1] > self.seq_length:
            X_seq = X_seq[:, :self.seq_length, :]

        print(f"Preprocessed data shape: {X_seq.shape}")
        print(f"Number of numeric features: {len(self.numeric_features)}")
        print(f"Number of categorical features: {len(self.categorical_features)}")
        print(f"Feature types: {self.feature_types}")
        print(f"Feature dimensions: {self.feature_dims}")

        return X_seq.astype(np.float32), y_encoded

    def compute_score(self, x, t, c=None):
        cond_score_cont, cond_score_disc = self.model(x, t, c)

        if c is None:
            uncond_score_cont, uncond_score_disc = cond_score_cont, cond_score_disc
        else:
            uncond_c = torch.full_like(c, -1)
            uncond_score_cont, uncond_score_disc = self.model(x, t, uncond_c)

        return (cond_score_cont, cond_score_disc), (uncond_score_cont, uncond_score_disc)

    def create_sequences(self, data, seq_length):
        n_samples, n_features = data.shape
        if n_samples < seq_length:
            pad_size = seq_length - n_samples
            padded_data = np.pad(data, ((0, pad_size), (0, 0)), mode='constant')
            return padded_data.reshape(1, seq_length, n_features)
        else:
            n_seq = n_samples - seq_length + 1
            sequences = np.zeros((n_seq, seq_length, n_features))
            for i in range(n_seq):
                sequences[i] = data[i:i+seq_length]
            return sequences

    def forward_process(self, X, t):
        X_cont = X[:, :, :self.num_numeric_features]
        X_disc = X[:, :, self.num_numeric_features:]

        noise_cont = torch.randn_like(X_cont, device=self.device)
        noise_disc = torch.randn_like(X_disc, device=self.device)

        alpha_cumprod = self.alphas_cumprod[t].unsqueeze(1).unsqueeze(1)

        X_cont_noisy = torch.sqrt(alpha_cumprod) * X_cont + torch.sqrt(1 - alpha_cumprod) * noise_cont

        X_disc_noisy_list = []
        for i, feat_dim in enumerate(self.feature_dims[self.num_numeric_features:]):
            X_disc_feat = X_disc[:, :, i:i+feat_dim]
            noise_disc_feat = noise_disc[:, :, i:i+feat_dim]
            X_disc_noisy_feat = self.gumbel_softmax(X_disc_feat + noise_disc_feat, tau=1, hard=False)
            X_disc_noisy_list.append(X_disc_noisy_feat)

        X_disc_noisy = torch.cat(X_disc_noisy_list, dim=-1)

        return X_cont_noisy, X_disc_noisy

    def interpolate_alphas_cumprod(self, t):
        low = torch.floor(t).long()
        high = torch.ceil(t).long()
        w = t - low.float()
        return (1 - w) * self.alphas_cumprod[low] + w * self.alphas_cumprod[high]

    def reverse_process(self, X, t_tensor, score):
        with torch.no_grad():
            noise_level = self.noise_schedule[t_tensor].unsqueeze(1).unsqueeze(2)

            alpha = self.model.interpolate_alphas(t_tensor).unsqueeze(1).unsqueeze(1)
            alpha_cumprod = self.model.interpolate_alphas_cumprod(t_tensor).unsqueeze(1).unsqueeze(1)
            beta = self.model.interpolate_betas(t_tensor).unsqueeze(1).unsqueeze(1)

            step_size = 1.0 / (torch.norm(score, dim=-1, keepdim=True).clamp(min=self.epsilon))

            noise = torch.randn_like(X)
            X_new = X + step_size * ((1 - alpha) / torch.sqrt(1 - alpha_cumprod)) * score + \
                torch.sqrt(2 * step_size * noise_level) * noise

        return X_new

    def improved_loss_function(self, X, X_noisy, predicted_noise, t):
        X_cont, X_disc = X[:, :, :self.num_numeric_features], X[:, :, self.num_numeric_features:]
        X_noisy_cont, X_noisy_disc = X_noisy[:, :, :self.num_numeric_features], X_noisy[:, :, self.num_numeric_features:]
        pred_noise_cont, pred_noise_disc = predicted_noise[:, :, :self.num_numeric_features], predicted_noise[:, :, self.num_numeric_features:]

        cont_loss = F.mse_loss(pred_noise_cont, X_cont - X_noisy_cont)

        disc_loss = F.kl_div(
            F.log_softmax(pred_noise_disc, dim=-1),
            F.softmax(X_disc, dim=-1),
            reduction='batchmean'
        )

        alpha = self.alphas_cumprod[t]
        loss = alpha * cont_loss + (1 - alpha) * disc_loss

        return loss

    def train(self, X, y):
        print(f"X shape: {X.shape}")
        print(f"y shape: {y.shape}")
        X_tensor = torch.from_numpy(X).float().to(self.device).requires_grad_(True)
        print(f"X_tensor shape: {X_tensor.shape}")
        y_tensor = torch.from_numpy(y).long().to(self.device)
        feature_specific_params = {
            'numeric_0': {'interval_min': 0, 'interval_max': 1, 'dynamic_thresholding_ratio': 0.99},
            'numeric_1': {'interval_min': 0, 'interval_max': 1, 'dynamic_thresholding_ratio': 0.99},
            'numeric_2': {'interval_min': 0, 'interval_max': 1, 'dynamic_thresholding_ratio': 0.98},
            'numeric_3': {'dynamic_thresholding_ratio': 0.97}
        }

        if self.model is None:
            num_classes = len(np.unique(y))
            self.model = EnhancedDiffusionModel(
                input_dim=X.shape[2],
                output_dim=X.shape[2],
                hidden_dim=128,
                time_dim=128,
                seq_length=self.seq_length,
                num_layers=4,
                num_heads=8,
                num_numeric_features=len(self.numeric_features),
                alphas_cumprod=self.alphas_cumprod.cpu().numpy(),
                alphas=self.alphas.cpu().numpy(),
                betas=self.betas.cpu().numpy(),
                num_classes=num_classes,
                feature_types=self.feature_types,
                feature_dims=self.feature_dims,
                feature_specific_params=feature_specific_params,
                dynamic_thresholding_ratio=0.995,
                interval_min=-1,
                interval_max=1
            ).to(self.device)
        self.optimizer = optim.AdamW(self.model.parameters(), lr=self.learning_rate)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=self.n_timesteps)

        try:
            for epoch in range(self.n_timesteps):
                self.optimizer.zero_grad()

                batch_size = min(128, X.shape[0])
                batch_indices = torch.randint(0, X.shape[0], (batch_size,))
                X_batch = X_tensor[batch_indices].clone()
                y_batch = y_tensor[batch_indices].clone()

                t = torch.randint(0, self.n_timesteps, (batch_size,), device=self.device)

                use_uncond = torch.rand(batch_size, device=self.device) < self.p_uncond
                c = torch.where(use_uncond, torch.full_like(y_batch, -1), y_batch)

                X_noisy = self.add_noise(X_batch, t)

                X_dilated = self.forward_process(X_noisy, t)

                (cond_score_cont, cond_score_disc), (uncond_score_cont, uncond_score_disc) = self.compute_score(X_dilated, t, c)

                loss = self.model.compute_loss(X_batch, X_dilated, t)

                loss.backward()

                for name, param in self.model.named_parameters():
                    if param.grad is not None:
                        if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                            print(f"Warning: NaN or Inf detected in gradients of {name}")

                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

                self.optimizer.step()
                self.scheduler.step()

                if (epoch + 1) % 100 == 0:
                    print(f"Epoch {epoch+1}/{self.n_timesteps}, Loss: {loss.item():.4f}")

        except RuntimeError as e:
            print(f"Error occurred: {e}")
            print(f"Error type: {type(e).__name__}")
            print(f"Error args: {e.args}")
            raise

        return self.model

    def initialize_noise_schedule(self):
        self.noise_schedule = torch.linspace(1, 0.01, self.n_timesteps).to(self.device)

    def score_matching_loss_continuous(self, X_cont, X_cont_dilated, score_pred_cont, t):

        lambda_t = self.model.interpolate_alphas_cumprod(t).unsqueeze(1).unsqueeze(1)

        batch_size, seq_len, num_features = X_cont.shape
        X_cont_flat = X_cont.reshape(-1, num_features)
        X_cont_dilated_flat = X_cont_dilated.reshape(-1, num_features)
        score_pred_cont_flat = score_pred_cont.reshape(-1, num_features)

        lambda_t_expanded = lambda_t.expand(batch_size, seq_len, 1).reshape(-1, 1)

        true_score = (X_cont_flat - torch.sqrt(lambda_t_expanded) * X_cont_dilated_flat) / (1 - lambda_t_expanded)

        loss = F.mse_loss(score_pred_cont_flat, true_score)
        print(f"X_cont shape: {X_cont.shape}, X_cont_dilated shape: {X_cont_dilated.shape}")
        print(f"score_pred_cont shape: {score_pred_cont.shape}, t shape: {t.shape}")
        return loss

    def score_matching_loss_discrete(self, X_disc, X_disc_dilated, score_pred_disc, t):
        lambda_t = self.model.interpolate_alphas_cumprod(t).unsqueeze(1).unsqueeze(1)

        batch_size, seq_len, num_features = X_disc.shape
        X_disc_flat = X_disc.reshape(-1, num_features)
        X_disc_dilated_flat = X_disc_dilated.reshape(-1, num_features)
        score_pred_disc_flat = score_pred_disc.reshape(-1, num_features)

        lambda_t_expanded = lambda_t.expand(batch_size, seq_len, 1).reshape(-1, 1)

        true_score = (X_disc_flat - X_disc_dilated_flat) / (1 - lambda_t_expanded)

        loss = F.binary_cross_entropy_with_logits(score_pred_disc_flat, true_score, reduction='none')

        loss = loss.sum(dim=-1).mean()

        return loss

    def generate(self, n_samples, class_labels=None, guidance_strength=1):
        X = torch.randn(n_samples, self.seq_length, self.input_dim, device=self.device)

        if class_labels is None:
            class_labels = torch.randint(0, self.model.num_classes, (n_samples,), device=self.device)
        else:
            class_labels = torch.tensor(class_labels, device=self.device)

        for t in reversed(range(self.n_timesteps)):
            t_tensor = torch.full((n_samples,), t, device=self.device)

            (cond_score_cont, cond_score_disc), (uncond_score_cont, uncond_score_disc) = self.compute_score(X, t_tensor, class_labels)

            guided_score_cont = uncond_score_cont + guidance_strength * (cond_score_cont - uncond_score_cont)
            guided_score_disc = uncond_score_disc + guidance_strength * (cond_score_disc - uncond_score_disc)

            guided_score = torch.cat([guided_score_cont, guided_score_disc], dim=-1)

            X = self.reverse_process(X, t_tensor, guided_score)

        X_np = X[:, -1, :].detach().cpu().numpy()

        X_cont_np = X_np[:, :self.num_numeric_features]
        X_disc_np = X_np[:, self.num_numeric_features:]

        X_cont_inv = self.numeric_scaler.inverse_transform(X_cont_np)

        X_disc_inv = []
        start_idx = 0
        for cat_feature, encoder in self.categorical_encoders.items():
            end_idx = start_idx + len(encoder.categories_[0])

            X_disc_cat = np.zeros((n_samples, len(encoder.categories_[0])))
            cat_indices = np.argmax(X_disc_np[:, start_idx:end_idx], axis=1)
            X_disc_cat[np.arange(n_samples), cat_indices] = 1

            X_disc_inv.append(encoder.inverse_transform(X_disc_cat))
            start_idx = end_idx

        X_generated = np.column_stack([X_cont_inv] + X_disc_inv)

        columns = list(self.numeric_features) + list(self.categorical_features)
        X_generated_df = pd.DataFrame(X_generated, columns=columns)

        return X_generated_df

    def impute(self, X):
        X_imputed = X.copy()

        print(f"Original X shape: {X.shape}")

        X_num = X_imputed[self.numeric_features].fillna(0)
        X_cat = X_imputed[self.categorical_features].fillna('missing')

        X_num_processed = self.numeric_scaler.transform(X_num)

        X_cat_processed = np.column_stack([
            self.categorical_encoders[feature].transform(X_cat[[feature]])
            for feature in self.categorical_features
        ])

        X_processed = np.column_stack([X_num_processed, X_cat_processed])

        print(f"X_processed shape: {X_processed.shape}")

        X_seq = self.create_sequences(X_processed, min(self.seq_length, X_processed.shape[0]))

        print(f"X_seq shape: {X_seq.shape}")

        X_cont = X_seq[:, :, :len(self.numeric_features)]
        X_disc = X_seq[:, :, len(self.numeric_features):]

        X_cont_tensor = torch.from_numpy(X_cont).float()
        X_disc_tensor = torch.from_numpy(X_disc).float()

        mask = torch.tensor(X.isna().values, dtype=torch.bool)
        print(f"Original mask shape: {mask.shape}")

        adjusted_mask = mask.unsqueeze(1).repeat(1, X_seq.shape[1], 1)
        adjusted_mask = adjusted_mask[:X_seq.shape[0], :, :]
        print(f"Adjusted mask shape: {adjusted_mask.shape}")

        expanded_mask = torch.zeros(X_seq.shape, dtype=torch.bool)
        expanded_mask[:, :, :adjusted_mask.shape[2]] = adjusted_mask
        print(f"Expanded mask shape: {expanded_mask.shape}")

        X_imputed_tensor = torch.cat([X_cont_tensor, X_disc_tensor], dim=-1)
        print(f"X_imputed_tensor shape: {X_imputed_tensor.shape}")
        X_noise = torch.randn_like(X_imputed_tensor)

        X_imputed_tensor = torch.where(expanded_mask, X_noise, X_imputed_tensor)

        with torch.no_grad():
            for t in reversed(range(self.n_timesteps)):
                X_imputed_tensor = self.reverse_process(X_imputed_tensor, torch.full((X_imputed_tensor.shape[0],), t))
                X_imputed_tensor = torch.where(expanded_mask, X_imputed_tensor, torch.cat([X_cont_tensor, X_disc_tensor], dim=-1))

        X_imputed_np = X_imputed_tensor.squeeze(0).numpy()
        X_imputed_original = self.custom_inverse_transform(X_imputed_np)

        X_imputed_df = pd.DataFrame(X_imputed_original, columns=X.columns, index=X.index)

        for col in X.columns:
            mask = X[col].isnull()
            X_imputed.loc[mask, col] = X_imputed_df.loc[mask, col]

        return X_imputed

    def calculate_advanced_metrics(self, real_data, generated_data):
        metrics = {}

        for col in real_data.select_dtypes(include=['float64', 'int64']).columns:
            ks_statistic, p_value = ks_2samp(real_data[col], generated_data[col])
            metrics[f'KS_statistic_{col}'] = ks_statistic
            metrics[f'KS_p_value_{col}'] = p_value

        for col in real_data.select_dtypes(include=['object', 'category']).columns:
            real_counts = real_data[col].value_counts()
            gen_counts = generated_data[col].value_counts()
            all_categories = set(real_counts.index) | set(gen_counts.index)
            real_counts = real_counts.reindex(all_categories, fill_value=0)
            gen_counts = gen_counts.reindex(all_categories, fill_value=0)
            chi2, p_value, _, _ = chi2_contingency([real_counts, gen_counts])
            metrics[f'Chi2_statistic_{col}'] = chi2
            metrics[f'Chi2_p_value_{col}'] = p_value

        for col in real_data.select_dtypes(include=['object', 'category']).columns:
            real_prob = real_data[col].value_counts(normalize=True)
            gen_prob = generated_data[col].value_counts(normalize=True)
            all_categories = set(real_prob.index) | set(gen_prob.index)
            real_prob = real_prob.reindex(all_categories, fill_value=0)
            gen_prob = gen_prob.reindex(all_categories, fill_value=0)
            imbalance = np.sum(np.abs(real_prob - gen_prob)) / 2
            metrics[f'Categorical_imbalance_{col}'] = imbalance

        for col in real_data.columns:
            real_prob = real_data[col].value_counts(normalize=True)
            gen_prob = generated_data[col].value_counts(normalize=True)
            all_categories = set(real_prob.index) | set(gen_prob.index)
            real_prob = real_prob.reindex(all_categories, fill_value=0)
            gen_prob = gen_prob.reindex(all_categories, fill_value=0)
            js_div = jensenshannon(real_prob, gen_prob)
            metrics[f'JS_divergence_{col}'] = js_div

        return metrics

    def safe_column_name(self, column_name):
        return re.sub(r'[^\w\s-]', '_', column_name)

    def generate_comparison_plots(self, real_data, generated_data):
        for col in real_data.columns:
            safe_col = self.safe_column_name(col)
            plt.figure(figsize=(10, 6))
            if real_data[col].dtype in ['float64', 'int64']:
                sns.kdeplot(real_data[col], label='Real', shade=True)
                sns.kdeplot(generated_data[col], label='Synthetic', shade=True)
                plt.title(f'Distribution Comparison: {safe_col}')
            else:
                real_counts = real_data[col].value_counts(normalize=True)
                gen_counts = generated_data[col].value_counts(normalize=True)
                all_categories = set(real_counts.index) | set(gen_counts.index)
                real_counts = real_counts.reindex(all_categories, fill_value=0)
                gen_counts = gen_counts.reindex(all_categories, fill_value=0)
                width = 0.35
                x = range(len(all_categories))
                plt.bar([i - width/2 for i in x], real_counts, width, label='Real')
                plt.bar([i + width/2 for i in x], gen_counts, width, label='Synthetic')
                plt.title(f'Categorical Distribution Comparison: {safe_col}')
                plt.xticks(x, [self.safe_column_name(str(cat)) for cat in all_categories], rotation=45, ha='right')
            plt.legend()
            plt.tight_layout()
            plt.savefig(f'distribution_comparison_{safe_col}.png')
            plt.close()

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
        sns.heatmap(real_data.corr(), ax=ax1, cmap='coolwarm', vmin=-1, vmax=1)
        ax1.set_title('Real Data Correlation')
        sns.heatmap(generated_data.corr(), ax=ax2, cmap='coolwarm', vmin=-1, vmax=1)
        ax2.set_title('Synthetic Data Correlation')
        plt.tight_layout()
        plt.savefig('correlation_heatmap_comparison.png')
        plt.close()

        num_features = min(5, len(real_data.columns))
        selected_features = real_data.columns[:num_features]
        sns.pairplot(real_data[selected_features])
        plt.savefig('pairplot_real.png')
        plt.close()
        sns.pairplot(generated_data[selected_features])
        plt.savefig('pairplot_synthetic.png')
        plt.close()

    def evaluate(self, X_real, X_generated):
        X_real_num = self.numeric_scaler.transform(X_real[self.numeric_features])
        X_real_cat = np.column_stack([
            self.categorical_encoders[feature].transform(X_real[[feature]])
            for feature in self.categorical_features
        ])
        X_real_transformed = np.column_stack([X_real_num, X_real_cat])

        X_generated_num = self.numeric_scaler.transform(X_generated[self.numeric_features])
        X_generated_cat = np.column_stack([
            self.categorical_encoders[feature].transform(X_generated[[feature]])
            for feature in self.categorical_features
        ])
        X_generated_transformed = np.column_stack([X_generated_num, X_generated_cat])

        X_real_flat = X_real_transformed.flatten()
        X_generated_flat = X_generated_transformed.flatten()

        w_distance = wasserstein_distance(X_real_flat, X_generated_flat)
        print(f"Wasserstein distance: {w_distance}")

        for col in self.numeric_features:
            real_hist, _ = np.histogram(X_real[col], bins=30, density=True)
            gen_hist, _ = np.histogram(X_generated[col], bins=30, density=True)
            kl_div = scipy.stats.entropy(real_hist + 1e-10, gen_hist + 1e-10)
            print(f"KL divergence for {col}: {kl_div}")

        for col in self.categorical_features:
            real_dist = X_real[col].value_counts(normalize=True)
            gen_dist = X_generated[col].value_counts(normalize=True)

            all_categories = set(real_dist.index) | set(gen_dist.index)
            real_dist = real_dist.reindex(all_categories, fill_value=0)
            gen_dist = gen_dist.reindex(all_categories, fill_value=0)

            real_dist = real_dist / real_dist.sum()
            gen_dist = gen_dist / gen_dist.sum()

            js_div = jensenshannon(real_dist, gen_dist)
            print(f"Jensen-Shannon divergence for {col}: {js_div}")

        fig, axs = plt.subplots(len(self.numeric_features), 1, figsize=(10, 5*len(self.numeric_features)))
        if len(self.numeric_features) == 1:
            axs = [axs]
        for i, col in enumerate(self.numeric_features):
            sns.histplot(X_real[col], kde=True, color='blue', alpha=0.5, ax=axs[i], label='Réel')
            sns.histplot(X_generated[col], kde=True, color='red', alpha=0.5, ax=axs[i], label='Synthétique')
            axs[i].set_title(f'Distribution de {col}')
            axs[i].legend()
        plt.tight_layout()
        plt.savefig('numeric_distributions.png')
        plt.close()

        fig, axs = plt.subplots(len(self.categorical_features), 1, figsize=(10, 5*len(self.categorical_features)))
        if len(self.categorical_features) == 1:
            axs = [axs]
        for i, col in enumerate(self.categorical_features):
            real_counts = X_real[col].value_counts(normalize=True)
            gen_counts = X_generated[col].value_counts(normalize=True)

            all_categories = list(set(real_counts.index) | set(gen_counts.index))
            real_counts = real_counts.reindex(all_categories, fill_value=0)
            gen_counts = gen_counts.reindex(all_categories, fill_value=0)

            x = range(len(all_categories))
            width = 0.35

            axs[i].bar([i - width/2 for i in x], real_counts, width, label='Réel', alpha=0.5)
            axs[i].bar([i + width/2 for i in x], gen_counts, width, label='Synthétique', alpha=0.5)
            axs[i].set_title(f'Distribution de {col}')
            axs[i].set_xticks(x)
            axs[i].set_xticklabels([str(cat) for cat in all_categories], rotation=45, ha='right')
            axs[i].legend()
        plt.tight_layout()
        plt.savefig('categorical_distributions.png')
        plt.close()

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))
        sns.heatmap(X_real[self.numeric_features].corr(), ax=ax1, cmap='coolwarm', annot=True)
        ax1.set_title('Corrélations - Données Réelles')
        sns.heatmap(X_generated[self.numeric_features].corr(), ax=ax2, cmap='coolwarm', annot=True)
        ax2.set_title('Corrélations - Données Synthétiques')
        plt.tight_layout()
        plt.savefig('correlation_heatmaps.png')
        plt.close()

    def add_noise(self, x, t):
        noise = torch.randn_like(x)
        sqrt_alphas_cumprod_t = torch.sqrt(self.alphas_cumprod[t]).view(-1, 1, 1)
        sqrt_one_minus_alphas_cumprod_t = torch.sqrt(1 - self.alphas_cumprod[t]).view(-1, 1, 1)
        return sqrt_alphas_cumprod_t * x + sqrt_one_minus_alphas_cumprod_t * noise

    def custom_inverse_transform(self, X):
        num_features = len(self.numeric_features)
        X_num = X[:, :num_features]
        X_cat = X[:, num_features:]

        X_num_inv = self.numeric_scaler.inverse_transform(X_num)

        X_cat_inv = []
        start_idx = 0
        for cat_feature, encoder in self.categorical_encoders.items():
            end_idx = start_idx + len(encoder.categories_[0])
            X_cat_inv.append(encoder.inverse_transform(X_cat[:, start_idx:end_idx]))
            start_idx = end_idx

        X_combined = np.column_stack([X_num_inv] + X_cat_inv)

        return X_combined

    @staticmethod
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


