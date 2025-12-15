import pandas as pd
import torch

from diffusion_project.pipeline import FinDiffusionPlus
from diffusion_project.visualization import (
    plot_numeric_comparisons,
    plot_categorical_comparisons,
)


if __name__ == "__main__":
    torch.autograd.set_detect_anomaly(True)
    torch.autograd.profiler.profile(enabled=True)
    torch.autograd.profiler.emit_nvtx(enabled=True)

    data_path = "/notebooks/data.csv"
    seq_length = 30
    dt = pd.read_csv(data_path)

    model = FinDiffusionPlus(n_timesteps=200, n_noise=200, learning_rate=0.001, seq_length=seq_length)
    X, y = model.preprocess_data(data_path)

    train_size = int(0.8 * len(X))
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]

    model.train(X_train, y_train)

    num_synthetic_samples = 1000
    synthetic_data = model.generate(num_synthetic_samples)

    print(f"Generated {num_synthetic_samples} synthetic samples.")
    print(synthetic_data.head())

    X_test_df = pd.DataFrame(
        model.custom_inverse_transform(X_test[:, -1, :]),
        columns=list(model.numeric_features) + list(model.categorical_features),
    )
    model.evaluate(X_test_df, synthetic_data)

    real_data = pd.read_csv(data_path)
    plot_numeric_comparisons(model, real_data, synthetic_data)
    plot_categorical_comparisons(model, real_data, synthetic_data)

    synthetic_data.to_csv("res.csv", index=False)
    print("\nSynthetic data exported to res.csv")


