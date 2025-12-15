import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def clean_column_name(name):
    return "".join(ch if ch.isalnum() or ch in (" ", "-") else "_" for ch in str(name))


def plot_numeric_comparisons(model, real_data, synthetic_data):
    num_features = len(model.numeric_features)
    if num_features == 0:
        print("Aucune caractéristique numérique à afficher.")
        return

    num_cols = min(3, num_features)
    num_rows = (num_features - 1) // num_cols + 1

    fig, axes = plt.subplots(num_rows, num_cols, figsize=(6 * num_cols, 5 * num_rows))
    if num_features == 1:
        axes = np.array([[axes]])
    elif num_rows == 1:
        axes = axes.reshape(1, -1)

    for i, feature in enumerate(model.numeric_features):
        row = i // num_cols
        col = i % num_cols
        clean_feature = clean_column_name(feature)

        sns.histplot(
            real_data[feature],
            color="blue",
            label="Réel",
            kde=True,
            ax=axes[row, col],
            alpha=0.5,
        )
        sns.histplot(
            synthetic_data[feature],
            color="red",
            label="Synthétique",
            kde=True,
            ax=axes[row, col],
            alpha=0.5,
        )

        axes[row, col].set_title(f"Distribution de {clean_feature}")
        axes[row, col].legend()

    for i in range(num_features, num_rows * num_cols):
        fig.delaxes(axes[i // num_cols, i % num_cols])

    plt.tight_layout()
    plt.savefig("numeric_comparisons_beta.png")
    plt.close()
    print("Le graphique des comparaisons numériques a été sauvegardé sous 'numeric_comparisons.png'")


def plot_categorical_comparisons(model, real_data, synthetic_data):
    cat_features = model.categorical_features
    if len(cat_features) == 0:
        print("Aucune caractéristique catégorique à afficher.")
        return

    num_cols = min(3, len(cat_features))
    num_rows = (len(cat_features) - 1) // num_cols + 1

    fig, axes = plt.subplots(num_rows, num_cols, figsize=(6 * num_cols, 5 * num_rows))
    if len(cat_features) == 1:
        axes = np.array([[axes]])
    elif num_rows == 1:
        axes = axes.reshape(1, -1)

    for i, feature in enumerate(cat_features):
        row = i // num_cols
        col = i % num_cols
        clean_feature = clean_column_name(feature)

        real_counts = real_data[feature].value_counts(normalize=True)
        synth_counts = synthetic_data[feature].value_counts(normalize=True)

        all_categories = sorted(set(real_counts.index) | set(synth_counts.index))
        real_counts = real_counts.reindex(all_categories, fill_value=0)
        synth_counts = synth_counts.reindex(all_categories, fill_value=0)

        x = np.arange(len(all_categories))
        width = 0.35

        axes[row, col].bar(x - width / 2, real_counts, width, label="Réel", alpha=0.7)
        axes[row, col].bar(x + width / 2, synth_counts, width, label="Synthétique", alpha=0.7)

        axes[row, col].set_title(f"Distribution de {clean_feature}")
        axes[row, col].set_xticks(x)
        axes[row, col].set_xticklabels(
            [clean_column_name(cat) for cat in all_categories],
            rotation=45,
            ha="right",
        )
        axes[row, col].legend()

    for i in range(len(cat_features), num_rows * num_cols):
        fig.delaxes(axes[i // num_cols, i % num_cols])

    plt.tight_layout()
    plt.savefig("categorical_comparisons_beta.png")
    plt.close()
    print("Le graphique des comparaisons catégoriques a été sauvegardé sous 'categorical_comparisons.png'")


