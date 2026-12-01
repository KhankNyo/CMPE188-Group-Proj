import os
import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("dataset/07_bank_marketing_train.csv")
columns = ["job", "marital", "contact", "month"]

os.makedirs("images/categorical", exist_ok=True)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

for ax, column in zip(axes.ravel(), columns):
    counts = data[column].fillna("unknown").value_counts()
    counts.plot(kind="bar", ax=ax, color="steelblue", edgecolor="black")

    ax.set_title(f"Distribution of {column}")
    ax.set_xlabel(column)
    ax.set_ylabel("Number of records")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()
plt.savefig(
    "images/categorical/categorical_distributions.png",
    dpi=150
)
