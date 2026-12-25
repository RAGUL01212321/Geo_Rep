import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# Dataset
N_SAMPLES = 200
X_MIN = -2.0
X_MAX = 2.0

# Network
WIDTH = 32

# Number of hidden layers to test
DEPTHS = [2, 3, 4, 5]

# Training
EPOCHS = 2000
LEARNING_RATE = 1e-3

# Perturbation
EPSILON = 1e-3
NUM_DIRECTIONS = 10

# Output directory
OUTPUT_DIR = "depth_experiment_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# TARGET FUNCTION
# ============================================================

def target_function(x):
    return x ** 2


# ============================================================
# NETWORK
# ============================================================

class SimpleNN(nn.Module):

    def __init__(self, num_hidden_layers, width=32):

        super().__init__()

        layers = []

        # Input layer
        layers.append(nn.Linear(1, width))
        layers.append(nn.Tanh())

        # Additional hidden layers
        for _ in range(num_hidden_layers - 1):
            layers.append(nn.Linear(width, width))
            layers.append(nn.Tanh())

        # Output layer
        layers.append(nn.Linear(width, 1))

        self.layers = nn.ModuleList(layers)

    def forward(self, x, return_hidden=False):

        hidden_outputs = []

        h = x

        for layer in self.layers:

            h = layer(h)

            # Store only activations after Linear layers
            if isinstance(layer, nn.Linear):
                if layer != self.layers[-1]:
                    hidden_outputs.append(h)

        output = h

        if return_hidden:
            return output, hidden_outputs

        return output


# ============================================================
# DATASET
# ============================================================

x = torch.linspace(
    X_MIN,
    X_MAX,
    N_SAMPLES,
    device=DEVICE
).reshape(-1, 1)

y = target_function(x)


print("=" * 80)
print("DEPTH EXPERIMENT")
print("=" * 80)

print(f"Device: {DEVICE}")
print(f"Dataset size: {N_SAMPLES}")
print(f"Input range: [{X_MIN}, {X_MAX}]")
print(f"Width: {WIDTH}")
print(f"Depths tested: {DEPTHS}")
print(f"Epsilon: {EPSILON}")
print(f"Random directions per layer: {NUM_DIRECTIONS}")


# ============================================================
# HELPER: GET LINEAR LAYERS
# ============================================================

def get_linear_layers(model):

    return [
        layer
        for layer in model.layers
        if isinstance(layer, nn.Linear)
    ]


# ============================================================
# HELPER: FLATTEN PARAMETERS OF ONE LAYER
# ============================================================

def flatten_layer_parameters(layer):

    params = []

    params.append(layer.weight.detach().flatten())

    if layer.bias is not None:
        params.append(layer.bias.detach().flatten())

    return torch.cat(params)


# ============================================================
# HELPER: APPLY PERTURBATION TO ONE LAYER
# ============================================================

def perturb_layer(layer, direction, epsilon):

    with torch.no_grad():

        weight_size = layer.weight.numel()

        weight_delta = direction[:weight_size]
        bias_delta = direction[weight_size:]

        weight_delta = weight_delta.reshape(layer.weight.shape)

        layer.weight.add_(epsilon * weight_delta)

        if layer.bias is not None:
            bias_delta = bias_delta.reshape(layer.bias.shape)
            layer.bias.add_(epsilon * bias_delta)


# ============================================================
# TRAIN NETWORK
# ============================================================

def train_model(model):

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    model.train()

    for epoch in range(EPOCHS):

        optimizer.zero_grad()

        prediction = model(x)

        loss = criterion(prediction, y)

        loss.backward()

        optimizer.step()

        if (epoch + 1) % 500 == 0:

            print(
                f"Epoch {epoch + 1}/{EPOCHS} "
                f"Loss = {loss.item():.8f}"
            )

    return model


# ============================================================
# RUN EXPERIMENT FOR ONE NETWORK DEPTH
# ============================================================

def run_depth_experiment(depth):

    print("\n")
    print("=" * 80)
    print(f"NETWORK DEPTH = {depth}")
    print("=" * 80)

    model = SimpleNN(
        num_hidden_layers=depth,
        width=WIDTH
    ).to(DEVICE)

    print("\nArchitecture:")

    print(
        f"1 -> "
        + " -> ".join([str(WIDTH)] * depth)
        + " -> 1"
    )

    print("\nTraining...")

    model = train_model(model)

    # --------------------------------------------------------
    # Base model
    # --------------------------------------------------------

    model.eval()

    with torch.no_grad():

        base_output, base_hidden = model(
            x,
            return_hidden=True
        )

        base_loss = torch.mean(
            (base_output - y) ** 2
        ).item()

    print("\nBase model:")
    print(f"MSE: {base_loss:.12f}")

    linear_layers = get_linear_layers(model)

    print(
        f"Number of linear layers: {len(linear_layers)}"
    )

    print(
        f"Number of hidden representations: "
        f"{len(base_hidden)}"
    )

    # --------------------------------------------------------
    # Base representation norms
    # --------------------------------------------------------

    base_hidden_norms = []

    for h in base_hidden:

        base_hidden_norms.append(
            torch.norm(h).item()
        )

    base_output_norm = torch.norm(
        base_output
    ).item()

    # --------------------------------------------------------
    # Results
    # --------------------------------------------------------

    results = []

    # --------------------------------------------------------
    # Perturb each parameter layer independently
    # --------------------------------------------------------

    for layer_index, layer in enumerate(linear_layers):

        # Last linear layer is the output layer
        if layer_index == len(linear_layers) - 1:

            layer_name = "Output"

        else:

            layer_name = f"Hidden_{layer_index + 1}"

        print("\n" + "-" * 80)
        print(
            f"Perturbing {layer_name}"
        )
        print("-" * 80)

        # Number of parameters in this layer
        num_params = layer.weight.numel()

        if layer.bias is not None:
            num_params += layer.bias.numel()

        # ----------------------------------------------------
        # Random directions
        # ----------------------------------------------------

        for direction_index in range(NUM_DIRECTIONS):

            # Generate random direction
            direction = torch.randn(
                num_params,
                device=DEVICE
            )

            # Normalize direction
            direction = direction / torch.norm(direction)

            # Save original parameters
            original_weight = layer.weight.detach().clone()

            if layer.bias is not None:
                original_bias = layer.bias.detach().clone()
            else:
                original_bias = None

            # ------------------------------------------------
            # Apply perturbation
            # ------------------------------------------------

            perturb_layer(
                layer,
                direction,
                EPSILON
            )

            # ------------------------------------------------
            # Forward pass
            # ------------------------------------------------

            with torch.no_grad():

                perturbed_output, perturbed_hidden = model(
                    x,
                    return_hidden=True
                )

                perturbed_loss = torch.mean(
                    (perturbed_output - y) ** 2
                ).item()

            # ------------------------------------------------
            # Parameter change
            # ------------------------------------------------

            current_weight = layer.weight.detach()

            delta_weight = torch.norm(
                current_weight - original_weight
            ).item()

            if layer.bias is not None:

                current_bias = layer.bias.detach()

                delta_bias = torch.norm(
                    current_bias - original_bias
                ).item()

            else:

                delta_bias = 0.0

            delta_theta = np.sqrt(
                delta_weight ** 2 +
                delta_bias ** 2
            )

            # ------------------------------------------------
            # Representation changes
            # ------------------------------------------------

            delta_hidden = []

            relative_hidden = []

            for i in range(len(base_hidden)):

                delta_h = torch.norm(
                    perturbed_hidden[i] - base_hidden[i]
                ).item()

                delta_h_relative = (
                    delta_h /
                    (base_hidden_norms[i] + 1e-12)
                )

                delta_hidden.append(delta_h)

                relative_hidden.append(
                    delta_h_relative
                )

            # ------------------------------------------------
            # Output change
            # ------------------------------------------------

            delta_y = torch.norm(
                perturbed_output - base_output
            ).item()

            relative_y = (
                delta_y /
                (base_output_norm + 1e-12)
            )

            # ------------------------------------------------
            # Loss change
            # ------------------------------------------------

            delta_loss = (
                perturbed_loss -
                base_loss
            )

            # ------------------------------------------------
            # Store result
            # ------------------------------------------------

            row = {

                "depth": depth,

                "perturbed_layer": layer_name,

                "direction": direction_index + 1,

                "epsilon": EPSILON,

                "delta_theta": delta_theta,

                "base_loss": base_loss,

                "perturbed_loss": perturbed_loss,

                "delta_loss": delta_loss,

                "delta_Y": delta_y,

                "relative_Y": relative_y
            }

            # Add hidden-layer measurements

            for i in range(len(delta_hidden)):

                row[
                    f"delta_H{i+1}"
                ] = delta_hidden[i]

                row[
                    f"relative_H{i+1}"
                ] = relative_hidden[i]

            results.append(row)

            # ------------------------------------------------
            # Restore original parameters
            # ------------------------------------------------

            with torch.no_grad():

                layer.weight.copy_(
                    original_weight
                )

                if layer.bias is not None:

                    layer.bias.copy_(
                        original_bias
                    )

    return model, pd.DataFrame(results)


# ============================================================
# RUN ALL DEPTHS
# ============================================================

all_results = []

models = {}

for depth in DEPTHS:

    model, results_df = run_depth_experiment(
        depth
    )

    models[depth] = model

    all_results.append(results_df)

    # Save individual depth results

    filename = os.path.join(
        OUTPUT_DIR,
        f"depth_{depth}_results.csv"
    )

    results_df.to_csv(
        filename,
        index=False
    )

    print(
        f"\nSaved: {filename}"
    )


# ============================================================
# COMBINE ALL RESULTS
# ============================================================

combined_results = pd.concat(
    all_results,
    ignore_index=True
)

combined_file = os.path.join(
    OUTPUT_DIR,
    "all_depth_results.csv"
)

combined_results.to_csv(
    combined_file,
    index=False
)

print("\n")
print("=" * 80)
print("ALL RESULTS SAVED")
print("=" * 80)

print(
    f"Combined CSV: {combined_file}"
)


# ============================================================
# MEAN RESULTS BY DEPTH AND LAYER
# ============================================================

group_columns = [
    "depth",
    "perturbed_layer"
]

numeric_columns = [
    column
    for column in combined_results.columns
    if column not in group_columns + ["direction"]
]

summary = (
    combined_results
    .groupby(group_columns)[numeric_columns]
    .mean()
    .reset_index()
)

summary_file = os.path.join(
    OUTPUT_DIR,
    "depth_summary.csv"
)

summary.to_csv(
    summary_file,
    index=False
)

print(
    f"Summary CSV: {summary_file}"
)
# ============================================================
# PRINT SUMMARY
# ============================================================

print("\n")
print("=" * 100)
print("DEPTH-WISE SUMMARY")
print("=" * 100)

for depth in DEPTHS:

    print(f"\nNetwork depth = {depth}")

    depth_data = summary[
        summary["depth"] == depth
    ]

    print(
        depth_data.to_string(
            index=False
        )
    )

# ============================================================
# SCALED VERSION OF THE COMPLETE RESULTS
# ============================================================
#
# IMPORTANT:
# This keeps EXACTLY the same rows and columns as
# all_depth_results.csv.
#
# No averaging.
# No grouping.
# No rows removed.
#
# Only the numerical values are scaled for readability.
# ============================================================

scaled_results = combined_results.copy()


# ------------------------------------------------------------
# Parameter perturbation
# Original:
# delta_theta ~ 1e-3
#
# Stored as:
# delta_theta_x1e-3
# ------------------------------------------------------------

scaled_results["delta_theta"] = (
    scaled_results["delta_theta"] / 1e-3
)


# ------------------------------------------------------------
# Hidden-layer changes
#
# Original values ~ 1e-2
#
# Stored as:
# delta_H1_x1e-2
# delta_H2_x1e-2
# etc.
# ------------------------------------------------------------

for column in scaled_results.columns:

    if column.startswith("delta_H"):

        scaled_results[column] = (
            scaled_results[column] / 1e-2
        )


# ------------------------------------------------------------
# Relative hidden-layer changes
#
# Original values ~ 1e-4
# ------------------------------------------------------------

for column in scaled_results.columns:

    if column.startswith("relative_H"):

        scaled_results[column] = (
            scaled_results[column] / 1e-4
        )


# ------------------------------------------------------------
# Output change
#
# Original:
# delta_Y ~ 1e-2
# ------------------------------------------------------------

scaled_results["delta_Y"] = (
    scaled_results["delta_Y"] / 1e-2
)


# ------------------------------------------------------------
# Relative output change
#
# Original:
# relative_Y ~ 1e-4
# ------------------------------------------------------------

scaled_results["relative_Y"] = (
    scaled_results["relative_Y"] / 1e-4
)


# ------------------------------------------------------------
# Loss change
#
# Original:
# delta_loss ~ 1e-7
# ------------------------------------------------------------

scaled_results["delta_loss"] = (
    scaled_results["delta_loss"] / 1e-7
)


# ------------------------------------------------------------
# Rename columns so scaling is explicitly shown
# ------------------------------------------------------------

rename_dict = {
    "delta_theta": "delta_theta_x1e-3",
    "delta_Y": "delta_Y_x1e-2",
    "relative_Y": "relative_Y_x1e-4",
    "delta_loss": "delta_loss_x1e-7"
}


for column in scaled_results.columns:

    if column.startswith("delta_H"):

        rename_dict[column] = (
            column + "_x1e-2"
        )

    elif column.startswith("relative_H"):

        rename_dict[column] = (
            column + "_x1e-4"
        )


scaled_results = scaled_results.rename(
    columns=rename_dict
)


# ------------------------------------------------------------
# Save COMPLETE scaled results
# ------------------------------------------------------------

scaled_file = os.path.join(
    OUTPUT_DIR,
    "all_depth_results_scaled.csv"
)

scaled_results.to_csv(
    scaled_file,
    index=False,
    float_format="%.8f"
)


# ------------------------------------------------------------
# Verify row count
# ------------------------------------------------------------

print("\n")
print("=" * 80)
print("COMPLETE SCALED RESULTS SAVED")
print("=" * 80)

print(
    f"Original rows : {len(combined_results)}"
)

print(
    f"Scaled rows   : {len(scaled_results)}"
)

print(
    f"Original columns : {len(combined_results.columns)}"
)

print(
    f"Scaled columns   : {len(scaled_results.columns)}"
)

print(
    f"\nSaved to: {scaled_file}"
)

# ============================================================
# PLOT 1:
# OUTPUT RESPONSE VS PERTURBED LAYER
# ============================================================

plt.figure(figsize=(10, 6))

for depth in DEPTHS:

    depth_data = summary[
        summary["depth"] == depth
    ]

    layer_labels = depth_data[
        "perturbed_layer"
    ].values

    output_changes = depth_data[
        "relative_Y"
    ].values

    plt.plot(
        range(len(layer_labels)),
        output_changes,
        marker="o",
        label=f"Depth {depth}"
    )

plt.xlabel("Perturbed Layer")
plt.ylabel("Relative Output Change")
plt.title(
    "Relative Output Change vs Perturbed Layer"
)

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plot_file = os.path.join(
    OUTPUT_DIR,
    "output_change_vs_layer.png"
)

plt.savefig(
    plot_file,
    dpi=300
)

plt.close()

print(
    f"Saved plot: {plot_file}"
)


# ============================================================
# PLOT 2:
# LOSS CHANGE VS PERTURBED LAYER
# ============================================================

plt.figure(figsize=(10, 6))

for depth in DEPTHS:

    depth_data = summary[
        summary["depth"] == depth
    ]

    layer_labels = depth_data[
        "perturbed_layer"
    ].values

    loss_changes = depth_data[
        "delta_loss"
    ].values

    plt.plot(
        range(len(layer_labels)),
        loss_changes,
        marker="o",
        label=f"Depth {depth}"
    )

plt.xlabel("Perturbed Layer")
plt.ylabel("Change in Loss")
plt.title(
    "Loss Change vs Perturbed Layer"
)

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plot_file = os.path.join(
    OUTPUT_DIR,
    "loss_change_vs_layer.png"
)

plt.savefig(
    plot_file,
    dpi=300
)

plt.close()

print(
    f"Saved plot: {plot_file}"
)


# ============================================================
# PLOT 3:
# PERTURBATION PROPAGATION FOR EACH DEPTH
# ============================================================

for depth in DEPTHS:

    depth_data = combined_results[
        combined_results["depth"] == depth
    ]

    # Average over random directions
    depth_mean = (
        depth_data
        .groupby("perturbed_layer")
        .mean(numeric_only=True)
    )

    hidden_columns = [
        column
        for column in depth_mean.columns
        if column.startswith("relative_H")
    ]

    representation_columns = (
        hidden_columns +
        ["relative_Y"]
    )

    plt.figure(figsize=(10, 6))

    for layer_name in depth_mean.index:

        values = depth_mean.loc[
            layer_name,
            representation_columns
        ].values

        plt.plot(
            range(len(values)),
            values,
            marker="o",
            label=layer_name
        )

    plt.xlabel(
        "Representation Depth"
    )

    plt.ylabel(
        "Relative Representation Change"
    )

    plt.title(
        f"Perturbation Propagation — "
        f"Network Depth {depth}"
    )

    plt.xticks(
        range(len(representation_columns)),
        representation_columns
    )

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plot_file = os.path.join(
        OUTPUT_DIR,
        f"propagation_depth_{depth}.png"
    )

    plt.savefig(
        plot_file,
        dpi=300
    )

    plt.close()

    print(
        f"Saved plot: {plot_file}"
    )


# ============================================================
# FINAL
# ============================================================

print("\n")
print("=" * 80)
print("EXPERIMENT COMPLETE")
print("=" * 80)

print(
    f"Results directory: {OUTPUT_DIR}"
)

print("\nFiles generated:")

for file in sorted(
    os.listdir(OUTPUT_DIR)
):

    print(
        f"  {file}"
    )