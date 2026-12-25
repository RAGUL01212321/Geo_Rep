import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# ============================================================
# 2. RANDOM SEEDS
# ============================================================

torch.manual_seed(42)
np.random.seed(42)


# ============================================================
# 3. DATASET
# ============================================================

N = 200

x = torch.linspace(-2, 2, N).reshape(-1, 1)
y = x ** 2

x = x.to(device)
y = y.to(device)

print("Dataset size:", N)
print("Input range: [-2, 2]")


# ============================================================
# 4. NEURAL NETWORK
# ============================================================

class SimpleNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.fc1 = nn.Linear(1, 20)
        self.fc2 = nn.Linear(20, 20)
        self.fc3 = nn.Linear(20, 1)

    def forward(self, x, return_hidden=False):

        h1 = torch.relu(self.fc1(x))

        h2 = torch.relu(self.fc2(h1))

        output = self.fc3(h2)

        if return_hidden:
            return output, h1, h2

        return output


model = SimpleNN().to(device)


# ============================================================
# 5. TRAIN MODEL
# ============================================================

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

epochs = 2000

print("\nTraining...")

for epoch in range(epochs):

    optimizer.zero_grad()

    prediction = model(x)

    loss = criterion(prediction, y)

    loss.backward()

    optimizer.step()

    if (epoch + 1) % 200 == 0:

        print(
            f"Epoch {epoch+1}/{epochs} "
            f"Loss = {loss.item():.8f}"
        )


# ============================================================
# 6. BASE MODEL
# ============================================================

model.eval()

with torch.no_grad():

    base_output, base_H1, base_H2 = model(
        x,
        return_hidden=True
    )

    base_loss = criterion(
        base_output,
        y
    ).item()


print("\nBase model:")
print("MSE:", base_loss)


# ============================================================
# 7. ORIGINAL PARAMETERS
# ============================================================

original_state = {
    name: param.detach().clone()
    for name, param in model.named_parameters()
}


# ============================================================
# 8. PARAMETERS GROUPED BY LAYER
# ============================================================

layer_parameters = {

    "Layer 1": [
        "fc1.weight",
        "fc1.bias"
    ],

    "Layer 2": [
        "fc2.weight",
        "fc2.bias"
    ],

    "Layer 3": [
        "fc3.weight",
        "fc3.bias"
    ]
}


# ============================================================
# 9. PERTURBATION MAGNITUDE
# ============================================================

# Keep this CONSTANT for every experiment.

epsilon = 1e-3

print("\nFixed perturbation magnitude:")
print("epsilon =", epsilon)


# ============================================================
# 10. NUMBER OF DIRECTIONS
# ============================================================

num_directions = 10

print(
    "Random directions per layer:",
    num_directions
)


# ============================================================
# 11. FUNCTION TO PERTURB ONE LAYER
# ============================================================

def perturb_layer(
    model,
    layer_name,
    direction_seed,
    epsilon
):

    # --------------------------------------------------------
    # Restore original parameters first
    # --------------------------------------------------------

    with torch.no_grad():

        for name, param in model.named_parameters():

            param.copy_(
                original_state[name]
            )


    # --------------------------------------------------------
    # Get parameters belonging to selected layer
    # --------------------------------------------------------

    parameter_names = layer_parameters[
        layer_name
    ]


    selected_parameters = []

    total_elements = 0

    for name, param in model.named_parameters():

        if name in parameter_names:

            selected_parameters.append(param)

            total_elements += param.numel()


    # --------------------------------------------------------
    # Create random direction
    # --------------------------------------------------------

    generator = torch.Generator(
        device=device
    )

    generator.manual_seed(
        direction_seed
    )

    direction = torch.randn(
        total_elements,
        device=device,
        generator=generator
    )


    # --------------------------------------------------------
    # Normalize direction
    # --------------------------------------------------------

    direction = (
        direction /
        torch.norm(direction)
    )


    # --------------------------------------------------------
    # Apply perturbation
    # --------------------------------------------------------

    index = 0

    with torch.no_grad():

        for param in selected_parameters:

            numel = param.numel()

            perturbation = direction[
                index:index + numel
            ].reshape(param.shape)

            param.add_(
                epsilon * perturbation
            )

            index += numel


    # --------------------------------------------------------
    # Return actual parameter change
    # --------------------------------------------------------

    delta_theta = torch.norm(
        epsilon * direction
    ).item()

    return delta_theta


# ============================================================
# 12. RUN EXPERIMENT
# ============================================================

results = []


print("\n")
print("=" * 120)
print("LAYER-WISE PARAMETER PERTURBATION EXPERIMENT")
print("=" * 120)


for layer_name in layer_parameters:

    print("\n")
    print("-" * 100)
    print(layer_name)
    print("-" * 100)


    for direction_id in range(
        1,
        num_directions + 1
    ):

        # ----------------------------------------------------
        # Apply perturbation
        # ----------------------------------------------------

        delta_theta = perturb_layer(
            model=model,
            layer_name=layer_name,
            direction_seed=direction_id,
            epsilon=epsilon
        )


        # ----------------------------------------------------
        # Forward pass
        # ----------------------------------------------------

        with torch.no_grad():

            perturbed_output, perturbed_H1, perturbed_H2 = model(
                x,
                return_hidden=True
            )

            perturbed_loss = criterion(
                perturbed_output,
                y
            ).item()


        # ----------------------------------------------------
        # Representation changes
        # ----------------------------------------------------

        delta_H1 = torch.norm(
            perturbed_H1 - base_H1
        ).item()

        delta_H2 = torch.norm(
            perturbed_H2 - base_H2
        ).item()

        delta_Y = torch.norm(
            perturbed_output - base_output
        ).item()


        # ----------------------------------------------------
        # Relative representation changes
        # ----------------------------------------------------

        relative_H1 = (
            delta_H1 /
            (
                torch.norm(base_H1).item()
                + 1e-12
            )
        )

        relative_H2 = (
            delta_H2 /
            (
                torch.norm(base_H2).item()
                + 1e-12
            )
        )

        relative_Y = (
            delta_Y /
            (
                torch.norm(base_output).item()
                + 1e-12
            )
        )


        # ----------------------------------------------------
        # Loss change
        # ----------------------------------------------------

        delta_loss = abs(
            perturbed_loss -
            base_loss
        )


        # ----------------------------------------------------
        # Store results
        # ----------------------------------------------------

        results.append({

            "layer": layer_name,

            "direction": direction_id,

            "epsilon": epsilon,

            "delta_theta": delta_theta,

            "delta_H1": delta_H1,

            "relative_H1": relative_H1,

            "delta_H2": delta_H2,

            "relative_H2": relative_H2,

            "delta_Y": delta_Y,

            "relative_Y": relative_Y,

            "base_loss": base_loss,

            "perturbed_loss": perturbed_loss,

            "delta_loss": delta_loss
        })


        # ----------------------------------------------------
        # Print result
        # ----------------------------------------------------

        print(
            f"Direction {direction_id:2d} | "
            f"Δθ = {delta_theta:.6e} | "
            f"ΔH1 = {delta_H1:.6e} | "
            f"ΔH2 = {delta_H2:.6e} | "
            f"ΔY = {delta_Y:.6e} | "
            f"ΔLoss = {delta_loss:.6e}"
        )


# ============================================================
# 13. RESTORE ORIGINAL MODEL
# ============================================================

with torch.no_grad():

    for name, param in model.named_parameters():

        param.copy_(
            original_state[name]
        )


# ============================================================
# 14. CREATE DATAFRAME
# ============================================================

df = pd.DataFrame(results)


print("\n")
print("=" * 120)
print("COMPLETE RESULTS")
print("=" * 120)

print(
    df.to_string(
        index=False
    )
)


# ============================================================
# 15. SAVE RESULTS
# ============================================================

df.to_csv(
    "layerwise_parameter_perturbation.csv",
    index=False
)

print(
    "\nResults saved to:"
    " layerwise_parameter_perturbation.csv"
)


# ============================================================
# 16. AVERAGE RESULTS FOR EACH LAYER
# ============================================================

summary = (
    df
    .groupby("layer")
    [
        [
            "delta_H1",
            "delta_H2",
            "delta_Y",
            "relative_H1",
            "relative_H2",
            "relative_Y",
            "delta_loss"
        ]
    ]
    .mean()
    .reset_index()
)


print("\n")
print("=" * 120)
print("AVERAGE RESPONSE BY LAYER")
print("=" * 120)

print(
    summary.to_string(
        index=False
    )
)


summary.to_csv(
    "layerwise_parameter_perturbation_summary.csv",
    index=False
)


# ============================================================
# 17. PLOT ΔH1
# ============================================================

plt.figure(figsize=(8, 5))

for layer in layer_parameters:

    values = df[
        df["layer"] == layer
    ]["delta_H1"]

    plt.plot(
        range(1, num_directions + 1),
        values,
        marker="o",
        label=layer
    )

plt.xlabel("Random Direction")
plt.ylabel(r"$\Delta H_1$")

plt.title(
    "Effect of Layer-wise Parameter Perturbations on $H_1$"
)

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "layerwise_delta_H1.png",
    dpi=300
)

plt.show()


# ============================================================
# 18. PLOT ΔH2
# ============================================================

plt.figure(figsize=(8, 5))

for layer in layer_parameters:

    values = df[
        df["layer"] == layer
    ]["delta_H2"]

    plt.plot(
        range(1, num_directions + 1),
        values,
        marker="o",
        label=layer
    )

plt.xlabel("Random Direction")
plt.ylabel(r"$\Delta H_2$")

plt.title(
    "Effect of Layer-wise Parameter Perturbations on $H_2$"
)

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "layerwise_delta_H2.png",
    dpi=300
)

plt.show()


# ============================================================
# 19. PLOT ΔY
# ============================================================

plt.figure(figsize=(8, 5))

for layer in layer_parameters:

    values = df[
        df["layer"] == layer
    ]["delta_Y"]

    plt.plot(
        range(1, num_directions + 1),
        values,
        marker="o",
        label=layer
    )

plt.xlabel("Random Direction")
plt.ylabel(r"$\Delta Y$")

plt.title(
    "Effect of Layer-wise Parameter Perturbations on Output"
)

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "layerwise_delta_Y.png",
    dpi=300
)

plt.show()


# ============================================================
# 20. AVERAGE RESPONSE COMPARISON
# ============================================================

plt.figure(figsize=(8, 5))

plt.bar(
    summary["layer"],
    summary["delta_Y"]
)

plt.xlabel("Perturbed Layer")
plt.ylabel(r"Mean $\Delta Y$")

plt.title(
    "Average Output Change for Equal Parameter Perturbations"
)

plt.grid(
    axis="y"
)

plt.tight_layout()

plt.savefig(
    "average_output_change_by_layer.png",
    dpi=300
)

plt.show()


# ============================================================
# 21. REPRESENTATION PROPAGATION
# ============================================================

plt.figure(figsize=(8, 5))

x_positions = np.arange(3)

for _, row in summary.iterrows():

    layer = row["layer"]

    values = [
        row["delta_H1"],
        row["delta_H2"],
        row["delta_Y"]
    ]

    plt.plot(
        x_positions,
        values,
        marker="o",
        label=layer
    )

plt.xticks(
    x_positions,
    [
        r"$\Delta H_1$",
        r"$\Delta H_2$",
        r"$\Delta Y$"
    ]
)

plt.ylabel("Mean Change")

plt.title(
    "Propagation of Parameter Perturbations Through the Network"
)

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "representation_propagation.png",
    dpi=300
)

plt.show()


print("\nAll experiments and plots completed.")