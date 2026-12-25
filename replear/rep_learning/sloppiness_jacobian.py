import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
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
# 2. REPRODUCIBILITY
# ============================================================

torch.manual_seed(42)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)


# ============================================================
# 3. DATASET
# ============================================================

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

test_dataset = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)


# IMPORTANT:
# We use a SMALL subset for the Jacobian experiment.
# Computing a full output Jacobian for all 10,000 test samples
# would be unnecessarily expensive.

train_loader = DataLoader(
    train_dataset,
    batch_size=128,
    shuffle=True
)

experiment_loader = DataLoader(
    test_dataset,
    batch_size=256,
    shuffle=False
)


# ============================================================
# 4. MODEL
# ============================================================

class MLP(nn.Module):

    def __init__(self):

        super().__init__()

        self.fc1 = nn.Linear(784, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)

        self.relu = nn.ReLU()

    def forward(self, x):

        x = x.view(x.size(0), -1)

        h1 = self.relu(self.fc1(x))

        h2 = self.relu(self.fc2(h1))

        logits = self.fc3(h2)

        return logits, h1, h2


model = MLP().to(device)


# ============================================================
# 5. TRAIN
# ============================================================

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=1e-3
)

epochs = 5

print("\nTraining...")

for epoch in range(epochs):

    model.train()

    total_loss = 0

    for x, y in train_loader:

        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()

        logits, _, _ = model(x)

        loss = criterion(logits, y)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    print(
        f"Epoch {epoch + 1}/{epochs} "
        f"Loss = {total_loss / len(train_loader):.4f}"
    )


# ============================================================
# 6. EVALUATION
# ============================================================

def evaluate(model):

    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    all_logits = []

    with torch.no_grad():

        for x, y in experiment_loader:

            x = x.to(device)
            y = y.to(device)

            logits, _, _ = model(x)

            loss = criterion(logits, y)

            total_loss += (
                loss.item() * x.size(0)
            )

            predictions = logits.argmax(dim=1)

            correct += (
                predictions == y
            ).sum().item()

            total += y.size(0)

            all_logits.append(
                logits.cpu()
            )

    return (
        total_loss / total,
        correct / total,
        torch.cat(all_logits)
    )


base_loss, base_accuracy, base_Y = evaluate(model)

print("\nBase model:")
print("Loss     :", base_loss)
print("Accuracy :", base_accuracy)


# ============================================================
# 7. COLLECT REPRESENTATIONS
# ============================================================

def get_representations(model):

    model.eval()

    H1 = []
    H2 = []
    Y = []

    with torch.no_grad():

        for x, _ in experiment_loader:

            x = x.to(device)

            logits, h1, h2 = model(x)

            H1.append(h1.cpu())
            H2.append(h2.cpu())
            Y.append(logits.cpu())

    return (
        torch.cat(H1),
        torch.cat(H2),
        torch.cat(Y)
    )


base_H1, base_H2, base_Y = get_representations(model)


# ============================================================
# 8. FLATTEN PARAMETERS
# ============================================================

def flatten_parameters(model):

    return torch.cat([
        p.detach().flatten()
        for p in model.parameters()
    ])


def flatten_tensors(tensors):

    return torch.cat([
        t.flatten()
        for t in tensors
    ])


# ============================================================
# 9. STORE ORIGINAL PARAMETERS
# ============================================================

original_state = {
    name: param.detach().clone()
    for name, param in model.named_parameters()
}


# ============================================================
# 10. BUILD A SMALL DATASET FOR JACOBIAN
# ============================================================

# We deliberately use only a few samples.
#
# This makes the output Jacobian manageable:
#
# output dimension = N * 10
#
# parameter dimension ≈ 109k

JACOBIAN_SAMPLES = 32

x_jacobian = []
y_jacobian = []

count = 0

for x, y in experiment_loader:

    x_jacobian.append(x)

    y_jacobian.append(y)

    count += len(x)

    if count >= JACOBIAN_SAMPLES:
        break

x_jacobian = torch.cat(x_jacobian)[:JACOBIAN_SAMPLES]

y_jacobian = torch.cat(y_jacobian)[:JACOBIAN_SAMPLES]

x_jacobian = x_jacobian.to(device)

print(
    "\nSamples used for Jacobian:",
    len(x_jacobian)
)


# ============================================================
# 11. COMPUTE OUTPUT JACOBIAN
# ============================================================

print("\nComputing output Jacobian...")

model.eval()

# IMPORTANT:
#
# We calculate the Jacobian with respect to ALL parameters.
#
# J_Y has dimensions:
#
#     (N * 10) × (#parameters)
#
# For this MLP:
#
#     320 × ~109k
#
# This is manageable.

def model_output_flat(params):

    index = 0

    reconstructed = []

    for original_param in model.parameters():

        numel = original_param.numel()

        reconstructed.append(
            params[
                index:index + numel
            ].view_as(original_param)
        )

        index += numel

    x = x_jacobian.view(
        x_jacobian.size(0),
        -1
    )

    # Manual forward pass using reconstructed parameters

    W1, b1 = reconstructed[0], reconstructed[1]

    W2, b2 = reconstructed[2], reconstructed[3]

    W3, b3 = reconstructed[4], reconstructed[5]

    h1 = torch.relu(
        x @ W1.T + b1
    )

    h2 = torch.relu(
        h1 @ W2.T + b2
    )

    logits = (
        h2 @ W3.T + b3
    )

    return logits.flatten()


# Current parameter vector

theta = flatten_parameters(model)

theta = theta.detach().requires_grad_(True)


# Compute Jacobian

J_Y = torch.autograd.functional.jacobian(
    model_output_flat,
    theta,
    vectorize=True
)

print(
    "Jacobian shape:",
    J_Y.shape
)


# ============================================================
# 12. SVD OF OUTPUT JACOBIAN
# ============================================================

print("\nComputing SVD...")

# J_Y = U S V^T
#
# V columns correspond to parameter-space directions.
#
# Largest singular value:
#
#     most prediction-sensitive direction
#
# Smallest singular value:
#
#     locally least prediction-sensitive direction

U, S, Vh = torch.linalg.svd(
    J_Y,
    full_matrices=False
)

print("\nJacobian singular values:")

print(
    "Largest:",
    S[0].item()
)

print(
    "Smallest:",
    S[-1].item()
)

print(
    "Condition ratio:",
    (
        S[0] /
        (S[-1] + 1e-12)
    ).item()
)


# ============================================================
# 13. SELECT DIRECTIONS
# ============================================================

stiff_direction = Vh[0].detach()

sloppy_direction = Vh[-1].detach()


# Normalize globally

stiff_direction /= (
    stiff_direction.norm() + 1e-12
)

sloppy_direction /= (
    sloppy_direction.norm() + 1e-12
)


# ============================================================
# 14. PUT FLAT VECTOR BACK INTO MODEL PARAMETERS
# ============================================================

def apply_parameter_vector(model, vector):

    index = 0

    with torch.no_grad():

        for param in model.parameters():

            numel = param.numel()

            param.copy_(
                vector[
                    index:index + numel
                ].view_as(param)
            )

            index += numel


def get_parameter_vector(model):

    return torch.cat([
        p.detach().flatten()
        for p in model.parameters()
    ])


# ============================================================
# 15. BASE PARAMETER VECTOR
# ============================================================

theta_0 = flatten_parameters(model)


# ============================================================
# 16. PERTURBATION FUNCTION
# ============================================================

def run_direction_experiment(
    direction,
    direction_name
):

    results = []

    # Relative perturbation sizes

    alphas = [
        1e-4,
        3e-4,
        1e-3,
        3e-3,
        1e-2,
        3e-2,
        1e-1,
        3e-1,
        1.0
    ]

    theta_norm = theta_0.norm().item()

    for alpha in alphas:

        # ----------------------------------------------------
        # Restore original model
        # ----------------------------------------------------

        apply_parameter_vector(
            model,
            theta_0
        )

        # ----------------------------------------------------
        # Apply globally normalized perturbation
        # ----------------------------------------------------

        theta_new = (
            theta_0
            + alpha * theta_norm * direction
        )

        apply_parameter_vector(
            model,
            theta_new
        )

        # ----------------------------------------------------
        # Parameter distance
        # ----------------------------------------------------

        actual_theta = get_parameter_vector(model)

        delta_W = torch.norm(
            actual_theta - theta_0
        ).item()

        relative_delta_W = (
            delta_W /
            (theta_norm + 1e-12)
        )

        # ----------------------------------------------------
        # Evaluate
        # ----------------------------------------------------

        loss, accuracy, Y = evaluate(model)

        H1, H2, Y = get_representations(model)

        # ----------------------------------------------------
        # Representation differences
        # ----------------------------------------------------

        delta_H1 = torch.norm(
            H1 - base_H1
        ).item()

        delta_H2 = torch.norm(
            H2 - base_H2
        ).item()

        delta_Y = torch.norm(
            Y - base_Y
        ).item()

        # ----------------------------------------------------
        # Relative differences
        # ----------------------------------------------------

        relative_H1 = (
            delta_H1 /
            (torch.norm(base_H1).item() + 1e-12)
        )

        relative_H2 = (
            delta_H2 /
            (torch.norm(base_H2).item() + 1e-12)
        )

        relative_Y = (
            delta_Y /
            (torch.norm(base_Y).item() + 1e-12)
        )

        # ----------------------------------------------------
        # Loss difference
        # ----------------------------------------------------

        delta_loss = abs(
            loss - base_loss
        )

        # ----------------------------------------------------
        # Store
        # ----------------------------------------------------

        results.append({

            "direction": direction_name,

            "alpha": alpha,

            "delta_W": delta_W,

            "relative_delta_W":
                relative_delta_W,

            "delta_H1":
                delta_H1,

            "relative_H1":
                relative_H1,

            "delta_H2":
                delta_H2,

            "relative_H2":
                relative_H2,

            "delta_Y":
                delta_Y,

            "relative_Y":
                relative_Y,

            "delta_loss":
                delta_loss,

            "accuracy":
                accuracy
        })

        print(
            f"{direction_name:>8} | "
            f"α={alpha:<7g} | "
            f"ΔW={relative_delta_W:.5f} | "
            f"ΔH1={relative_H1:.5f} | "
            f"ΔH2={relative_H2:.5f} | "
            f"ΔY={relative_Y:.5f} | "
            f"LossΔ={delta_loss:.6f} | "
            f"Acc={accuracy:.4f}"
        )

    return results


# ============================================================
# 17. RUN BOTH EXPERIMENTS
# ============================================================

print("\n")
print("=" * 80)
print("STIFF / MOST PREDICTION-SENSITIVE DIRECTION")
print("=" * 80)

stiff_results = run_direction_experiment(
    stiff_direction,
    "stiff"
)


print("\n")
print("=" * 80)
print("SLOPPY / LEAST PREDICTION-SENSITIVE DIRECTION")
print("=" * 80)

sloppy_results = run_direction_experiment(
    sloppy_direction,
    "sloppy"
)


# ============================================================
# 18. SAVE RESULTS
# ============================================================

results = (
    stiff_results +
    sloppy_results
)

df = pd.DataFrame(results)

df.to_csv(
    "jacobian_sloppiness_results.csv",
    index=False
)

print(
    "\nSaved:"
    "\njacobian_sloppiness_results.csv"
)


# ============================================================
# 19. PRINT COMPARISON
# ============================================================

print("\n")
print("=" * 80)
print("FINAL COMPARISON")
print("=" * 80)

print(
    df[
        [
            "direction",
            "alpha",
            "relative_delta_W",
            "relative_H1",
            "relative_H2",
            "relative_Y",
            "delta_loss",
            "accuracy"
        ]
    ].to_string(index=False)
)


# ============================================================
# 20. PLOT REPRESENTATION / OUTPUT SENSITIVITY
# ============================================================

plt.figure(figsize=(9, 7))

for direction_name in ["stiff", "sloppy"]:

    subset = df[
        df["direction"] == direction_name
    ]

    plt.loglog(
        subset["relative_delta_W"],
        subset["relative_H1"],
        marker="o",
        label=f"{direction_name} → H1"
    )

    plt.loglog(
        subset["relative_delta_W"],
        subset["relative_H2"],
        marker="o",
        label=f"{direction_name} → H2"
    )

    plt.loglog(
        subset["relative_delta_W"],
        subset["relative_Y"],
        marker="o",
        label=f"{direction_name} → Y"
    )


plt.xlabel(
    "Relative Parameter Change"
)

plt.ylabel(
    "Relative Change"
)

plt.title(
    "Parameter → Representation → Prediction Sensitivity"
)

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "jacobian_sensitivity_comparison.png",
    dpi=300
)

plt.show()


# ============================================================
# 21. PLOT SINGULAR VALUE SPECTRUM
# ============================================================

plt.figure(figsize=(9, 6))

plt.semilogy(
    S.detach().cpu().numpy(),
    marker="o"
)

plt.xlabel(
    "Singular-value index"
)

plt.ylabel(
    "Singular value"
)

plt.title(
    "Output Jacobian Singular Value Spectrum"
)

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "jacobian_spectrum.png",
    dpi=300
)

plt.show()


# ============================================================
# 22. RESTORE ORIGINAL MODEL
# ============================================================

apply_parameter_vector(
    model,
    theta_0
)

print("\nExperiment complete.")