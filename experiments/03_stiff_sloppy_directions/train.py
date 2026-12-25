import os

import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. DEVICE + REPRODUCIBILITY
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.manual_seed(42)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

print("Device:", device)


# ============================================================
# 2. CREATE DATASET
# ============================================================

# Target function:
#
#                       y = x^2
#
# Input range:
#
#                       x ∈ [-2, 2]

N = 200

x = torch.linspace(
    -2.0,
    2.0,
    N
).reshape(-1, 1).to(device)

y = x ** 2

print("Dataset size:", N)
print("Input range: [-2, 2]")


# ============================================================
# 3. CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs("plots", exist_ok=True)

print("Plot directory: plots/")


# ============================================================
# 4. DEFINE NEURAL NETWORK
# ============================================================

class MLP(nn.Module):

    def __init__(self):

        super().__init__()

        self.fc1 = nn.Linear(1, 20)
        self.fc2 = nn.Linear(20, 20)
        self.fc3 = nn.Linear(20, 1)

    def forward(self, x):

        H1 = torch.relu(
            self.fc1(x)
        )

        H2 = torch.relu(
            self.fc2(H1)
        )

        Y = self.fc3(H2)

        return Y, H1, H2


model = MLP().to(device)


# ============================================================
# 5. TRAIN NETWORK
# ============================================================

criterion = nn.MSELoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=1e-3
)

epochs = 2000

print("\nTraining...")

for epoch in range(epochs):

    model.train()

    optimizer.zero_grad()

    Y, _, _ = model(x)

    loss = criterion(Y, y)

    loss.backward()

    optimizer.step()

    if (epoch + 1) % 200 == 0:

        print(
            f"Epoch {epoch + 1}/{epochs} "
            f"Loss = {loss.item():.8f}"
        )


# ============================================================
# 6. BASELINE MODEL
# ============================================================

model.eval()

with torch.no_grad():

    base_Y, base_H1, base_H2 = model(x)

    base_loss = criterion(
        base_Y,
        y
    ).item()


print("\nBase model:")
print("MSE:", base_loss)


# ============================================================
# 7. FLATTEN PARAMETERS
# ============================================================

def flatten_parameters(model):

    return torch.cat([
        p.detach().flatten()
        for p in model.parameters()
    ])


theta_0 = flatten_parameters(model)

print(
    "Number of parameters:",
    theta_0.numel()
)


# ============================================================
# 8. FORWARD PASS USING PARAMETER VECTOR
# ============================================================

def forward_from_parameters(theta):

    index = 0

    params = []

    for p in model.parameters():

        numel = p.numel()

        params.append(
            theta[
                index:index + numel
            ].view_as(p)
        )

        index += numel


    # Parameter ordering:
    #
    # fc1.weight
    # fc1.bias
    # fc2.weight
    # fc2.bias
    # fc3.weight
    # fc3.bias

    W1, b1 = params[0], params[1]
    W2, b2 = params[2], params[3]
    W3, b3 = params[4], params[5]


    H1 = torch.relu(
        x @ W1.T + b1
    )

    H2 = torch.relu(
        H1 @ W2.T + b2
    )

    Y = (
        H2 @ W3.T + b3
    )

    return Y, H1, H2


# ============================================================
# 9. COMPUTE OUTPUT JACOBIAN
# ============================================================

print("\nComputing output Jacobian...")

theta_for_jacobian = (
    theta_0
    .detach()
    .requires_grad_(True)
)


def output_function(theta):

    Y, _, _ = forward_from_parameters(theta)

    return Y.flatten()


J_Y = torch.autograd.functional.jacobian(
    output_function,
    theta_for_jacobian,
    vectorize=True
)


print(
    "Jacobian shape:",
    J_Y.shape
)


# ============================================================
# 10. COMPUTE SVD
# ============================================================

print("\nComputing SVD...")

U, S, Vh = torch.linalg.svd(
    J_Y,
    full_matrices=False
)


largest_singular_value = S[0].item()
smallest_singular_value = S[-1].item()

condition_ratio = (
    largest_singular_value /
    (smallest_singular_value + 1e-12)
)


print("\nSingular values:")

print(
    "Largest singular value:",
    largest_singular_value
)

print(
    "Smallest singular value:",
    smallest_singular_value
)

print(
    "Condition ratio:",
    condition_ratio
)


# ============================================================
# 11. EXTRACT STIFF + SLOPPY DIRECTIONS
# ============================================================

# Largest singular value
# ->
# Most output-sensitive direction

v_stiff = Vh[0].detach().clone()


# Smallest singular value
# ->
# Least output-sensitive direction

v_sloppy = Vh[-1].detach().clone()


# Normalize both directions

v_stiff = (
    v_stiff /
    (v_stiff.norm() + 1e-12)
)

v_sloppy = (
    v_sloppy /
    (v_sloppy.norm() + 1e-12)
)


print("\nDirection norms:")

print(
    "Stiff direction norm:",
    v_stiff.norm().item()
)

print(
    "Sloppy direction norm:",
    v_sloppy.norm().item()
)


# ============================================================
# 12. EPSILON VALUES
# ============================================================

# Parameter perturbation:
#
#               θ' = θ₀ + εv
#
# Since ||v|| = 1:
#
#               ||Δθ|| = ε

epsilons = [
    1e-6,
    1e-5,
    1e-4,
    1e-3,
    1e-2,
    1e-1
]


print("\nEpsilon values:")

for epsilon in epsilons:
    print(epsilon)


# ============================================================
# 13. RUN PERTURBATION EXPERIMENT
# ============================================================

def run_experiment(
    direction,
    direction_name
):

    results = []

    print("\n")
    print("=" * 110)
    print(
        f"{direction_name.upper()} / "
        f"OUTPUT-SENSITIVITY DIRECTION"
    )
    print("=" * 110)


    for epsilon in epsilons:

        # ----------------------------------------------------
        # Parameter perturbation
        #
        # θ' = θ₀ + εv
        # ----------------------------------------------------

        theta_new = (
            theta_0
            +
            epsilon * direction
        )


        # ----------------------------------------------------
        # Parameter change
        # ----------------------------------------------------

        delta_theta = torch.norm(
            theta_new - theta_0
        ).item()


        # ----------------------------------------------------
        # Forward pass
        # ----------------------------------------------------

        Y_new, H1_new, H2_new = (
            forward_from_parameters(theta_new)
        )


        # ----------------------------------------------------
        # Representation changes
        # ----------------------------------------------------

        delta_H1 = torch.norm(
            H1_new - base_H1
        ).item()

        delta_H2 = torch.norm(
            H2_new - base_H2
        ).item()


        # ----------------------------------------------------
        # Output change
        # ----------------------------------------------------

        delta_Y = torch.norm(
            Y_new - base_Y
        ).item()


        # ----------------------------------------------------
        # Relative changes
        #
        # Relative change =
        #
        #       ||new - original||
        #       ------------------
        #        ||original||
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
        # Perturbed loss
        # ----------------------------------------------------

        perturbed_loss = criterion(
            Y_new,
            y
        ).item()


        # ----------------------------------------------------
        # Absolute loss change
        # ----------------------------------------------------

        delta_loss = abs(
            perturbed_loss -
            base_loss
        )


        # ----------------------------------------------------
        # Store results
        # ----------------------------------------------------

        results.append({

            "direction":
                direction_name,

            "epsilon":
                epsilon,

            "delta_theta":
                delta_theta,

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

            "base_loss":
                base_loss,

            "perturbed_loss":
                perturbed_loss,

            "delta_loss":
                delta_loss
        })


        # ----------------------------------------------------
        # Print
        # ----------------------------------------------------

        print(
            f"{direction_name:>6} | "
            f"ε={epsilon:<8g} | "
            f"Δθ={delta_theta:.8e} | "
            f"ΔH1={delta_H1:.8e} | "
            f"rel.H1={relative_H1:.8e} | "
            f"ΔH2={delta_H2:.8e} | "
            f"rel.H2={relative_H2:.8e} | "
            f"ΔY={delta_Y:.8e} | "
            f"rel.Y={relative_Y:.8e} | "
            f"ΔLoss={delta_loss:.8e}"
        )


    return results


# ============================================================
# 14. RUN STIFF EXPERIMENT
# ============================================================

stiff_results = run_experiment(
    v_stiff,
    "stiff"
)


# ============================================================
# 15. RUN SLOPPY EXPERIMENT
# ============================================================

sloppy_results = run_experiment(
    v_sloppy,
    "sloppy"
)


# ============================================================
# 16. COMBINE RESULTS
# ============================================================

results = (
    stiff_results
    +
    sloppy_results
)

df = pd.DataFrame(results)


print("\n")
print("=" * 120)
print("COMPLETE RESULTS")
print("=" * 120)

print(
    df.to_string(index=False)
)


# ============================================================
# 17. SAVE RESULTS TO CSV
# ============================================================

csv_path = (
    "stiff_sloppy_epsilon_experiment.csv"
)

df.to_csv(
    csv_path,
    index=False
)

print(
    "\nResults saved to:",
    csv_path
)


# ============================================================
# 18. SEPARATE DATAFRAMES
# ============================================================

stiff_df = df[
    df["direction"] == "stiff"
].copy()

sloppy_df = df[
    df["direction"] == "sloppy"
].copy()


# ============================================================
# 19. PLOT 1:
#     SINGULAR VALUE SPECTRUM
# ============================================================

plt.figure(figsize=(9, 6))

plt.semilogy(
    S.detach().cpu().numpy(),
    marker="o"
)

plt.xlabel(
    "Singular value index"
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
    "plots/singular_value_spectrum.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close()


# ============================================================
# 20. PLOT 2:
#     OUTPUT CHANGE VS EPSILON
# ============================================================

plt.figure(figsize=(9, 6))

plt.loglog(
    stiff_df["epsilon"],
    stiff_df["delta_Y"],
    marker="o",
    label="Stiff"
)

plt.loglog(
    sloppy_df["epsilon"],
    sloppy_df["delta_Y"],
    marker="o",
    label="Sloppy"
)

plt.xlabel(
    "Perturbation magnitude ε"
)

plt.ylabel(
    "Output change ||ΔY||"
)

plt.title(
    "Output Change vs Perturbation Magnitude"
)

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "plots/output_change_vs_epsilon.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close()


# ============================================================
# 21. PLOT 3:
#     RELATIVE OUTPUT CHANGE VS EPSILON
# ============================================================

plt.figure(figsize=(9, 6))

plt.loglog(
    stiff_df["epsilon"],
    stiff_df["relative_Y"],
    marker="o",
    label="Stiff"
)

plt.loglog(
    sloppy_df["epsilon"],
    sloppy_df["relative_Y"],
    marker="o",
    label="Sloppy"
)

plt.xlabel(
    "Perturbation magnitude ε"
)

plt.ylabel(
    "Relative output change"
)

plt.title(
    "Relative Output Change vs Perturbation Magnitude"
)

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "plots/relative_output_change_vs_epsilon.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close()


# ============================================================
# 22. PLOT 4:
#     H1 CHANGE VS EPSILON
# ============================================================

plt.figure(figsize=(9, 6))

plt.loglog(
    stiff_df["epsilon"],
    stiff_df["delta_H1"],
    marker="o",
    label="Stiff"
)

plt.loglog(
    sloppy_df["epsilon"],
    sloppy_df["delta_H1"],
    marker="o",
    label="Sloppy"
)

plt.xlabel(
    "Perturbation magnitude ε"
)

plt.ylabel(
    "First hidden-layer change ||ΔH₁||"
)

plt.title(
    "First Hidden Representation Change"
)

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "plots/H1_change_vs_epsilon.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close()


# ============================================================
# 23. PLOT 5:
#     H2 CHANGE VS EPSILON
# ============================================================

plt.figure(figsize=(9, 6))

plt.loglog(
    stiff_df["epsilon"],
    stiff_df["delta_H2"],
    marker="o",
    label="Stiff"
)

plt.loglog(
    sloppy_df["epsilon"],
    sloppy_df["delta_H2"],
    marker="o",
    label="Sloppy"
)

plt.xlabel(
    "Perturbation magnitude ε"
)

plt.ylabel(
    "Second hidden-layer change ||ΔH₂||"
)

plt.title(
    "Second Hidden Representation Change"
)

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "plots/H2_change_vs_epsilon.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close()


# ============================================================
# 24. PLOT 6:
#     LOSS CHANGE VS EPSILON
# ============================================================

plt.figure(figsize=(9, 6))

plt.loglog(
    stiff_df["epsilon"],
    stiff_df["delta_loss"],
    marker="o",
    label="Stiff"
)

plt.loglog(
    sloppy_df["epsilon"],
    sloppy_df["delta_loss"],
    marker="o",
    label="Sloppy"
)

plt.xlabel(
    "Perturbation magnitude ε"
)

plt.ylabel(
    "Loss change |ΔL|"
)

plt.title(
    "Loss Change vs Perturbation Magnitude"
)

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "plots/loss_change_vs_epsilon.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close()


# ============================================================
# 25. PLOT 7:
#     RELATIVE H1 CHANGE
# ============================================================

plt.figure(figsize=(9, 6))

plt.loglog(
    stiff_df["epsilon"],
    stiff_df["relative_H1"],
    marker="o",
    label="Stiff"
)

plt.loglog(
    sloppy_df["epsilon"],
    sloppy_df["relative_H1"],
    marker="o",
    label="Sloppy"
)

plt.xlabel(
    "Perturbation magnitude ε"
)

plt.ylabel(
    "Relative H₁ change"
)

plt.title(
    "Relative H₁ Change vs Perturbation Magnitude"
)

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "plots/relative_H1_change_vs_epsilon.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close()


# ============================================================
# 26. PLOT 8:
#     RELATIVE H2 CHANGE
# ============================================================

plt.figure(figsize=(9, 6))

plt.loglog(
    stiff_df["epsilon"],
    stiff_df["relative_H2"],
    marker="o",
    label="Stiff"
)

plt.loglog(
    sloppy_df["epsilon"],
    sloppy_df["relative_H2"],
    marker="o",
    label="Sloppy"
)

plt.xlabel(
    "Perturbation magnitude ε"
)

plt.ylabel(
    "Relative H₂ change"
)

plt.title(
    "Relative H₂ Change vs Perturbation Magnitude"
)

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "plots/relative_H2_change_vs_epsilon.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close()


# ============================================================
# 27. PLOT 9:
#     ORIGINAL FUNCTION APPROXIMATION
# ============================================================

plt.figure(figsize=(9, 6))

plt.plot(
    x.detach().cpu().numpy(),
    y.detach().cpu().numpy(),
    label="True x²"
)

plt.plot(
    x.detach().cpu().numpy(),
    base_Y.detach().cpu().numpy(),
    label="Neural network"
)

plt.xlabel(
    "x"
)

plt.ylabel(
    "y"
)

plt.title(
    "Neural Network Approximation of x²"
)

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "plots/function_approximation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close()


# ============================================================
# 28. PLOT 10:
#     STIFF VS SLOPPY FUNCTION
# ============================================================

# Use a moderate epsilon so the difference
# can be visualized without making the graph extreme.

epsilon_visual = 1e-2


Y_stiff, _, _ = forward_from_parameters(
    theta_0 +
    epsilon_visual * v_stiff
)

Y_sloppy, _, _ = forward_from_parameters(
    theta_0 +
    epsilon_visual * v_sloppy
)


plt.figure(figsize=(9, 6))

plt.plot(
    x.detach().cpu().numpy(),
    y.detach().cpu().numpy(),
    label="True x²"
)

plt.plot(
    x.detach().cpu().numpy(),
    base_Y.detach().cpu().numpy(),
    label="Original NN"
)

plt.plot(
    x.detach().cpu().numpy(),
    Y_stiff.detach().cpu().numpy(),
    label=f"Stiff, ε={epsilon_visual}"
)

plt.plot(
    x.detach().cpu().numpy(),
    Y_sloppy.detach().cpu().numpy(),
    label=f"Sloppy, ε={epsilon_visual}"
)

plt.xlabel(
    "x"
)

plt.ylabel(
    "y"
)

plt.title(
    "Effect of Stiff and Sloppy Parameter Perturbations"
)

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "plots/stiff_sloppy_function_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close()


# ============================================================
# 29. FINAL SUMMARY
# ============================================================

print("\n")
print("=" * 80)
print("EXPERIMENT COMPLETE")
print("=" * 80)

print(
    "\nBase model MSE:",
    base_loss
)

print(
    "Largest singular value:",
    largest_singular_value
)

print(
    "Smallest singular value:",
    smallest_singular_value
)

print(
    "Condition ratio:",
    condition_ratio
)

print(
    "\nCSV:"
)

print(
    csv_path
)

print(
    "\nPlots saved in:"
)

print(
    "plots/"
)

print(
    "\nGenerated plots:"
)

print(
    "1. singular_value_spectrum.png"
)

print(
    "2. output_change_vs_epsilon.png"
)

print(
    "3. relative_output_change_vs_epsilon.png"
)

print(
    "4. H1_change_vs_epsilon.png"
)

print(
    "5. H2_change_vs_epsilon.png"
)

print(
    "6. loss_change_vs_epsilon.png"
)

print(
    "7. relative_H1_change_vs_epsilon.png"
)

print(
    "8. relative_H2_change_vs_epsilon.png"
)

print(
    "9. function_approximation.png"
)

print(
    "10. stiff_sloppy_function_comparison.png"
)