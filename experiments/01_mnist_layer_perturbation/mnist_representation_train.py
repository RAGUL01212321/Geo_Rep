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

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)


# ============================================================
# 2. DATASET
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

train_loader = DataLoader(
    train_dataset,
    batch_size=128,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=512,
    shuffle=False
)


# ============================================================
# 3. SMALL MLP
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
# 4. TRAIN
# ============================================================

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=1e-3
)

epochs = 5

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
        f"Loss: {total_loss / len(train_loader):.4f}"
    )


# ============================================================
# 5. EVALUATION FUNCTION
# ============================================================

def evaluate(model):

    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    all_logits = []

    with torch.no_grad():

        for x, y in test_loader:

            x = x.to(device)
            y = y.to(device)

            logits, _, _ = model(x)

            loss = criterion(logits, y)

            total_loss += loss.item() * x.size(0)

            predictions = logits.argmax(dim=1)

            correct += (predictions == y).sum().item()
            total += y.size(0)

            all_logits.append(logits.cpu())

    avg_loss = total_loss / total
    accuracy = correct / total

    all_logits = torch.cat(all_logits)

    return avg_loss, accuracy, all_logits


# ============================================================
# 6. COLLECT REPRESENTATIONS
# ============================================================

def get_representations(model):

    model.eval()

    h1_all = []
    h2_all = []
    logits_all = []

    with torch.no_grad():

        for x, _ in test_loader:

            x = x.to(device)

            logits, h1, h2 = model(x)

            h1_all.append(h1.cpu())
            h2_all.append(h2.cpu())
            logits_all.append(logits.cpu())

    H1 = torch.cat(h1_all)
    H2 = torch.cat(h2_all)
    Y = torch.cat(logits_all)

    return H1, H2, Y


# ============================================================
# 7. SAVE ORIGINAL STATE
# ============================================================

original_state = {
    name: param.detach().clone()
    for name, param in model.named_parameters()
}


# ============================================================
# 8. CREATE A RANDOM PARAMETER DIRECTION
# ============================================================

direction = {}

for name, param in model.named_parameters():

    direction[name] = torch.randn_like(param)

    # Normalize each parameter tensor
    direction[name] /= direction[name].norm() + 1e-12


# ============================================================
# 9. BASELINE
# ============================================================

base_loss, base_accuracy, base_logits = evaluate(model)

base_H1, base_H2, base_Y = get_representations(model)

print("\nBASE MODEL")
print("Loss:", base_loss)
print("Accuracy:", base_accuracy)


# ============================================================
# 10. PERTURBATION EXPERIMENT
# ============================================================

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

results = []


for alpha in alphas:

    # --------------------------------------------------------
    # Restore original parameters
    # --------------------------------------------------------

    with torch.no_grad():

        for name, param in model.named_parameters():

            param.copy_(
                original_state[name]
            )

    # --------------------------------------------------------
    # Apply perturbation
    # --------------------------------------------------------

    with torch.no_grad():

        for name, param in model.named_parameters():

            param.add_(
                alpha * direction[name]
            )

    # --------------------------------------------------------
    # Measure parameter change
    # --------------------------------------------------------

    parameter_difference_squared = 0
    parameter_original_squared = 0

    for name, param in model.named_parameters():

        difference = param - original_state[name]

        parameter_difference_squared += (
            difference ** 2
        ).sum().item()

        parameter_original_squared += (
            original_state[name] ** 2
        ).sum().item()

    delta_W = np.sqrt(
        parameter_difference_squared
    )

    relative_delta_W = (
        delta_W /
        (np.sqrt(parameter_original_squared) + 1e-12)
    )

    # --------------------------------------------------------
    # Evaluate perturbed model
    # --------------------------------------------------------

    loss, accuracy, logits = evaluate(model)

    H1, H2, Y = get_representations(model)

    # --------------------------------------------------------
    # Representation changes
    # --------------------------------------------------------

    delta_H1 = torch.norm(
        H1 - base_H1
    ).item()

    delta_H2 = torch.norm(
        H2 - base_H2
    ).item()

    # --------------------------------------------------------
    # Prediction change
    # --------------------------------------------------------

    delta_Y = torch.norm(
        Y - base_Y
    ).item()

    # --------------------------------------------------------
    # Relative changes
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Store
    # --------------------------------------------------------

    results.append({

        "alpha": alpha,

        "delta_W": delta_W,
        "relative_delta_W": relative_delta_W,

        "delta_H1": delta_H1,
        "relative_H1": relative_H1,

        "delta_H2": delta_H2,
        "relative_H2": relative_H2,

        "delta_Y": delta_Y,
        "relative_Y": relative_Y,

        "delta_loss": abs(loss - base_loss),

        "accuracy": accuracy
    })

    print(
        f"\nalpha = {alpha:.4g}"
    )

    print(
        f"ΔW  = {delta_W:.6f}"
    )

    print(
        f"ΔH1 = {delta_H1:.6f}"
    )

    print(
        f"ΔH2 = {delta_H2:.6f}"
    )

    print(
        f"ΔY  = {delta_Y:.6f}"
    )

    print(
        f"Loss = {loss:.6f}"
    )

    print(
        f"Accuracy = {accuracy:.4f}"
    )


# ============================================================
# 11. RESTORE MODEL
# ============================================================

with torch.no_grad():

    for name, param in model.named_parameters():

        param.copy_(
            original_state[name]
        )


# ============================================================
# 12. SAVE RESULTS
# ============================================================

df = pd.DataFrame(results)

df.to_csv(
    "sloppiness_results.csv",
    index=False
)

print("\nResults:")
print(df)


# ============================================================
# 13. PLOT
# ============================================================

plt.figure(figsize=(8, 6))

plt.loglog(
    df["relative_delta_W"],
    df["relative_H1"],
    marker="o",
    label="H1"
)

plt.loglog(
    df["relative_delta_W"],
    df["relative_H2"],
    marker="o",
    label="H2"
)

plt.loglog(
    df["relative_delta_W"],
    df["relative_Y"],
    marker="o",
    label="Prediction"
)

plt.xlabel("Relative Parameter Change")
plt.ylabel("Relative Change")
plt.title("Parameter → Representation → Prediction Sensitivity")

plt.legend()
plt.grid(True)

plt.savefig(
    "sensitivity_plot.png",
    dpi=300
)

plt.show()