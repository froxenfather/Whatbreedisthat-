from dotenv import load_dotenv
import kagglehub
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
import torchvision
from torchvision import transforms
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18
import time
load_dotenv() 
np.random.seed(42)
torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("CUDA available:", torch.cuda.is_available())
print("PyTorch CUDA version:", torch.version.cuda)

#hyperparameters
BATCH_SIZE=32
N_EPOCHS = 20
LR = 1e-3
HIDDEN_DIM = 512
DROPOUT_RATE = 0.4
loss_fn = nn.CrossEntropyLoss()
use_pretrained = True

# Download latest version
path = kagglehub.dataset_download("gpiosenka/70-dog-breedsimage-data-set")
print("Path to dataset files:", path)

df = pd.read_csv(os.path.join(path, "dogs.csv"))
df["labels"] = df["labels"].str.strip().str.replace(r"\s+", " ", regex=True)
class_to_idx = {label: idx for idx, label in enumerate(df["labels"].unique())}

class DogDataset(Dataset):
    def __init__(self, df, transform=None):
        self.image_paths = df["filepaths"]
        self.labels = df["labels"]
        self.transform = transform

    def __len__(self):
        return self.image_paths.shape[0]

    def __getitem__(self, idx):
        if idx >= self.__len__(): raise IndexError

        img_path = os.path.join(path, self.image_paths.iloc[idx])
        img = Image.open(img_path).convert("RGB")

        if self.transform:
            img = self.transform(img)
        else:
            img = transforms.ToTensor()(img)

        label = class_to_idx[self.labels.iloc[idx]]

        return img, torch.tensor(label, dtype=torch.long)

print("creating datasets")
weights = ResNet18_Weights.DEFAULT
transform = weights.transforms()
train_dataset = DogDataset(df[df["data set"] == "train"], transform)
test_dataset = DogDataset(df[df["data set"] == "test"], transform)
val_dataset = DogDataset(df[df["data set"] == "valid"], transform)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)
test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)
val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# Training and evaluation helpers.
def train_one_epoch(model, loader, optimizer, scheduler, loss_fn, device):
    """Train model for one pass over loader. Return mean loss."""
    model.train()
    running_loss = 0.0
    total = 0
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        optimizer.zero_grad()
        logits = model(xb)
        loss = loss_fn(logits, yb)
        loss.backward()
        optimizer.step()
        scheduler.step()
        running_loss += loss.item() * xb.size(0)
        total += xb.size(0)
    return running_loss / total


def evaluate(model, loader, loss_fn, device):
    """Evaluate model. Return (mean_loss, accuracy, predictions, true_labels)."""
    model.eval()
    running_loss = 0.0
    total = 0
    correct = 0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            preds = logits.argmax(dim=1)
            running_loss += loss.item() * xb.size(0)
            total += xb.size(0)
            correct += int((preds == yb).sum().item())
            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(yb.cpu().numpy().tolist())
    return running_loss / total, correct / total, np.array(all_preds), np.array(all_labels)

#images are 224x224, so tensors are (3, 224, 224)
class TestCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Dropout2d(DROPOUT_RATE),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout2d(DROPOUT_RATE),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout2d(DROPOUT_RATE),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout2d(DROPOUT_RATE),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout2d(DROPOUT_RATE),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout2d(DROPOUT_RATE),
            nn.MaxPool2d(kernel_size=2)
        )
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.classifier = nn.Sequential(
            nn.Linear(128*4*4, HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(DROPOUT_RATE),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(DROPOUT_RATE),
            nn.Linear(HIDDEN_DIM, 70)
        )

    def forward(self, x):
        f = self.features(x)
        f = self.pool(f)
        f = torch.flatten(f, start_dim=1)
        return self.classifier(f)

class PretrainedCNN(nn.Module):
    def __init__(self):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT
        self.model = resnet18(weights=weights)
        for param in self.model.parameters():
            param.requires_grad = False
        in_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Linear(in_features, HIDDEN_DIM),
            nn.Dropout(DROPOUT_RATE),
            nn.ReLU(),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            nn.Dropout(DROPOUT_RATE),
            nn.ReLU(),
            nn.Linear(HIDDEN_DIM, 70)
        )
    
    def forward(self, x):
        logits = self.model(x)
        return logits

#training
print("creating model")
model = TestCNN()
if use_pretrained:
    model = PretrainedCNN()
print("to device")
model.to(device)
print("optimizing")
optimizer = torch.optim.AdamW(model.model.fc.parameters(), LR, weight_decay=0.05)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, N_EPOCHS * len(train_loader))

print("starting training")
accuracies = []
val_accuracies = []
losses = []
times = []
for i in range(N_EPOCHS):
    start_time = time.time()
    print(f"Starting epoch {i + 1} of {N_EPOCHS}")
    loss = train_one_epoch(model, train_loader, optimizer, scheduler, loss_fn, device)
    losses.append(loss)
    end_time = time.time()
    times.append(end_time - start_time)

    _, accuracy, preds, labels = evaluate(model, train_loader, loss_fn, device)
    accuracies.append(accuracy)

    _, accuracy, preds, labels = evaluate(model, test_loader, loss_fn, device)
    val_accuracies.append(accuracy)

print("preparing results")
print(f"Best Training Accuracy: {max(accuracies)}")
print(f"Best Validation Accuracy: {max(val_accuracies):.4f}")
print(f"Avg time per epoch: {sum(times) / len(times)}")

fig, (ax1, ax2) = plt.subplots(1, 2)

ax1.plot(losses)
ax1.set_title("Losses")
ax1.set_xlabel("Epochs")
ax1.set_ylabel("Loss")
ax1.grid(True)

ax2.plot(accuracies)
ax2.plot(val_accuracies, color='red')
ax2.set_title("Accuracies")
ax2.set_xlabel("Epochs")
ax2.set_ylabel("Accuracy")
ax2.grid(True)

plt.tight_layout()
plt.show()

#save weights for later
torch.save(model.state_dict(), "model_weights.pt")