import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", device)

train_dir = "dataset_split/train"
val_dir = "dataset_split/val"

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ToTensor()
])

train_dataset = datasets.ImageFolder(train_dir, transform=transform)
val_dataset = datasets.ImageFolder(val_dir, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32)

print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))

model = models.resnet18(weights="DEFAULT")
model.fc = nn.Linear(model.fc.in_features, 2)
model = model.to(device)

class_weights = torch.tensor([3.0,1.0]).to(device)

criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = optim.Adam(model.parameters(), lr=0.0001)

epochs = 5

train_acc_history = []
val_acc_history = []

for epoch in range(epochs):

    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        _, predicted = torch.max(outputs,1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    train_acc = 100 * correct / total
    train_acc_history.append(train_acc)

    model.eval()

    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            _, predicted = torch.max(outputs,1)

            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()

    val_acc = 100 * val_correct / val_total
    val_acc_history.append(val_acc)

    print("\nEpoch", epoch+1)
    print("Training Accuracy:", train_acc)
    print("Validation Accuracy:", val_acc)

print("\nTraining complete")

os.makedirs("models", exist_ok=True)

torch.save(model.state_dict(), "models/cnn_model.pth")

print("Model saved to models/cnn_model.pth")

os.makedirs("results", exist_ok=True)

with open("results/training_log.txt", "w") as f:

    f.write("Training Accuracy per Epoch:\n")
    f.write(str(train_acc_history)+"\n\n")

    f.write("Validation Accuracy per Epoch:\n")
    f.write(str(val_acc_history))

print("Training log saved")