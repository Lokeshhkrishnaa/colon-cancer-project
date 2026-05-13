import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

from sklearn.metrics import classification_report, confusion_matrix

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

test_dir = "dataset_split/test"

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

test_dataset = datasets.ImageFolder(test_dir, transform=transform)

test_loader = DataLoader(test_dataset, batch_size=32)

print("Test images:", len(test_dataset))

model = models.efficientnet_b0()

model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)

model.load_state_dict(torch.load("models/efficientnet_model.pth"))

model = model.to(device)

model.eval()

y_true = []
y_pred = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        _, predicted = torch.max(outputs,1)

        y_true.extend(labels.numpy())
        y_pred.extend(predicted.cpu().numpy())

print("\nConfusion Matrix:")
print(confusion_matrix(y_true,y_pred))

print("\nClassification Report:")
print(classification_report(y_true,y_pred))