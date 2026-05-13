import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import roc_curve, auc

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

test_dir = "dataset_split/test"

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

test_dataset = datasets.ImageFolder(test_dir, transform=transform)

test_loader = DataLoader(test_dataset, batch_size=32)

model = models.resnet18()
model.fc = nn.Linear(model.fc.in_features, 2)

model.load_state_dict(torch.load("models/cnn_model.pth"))

model = model.to(device)
model.eval()

y_true = []
y_pred = []
y_scores = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        probs = torch.softmax(outputs, dim=1)

        _, predicted = torch.max(outputs,1)

        y_true.extend(labels.numpy())
        y_pred.extend(predicted.cpu().numpy())
        y_scores.extend(probs[:,1].cpu().numpy())


cm = confusion_matrix(y_true,y_pred)

class_names = ["Cancer","Normal"]

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

disp.plot(cmap="Blues")

plt.title("Confusion Matrix")

plt.savefig("results/confusion_matrix.png")

plt.close()


fpr, tpr, _ = roc_curve(y_true, y_scores)

roc_auc = auc(fpr, tpr)

plt.figure()

plt.plot(fpr, tpr, label="AUC = %0.3f" % roc_auc)

plt.plot([0,1],[0,1],'--')

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title("ROC Curve")

plt.legend()

plt.savefig("results/roc_curve.png")

plt.close()

train_acc = [96.29, 99.11, 99.36, 99.50, 99.68]
val_acc = [99.08, 99.50, 99.42, 99.42, 99.50]

epochs = range(1,6)

plt.figure()

plt.plot(epochs, train_acc, label="Training Accuracy")

plt.plot(epochs, val_acc, label="Validation Accuracy")

plt.xlabel("Epoch")

plt.ylabel("Accuracy (%)")

plt.title("Training vs Validation Accuracy")

plt.legend()

plt.savefig("results/accuracy_graph.png")

plt.close()

print("Graphs saved in results folder")