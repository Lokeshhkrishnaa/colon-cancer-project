import torch
import torch.nn as nn
from torchvision import models


class SimpleCNN(nn.Module):

    def __init__(self):
        super(SimpleCNN,self).__init__()

        self.conv = nn.Sequential(

            nn.Conv2d(3,16,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16,32,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32,64,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.fc = nn.Sequential(

            nn.Flatten(),
            nn.Linear(64*28*28,128),
            nn.ReLU(),
            nn.Linear(128,2)
        )

    def forward(self,x):

        x = self.conv(x)
        x = self.fc(x)

        return x


# ---------------- U-NET MODEL ---------------- #

class DoubleConv(nn.Module):

    def __init__(self,in_c,out_c):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(in_c,out_c,3,padding=1),
            nn.ReLU(),
            nn.Conv2d(out_c,out_c,3,padding=1),
            nn.ReLU()
        )

    def forward(self,x):
        return self.conv(x)


class UNet(nn.Module):

    def __init__(self):
        super().__init__()

        self.down1 = DoubleConv(3,64)
        self.pool1 = nn.MaxPool2d(2)

        self.down2 = DoubleConv(64,128)
        self.pool2 = nn.MaxPool2d(2)

        self.down3 = DoubleConv(128,256)
        self.pool3 = nn.MaxPool2d(2)

        self.bottom = DoubleConv(256,512)

        self.up3 = nn.ConvTranspose2d(512,256,2,2)
        self.conv3 = DoubleConv(512,256)

        self.up2 = nn.ConvTranspose2d(256,128,2,2)
        self.conv2 = DoubleConv(256,128)

        self.up1 = nn.ConvTranspose2d(128,64,2,2)
        self.conv1 = DoubleConv(128,64)

        self.final = nn.Conv2d(64,1,1)

    def forward(self,x):

        d1 = self.down1(x)
        d2 = self.down2(self.pool1(d1))
        d3 = self.down3(self.pool2(d2))

        b = self.bottom(self.pool3(d3))

        u3 = self.up3(b)
        u3 = torch.cat([u3,d3],dim=1)
        u3 = self.conv3(u3)

        u2 = self.up2(u3)
        u2 = torch.cat([u2,d2],dim=1)
        u2 = self.conv2(u2)

        u1 = self.up1(u2)
        u1 = torch.cat([u1,d1],dim=1)
        u1 = self.conv1(u1)

        return torch.sigmoid(self.final(u1))


# ---------------- MODEL LOADER ---------------- #

def load_model(model_name, device):

    if model_name == "resnet":

        model = models.resnet18()
        model.fc = nn.Linear(model.fc.in_features,2)

        model.load_state_dict(
            torch.load("models/cnn_model.pth", map_location=device)
        )

    elif model_name == "efficientnet":

        model = models.efficientnet_b0()
        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features,2
        )

        model.load_state_dict(
            torch.load("models/efficientnet_model.pth", map_location=device)
        )

    elif model_name == "simplecnn":

        model = SimpleCNN()

        model.load_state_dict(
            torch.load("models/simplecnn_model.pth", map_location=device)
        )

    elif model_name == "unet":

        model = UNet()

        model.load_state_dict(
            torch.load("models/unet_model.pth", map_location=device)
        )

    else:

        raise ValueError("Unknown model")

    model = model.to(device)
    model.eval()

    return model