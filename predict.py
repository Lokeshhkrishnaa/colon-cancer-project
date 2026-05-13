import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np
import os

from model_loader import load_model


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


transform = transforms.Compose([
    transforms.Resize((256,256)),
    transforms.ToTensor()
])


class_names = ["Cancer","Normal"]


def predict(image_path, model_name):

    image = Image.open(image_path).convert("RGB")

    image_tensor = transform(image).unsqueeze(0).to(device)

    model = load_model(model_name, device)


    if model_name == "unet":

        with torch.no_grad():

            mask = model(image_tensor)

        mask = mask.squeeze().cpu().numpy()

        mask = (mask > 0.5).astype(np.uint8) * 255

        mask_img = Image.fromarray(mask)

        mask_path = os.path.join("static/uploads","predicted_mask.png")
        mask_img.save(mask_path)

        return "Segmentation Complete", 1.0


    with torch.no_grad():

        outputs = model(image_tensor)

        probs = F.softmax(outputs, dim=1)

        confidence, predicted = torch.max(probs,1)

    predicted_class = class_names[predicted.item()]

    confidence = confidence.item()

    return predicted_class, confidence