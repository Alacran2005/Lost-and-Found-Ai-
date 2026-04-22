import os
from PIL import Image
import torch
from torchvision import transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from sklearn.metrics.pairwise import cosine_similarity

weights = EfficientNet_B0_Weights.DEFAULT
model = efficientnet_b0(weights=weights)
model.classifier = torch.nn.Identity()
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

def get_features(img_path):
    img = Image.open(img_path).convert("RGB")
    img = transform(img).unsqueeze(0)
    with torch.no_grad():
        features = model(img)
    return features.numpy()

def similarity(img1, img2):
    f1 = get_features(img1)
    f2 = get_features(img2)
    return cosine_similarity(f1, f2)[0][0]

lost_image = "images/lost/lost1.jpg"
found_folder = "images/found"

results = []

for file in os.listdir(found_folder):
    if file.lower().endswith((".jpg", ".jpeg", ".png")):
        path = os.path.join(found_folder, file)
        score = similarity(lost_image, path)
        results.append((file, score))

results.sort(key=lambda x: x[1], reverse=True)

print("\nTop Matches:")
for file, score in results:
    print(f"{file}: {score:.4f}")