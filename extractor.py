import torch
import torchvision.models as models

def get_feature_extractor(device):
    model = models.resnet50(pretrained=True)
    
    # Remove final classification layer
    model.fc = torch.nn.Identity()
    
    model = model.to(device)
    model.eval()
    
    return model

import torchvision.transforms as transforms

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    )
])

def extract_features(patches, model, device, batch_size=32):

    features = []

    with torch.no_grad():
        for i in range(0, len(patches), batch_size):

            batch = patches[i:i+batch_size]

            batch_tensor = torch.stack(
                [transform(p) for p in batch]
            ).to(device)

            feat = model(batch_tensor)   # (B, 2048)

            features.append(feat.cpu())

    features = torch.cat(features, dim=0)  # (N, 2048)

    return features