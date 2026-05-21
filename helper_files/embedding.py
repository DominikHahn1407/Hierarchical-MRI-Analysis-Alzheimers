import torch
import torch.nn as nn
import torchvision.transforms as T
from transformers import AutoImageProcessor, AutoModel

class DinoV2Embedder(nn.Module):
    def __init__(self, model_name="facebook/dinov2-base"):
        super().__init__()
        self.processor = AutoImageProcessor.from_pretrained(model_name, use_fast=False)
        self.model = AutoModel.from_pretrained(model_name)

    @torch.no_grad()
    def forward(self, x):
        inputs = {"pixel_values": x}
        outputs = self.model(**inputs)
        cls = outputs.last_hidden_state[:, 0, :]
        return cls

def make_dinov2_transform(processor, image_size=224):
    mean = processor.image_mean
    std = processor.image_std

    return T.Compose([
        T.Resize((image_size, image_size)),
        T.Grayscale(num_output_channels=3),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])