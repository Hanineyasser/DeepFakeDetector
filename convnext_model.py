import torch
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny


def build_convnext_tiny(pretrained=False):
    weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
    model = convnext_tiny(weights=weights)
    model.classifier[2] = torch.nn.Linear(model.classifier[2].in_features, 2)
    return model


def load_convnext_checkpoint(checkpoint_path):
    backbone = build_convnext_tiny()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("state_dict", checkpoint)
    model_state = {
        key.removeprefix("model."): value
        for key, value in state_dict.items()
        if key.startswith("model.")
    }
    if not model_state:
        model_state = state_dict
    backbone.load_state_dict(model_state, strict=True)
    backbone.eval()
    return backbone
