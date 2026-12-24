"""The network: a U-Net whose first half already learned to see on ImageNet photos."""
import segmentation_models_pytorch as smp
import torch

WEIGHTS = "https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-weights/resnet18d_ra2-48a79e06.pth"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def build(pretrained=False):
    net = smp.Unet("tu-resnet18d", encoder_weights=None, classes=5, decoder_channels=(128, 64, 48, 32, 16))
    if pretrained:
        state = torch.hub.load_state_dict_from_url(WEIGHTS, map_location="cpu")
        missing, _ = net.encoder.model.load_state_dict(state, strict=False)
        assert not missing, missing
    return net


class WithInput(torch.nn.Module):
    """Takes raw pictures (0-255), so nobody can forget the normalisation."""
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.register_buffer("mean", MEAN * 255)
        self.register_buffer("std", STD * 255)

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


def device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
