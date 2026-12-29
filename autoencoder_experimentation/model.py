"""
Models that use the sage Q-transform in different ways.

Approach 1: a U-Net based with the general structure based on DeepExtractor to remove glitches from the Q-transform tile energies

Input: log1p(E_in): median normalized Q-transform tile energies of x (background + glitches) [B, 1, 256, 896]
Output: log1p(E_out): median normalized Q-transform tile energies with just the background (x - glitches) [B, 1, 256, 896]

"""

import torch
import torch.nn.functional as F
# from torchvision.transforms import v2
from torch import nn

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, X):
        return self.conv(X)

class UNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, features=[64, 128, 256, 512]):
        super(UNet, self).__init__()
        self.encoder = nn.ModuleList()
        self.decoder = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # encoder
        # dimensions get halved at each convolution from (256,896) to (16,56)
        # channels go from 1 to 512
        for feature in features:
            self.encoder.append(DoubleConv(in_channels=in_channels, out_channels=feature))
            in_channels = feature

        # 512 channels to 1024 
        self.bottleneck = DoubleConv(in_channels=features[-1], out_channels=features[-1]*2)

        # decoder
        for feature in reversed(features):
            self.decoder.append(nn.ConvTranspose2d(feature*2, feature, kernel_size=2, stride=2))
            self.decoder.append(DoubleConv(in_channels=feature*2, out_channels=feature)) # feature from TConv + feature from skip

        self.final_layer = nn.Conv2d(in_channels=features[0], out_channels=out_channels, kernel_size=1)

    def forward(self, X):
        # original_size = X.size()[-2:] # Gets H and W of original input
        encoder_outputs = [] # for skip connections

        for enc_layer in self.encoder:
            X = enc_layer(X)
            encoder_outputs.append(X)
            X = self.pool(X)

        X = self.bottleneck(X)
        encoder_outputs = encoder_outputs[::-1] # reversing for use with the decoder

        # step is set to 2 to account for ConvTranspose2d and DoubleConv
        for i in range(0, len(self.decoder), 2):
            X = self.decoder[i](X) # transpose layer
            skip_connection = encoder_outputs[i//2] # i // 2 because decoder has twice as many layers as encoder

            # if the size of the skip connection and the upsampled output don't match
            # they need to be inerpolated to match
            if X.shape[-2:] != skip_connection.shape[-2:]:
                # X = v2.functional.resize(X, size=skip_connection.size()[-2:], interpolation=v2.InterpolationMode.BILINEAR)
                X = F.interpolate(X, size=skip_connection.size()[-2:], mode="bilinear")

            X = torch.cat([X, skip_connection], dim=1) # concatenate along channel dimension
            X = self.decoder[i+1](X) # double convolution

        return self.final_layer(X)

def tile_energy(qt, x):
    """Whitened frames (B, 1, L) or (B, L) -> median-normalised tile energy (B, 1, 256, 896).

    Same orientation as the RGB images: frequency on rows (lowest at the bottom), time on columns.
    """
    if x.dim() == 3:
        x = x[:, 0] # one detector -> (B, L)
    spec = qt(x) # (B, n_times, n_freqs) = (B, 896, 256)
    spec = spec.clamp_min(0) # spline resampling overshoots slightly below 0 so it needs to be clamped
    return spec.transpose(-1, -2).flip(-2).unsqueeze(1) # (B, 1, 256, 896) (batch, detector, height (hz), width (sec))

class QTransformPairs:
    """Wraps a DataLoader of raw frames and yields the log energies (log1p E_in, log1p E_bg) batches on `device`.

    Re-iterable: every `for ... in pairs` starts a fresh pass over the loader.
    """

    def __init__(self, loader, qt, device):
        self.loader, self.qt, self.device = loader, qt, device

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        for batch in self.loader:
            x = batch["x"].to(self.device).float()
            g = batch["glitch"].to(self.device).float()
            with torch.no_grad():
                inp = torch.log1p(tile_energy(self.qt, x))
                target = torch.log1p(tile_energy(self.qt, x - g))   # subtract in the time domain
            yield inp, target

def load_model(path, model, device="cpu"):
    """Loading the model from a checkpoint in case the training is interrupted."""
    ckpt = torch.load(path, map_location=device)
    model = model.to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt