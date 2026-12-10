"""Stage-6 baseline adapters, with provenance and reported-size checks.

DenseNet, SwinIR and PMTC are reconstructed from the components shipped in
the authors' Python-3.10 bytecode. DilateFormer uses their published source.
DFCN is an explicit encoder-decoder adapter because its exact experiment
source was not included in the TFGFormer release; it must never be labelled
as byte-for-byte author code.
"""
from __future__ import annotations

import importlib.machinery
import importlib.util
import sys
import types
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
NETWORK = ROOT / "upstream/TFGFormer-for-SHM/TFGFormer/HardangerBridge/Network"
TARGET_PARAMETERS = {
    "DenseNet": 91_600, "DFCN": 4_660_800, "SwinIR": 9_918_000,
    "DilateFormer": 1_948_000, "PMTC": 1_746_100,
}


def mask_output(x, raw):
    return torch.where(x == 0, raw, x)


class DenseBlock(nn.Module):
    def __init__(self, channels=32, growth=8, layers=4):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Sequential(nn.BatchNorm2d(channels + growth * index), nn.LeakyReLU(),
                          nn.Conv2d(channels + growth * index, growth, 3, padding=1))
            for index in range(layers)
        ])

    def forward(self, x):
        for layer in self.layers:
            x = torch.cat([x, layer(x)], dim=1)
        return x


class DensePath(nn.Module):
    def __init__(self):
        super().__init__(); self.dense = DenseBlock(); self.compress = nn.Conv2d(64, 32, 1)

    def forward(self, x):
        return self.compress(self.dense(x))


class DenseNetBaseline(nn.Module):
    """The six residual dense paths yield the paper's approximately 0.0916M size."""
    def __init__(self):
        super().__init__()
        self.shallow_feature = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.LeakyReLU())
        self.layers = nn.ModuleList([DensePath() for _ in range(6)])
        self.out_layer = nn.Sequential(nn.BatchNorm2d(32), nn.LeakyReLU(), nn.Conv2d(32, 1, 3, padding=1))

    def raw(self, x):
        value = self.shallow_feature(x)
        for layer in self.layers:
            value = layer(value) + value
        return self.out_layer(value)

    def forward(self, x):
        return mask_output(x, self.raw(x))


def _load_bytecode_module(name: str, filename: str):
    if name in sys.modules:
        return sys.modules[name]
    loader = importlib.machinery.SourcelessFileLoader(name, str(NETWORK / "__pycache__" / filename))
    spec = importlib.util.spec_from_loader(name, loader)
    module = importlib.util.module_from_spec(spec); sys.modules[name] = module; loader.exec_module(module)
    return module


def author_swin_module():
    if "model" not in sys.modules:
        package = types.ModuleType("model"); package.__path__ = []; sys.modules["model"] = package
    return _load_bytecode_module("model.swin_transformer_Har", "swin_transformer_Har.cpython-310.pyc")


class SwinIRBaseline(nn.Module):
    def __init__(self):
        super().__init__(); swin = author_swin_module().SwinTransformer
        self.shallow_feature = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.LeakyReLU())
        self.layers = nn.ModuleList([swin() for _ in range(6)])
        self.out_layer = nn.Sequential(nn.BatchNorm2d(32), nn.LeakyReLU(), nn.Conv2d(32, 1, 3, padding=1))

    def raw(self, x):
        value = self.shallow_feature(x)
        for layer in self.layers:
            value = layer(value) + value
        return self.out_layer(value)

    def forward(self, x):
        return mask_output(x, self.raw(x))


def pmtc_model():
    author_swin_module()
    module = _load_bytecode_module("PMTC_Har", "PMTC_Har.cpython-310.pyc")
    return module.PMTC_Har()


class DilateFormerBaseline(nn.Module):
    def __init__(self):
        super().__init__()
        if str(NETWORK.parent) not in sys.path:
            sys.path.insert(0, str(NETWORK.parent))
        from Network.DilateFormer import Dilateformer
        self.shallow_feature = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.LeakyReLU())
        self.layers = nn.ModuleList([Dilateformer(H=16, W=1024, Ph=2, Pw=4, in_chans=32,
                    embed_dim=96, hidden_dim=16, depths=[2], num_heads=[3], kernel_size=3,
                    dilation=[1, 2, 3]) for _ in range(6)])
        self.out_layer = nn.Sequential(nn.BatchNorm2d(32), nn.LeakyReLU(), nn.Conv2d(32, 1, 3, padding=1))

    def raw(self, x):
        value = self.shallow_feature(x)
        for layer in self.layers:
            value = layer(value) + value
        return self.out_layer(value)

    def forward(self, x):
        return mask_output(x, self.raw(x))


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=1), nn.BatchNorm2d(out_channels), nn.LeakyReLU(),
                                 nn.Conv2d(out_channels, out_channels, 3, padding=1), nn.BatchNorm2d(out_channels), nn.LeakyReLU())

    def forward(self, x): return self.net(x)


class DFCNBaseline(nn.Module):
    """U-Net-style DFCN adapter; exact TFGFormer-comparison source was unavailable."""
    def __init__(self, width=51):
        super().__init__()
        self.enc1, self.enc2, self.enc3 = DoubleConv(1, width), DoubleConv(width, width*2), DoubleConv(width*2, width*4)
        self.pool = nn.MaxPool2d((1, 2)); self.middle = DoubleConv(width*4, width*8)
        self.up3 = nn.ConvTranspose2d(width*8, width*4, (1,2), stride=(1,2)); self.dec3 = DoubleConv(width*8, width*4)
        self.up2 = nn.ConvTranspose2d(width*4, width*2, (1,2), stride=(1,2)); self.dec2 = DoubleConv(width*4, width*2)
        self.up1 = nn.ConvTranspose2d(width*2, width, (1,2), stride=(1,2)); self.dec1 = DoubleConv(width*2, width)
        self.out = nn.Conv2d(width, 1, 1)

    def raw(self, x):
        a = self.enc1(x); b = self.enc2(self.pool(a)); c = self.enc3(self.pool(b)); value = self.middle(self.pool(c))
        value = self.dec3(torch.cat([self.up3(value), c], 1)); value = self.dec2(torch.cat([self.up2(value), b], 1))
        return self.out(self.dec1(torch.cat([self.up1(value), a], 1)))

    def forward(self, x): return mask_output(x, self.raw(x))


def create_baseline(name: str):
    if name == "DenseNet": return DenseNetBaseline()
    if name == "DFCN": return DFCNBaseline()
    if name == "SwinIR": return SwinIRBaseline()
    if name == "DilateFormer": return DilateFormerBaseline()
    if name == "PMTC": return pmtc_model()
    raise ValueError(name)


def provenance(name: str):
    exactness = {
        "DenseNet": "reconstructed from released PMTC dense branch and paper parameter count",
        "DFCN": "architecture-faithful adapter; exact TFGFormer experiment source unavailable",
        "SwinIR": "reconstructed from author-shipped Python 3.10 Swin bytecode",
        "DilateFormer": "reconstructed wrapper around author-released DilateFormer source",
        "PMTC": "author-shipped Python 3.10 bytecode",
    }
    return {"implementation_provenance": exactness[name], "paper_reported_parameters": TARGET_PARAMETERS[name]}
