import torch
import torch.nn as nn
import torch.nn.functional as F


class TinyCapacityPredictor(nn.Module):
    """
    看开头判全身 - 电芯分容容量缺陷预测模块
    Tiny 1D-CNN 多输出头（回归 + 分类）
    输入: [batch, 3(I/V/T), 128]
    输出: 回归(容量, DCR, SOH) + 分类(良品/微短路/极耳虚焊)
    """

    def __init__(self, input_channels=3, seq_len=128, n_regressions=3, n_classes=3):
        super().__init__()
        self.input_channels = input_channels
        self.seq_len = seq_len
        self.n_regressions = n_regressions
        self.n_classes = n_classes

        self.features = nn.Sequential(
            nn.Conv1d(input_channels, 16, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),

            nn.Conv1d(16, 32, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),

            nn.Conv1d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(8),
        )

        self._compute_flat_size()

        self.regressor = nn.Sequential(
            nn.Linear(self.flat_size, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, n_regressions),
        )

        self.classifier = nn.Sequential(
            nn.Linear(self.flat_size, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, n_classes),
        )

    def _compute_flat_size(self):
        with torch.no_grad():
            dummy = torch.zeros(1, self.input_channels, self.seq_len)
            out = self.features(dummy)
            self.flat_size = out.numel()

    def forward(self, x):
        feat = self.features(x)
        feat_flat = feat.view(feat.size(0), -1)
        reg_out = self.regressor(feat_flat)
        cls_out = self.classifier(feat_flat)
        return reg_out, cls_out

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters())


class HPPCPulseSegmenter(nn.Module):
    """
    自动揪脉冲 - HPPC脉冲自动解析模块
    极简1D卷积分割网络
    输入: [batch, 3(I/V/T), 512]
    输出: [batch, 1, 512] 脉冲概率掩码
    """

    def __init__(self, input_channels=3):
        super().__init__()
        self.input_channels = input_channels

        self.encoder = nn.Sequential(
            nn.Conv1d(input_channels, 16, kernel_size=7, stride=1, padding=3),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.Conv1d(16, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose1d(32, 16, kernel_size=5, stride=2, padding=2, output_padding=1),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.Conv1d(16, 1, kernel_size=7, stride=1, padding=3),
        )

    def forward(self, x):
        enc = self.encoder(x)
        dec = self.decoder(enc)
        return dec

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters())


class AnomalyAutoencoder(nn.Module):
    """
    认熟脸查异类 - 电芯老化异常安全预警模块
    轻量化1D卷积自编码器 1D-AE
    输入: [batch, 3(I/V/T), 256]
    输出: [batch, 3, 256] 重构波形
    """

    def __init__(self, input_channels=3, latent_dim=32):
        super().__init__()
        self.input_channels = input_channels
        self.latent_dim = latent_dim

        self.encoder = nn.Sequential(
            nn.Conv1d(input_channels, 16, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.Conv1d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
        )

        self._compute_enc_size()

        self.fc_enc = nn.Linear(self.enc_flat_size, latent_dim)
        self.fc_dec = nn.Linear(latent_dim, self.enc_flat_size)

        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=0),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose1d(32, 16, kernel_size=5, stride=2, padding=2, output_padding=0),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.ConvTranspose1d(16, input_channels, kernel_size=5, stride=2, padding=2, output_padding=0),
        )

    def _compute_enc_size(self):
        with torch.no_grad():
            dummy = torch.zeros(1, self.input_channels, 256)
            enc = self.encoder(dummy)
            self.enc_flat_size = enc.numel()
            self.enc_shape = enc.shape[1:]

    def encode(self, x):
        enc = self.encoder(x)
        enc_flat = enc.view(enc.size(0), -1)
        z = self.fc_enc(enc_flat)
        return z

    def decode(self, z):
        dec_flat = self.fc_dec(z)
        dec_in = dec_flat.view(dec_flat.size(0), *self.enc_shape)
        out = self.decoder(dec_in)
        return torch.tanh(out)

    def forward(self, x):
        z = self.encode(x)
        recon = self.decode(z)
        return recon

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters())
