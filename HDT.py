


# ---------------- 正弦位置编码 ----------------
import os, math, torch, matplotlib.pyplot as plt
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset
from scipy.io import loadmat
from tqdm import tqdm
import numpy as np
from piq import ssim
import torchvision.models as models

# ---------------- 配置 ----------------
DATASET_PATH = r"E:\\EIT\\HAND_DRAWN_DATASET1"
BATCH_SIZE = 32
NUM_EPOCHS = 100
LEARNING_RATE = 6e-5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("使用设备:", DEVICE)
DEPTH=12
HEADS=12
# ---------------- 正弦位置编码 ----------------
import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedFusion(nn.Module):
    def __init__(self, dim):
        super(GatedFusion, self).__init__()
        # 输入是空间特征和频域特征拼接，每个位置对应 dim=1，这里是1024长度
        self.gate_fc = nn.Linear(1024 * 2, 1024)  # 输出维度和输入一样，每个位置一个 gate

    def forward(self, space_out, reconstructed_spatial):
        # 拼接空间特征和频域特征（同一个位置拼接）
        concat = torch.cat([space_out, reconstructed_spatial], dim=-1)  # [batch_size, 1024*2]

        # gate 计算：每个位置生成一个 gate
        gate = torch.sigmoid(self.gate_fc(concat))  # [batch_size, 1024]

        # 融合
        fused_out = gate * reconstructed_spatial + (1 - gate) * space_out
        return fused_out


class TriGatedFusion(nn.Module):
    def __init__(self, dim=1024, hidden_dim=2048, num_layers=4, dropout=0.1):
        super(TriGatedFusion, self).__init__()
        layers = []
        in_dim = dim * 3
        for i in range(num_layers):
            out_dim = hidden_dim if i < num_layers - 1 else dim * 3
            layers.append(nn.Linear(in_dim, out_dim))
            if i < num_layers - 1:
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(dropout))
                in_dim = hidden_dim
        self.mlp = nn.Sequential(*layers)
        self.gate_norm = nn.LayerNorm(dim * 3)
        self.sigmoid = nn.Sigmoid()
        self.res_scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, space_feat, amp_feat, phase_feat):
        concat = torch.cat([space_feat, amp_feat, phase_feat], dim=-1)  # [B, 3*dim]
        x = self.mlp(concat)
        x = self.gate_norm(x)
        gates = self.sigmoid(x)  # [B, 3*dim]

        B, D = space_feat.size()
        gate_space = gates[:, :D]
        gate_amp = gates[:, D:2 * D]
        gate_phase = gates[:, 2 * D:]

        fused = gate_space * space_feat + gate_amp * amp_feat + gate_phase * phase_feat

        # 残差融合增强
        fused = fused
        return fused

class LightUNet2D(nn.Module):
    def __init__(self, in_channels=1, base_channels=16):
        super().__init__()
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.pool = nn.MaxPool2d(2)

        self.bottleneck = nn.Sequential(
            nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels * 2, base_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )

        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.dec1 = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, 1, kernel_size=3, padding=1)
        )

    def forward(self, x):  # x: [B, 1, 32, 32]
        e1 = self.enc1(x)
        p = self.pool(e1)
        b = self.bottleneck(p)
        u = self.up(b)
        cat = torch.cat([u, e1], dim=1)
        out = self.dec1(cat)
        return out
# ---------------- 正弦位置编码 ----------------
#def get_sinusoid_encoding(n_position, d_hid):
   # position = torch.arange(0, n_position).unsqueeze(1)
   # div_term = torch.exp(torch.arange(0, d_hid, 2) * -(torch.log(torch.tensor(10000.0)) / d_hid))
   # pe = torch.zeros(n_position, d_hid)
   # 3pe[:, 0::2] = torch.sin(position * div_term)
    #pe[:, 1::2] = torch.cos(position * div_term)
   # return pe


# ---------------- ViT Block ----------------
class ViTBlock(nn.Module):
    def __init__(self, dim, heads=12, mlp_dim=3072, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, dim)
        )

    def forward(self, x):
        # Self-attention
        attn_out, _ = self.attn(x, x, x)
        x = self.norm1(x + attn_out)  # Add & Norm

        # Feedforward MLP
        mlp_out = self.mlp(x)
        x = self.norm2(x + mlp_out)  # Add & Norm

        return x


# ---------------- Simple1DViT ----------------
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class Simple1DViT(nn.Module):
    def __init__(self, input_len=1024, patch_size=4, dim=768, depth=12, heads=12, mlp_dim=3072):
        super(Simple1DViT, self).__init__()
        self.input_len = input_len
        self.patch_size = patch_size

        # Linear projection of patches
        self.embedding = nn.Linear(patch_size, dim)

        # Sinusoidal Position Encoding
        self.positional_encoding = self.get_sinusoidal_encoding(input_len // patch_size, dim)

        # Transformer layers
        self.transformer_blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=dim, nhead=heads, dim_feedforward=mlp_dim)
            for _ in range(depth)
        ])

        # Instead of outputting to the original input length, we output directly to input_len
        # Add a final layer that directly maps transformer output to the same length as input_len
        self.fc_out = nn.Linear(dim, input_len)  # Match input_len instead of using patches

        self.alpha = nn.Parameter(torch.tensor(0.5))
    def get_sinusoidal_encoding(self, num_patches, dim):
        """
        Generate a sinusoidal position encoding for the number of patches and dimension size.
        """
        positions = torch.arange(num_patches, dtype=torch.float).unsqueeze(1)  # (num_patches, 1)
        div_term = torch.exp(torch.arange(0, dim, 2).float() * -(math.log(10000.0) / dim))  # (dim//2,)
        pe = torch.zeros(num_patches, dim)
        pe[:, 0::2] = torch.sin(positions * div_term)  # (num_patches, dim//2)
        pe[:, 1::2] = torch.cos(positions * div_term)  # (num_patches, dim//2)
        pe = pe.unsqueeze(0)  # (1, num_patches, dim)
        return pe

    def forward(self, x):
        residual=x
        # Move positional encoding to the same device as input tensor x
        device = x.device
        self.positional_encoding = self.positional_encoding.to(device)

        # Create patches (assuming input size is divisible by patch_size)
        patches = x.view(x.size(0), -1, self.patch_size)  # [batch_size, num_patches, patch_size]
        patches = self.embedding(patches)  # [batch_size, num_patches, dim]

        # Add positional encoding
        x = patches + self.positional_encoding

        # Pass through transformer blocks
        for block in self.transformer_blocks:
            x = block(x)

        # Instead of outputting the 3D tensor [batch_size, num_patches, dim], use a pooling operation or
        # modify the final layer to output [batch_size, input_len] directly.
        x = x.mean(dim=1)  # Average across patches, now shape: [batch_size, dim]

        # Map from dim to input_len
        out = self.fc_out(x)  # Final output: [batch_size, input_len]
        return self.alpha*out+residual


import torch
import torch.nn as nn

class HybridDomainViT(nn.Module):
    def __init__(self, input_len=1024, patch_size=4, dim=768, depth=12, heads=12, mlp_dim=3072):
        super(HybridDomainViT, self).__init__()
        # Simple 1D ViT model
        self.space_vit = Simple1DViT(input_len=input_len, patch_size=patch_size, dim=dim,
                                     depth=depth, heads=heads, mlp_dim=mlp_dim)
        self.freq_vit = Simple1DViT(input_len=input_len * 2, patch_size=patch_size * 2, dim=dim,
                                    depth=depth, heads=heads, mlp_dim=mlp_dim)
        self.tri_gated_fusion = TriGatedFusion(dim=input_len)
        self.gated_fusion = GatedFusion(dim)
        self.beta = nn.Parameter(torch.tensor(0.5))
    def forward(self, x):
        residual=x
        # Step 1: Process spatial domain (direct pass)
        space_out = self.space_vit(x)  # Shape: [batch_size, input_len]

        # Step 2: Process frequency domain
        # Apply FFT to the input (convert to complex)
        freq_input = torch.fft.fft(x)

        # Extract magnitude and phase
        magnitude = freq_input.abs()
        phase = torch.angle(freq_input)

        # Combine magnitude and phase into a single sequence (2048-length)
        freq_seq = torch.stack([magnitude, phase], dim=-1).flatten(start_dim=-2)

        # Pass through the 1D ViT in the frequency domain
        freq_out = self.freq_vit(freq_seq)  # Shape: [batch_size, num_patches, 2048]
          # For debugging

        # Step 3: Extract magnitude and phase from freq_out
        # Magnitude is stored in even indices, phase is stored in odd indices
        magnitude = freq_out[:,  ::2]  # Even indices as magnitude
        phase = freq_out[:,  1::2]     # Odd indices as phase

        # Step 4: Reconstruct real and imaginary parts from magnitude and phase
        real_part = magnitude * torch.cos(phase)  # Real part from magnitude and phase
        imag_part = magnitude * torch.sin(phase)  # Imaginary part from magnitude and phase

        # Reconstruct complex numbers (2048-length for each patch)
        reconstructed_complex = torch.complex(real_part, imag_part)
        reconstructed_spatial_complex = torch.fft.ifft(reconstructed_complex)  # [batch, 1024]
        amp_out = reconstructed_spatial_complex.abs()      # 幅度向量
        phase_out = torch.angle(reconstructed_spatial_complex)  # 相位向量

        # Apply IFFT to get back to spatial domain (1024-length)
        reconstructed_spatial = torch.fft.ifft(reconstructed_complex).real  # Keep real part only

        # Log the size of reconstructed_spatial

        #print(reconstructed_spatial.size())
        #print(space_out.size())
        # Step 5: Gated Fusion

        fused_out = self.tri_gated_fusion(space_out, amp_out, phase_out)
        #fused_out = self.gated_fusion(space_out, reconstructed_spatial)
       # fused_out=torch.clamp(fused_out,0,0.8)



        return fused_out

# ---------------- Laplacian Loss ----------------
def laplacian_loss(pred, target):
    pred_img = pred.view(pred.size(0), 1, 32, 32)
    target_img = target.view(target.size(0), 1, 32, 32)

    lap_kernel = torch.tensor([[0, 1, 0],
                               [1, -4, 1],
                               [0, 1, 0]], dtype=pred.dtype, device=pred.device).unsqueeze(0).unsqueeze(0)

    pred_lap = F.conv2d(pred_img, lap_kernel, padding=1)
    target_lap = F.conv2d(target_img, lap_kernel, padding=1)

    return F.l1_loss(pred_lap, target_lap)


# ---------------- 损失函数 ----------------
def total_loss(pred, target):
    # Clamp到[0, 1]，防止ssim报错
    pred_clamped = pred.clamp(0, 1)
    target_clamped = target.clamp(0, 1)

    ssim_loss = 1 - ssim(pred_clamped.view(-1, 1, 32, 32),
                          target_clamped.view(-1, 1, 32, 32),
                          data_range=1.0)

    lap_loss = laplacian_loss(pred, target)

    pixel_loss = F.smooth_l1_loss(pred, target, beta=0.01)

    return 50 * pixel_loss + 20 * lap_loss

def loss_func(pred, gt, bg_value=1.0, epsilon=0.05, lambda_abs=0.5):
    mse_loss = nn.MSELoss()(pred, gt)
    # 绝对值正则化，仅针对接近背景的元素
    mask = (pred - bg_value).abs() < epsilon
    abs_loss = torch.mean((pred[mask] - bg_value).abs()) if mask.any() else 0.0
    return mse_loss + lambda_abs * abs_loss

# ---------------- 数据加载 ----------------

def normalize_to_01(x):
    x_min = x.amin(dim=1, keepdim=True)
    x_max = x.amax(dim=1, keepdim=True)
    return (x - x_min) / (x_max - x_min + 1e-8)

# ---------------- 数据加载 ----------------
def load_all_data(root_dir):
    xs, ys = [], []
    dirs = sorted(os.listdir(root_dir), key=lambda d: int(d))
    for d in tqdm(dirs, desc="加载数据"):
        f = os.path.join(root_dir, d, "workspace.mat")
        if not os.path.exists(f):
            continue
        m = loadmat(f, struct_as_record=False, squeeze_me=True)
        x = torch.tensor(m["img_recon"].elem_data.astype("float32").flatten())
        y = torch.tensor(m["img_2"].elem_data.astype("float32").flatten())
       # x = torch.clamp(x, min=-0.8, max=0.0)  #
        x_max = np.abs(x).max() + 1e-8
        y_max = np.abs(y).max() + 1e-8
        x = x / x_max
        y = y / y_max
        xs.append(x)
        ys.append(y)
    return torch.stack(xs), torch.stack(ys)

# ---------------- Pearson ----------------
def pearson_corr(x, y):
    vx = x - x.mean(dim=1, keepdim=True)
    vy = y - y.mean(dim=1, keepdim=True)
    corr = (vx * vy).sum(dim=1) / (vx.norm(dim=1) * vy.norm(dim=1) + 1e-8)
    return corr.mean().item()

# ---------------- 主程序 ----------------
def main():
    imgs, labels = load_all_data(DATASET_PATH)
    loader = DataLoader(TensorDataset(imgs, labels),
                        batch_size=BATCH_SIZE, shuffle=True, num_workers=4)

    model =HybridDomainViT().to(DEVICE)

    # ========== 新增：载入预训练模型 ==========
    load_pretrained = True
    pretrained_path = 'best_model.pth'
    if load_pretrained and os.path.exists(pretrained_path):
        print(f"🔄 加载预训练模型: {pretrained_path}")
        state_dict = torch.load(pretrained_path, map_location=DEVICE)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            print("⚠️ 缺失的权重:", missing)
        if unexpected:
            print("⚠️ 未使用的权重:", unexpected)
    else:
        print("⚠️ 未加载预训练模型，模型将从头训练。")
    # =====================================

    #for param in model.space_vit.parameters():
       # param.requires_grad = False
    #for param in model.freq_vit.parameters():
     # param.requires_grad = False

    # 2. 只优化 TriGatedFusion（和 beta，可选）
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    scheduler = CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
    criterion = nn.MSELoss()
    best_ssim = 0.9
    best_model_path = "best_model.pth"

    log_file = open("train_log.txt", "w")

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        running = 0.0

        for xb, yb in tqdm(loader, desc=f"Epoch {epoch}/{NUM_EPOCHS}"):
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            pred = model(xb)

            loss = criterion(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running += loss.item()

        avg = running / len(loader)
        pred_img = pred.detach().view(-1, 1, 32, 32).clamp(0, 1)
        gt_img = yb.detach().view(-1, 1, 32, 32).clamp(0, 1)
        # SSIM 计算保持一致
        ssim_val = ssim(pred_img, gt_img, data_range=1.0).item()
        cos_sim = F.cosine_similarity(pred.detach(), yb.detach(), dim=1).mean().item()
        pearson_r = pearson_corr(pred.detach(), yb.detach())

        log_str = f"Epoch {epoch}  Loss {1000 * avg:.6f} | SSIM {ssim_val:.4f} | CosSim {cos_sim:.4f} | PearsonR {pearson_r:.4f}"
        print(log_str)
        print(f"alphaspace: {model.space_vit.alpha.item()}, alphafreq: {model.freq_vit.alpha.item()}")
        log_file.write(log_str + "\n")
        log_file.flush()

        scheduler.step()

        if ssim_val > best_ssim:
            best_ssim = ssim_val
            torch.save(model.state_dict(), best_model_path)
            print(f"🚀 新的最佳SSIM {best_ssim:.4f}，模型已保存到 {best_model_path}")

    torch.save(model.state_dict(), "vit_model_last.pth")
    print("✅ 训练完成，最后模型保存在 vit_model_last.pth")
    log_file.close()
    #os.system("shutdown /s /t 30")

if __name__ == "__main__":
    main()
