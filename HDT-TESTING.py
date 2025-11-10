import os
import torch
import numpy as np
from scipy.io import loadmat, savemat
from tqdm import tqdm
import math
import torch.nn as nn
import torch
import torch.nn as nn
import math
import pywt  # 确保已安装 pywavelets

import os
import numpy as np
import torch
from scipy.io import loadmat, savemat
from tqdm import tqdm

# ------- 配置 -------D
DATASET_PATH = r"E:\EIT\HAND_DRAWN_DATASET1"
MODEL_PATH = ("vit_model_spacet.pth")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("使用设备:", DEVICE)
DEPTH=12
HEADS=12
N_ITER = 1
# ---------------- 正弦位置编码 ----------------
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
        space_out = self.space_vit(x) # Shape: [batch_size, input_len]

        # Step 2: Process frequency domain
        # Apply FFT to the input (convert to complex)
        freq_input = torch.fft.fft(x)

        # Extract magnitude and phase
        magnitude = freq_input.abs()
        phase = torch.angle(freq_input)

        # Combine magnitude and phase into a single sequence (2048-length)
        freq_seq = torch.stack([magnitude, phase], dim=-1).flatten(start_dim=-2)

        # Pass through the 1D ViT in the frequency domain
        freq_out = self.freq_vit(freq_seq)# Shape: [batch_size, num_patches, 2048]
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



        return fused_out
# ------- 模型结构 (复制自训练脚本保持一致) -------
# 省略: 模型定义全部保持一致，建议你从训练脚本粘贴过来，必须**完全一致**。

  # ✅ 可调的迭代次数（模型输出再输入几次）

# ------- 加载单个样本并推理 -------
def process_folder(folder_path, model, n_iter=N_ITER):
    workspace_path = os.path.join(folder_path, "workspace.mat")
    if not os.path.exists(workspace_path):
        return

    mat = loadmat(workspace_path, struct_as_record=False, squeeze_me=True)
    x = mat["img_recon"].elem_data.astype(np.float32).flatten()
    y = mat["img_2"].elem_data.astype(np.float32).flatten()

    x_max = np.abs(x).max() + 1e-8
    y_max = np.abs(y).max() + 1e-8
    x_norm = torch.tensor(x / x_max).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        pred_norm = x_norm.clone()
        # ✅ 关键部分：循环输入
        for i in range(n_iter):
            pred_norm = model(pred_norm)
        pred = pred_norm.cpu().squeeze(0).numpy() * y_max

    def make_img_like(ref_obj, elem_data):
        return {
            "type": getattr(ref_obj, "type", "image"),
            "name": getattr(ref_obj, "name", ""),
            "elem_data": elem_data,
            "fwd_model": {
                "nodes": ref_obj.fwd_model.nodes,
                "elems": ref_obj.fwd_model.elems,
                "type": ref_obj.fwd_model.type,
                "name": ref_obj.fwd_model.name,
                "electrode": ref_obj.fwd_model.electrode,
            }
        }

    img_input = make_img_like(mat["img_recon"], x)
    img_gt = make_img_like(mat["img_recon"], y)
    img_pred = make_img_like(mat["img_recon"], pred)

    save_path = os.path.join(folder_path, f"result_iter{n_iter}.mat")
    savemat(save_path, {
        "img_recon_input": img_input,
        "img_recon_gt": img_gt,
        "img_recon_pred": img_pred,
    }, do_compression=True)
    print(f"✅ 推理完成 ({n_iter} 次迭代): {save_path}")

# ------- 主程序 -------
def main():
    model = HybridDomainViT().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE), strict=False)
    model.eval()

    all_folders = sorted(os.listdir(DATASET_PATH), key=lambda x: int(x))
    for folder in tqdm(all_folders, desc=f"批量推理 ({N_ITER} 次迭代)"):
        folder_path = os.path.join(DATASET_PATH, folder)
        if os.path.isdir(folder_path):
            process_folder(folder_path, model, n_iter=N_ITER)

if __name__ == "__main__":
    main()