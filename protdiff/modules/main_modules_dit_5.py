from typing import Callable, Union

from protdiff.modules.transformer import Reconstructor, Tokenizer, Transformer
import torch
import torch.nn as nn
import torch.optim

ModuleType = Union[str, Callable[..., nn.Module]]

class SiLU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)

class PositionalEmbedding(torch.nn.Module):
    def __init__(self, num_channels, max_positions=10000, endpoint=False):
        super().__init__()
        self.num_channels = num_channels
        self.max_positions = max_positions
        self.endpoint = endpoint

    def forward(self, x):
        freqs = torch.arange(start=0, end=self.num_channels//2, dtype=torch.float32, device=x.device)
        freqs = freqs / (self.num_channels // 2 - (1 if self.endpoint else 0))
        freqs = (1 / self.max_positions) ** freqs
        x = x.ger(freqs.to(x.dtype))
        x = torch.cat([x.cos(), x.sin()], dim=1)
        return x
    
class MLPDiffusion(nn.Module):
    def __init__(self, d_in, dim_hidden = 512):
        super().__init__()
        self.dim_hidden = dim_hidden

        self.proj = nn.Linear(d_in, dim_hidden)
        self.mlp = nn.Sequential(
            # nn.Linear(dim_hidden, dim_hidden),
            nn.Dropout(0.5),
            nn.SiLU(),
            nn.Linear(dim_hidden, d_in),
            nn.Dropout(0.5)
        )
    
    def forward(self, x):
        residual = x
        x = self.proj(x)
        return residual + self.mlp(x)
    
class DiTBlock(nn.Module):
    def __init__(self, d_model, n_head=1, factor=4, dropout=0.1, use_cross_attn=True):
        super().__init__()
        self.use_cross_attn = use_cross_attn
        # 1. Self-Attention 模块
        # AdaLN 负责根据时间步 t 调节 Norm 的参数 (scale, shift)
        self.ada_ln1 = AdaLN(d_model, d_cond=d_model) # 注意：这里只输入时间 embedding
        self.attn1 = nn.MultiheadAttention(d_model, n_head, batch_first=True, dropout=dropout)
        
        # 2. Cross-Attention 模块
        if use_cross_attn:
            self.ada_ln2 = AdaLN(d_model, d_cond=d_model)
            self.attn2 = nn.MultiheadAttention(d_model, n_head, batch_first=True, dropout=dropout)
        
        # 3. FFN 模块
        self.ada_ln3 = AdaLN(d_model, d_cond=d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * factor),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * factor, d_model),
            nn.Dropout(dropout)
        )
        self.gate_cross = nn.Parameter(torch.tensor([0.0]))

    def forward(self, x, cond, t_emb):
        """
        x: [Batch, 300, d_model]     (主数据)
        cond: [Batch, 49, d_model]   (临床条件，作为 Key/Value)
        t_emb: [Batch, d_time_emb]   (时间步向量，驱动 AdaLN)
        """
        
        # --- Step 1: Cross-Attention (先看条件) ---
        if self.use_cross_attn:
            # 主流顺序：Self 之后紧跟 Cross
            x_norm = self.ada_ln2(x, t_emb)
            # Query 来自 x (当前蛋白状态), Key/Value 来自 cond (临床数据)
            attn_out, _ = self.attn2(query=x_norm, key=cond, value=cond)
            x = x + attn_out * self.gate_cross # Residual 2
            # x = x + attn_out

        # --- Step 2: Self-Attention (再看自己) ---
        # 这里的 AdaLN 会根据 t_emb 生成 scale, shift
        # 逻辑：x = x + Attention(Norm(x, t))
        x_norm = self.ada_ln1(x, t_emb)
        attn_out, _ = self.attn1(x_norm, x_norm, x_norm)
        x = x + attn_out # Residual 1
        
        # --- Step 3: FFN (整合信息) ---
        x_norm = self.ada_ln3(x, t_emb)
        ffn_out = self.ffn(x_norm)
        x = x + ffn_out # Residual 3
        
        return x
    
class ProteinDiT_CFG(nn.Module):
    """
        Input:
            x: [bs, d_target]
            cond: [bs, d_cond]
        Output:
            x_num_pred: [bs, d_numerical], the predicted mean for numerical data
    """
    def __init__(
            self, d_target, d_cond, num_layers, d_token,
            n_head = 1, factor = 4, bias = True, dim_t=512, use_mlp=True, **kwargs
        ):
        super().__init__()
        self.d_target = d_target
        self.d_cond = d_cond
        self.d_token = d_token
        
        self.time_mlp = nn.Sequential(
            PositionalEmbedding(d_token), # 正弦位置编码
            nn.Linear(d_token, d_token),
            nn.SiLU(),
            nn.Linear(d_token, d_token)
        )

        self.x_tokenizer = Tokenizer(d_target, None, d_token, bias = bias)
        self.cond_tokenizer = Tokenizer(d_cond, None, d_token, bias = bias)
        
        self.encoder = nn.ModuleList([
            # DiTBlock(d_token, n_head, factor, use_cross_attn=(i%2 != 0)) for i in range(num_layers)
            DiTBlock(d_token, n_head, factor, use_cross_attn=True),
            DiTBlock(d_token, n_head, factor, use_cross_attn=True),
            DiTBlock(d_token, n_head, factor, use_cross_attn=True),
        ])
        d_in = d_token * d_target
        self.mlp = MLPDiffusion(d_in, dim_hidden=dim_t)
        self.decoder = nn.ModuleList([
            DiTBlock(d_token, n_head, factor, use_cross_attn=True),
            DiTBlock(d_token, n_head, factor, use_cross_attn=True),
            DiTBlock(d_token, n_head, factor, use_cross_attn=True)
        ])
        self.final_norm = AdaLN(d_token, d_token)
        self.detokenizer = Reconstructor(d_target, d_token)

    def forward(self, x, cond, timesteps, cond_mask=None):
        t_emb = self.time_mlp(timesteps)

        x_emb_raw = self.x_tokenizer(x, None)
        x_emb = x_emb_raw[:, 1:, :]  # ignore the first CLS token.
        cond_emb_raw = self.cond_tokenizer(cond, None)
        cond_emb = cond_emb_raw[:, 1:, :]  # ignore the first CLS token.

        if cond_mask is not None:
            cond_mask = cond_mask.unsqueeze(-1) #cond_mask: [bs, d_cond]->[bs, d_cond, 1]
            cond_emb = cond_emb * cond_mask  # apply mask to cond_emb
        x_pred = x_emb
        for block in self.encoder:
            x_pred = block(x_pred, cond_emb, t_emb)
        y_pred = self.mlp(x_pred.reshape(x_pred.shape[0], -1))
        pred_x = y_pred.reshape(x_pred.shape)
        for block in self.decoder:
            pred_x = block(pred_x, cond_emb, t_emb)
        pred_x = self.final_norm(pred_x, t_emb)
        x_pred = self.detokenizer(pred_x)

        return x_pred

class AdaLN(nn.Module):
    """
    Adaptive Layer Normalization (亦可视为一种特殊的 FiLM)
    由 condition 预测 norm 的 scale 和 shift
    """
    def __init__(self, d_model, d_cond):
        super().__init__()
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False) # 关闭自带参数，改用预测参数
        self.cond_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_cond, d_model * 2) # 预测 gamma 和 beta
        )
        # 初始化为 0，让初始状态等同于标准 LayerNorm，保证训练稳定性
        nn.init.zeros_(self.cond_proj[1].weight)
        nn.init.zeros_(self.cond_proj[1].bias)

    def forward(self, x, condition):
        # x: [batch, d_model]
        # condition: [batch, d_cond]
        
        # 1. 标准归一化
        normalized_x = self.norm(x)
        
        # 2. 预测调制参数
        scale_shift = self.cond_proj(condition)
        gamma, beta = scale_shift.chunk(2, dim=-1)
        
        # 3. 调制 (AdaGN/FiLM 核心)
        return normalized_x * (1 + gamma.unsqueeze(1)) + beta.unsqueeze(1)

class ResBlock_AdaLN(nn.Module):
    def __init__(self, d_model, d_cond, dropout=0.1):
        super().__init__()
        self.ada_ln1 = AdaLN(d_model, d_cond)
        self.linear1 = nn.Linear(d_model, d_model)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout)
        
        self.ada_ln2 = AdaLN(d_model, d_cond)
        self.linear2 = nn.Linear(d_model, d_model)

    def forward(self, x, cond_emb):
        residual = x
        
        # Block 1
        x = self.ada_ln1(x, cond_emb)
        x = self.linear1(x)
        x = self.act(x)
        x = self.dropout(x)
        
        # Block 2
        x = self.ada_ln2(x, cond_emb)
        x = self.linear2(x)
        
        return x + residual

class Precond(nn.Module):
    def __init__(self,
        denoise_fn,
        sigma_data = 0.5,              # Expected standard deviation of the training data.
        net_conditioning = "sigma",
    ):
        super().__init__()
        self.sigma_data = sigma_data
        self.net_conditioning = net_conditioning
        self.denoise_fn_F = denoise_fn

    def forward(self, x, cond, t, sigma, cond_mask=None):

        x = x.to(torch.float32)

        sigma = sigma.to(torch.float32)
        assert sigma.ndim == 2
        if sigma.dim() > 1: # if learnable column-wise noise schedule, sigma conditioning is set to the defaults schedule of rho=7
            sigma_cond = (0.002 ** (1/7) + t * (80 ** (1/7) - 0.002 ** (1/7))).pow(7)
        else:
            sigma_cond = sigma 
        dtype = torch.float32

        c_skip = self.sigma_data ** 2 / (sigma ** 2 + self.sigma_data ** 2)
        c_out = sigma * self.sigma_data / (sigma ** 2 + self.sigma_data ** 2).sqrt()
        c_in = 1 / (self.sigma_data ** 2 + sigma ** 2).sqrt()
        c_noise = sigma_cond.log() / 4

        x_in = c_in * x
        if self.net_conditioning == "sigma":
            F_x = self.denoise_fn_F(x_in, cond, c_noise.flatten(), cond_mask=cond_mask)
        elif self.net_conditioning == "t":
            F_x = self.denoise_fn_F(x_in, cond, t, cond_mask=cond_mask)

        assert F_x.dtype == dtype
        D_x = c_skip * x + c_out * F_x.to(torch.float32)
        
        return D_x
    

class Model(nn.Module):
    def __init__(
            self, denoise_fn,
            sigma_data=0.5, 
            precond=False, 
            net_conditioning="sigma",
            **kwargs
        ):
        super().__init__()
        self.precond = precond
        if precond:
            self.denoise_fn_D = Precond(
                denoise_fn,
                sigma_data=sigma_data,
                net_conditioning=net_conditioning
            )
        else:
            self.denoise_fn_D = denoise_fn

    def forward(self, x, cond, t, sigma=None, cond_mask=None):
        if self.precond:
            return self.denoise_fn_D(x, cond, t, sigma, cond_mask=cond_mask)
        else:
            return self.denoise_fn_D(x, cond, t, cond_mask=cond_mask)
