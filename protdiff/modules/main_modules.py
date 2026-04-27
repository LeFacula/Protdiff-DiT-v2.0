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
        return normalized_x * (1 + gamma) + beta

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

class MLPDiffusion(nn.Module):
    def __init__(self, d_in, d_cond, dim_t = 512, num_layers=4):
        super().__init__()
        self.dim_t = dim_t

        self.proj = nn.Linear(d_in, dim_t)

        # self.mlp = nn.Sequential(
        #     nn.Linear(dim_t, dim_t * 2),
        #     nn.SiLU(),
        #     nn.Linear(dim_t * 2, dim_t * 2),
        #     nn.SiLU(),
        #     nn.Linear(dim_t * 2, dim_t),
        #     nn.SiLU(),
        #     nn.Linear(dim_t, d_in),
        # ) if use_mlp else nn.Linear(dim_t, d_in)

        self.map_noise = PositionalEmbedding(num_channels=dim_t)
        self.time_embed = nn.Sequential(
            nn.Linear(dim_t, dim_t),
            nn.SiLU(),
            nn.Linear(dim_t, dim_t)
        )

        self.d_cond_total = dim_t + d_cond  # time embedding + condition embedding
        self.blocks = nn.ModuleList([
            ResBlock_AdaLN(dim_t, self.d_cond_total) 
            for _ in range(num_layers)
        ])

        self.final_norm = AdaLN(dim_t, self.d_cond_total)
        self.head = nn.Linear(dim_t, d_in)
    
    def forward(self, x, condition, timesteps):
        # 1. 处理 Time
        t_emb = self.map_noise(timesteps)
        t_emb = t_emb.reshape(t_emb.shape[0], 2, -1).flip(1).reshape(*t_emb.shape)
        t_emb = self.time_embed(t_emb) # [bs, dim_t]
        
        # 2. 融合 Time 和 Condition (作为 AdaLN 的驱动信号)
        # condition 应该是全局的条件向量。
        # 如果 condition 是 [bs, d_cond]，直接拼接
        global_cond = torch.cat([t_emb, condition], dim=-1) # [bs, dim_t + d_cond]
        
        # 3. 主干网络
        h = self.proj(x)
        for block in self.blocks:
            h = block(h, global_cond)
            
        h = self.final_norm(h, global_cond)
        output = self.head(h)
        
        return output
        # emb = self.map_noise(timesteps)
        # emb = emb.reshape(emb.shape[0], 2, -1).flip(1).reshape(*emb.shape) # swap sin/cos
        # emb = self.time_embed(emb)
    
        # x = self.proj(x) + emb
        # return self.mlp(x)
    
class UniModMLP_CFG(nn.Module):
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
        if isinstance(num_layers, int):
            num_trans_layers = num_layers
            num_mlp_layers = num_layers
        else:
            num_trans_layers, num_mlp_layers = num_layers

        self.x_tokenizer = Tokenizer(d_target, None, d_token, bias = bias)
        self.cond_tokenizer = Tokenizer(d_cond, None, d_token, bias = bias)
        self.encoder = Transformer(num_trans_layers, d_token, n_head, d_token, factor)
        d_in = d_token * (d_target + d_cond)
        d_cond_vec = d_token * d_cond
        self.mlp = MLPDiffusion(d_in, d_cond_vec,dim_t=dim_t, num_layers=num_mlp_layers)
        self.decoder = Transformer(num_trans_layers, d_token, n_head, d_token, factor)
        self.detokenizer = Reconstructor(d_target, d_token)
        
        self.model = nn.ModuleList([self.x_tokenizer, self.cond_tokenizer, self.encoder, self.mlp, self.decoder, self.detokenizer])

    def forward(self, x, cond, timesteps, cond_mask=None):
        x_emb_raw = self.x_tokenizer(x, None)
        x_emb = x_emb_raw[:, 1:, :]  # ignore the first CLS token.
        cond_emb_raw = self.cond_tokenizer(cond, None)
        cond_emb = cond_emb_raw[:, 1:, :]  # ignore the first CLS token.

        if cond_mask is not None:
            cond_mask = cond_mask.unsqueeze(-1) #cond_mask: [bs, d_cond]->[bs, d_cond, 1]
            cond_emb = cond_emb * cond_mask  # apply mask to cond_emb

        encoder_input = torch.cat([cond_emb, x_emb], dim=1)
        y = self.encoder(encoder_input)

        cond_vec = cond_emb.reshape(cond_emb.shape[0], -1)

        pred_y = self.mlp(y.reshape(y.shape[0], -1), cond_vec, timesteps)
        pred_e = self.decoder(pred_y.reshape(*y.shape))
        pred_x = pred_e[:, self.d_cond:, :]
        x_pred = self.detokenizer(pred_x)

        return x_pred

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
