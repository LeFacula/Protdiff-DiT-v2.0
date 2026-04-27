import torch.nn.functional as F
import torch
import math
import numpy as np
from protdiff.models.noise_schedule import *
from tqdm import tqdm
from itertools import chain

"""
“Our implementation of the ”
"""

S_churn= 1
S_min=0
S_max=float('inf')
S_noise=0.1

class ConditionalProtDiff(torch.nn.Module):
    def __init__(
            self,
            num_prot: int,
            num_cond: int,
            denoise_fn,
            cfg_prob=0.1,
            num_timesteps=1000,
            scheduler='power_mean',
            noise_dist='uniform',
            edm_params={},
            noise_dist_params={},
            noise_schedule_params={},
            sampler_params={},
            device=torch.device('cpu'),
            **kwargs
        ):

        super(ConditionalProtDiff, self).__init__()

        self.num_prot = num_prot
        self.num_cond = num_cond
        self.cfg_prob = cfg_prob
        self.neg_infinity = -1000000.0 

        self._denoise_fn = denoise_fn
        self.num_timesteps = num_timesteps
        self.scheduler = scheduler
        self.noise_dist = noise_dist
        self.edm_params = edm_params
        self.noise_dist_params = noise_dist_params
        self.sampler_params = sampler_params
        
        self.w_num = 0.0
        self.num_mask_idx = []
        
        self.device = device
        
        if self.scheduler == 'power_mean':
            self.schedule = PowerMeanNoise(**noise_schedule_params)
        elif self.scheduler == 'power_mean_per_column':
            self.schedule = PowerMeanNoise_PerColumn(num_numerical = num_prot, **noise_schedule_params)
        else:
            raise NotImplementedError(f"The noise schedule--{self.scheduler}-- is not implemented for contiuous data at CTIME ")

    def train_loss(self, x, cond):
        """
        param x: protien data [bs, num_prot]
        param cond: condition data [bs, num_cond]
        """
        b = x.shape[0]
        device = x.device

        x_target = x
        mask = torch.bernoulli(torch.ones(b, 1, device=self.device) * (1 - self.cfg_prob))  # [bs, 1], mask for classifier-free guidance

        # Sample noise level
        if self.noise_dist == "uniform_t":
            t = torch.rand(b, device=device, dtype=x_target.dtype).unsqueeze(-1)   # [bs, 1], uniform dist over t
            sigma = self.schedule.total_noise(t)

        else:
            sigma = self.sample_ctime_noise(x)       
            t = self.schedule.inverse_to_t(sigma)
            while torch.any((t < 0) + (t > 1)):     
                # restrict t to [0,1]
                # this iterative approach is equivalent to sampling from a truncated version of the orignal noise distribution
                invalid_idx = ((t < 0) + (t > 1)).nonzero().squeeze(-1)
                sigma[invalid_idx] = self.sample_ctime_noise(x[:len(invalid_idx)])
                t = self.schedule.inverse_to_t(sigma)
            assert not torch.any((t < 0) + (t > 1))
        
        # Continuous forward diff
        x_target_t = x_target

        noise = torch.randn_like(x_target)
        x_target_t = x_target + noise * sigma
        
        # Predict orignal data (distribution)
        model_out = self._denoise_fn(   
            x_target_t, cond,
            t.squeeze(), sigma=sigma, cond_mask=mask
        )

        loss = self._edm_loss(model_out, x_target, sigma)

        # ppi_loss = self.ppi_loss(model_out, x_target)
        # loss = loss.mean() + 0.01 * ppi_loss.mean()
            
        return loss.mean()

    @torch.no_grad()
    def sample_cfg(self, cond, guidance_scale=2.0):
        """
        Classifier-free guidance sampling.
        cond: condition data [bs, num_cond]
        guidance_scale: float, the scale for classifier-free guidance
        """
        b = cond.shape[0]
        device = self.device
        dtype = torch.float32
        
        # Create the chain of t
        t = torch.linspace(0,1,self.num_timesteps, dtype=dtype, device=device)      # times = 0.0,...,1.0
        t = t.unsqueeze(1)      # [num_timesteps, 1]

        # Compute the chains of sigma
        sigma_cur = self.schedule.total_noise(t)
        sigma_next = torch.zeros_like(sigma_cur)
        sigma_next[1:] = sigma_cur[0:-1]

        
        # Prepare sigma_hat for stochastic sampling mode
        if self.sampler_params['stochastic_sampler']:
            gamma = min(S_churn / self.num_timesteps, np.sqrt(2) - 1) * (S_min <= sigma_cur) * (sigma_cur <= S_max)
            sigma_hat = sigma_cur + gamma * sigma_cur
            t_hat = self.schedule.inverse_to_t(sigma_hat)
            t_hat = torch.min(t_hat, dim=-1, keepdim=True).values    # take the samllest t_hat induced by sigma
            zero_gamma = (gamma==0).any()
            t_hat[zero_gamma] = t[zero_gamma]
            out_of_bound = (t_hat > 1).squeeze()
            sigma_hat[out_of_bound] = sigma_cur[out_of_bound]
            t_hat[out_of_bound] = t[out_of_bound]
        else:
            t_hat = t
            sigma_hat = sigma_cur
                
        # Sample priors for target
        z_norm = torch.randn((b, self.num_prot), device=device) * sigma_cur[-1] 
        
        pbar = tqdm(reversed(range(0, self.num_timesteps)), total=self.num_timesteps)
        pbar.set_description(f"Sampling Progress")
        for i in pbar:                  
            z_norm = self.edm_update(
                cond, z_norm, i, 
                t[i], t[i-1] if i > 0 else None, t_hat[i],
                sigma_cur[i], sigma_next[i], sigma_hat[i], guidance_scale
            )
        
        sample = z_norm.cpu()
        return sample
        
    
    def sample_ctime_noise(self, batch):
        if self.noise_dist == 'log_norm':
            rnd_normal = torch.randn(batch.shape[0], device=batch.device)
            sigma = (rnd_normal * self.noise_dist_params['P_std'] + self.noise_dist_params['P_mean']).exp()
        else:
            raise NotImplementedError(f"The noise distribution--{self.noise_dist}-- is not implemented for CTIME ")
        return sigma

    def _edm_loss(self, D_yn, y, sigma):
        weight = (sigma ** 2 + self.edm_params['sigma_data'] ** 2) / (sigma * self.edm_params['sigma_data']) ** 2
    
        target = y
        loss = weight * ((D_yn - target) ** 2)

        return loss
    
    def correlation_matrix(self, x):
        # x: [Batch, 300]
        # 1. 归一化 (Z-score)
        mean = x.mean(dim=0, keepdim=True)
        std = x.std(dim=0, keepdim=True) + 1e-8
        x_norm = x - mean
        
        # 2. 计算相关性矩阵 [300, 300]
        # 也就是 PPI 网络结构
        cov = (x_norm.T @ x_norm) / (x.shape[0] - 1)
        corr = cov / (std.T @ std)
        return corr

    def ppi_loss(self, pred_x0, real_x):
        # 计算预测值的 PPI 结构
        corr_pred = self.correlation_matrix(pred_x0)
        # 计算真实值的 PPI 结构
        corr_real = self.correlation_matrix(real_x)

        loss = ((corr_pred - corr_real) ** 2)
        # 让两者尽可能一致
        return loss
    
    def edm_update(
            self, cond, x_cur, i, 
            t_cur, t_next, t_hat,
            sigma_cur, sigma_next, sigma_hat, guidance_scale=2.0,
        ):
        """
        i = T-1,...,0
        """
        
        b = x_cur.shape[0]
        
        # Get x_hat by move towards the noise by a small step
        x_hat = x_cur + (sigma_hat ** 2 - sigma_cur ** 2).sqrt() * S_noise * torch.randn_like(x_cur)
        
        # no classifier-free guidance during sampling
        mask_cond = torch.ones(b, 1, device=self.device)   
        mask_uncond = torch.zeros(b, 1, device=self.device)

        # Get predictions
        D_cond = self._denoise_fn(
            x_hat.float(), cond,
            t_hat.squeeze().repeat(b), sigma=sigma_hat.unsqueeze(0).repeat(b,1),  # sigma accepts (bs, K_num)
            cond_mask=mask_cond
        )
        D_uncond = self._denoise_fn(
            x_hat.float(), cond,
            t_hat.squeeze().repeat(b), sigma=sigma_hat.unsqueeze(0).repeat(b,1),  # sigma accepts (bs, K_num)
            cond_mask=mask_uncond
        )
        
        denoised = D_uncond + guidance_scale * (D_cond - D_uncond)
        
        # Euler step
        d_cur = (x_hat - denoised) / sigma_hat
        x_next = x_hat + (sigma_next - sigma_hat) * d_cur
        
        # Apply 2nd order correction.
        if self.sampler_params['second_order_correction']:
            if i > 0:
                D_cond = self._denoise_fn(
                    x_next.float(), cond, t_next.squeeze().repeat(b), 
                    sigma=sigma_next.unsqueeze(0).repeat(b,1), cond_mask=mask_cond
                )
                D_uncond = self._denoise_fn(
                    x_next.float(), cond, t_next.squeeze().repeat(b), 
                    sigma=sigma_next.unsqueeze(0).repeat(b,1), cond_mask=mask_uncond
                )
                denoised = D_uncond + guidance_scale * (D_cond - D_uncond)

                d_prime = (x_next - denoised) / sigma_next
                x_next = x_hat + (sigma_next - sigma_hat) * (0.5 * d_cur + 0.5 * d_prime)
        
        return x_next

