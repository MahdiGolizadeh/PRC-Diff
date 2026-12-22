"""Frozen SD1.5 encoder and 21 internal U-Net decoder feature taps."""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F

def construct_noisy_latent(z0, noise, alpha_bar):
    """q(z_t|z_0) diffusion equation with per-sample alpha-bar broadcasting."""
    if z0.shape != noise.shape: raise ValueError("latent and Gaussian noise shapes must match")
    alpha=torch.as_tensor(alpha_bar,device=z0.device,dtype=z0.dtype)
    if alpha.ndim==1: alpha=alpha.view(-1,*([1]*(z0.ndim-1)))
    return alpha.sqrt()*z0+(1-alpha).clamp_min(0).sqrt()*noise

def concatenate_conv_attention(conv, attention):
    """Resize a token/spatial attention output to BCHW and concatenate channels."""
    if conv.ndim!=4: raise ValueError("convolution output must be BCHW")
    b,_,h,w=conv.shape
    if attention.ndim==3:
        side=int(attention.shape[1]**.5)
        if side*side!=attention.shape[1]: raise ValueError("cross-attention token count must form a square map")
        attention=attention.transpose(1,2).reshape(b,-1,side,side)
    if attention.ndim!=4 or attention.shape[0]!=b: raise ValueError("attention output must map to BCHW")
    if attention.shape[-2:]!=(h,w): attention=F.interpolate(attention,size=(h,w),mode="bilinear",align_corners=False)
    return torch.cat((conv,attention),dim=1)

class SD15FeatureExtractor(nn.Module):
    def __init__(self, model_id="runwayml/stable-diffusion-v1-5", device=None,
                 dtype=torch.float16, up_block_indices=(0, 1, 2, 3)):
        super().__init__()
        try:
            from diffusers import StableDiffusionPipeline
        except ImportError as exc:
            raise ImportError("Install diffusers to use SD15FeatureExtractor") from exc
        if device is not None and torch.device(device).type == "cpu": dtype=torch.float32
        pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype)
        self.vae, self.text_encoder, self.unet = pipe.vae, pipe.text_encoder, pipe.unet
        self.tokenizer, self.scheduler = pipe.tokenizer, pipe.scheduler
        del pipe
        self.device_name = device
        self.up_block_indices = tuple(up_block_indices)
        for module in (self.vae, self.text_encoder, self.unet):
            module.requires_grad_(False).eval()
            if device is not None: module.to(device)
        self._handles = []
        self._capture = None
        for i in self.up_block_indices:
            block = self.unet.up_blocks[i]
            for j, resnet in enumerate(block.resnets):
                # Match the historical extractor: conv2 before the residual addition.
                self._handles.append(resnet.conv2.register_forward_hook(self._make_hook(f"r{i}_{j}")))
            attentions = getattr(block, "attentions", None)
            if attentions is not None:
                for j, attention in enumerate(attentions):
                    # Historical CA features are full transformer outputs after FF.
                    transformer = attention.transformer_blocks[0]
                    self._handles.append(transformer.register_forward_hook(self._make_hook(f"ca{i}_{j}")))

    def _make_hook(self, key):
        def hook(_module, _inputs, output):
            if self._capture is not None:
                if isinstance(output, (tuple, list)): output = output[0]
                self._capture[key] = output
        return hook

    def close(self):
        for handle in self._handles: handle.remove()
        self._handles.clear()

    @torch.no_grad()
    def encode_latents(self, images):
        x = images.to(device=next(self.vae.parameters()).device, dtype=next(self.vae.parameters()).dtype)
        # Diffusers VAE convention expects [-1,1] RGB.
        if x.min() >= 0: x = x * 2 - 1
        return self.vae.encode(x).latent_dist.mean * self.vae.config.scaling_factor

    @torch.no_grad()
    def noisy_latent(self, images, timestep=100, noise=None):
        z0 = self.encode_latents(images)
        noise = torch.randn_like(z0) if noise is None else noise.to(z0)
        t = torch.full((len(z0),), int(timestep), device=z0.device, dtype=torch.long)
        alpha_bar=self.scheduler.alphas_cumprod.to(z0.device)[t]
        return construct_noisy_latent(z0,noise,alpha_bar), noise, t

    @torch.no_grad()
    def extract(self, noisy_latents, timestep, prompts):
        if isinstance(prompts, str): prompts = [prompts] * len(noisy_latents)
        tokens = self.tokenizer(prompts, padding="max_length", max_length=self.tokenizer.model_max_length,
                                truncation=True, return_tensors="pt").input_ids.to(noisy_latents.device)
        embeds = self.text_encoder(tokens)[0]
        self._capture = {}
        self.unet(noisy_latents, timestep, encoder_hidden_states=embeds)
        captured, self._capture = self._capture, None
        features = {}
        for i in self.up_block_indices:
            parts = []
            block = self.unet.up_blocks[i]
            for j, _ in enumerate(block.resnets):
                res = captured.get(f"r{i}_{j}")
                if res is None or res.ndim != 4:
                    raise RuntimeError(f"Missing or invalid ResNet tap {(i, j)}")
                parts.append(res)
            for j, _ in enumerate(getattr(block, "attentions", ())):
                ca = captured.get(f"ca{i}_{j}")
                if ca is None: raise RuntimeError(f"Missing transformer tap {(i, j)}")
                b, _, h, w = parts[j].shape
                if ca.ndim == 3 and ca.shape[:2] == (b, h * w):
                    ca = ca.transpose(1, 2).reshape(b, -1, h, w)
                if ca.ndim != 4 or ca.shape[0] != b or ca.shape[-2:] != (h, w):
                    raise ValueError(f"Transformer tap {(i, j)} has incompatible shape {tuple(ca.shape)}")
                parts.append(ca)
            features[f"L{i}"] = torch.cat(parts, dim=1)
        if len(features) != 4: raise RuntimeError("exactly four decoder levels are required")
        return features

    @torch.no_grad()
    def multi_view(self, images, prompts, timestep=100, noise=None, neutral_prompt=""):
        zt, noise, t = self.noisy_latent(images, timestep, noise)
        neutral = self.extract(zt, t, [neutral_prompt] * len(images))
        views = [self.extract(zt, t, p) for p in prompts]
        return neutral, views, {"noise": noise, "timestep": t}

    def train(self, mode=True):
        super().train(False)
        for module in (self.vae, self.text_encoder, self.unet): module.eval()
        return self
