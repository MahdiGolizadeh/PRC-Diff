"""Batch-safe Stage 1 and Stage 2 view construction over the frozen SD extractor."""
from __future__ import annotations
import torch
import torch.nn.functional as F
from .perturbation import spectral_residual_saliency, object_aware_mask, resize_mask, inject_prompt_residual

def _pad_stack(images):
    h=max(x.shape[-2] for x in images); w=max(x.shape[-1] for x in images)
    h=(h+63)//64*64; w=(w+63)//64*64
    return torch.stack([F.pad(x,(0,w-x.shape[-1],0,h-x.shape[-2])) for x in images])

def _masks(batch, feature_sizes, p5=None, p95=None, device=None, min_value=.3, max_value=1.):
    result=[]
    height=max(x.shape[-2] for x in batch["images"])
    width=max(x.shape[-1] for x in batch["images"])
    height=(height+63)//64*64; width=(width+63)//64*64
    for image,boxes in zip(batch["images"],batch["boxes"]):
        sal=spectral_residual_saliency(image)
        mask=object_aware_mask(sal,boxes,p5,p95,min_value,max_value)
        result.append(F.pad(mask,(0,width-mask.shape[-1],0,height-mask.shape[-2]),value=1.))
    size_map={k:v for k,v in feature_sizes.items()}
    per_image=[resize_mask(m,size_map) for m in result]
    return {k:torch.cat([item[k] for item in per_image],0).to(device) for k in size_map}

class Stage1ViewBuilder:
    """Extract one neutral and K prompted feature batches with shared z_t/noise."""
    def __init__(self, diffusion, prompt_sampler, timestep=100, neutral_prompt="", p5=None, p95=None,
                 min_value=.3, max_value=1.):
        self.diffusion,self.prompt_sampler=diffusion,prompt_sampler
        self.timestep,self.neutral_prompt,self.p5,self.p95=timestep,neutral_prompt,p5,p95
        self.last_metadata=None
        self.mask_bounds=(min_value,max_value)
    @torch.no_grad()
    def __call__(self,batch,strength):
        if self.p5 is None or self.p95 is None:
            raise ValueError("fit SIM10K training saliency percentiles and pass p5/p95 before training")
        images=_pad_stack(batch["images"]).to(next(self.diffusion.unet.parameters()).device)
        prompts=[self.prompt_sampler.sample() for _ in range(len(images))]
        self.last_metadata={"prompts":prompts,"timestep":self.timestep,"strength":float(strength)}
        view_prompts=[[prompts[i][k] for i in range(len(images))] for k in range(self.prompt_sampler.k)]
        neutral,prompted,_=self.diffusion.multi_view(images,view_prompts,self.timestep,neutral_prompt=self.neutral_prompt)
        sizes={k:v.shape[-2:] for k,v in neutral.items()}
        masks=_masks(batch,sizes,self.p5,self.p95,images.device,*self.mask_bounds)
        return [neutral]+[inject_prompt_residual(neutral,p,masks,strength) for p in prompted]

class Stage2ViewBuilder:
    """Apply sampled clean/corrupted teacher views; student inputs remain untouched."""
    def __init__(self,diffusion,neutral_prompt="",p5=None,p95=None,min_value=.3,max_value=1.):
        self.diffusion,self.neutral_prompt,self.p5,self.p95=diffusion,neutral_prompt,p5,p95
        self.mask_bounds=(min_value,max_value)
    @torch.no_grad()
    def __call__(self,batch,view_configs):
        if self.p5 is None or self.p95 is None:
            raise ValueError("Stage 2 must reuse Stage 1 SIM10K training saliency percentiles")
        images=_pad_stack(batch["images"]).to(next(self.diffusion.unet.parameters()).device)
        latent_cache=torch.empty((len(images),4,images.shape[-2]//8,images.shape[-1]//8),device=images.device,
                                 dtype=next(self.diffusion.unet.parameters()).dtype)
        neutral={}; timesteps=torch.tensor([int(c["timestep"]) for c in view_configs],device=images.device,dtype=torch.long)
        # Each image gets one z_t/noise draw, reused for its neutral and prompted passes.
        for timestep in timesteps.unique(sorted=True).tolist():
            indices=torch.where(timesteps==timestep)[0]
            zt,_,t=self.diffusion.noisy_latent(images[indices],timestep)
            latent_cache[indices]=zt
            feats=self.diffusion.extract(zt,t,[self.neutral_prompt]*len(indices))
            for key,value in feats.items():
                if key not in neutral: neutral[key]=torch.empty((len(images),*value.shape[1:]),device=value.device,dtype=value.dtype)
                neutral[key][indices]=value
        corrupted=[i for i,c in enumerate(view_configs) if not c["clean"]]
        if not corrupted: return neutral
        sizes={k:v.shape[-2:] for k,v in neutral.items()}
        masks=_masks(batch,sizes,self.p5,self.p95,images.device,*self.mask_bounds)
        out={k:v.clone() for k,v in neutral.items()}
        for timestep in timesteps.unique(sorted=True).tolist():
            indices=[i for i in corrupted if int(view_configs[i]["timestep"])==timestep]
            if not indices: continue
            idx=torch.tensor(indices,device=images.device)
            prompted=self.diffusion.extract(latent_cache[idx],timesteps[idx],[view_configs[i]["prompt"] for i in indices])
            for position,i in enumerate(indices):
                base={k:v[i:i+1] for k,v in neutral.items()}
                prompt={k:v[position:position+1] for k,v in prompted.items()}
                mask={k:v[i:i+1] for k,v in masks.items()}
                perturbed=inject_prompt_residual(base,prompt,mask,view_configs[i]["strength"])
                for k in out: out[k][i:i+1]=perturbed[k]
        return out
