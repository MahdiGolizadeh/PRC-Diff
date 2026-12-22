import torch
from prc_diff.aggregation import FeatureAggregation
from prc_diff.losses import js_divergence, object_kd_losses, spatial_correlation_loss
from prc_diff.perturbation import inject_prompt_residual, object_aware_mask, percentile_normalize, estimate_saliency_percentiles
from prc_diff.roi import build_shared_rois
from prc_diff.stage2 import FrozenTeacher, TeacherViewSampler
from prc_diff.teacher import PIOCProjectionHead
from prc_diff.prompts import PromptSampler
from prc_diff.prototypes import PrototypeBank
from prc_diff.stage2 import StudentPIOCRegularizer
from prc_diff.training import build_optimizer, assert_optimizer_excludes
from prc_diff.views import Stage2ViewBuilder
import torch.nn.functional as F
from prc_diff.diffusion import construct_noisy_latent, concatenate_conv_attention
from prc_diff.data import parse_voc_annotation

def test_mask_and_residual():
    sal = torch.arange(100, dtype=torch.float32).reshape(10,10)
    m = object_aware_mask(sal, torch.tensor([[2,2,8,8]]), 0, 99)
    assert torch.all(m[:2] == 1) and m[2:8,2:8].min() >= .3
    n={"a":torch.zeros(1,2,3,3)}; p={"a":torch.ones(1,2,3,3)}
    out=inject_prompt_residual(n,p,{"a":torch.full((1,1,3,3),.5)},.2)
    assert torch.allclose(out["a"], torch.full_like(out["a"],.1))
    normalized=percentile_normalize(sal,0,99)
    assert m[2,2] < m[7,7]  # low saliency has stronger protection

def test_aggregation_and_gradients():
    model=FeatureAggregation([4,8,16,32], bottleneck_channels=16); xs=[torch.randn(2,c,s,s,requires_grad=True) for c,s in zip([4,8,16,32],[8,16,32,64])]
    out=model(xs); assert list(out)==["P2","P3","P4","P5"]
    assert [x.shape[1] for x in out.values()] == [256]*4
    assert [x.shape[-1] for x in out.values()] == [128,64,32,16]
    sum(x.mean() for x in out.values()).backward(); assert xs[0].grad is not None

def test_roi_assignments_and_kd():
    gt=torch.tensor([[0.,0.,10.,10.]])
    rois=build_shared_rois(torch.tensor([[1.,1.,9.,9.],[20.,20.,30.,30.]]),gt,torch.tensor([0]))
    assert rois.is_foreground.any() and (~rois.is_foreground).any()
    logits=torch.randn(len(rois.boxes),3,requires_grad=True); t=torch.randn_like(logits)
    losses=object_kd_losses(logits,t,logits[:,:1].repeat(1,4),torch.zeros(len(logits),4),rois.is_foreground)
    (losses["classification"]+losses["box"]).backward(); assert logits.grad is not None

def test_numerical_losses_and_projection():
    z=torch.zeros(2,3); assert percentile_normalize(z).isfinite().all()
    assert js_divergence(z,z).isfinite()
    s=[torch.randn(1,4,8,8,requires_grad=True)]; t=[torch.randn(1,5,8,8)]
    loss=spatial_correlation_loss(s,t); loss.backward(); assert s[0].grad is not None
    head=PIOCProjectionHead(); out=head(torch.randn(3,256,7,7)); assert out.shape==(3,128)
    assert torch.allclose(out.norm(dim=-1), torch.ones(3), atol=1e-5)

def test_teacher_frozen_and_sampling_modes():
    teacher=FrozenTeacher(torch.nn.Linear(2,1)); result=teacher(torch.ones(1,2))
    assert not result.requires_grad and not any(p.requires_grad for p in teacher.parameters())
    sampler=TeacherViewSampler("clean_only"); assert sampler.sample(None)["clean"]

def test_reproducible_prompts_and_prototype_absent_class():
    a=PromptSampler(seed=91); b=PromptSampler(seed=91)
    assert a.sample()==b.sample()
    bank=PrototypeBank(3,dim=4,momentum=.99)
    bank.update(torch.tensor([[1.,0,0,0]]),torch.tensor([1]))
    before=bank.values.clone(); bank.update(torch.tensor([[0.,1,0,0]]),torch.tensor([2]))
    assert torch.equal(bank.values[0],before[0]) and bank.initialized[2]


def test_optional_prompt_combinations():
    vocab={"weather":["a foggy photo"],"time":["a nighttime photo"]}
    plain=PromptSampler(k=2, seed=3, vocabulary=vocab)
    assert set(plain.sample()) == {"a foggy photo","a nighttime photo"}
    combined=PromptSampler(k=1, seed=3, vocabulary=vocab, combinations_config={"enabled":True})
    assert combined.sample() == ["a photo with foggy and nighttime conditions"]
    state=combined.state_dict()
    expected=combined.sample()
    combined.load_state_dict(state)
    assert combined.sample() == expected


def test_optional_attribute_sampling():
    from prc_diff.prompts import compose_attributes, sample_attributes
    import random
    groups={"time":["night"],"weather":["rainy"],"sensor":["dashcam"],"scene":["urban street"]}
    probabilities={g:1 for g in groups}
    attrs=sample_attributes(random.Random(1),groups,probabilities)
    assert compose_attributes(attrs) == "a night rainy dashcam photo of an urban street"
    sampler=PromptSampler(k=2, seed=7, attribute_config={
        "enabled":True, "groups":groups, "probabilities":{"weather":1}})
    assert sampler.sample() == ["a rainy photo", "a rainy photo"]
    sampler=PromptSampler(k=1, seed=7, attribute_config={
        "enabled":True, "groups":groups, "probabilities":{"time":.1}})
    assert sampler.sample()[0] == "a night photo"

def test_stage2_optional_regularizer_reuses_stage1_pioc():
    rois=build_shared_rois(torch.tensor([[1.,1.,9.,9.],[20.,20.,30.,30.]]),
        torch.tensor([[0.,0.,10.,10.]]),torch.tensor([0]))
    rois.image_index.zero_()
    z=torch.randn(len(rois.boxes),128,requires_grad=True)
    disabled=StudentPIOCRegularizer(enabled=False)
    assert disabled(z,rois)["total"].item()==0
    bank=PrototypeBank(1,dim=128)
    enabled=StudentPIOCRegularizer(enabled=True,prototypes=bank)
    losses=enabled(z,rois)
    assert set(losses)=={"total","object","class","uniformity","prototype"}
    losses["total"].backward(); assert z.grad is not None
    assert bank.initialized[0]

def test_optimizer_excludes_frozen_parameters():
    frozen=torch.nn.Linear(2,2); frozen.requires_grad_(False)
    trainable=torch.nn.Linear(2,1)
    optimizer=build_optimizer([trainable],1e-3)
    assert_optimizer_excludes(optimizer,[frozen])

def test_stage2_view_builder_preserves_clean_and_reuses_timestep_latents():
    class FakeDiffusion:
        def __init__(self): self.unet=torch.nn.Conv2d(3,4,1); self.neutral={}
        def noisy_latent(self,images,timestep):
            pooled=F.avg_pool2d(images,8); latent=torch.cat([pooled,pooled.mean(1,keepdim=True)],1)
            return latent,torch.zeros_like(latent),torch.full((len(images),),timestep,device=images.device)
        def extract(self,latent,timestep,prompts):
            result={f"L{i}":F.interpolate(latent,size=(8*2**i,8*2**i),mode="nearest") for i in range(4)}
            if all(not p for p in prompts):
                for i,t in enumerate(timestep.tolist()): self.neutral[t]=[x[i:i+1].clone() for x in result.values()]
            offset=torch.tensor([float(bool(p)) for p in prompts],device=latent.device).view(-1,1,1,1)
            return {k:v+offset for k,v in result.items()}
    fake=FakeDiffusion(); builder=Stage2ViewBuilder(fake,p5=0.,p95=1.)
    images=[torch.rand(3,64,64),torch.rand(3,64,64)]
    batch={"images":images,"boxes":[torch.tensor([[8.,8.,48.,48.]])]*2}
    configs=[{"clean":True,"timestep":100},{"clean":False,"timestep":200,"prompt":"a foggy photo","strength":.4}]
    result=builder(batch,configs)
    assert torch.equal(result["L0"][0:1],fake.neutral[100][0])
    assert result["L0"].shape==(2,4,8,8)
    assert not torch.equal(result["L0"][1:2],fake.neutral[200][0])

def test_latent_noise_equation_and_attention_concatenation():
    z=torch.ones(2,4,3,3); noise=torch.zeros_like(z)
    noisy=construct_noisy_latent(z,noise,torch.tensor([.25,.81]))
    assert torch.allclose(noisy[:,0,0,0],torch.tensor([.5,.9]))
    conv=torch.randn(2,5,8,8); attn=torch.randn(2,64,7)
    combined=concatenate_conv_attention(conv,attn)
    assert combined.shape==(2,12,8,8)

def test_voc_parser_and_configured_class_mapping(tmp_path):
    xml=tmp_path/"car.xml"
    xml.write_text("<annotation><object><name>car</name><bndbox><xmin>1</xmin><ymin>2</ymin><xmax>10</xmax><ymax>12</ymax></bndbox></object></annotation>")
    boxes,labels=parse_voc_annotation(xml,{"car":0})
    assert torch.equal(boxes,torch.tensor([[0.,1.,10.,12.]]))
    assert torch.equal(labels,torch.tensor([0]))
