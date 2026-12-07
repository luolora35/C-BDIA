"""Run one task using the user's Dec-6 C-BDIA implementation. No weight downloads."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from functools import lru_cache
from types import MethodType

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True, help='Existing local SD1.4 directory')
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--method', choices=['ddim','bdia','cddim','cbdia'], default='cbdia')
    p.add_argument('--steps', type=int, default=50)
    p.add_argument('--cache-threshold', type=float, default=0.14)
    p.add_argument('--gamma', type=float, default=0.5)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--save-diagnostics', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    a=p.parse_args()
    if a.steps<2 or a.steps>1000: p.error('steps must be between 2 and 1000')
    if a.cache_threshold<0: p.error('cache threshold must be nonnegative')
    suite=Path(__file__).resolve().parents[1]
    repo=a.repo.resolve(); model=a.model.resolve(); out=a.output.resolve()
    import yaml
    cfg=yaml.safe_load(a.config.read_text())
    sequence=Path(cfg['dataset_config']['path']).name
    data_path=suite/'data'/sequence
    images=sorted(data_path.glob('*.jpg'))
    if len(images)!=8: raise ValueError(f'Expected 8 input frames: {data_path}')
    print(json.dumps(dict(config=str(a.config.resolve()),sequence=sequence,frames=8,
        method=a.method,steps=a.steps,cache=a.method.startswith('c'),
        threshold=a.cache_threshold if a.method.startswith('c') else None,
        repo=str(repo),model=str(model),output=str(out)),indent=2),flush=True)
    if a.dry_run: return
    for sub in ['tokenizer','text_encoder','vae','unet','scheduler']:
        if not (model/sub).is_dir(): raise FileNotFoundError(model/sub)
    required=['bdia_cache.py','video_diffusion/pipelines/BDIAScheduler.py',
        'video_diffusion/pipelines/BDIAState.py',
        'video_diffusion/pipelines/p2p_ddim_spatial_temporal.py']
    for name in required:
        if not (repo/name).is_file(): raise FileNotFoundError(repo/name)
    uses_bdia=a.method in ['bdia','cbdia']
    uses_cache=a.method in ['cddim','cbdia']
    if uses_bdia:
        scheduler_code=(repo/required[1]).read_text()
        if 'if int(timestep) == int(self.timesteps[0]):' not in scheduler_code or 'self.alphas_cumprod[int(self.t_last)]' not in scheduler_code:
            raise RuntimeError('BDIA scheduler does not contain the Dec-6 corrections. Use the verified Dec-6 repository snapshot; this runner does not alter repository files.')
    sys.path.insert(0,str(repo))
    import numpy as np
    import torch
    from PIL import Image
    from accelerate import Accelerator
    from accelerate.utils import set_seed
    from diffusers import AutoencoderKL,DDIMScheduler
    from transformers import CLIPTextModel,CLIPTokenizer
    from bdia_cache import BDIAScheduler,UNetPseudo3DConditionModel,ImageSequenceDataset,reset_teacache,teacache_forward
    from video_diffusion.pipelines.p2p_ddim_spatial_temporal import P2pDDIMSpatioTemporalPipeline
    from video_diffusion.pipelines.BDIAState import P2pBDIASpatioTemporalStableDiffusionPipeline
    from video_diffusion.common.image_util import save_gif_mp4_folder_type
    signature=dict(config_sha256=hashlib.sha256(a.config.read_bytes()).hexdigest(),
        method=a.method,steps=a.steps,threshold=a.cache_threshold if uses_cache else None,
        gamma=a.gamma if uses_bdia else None,seed=a.seed,model_path=str(model),
        input_sha256={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in images},
        code_sha256={n:hashlib.sha256((repo/n).read_bytes()).hexdigest() for n in required})
    if (out/'result.json').exists():
        previous=json.loads((out/'result.json').read_text())
        if previous.get('signature')!=signature: raise RuntimeError('Output exists for different settings. Choose another output directory.')
        print('ALREADY_COMPLETE',out);return
    if out.exists() and any(out.iterdir()):
        raise RuntimeError('Partial output exists. Preserve/rename it before retrying.')
    out.mkdir(parents=True,exist_ok=True)
    set_seed(a.seed)
    acc=Accelerator(mixed_precision='fp16')
    if acc.device.type!='cuda': raise RuntimeError('CUDA GPU required for inference')
    tok=CLIPTokenizer.from_pretrained(model/'tokenizer',local_files_only=True)
    source,target=cfg['editing_config']['editing_prompts']
    for prompt in [source,target]:
        if len(tok.encode(prompt))>tok.model_max_length: raise ValueError('Prompt exceeds CLIP token limit')
    clip=CLIPTextModel.from_pretrained(model/'text_encoder',torch_dtype=torch.float16,local_files_only=True).to(acc.device).eval().requires_grad_(False)
    vae=AutoencoderKL.from_pretrained(model/'vae',torch_dtype=torch.float16,local_files_only=True).to(acc.device).eval().requires_grad_(False)
    net=UNetPseudo3DConditionModel.from_2d_model(str(model/'unet'),cfg['model_config']).eval().requires_grad_(False)
    net.forward=MethodType(teacache_forward,net)
    net.enable_teacache=False;net.num_steps=a.steps;net.rel_l1_thresh=a.cache_threshold
    net.unet_call_cnt=0;net.unet_skip_cnt=0;reset_teacache(net)
    net=acc.prepare(net)
    stype=BDIAScheduler if uses_bdia else DDIMScheduler
    scheduler=stype.from_pretrained(str(model/'scheduler'),local_files_only=True)
    if uses_bdia:scheduler.gamma=a.gamma
    data=dict(cfg['dataset_config']);data['path']=str(data_path)
    raw=ImageSequenceDataset(**data,prompt_ids=tok(source,return_tensors='pt').input_ids)[0]['images']
    frames=raw.permute(1,0,2,3).to(acc.device,dtype=torch.float16)
    assert tuple(frames.shape)==(8,3,512,512)
    source_images=[Image.fromarray(x) for x in ((raw.permute(1,2,3,0).numpy()+1)*127.5).round().clip(0,255).astype(np.uint8)]
    save_gif_mp4_folder_type(source_images,str(out/'input.gif'))
    ptype=P2pBDIASpatioTemporalStableDiffusionPipeline if uses_bdia else P2pDDIMSpatioTemporalPipeline
    class StepMaps(tuple):
        @lru_cache(maxsize=1)
        def __getitem__(self,index):return torch.load(super().__getitem__(index),map_location='cpu')
    counts={'inversion':0,'reconstruction':0,'edited':0};phase='inversion'
    def count_call(module,inputs,outputs):counts[phase]+=1
    hook=net.register_forward_hook(count_call)
    stats=dict(signature=signature,sequence=sequence,source_prompt=source,target_prompt=target,
        cache_scope='reconstruction and editing only; inversion cache disabled',
        guidance_scale=cfg['editing_config']['guidance_scale'],
        gpu=torch.cuda.get_device_name(),torch_version=torch.__version__,
        inversion_boundary='Existing BDIAState cap 981 retained for compatibility; not independently rederived',
        seed=a.seed,attention_storage='disk with one-step read cache',inference_verified=True)
    (out/'parameters.json').write_text(json.dumps(stats,indent=2)+'\n')
    (out/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
    original_cwd=Path.cwd()
    with tempfile.TemporaryDirectory(prefix='attention-',dir=out) as scratch,torch.no_grad():
        os.chdir(scratch)
        try:
            pipe=ptype(vae,clip,tok,net,scheduler,disk_store=True)
            pipe.enable_xformers_memory_efficient_attention()
            scheduler.set_timesteps(a.steps)
            scheduler.x_last=None;scheduler.t_last=None;scheduler._runtime_inited=False
            stats['timesteps']=[int(t) for t in scheduler.timesteps]
            emb=pipe._encode_prompt(source,acc.device,1,True,None)
            gen=torch.Generator(device=acc.device).manual_seed(a.seed)
            torch.cuda.synchronize();start=time.perf_counter()
            latents=pipe.prepare_latents_ddim_inverted(frames,1,1,emb,store_attention=True,prompt=source,generator=gen)
            torch.cuda.synchronize();stats['inversion_seconds']=time.perf_counter()-start
            assert len(latents)==a.steps+1 and counts['inversion']==a.steps
            assert len(pipe.store_controller.attention_store_all_step)==a.steps
            pipe.store_controller.attention_store_all_step=StepMaps(pipe.store_controller.attention_store_all_step)
            if a.save_diagnostics:torch.save([x.detach().cpu() for x in latents],out/'inversion_latents.pt')
            assert not net.enable_teacache and net.unet_skip_cnt==0
            stats['phases']={}
            for idx,name,prompt in [(0,'reconstruction',source),(1,'edited',target)]:
                phase=name;reset_teacache(net);net.enable_teacache=uses_cache
                scheduler.x_last=None;scheduler.t_last=None;scheduler._runtime_inited=False
                settings=dict(cfg['editing_config']['p2p_config'][idx]);settings['use_inversion_attention']=True
                gen=torch.Generator(device=acc.device).manual_seed(a.seed)
                # blend_words uses save_path internally, even when images are not requested.
                masks=out/(name+'_attention');masks.mkdir(exist_ok=True)
                torch.cuda.synchronize();start=time.perf_counter()
                result=pipe(prompt=prompt,source_prompt=source,edit_type='swap',image=frames,
                    latents=latents[-1].clone(),num_inference_steps=a.steps,
                    guidance_scale=cfg['editing_config']['guidance_scale'],clip_length=8,
                    generator=gen,save_self_attention=False,save_path=str(masks),**settings)
                torch.cuda.synchronize();seconds=time.perf_counter()-start
                records=pipe._onestep_records
                assert len(records)==a.steps and counts[name]==a.steps
                assert [r['timestep'] for r in records]==stats['timesteps']
                assert all(torch.isfinite(r['latent_out']).all().item() for r in records)
                hit=sum(bool(r['cache_hit']) for r in records)
                assert hit==net.unet_skip_cnt and a.steps-hit==net.unet_call_cnt
                if not uses_cache:assert hit==0
                assert not records[0]['cache_hit'] and not records[-1]['cache_hit']
                stats['phases'][name]=dict(seconds=seconds,full_unet_calls=net.unet_call_cnt,cache_hits=hit,
                    cache_schedule=[dict(step=i,timestep=int(r['timestep']),cache_hit=bool(r['cache_hit'])) for i,r in enumerate(records)])
                if a.save_diagnostics:torch.save(records,out/(name+'_onestep.pt'))
                edited=result['sdimage_output'].images[0]
                assert len(edited)==8
                save_gif_mp4_folder_type(edited,str(out/(name+'.gif')))
                print('PHASE_COMPLETE',name,seconds,flush=True)
            StepMaps.__getitem__.cache_clear()
        finally:os.chdir(original_cwd)
    hook.remove();stats['unet_calls']=counts
    stats['peak_vram_gib']=torch.cuda.max_memory_allocated()/1024**3
    (out/'result.json').write_text(json.dumps(stats,indent=2)+'\n')
    print('SUCCESS',out,flush=True)

if __name__=='__main__':main()
