import csv, hashlib, io, json, zipfile
from pathlib import Path
from collections import Counter
from PIL import Image, ImageDraw, ImageFont
import yaml

ROOT=Path(__file__).resolve().parents[1]
import argparse
_parser=argparse.ArgumentParser(description='Rebuild dataset and YAML from the official DAVIS archive')
_parser.add_argument('--archive',type=Path,required=True)
ARCHIVE=_parser.parse_args().archive
# category | DAVIS sequence | source | target | source focus | target focus | Chinese edit
SPEC='''style|boxing-fisheye|two boxers sparring in an outdoor boxing ring|watercolor painting of two boxers sparring in an outdoor boxing ring|boxers|watercolor|水彩风格
style|breakdance-flare|a man breakdancing on a street beside a stone building|oil painting of a man breakdancing on a street beside a stone building|man|oil|油画风格
style|color-run|people celebrating in a cloud of colored powder|cartoon illustration of people celebrating in a cloud of colored powder|people|cartoon|卡通风格
style|crossing|people walking across a crosswalk on a city street|pencil sketch of people walking across a crosswalk on a city street|people|pencil|铅笔素描
style|dance-jump|a woman in a pink dress dancing beside a stone fountain|watercolor painting of a woman in a pink dress dancing beside a stone fountain|woman|watercolor|水彩风格
style|dancing|people dancing in a crowded outdoor gathering|oil painting of people dancing in a crowded outdoor gathering|people|oil|油画风格
style|disc-jockey|a disc jockey performing indoors under warm lights|cartoon illustration of a disc jockey performing indoors under warm lights|jockey|cartoon|卡通风格
style|hockey|a person playing hockey on an outdoor court|pencil sketch of a person playing hockey on an outdoor court|person|pencil|铅笔素描
style|kite-walk|a person carrying kitesurfing equipment along a sandy beach|watercolor painting of a person carrying kitesurfing equipment along a sandy beach|person|watercolor|水彩风格
style|lindy-hop|people dancing in a room with a wooden floor|oil painting of people dancing in a room with a wooden floor|people|oil|油画风格
style|miami-surf|a person surfing on an ocean wave|cartoon illustration of a person surfing on an ocean wave|person|cartoon|卡通风格
style|rollerblade|a person rollerblading beside a wall with colorful graffiti|pencil sketch of a person rollerblading beside a wall with colorful graffiti|person|pencil|铅笔素描
style|skate-park|a skateboarder riding in a concrete skate park|watercolor painting of a skateboarder riding in a concrete skate park|skateboarder|watercolor|水彩风格
style|snowboard|a person snowboarding down a snowy slope|oil painting of a person snowboarding down a snowy slope|person|oil|油画风格
style|surf|a person windsurfing across the sea with a green sail|cartoon illustration of a person windsurfing across the sea with a green sail|person|cartoon|卡通风格
object|bear|a bear walking on rocks beside a stone wall|a tiger walking on rocks beside a stone wall|bear|tiger|熊变老虎
object|boat|a boat moving across the water near a rocky shore|a yacht moving across the water near a rocky shore|boat|yacht|船变游艇
object|bus|a bus driving along a city street|a tram driving along a city street|bus|tram|公交车变有轨电车
object|car-turn|a silver jeep driving along a road in the countryside|a silver truck driving along a road in the countryside|jeep|truck|吉普车变卡车
object|elephant|an elephant walking among rocks in an enclosure|a mammoth walking among rocks in an enclosure|elephant|mammoth|大象变猛犸象
object|mallard-water|a duck swimming in rippling water|a swan swimming in rippling water|duck|swan|鸭变天鹅
object|rhino|a rhinoceros walking among rocks near a tree|a hippopotamus walking among rocks near a tree|rhinoceros|hippopotamus|犀牛变河马
object|blackswan|a black swan swimming in a pond near green plants|a black goose swimming in a pond near green plants|swan|goose|天鹅变鹅
object|camel|a camel walking in a sandy enclosure near a fence|a llama walking in a sandy enclosure near a fence|camel|llama|骆驼变羊驼
object|cows|a cow walking on the ground beside a grassy hillside|a zebra walking on the ground beside a grassy hillside|cow|zebra|牛变斑马
object|dog|a dog walking over dry grass|a wolf walking over dry grass|dog|wolf|狗变狼
object|goat|a goat standing on a rocky mountainside|a deer standing on a rocky mountainside|goat|deer|山羊变鹿
object|gold-fish|fish swimming in a blue aquarium|jellyfish swimming in a blue aquarium|fish|jellyfish|鱼变水母
object|pigs|pigs walking on dirt in an enclosure|sheep walking on dirt in an enclosure|pigs|sheep|猪变绵羊
object|train|a toy train moving along tracks in a miniature landscape|a toy tram moving along tracks in a miniature landscape|train|tram|玩具火车变玩具有轨电车
attribute|classic-car|a black vintage racing car moving past a crowd|a red vintage racing car moving past a crowd|car|car|黑色赛车变红色
attribute|cat-girl|a girl holding a striped cat outdoors|a girl holding a white cat outdoors|cat|cat|条纹猫变白猫
attribute|dogs-scale|a dark dog standing on a scale indoors|a golden dog standing on a scale indoors|dog|dog|深色狗变金色
attribute|flamingo|pale flamingos standing in a pond|purple flamingos standing in a pond|flamingos|flamingos|火烈鸟变紫色
attribute|horsejump-low|a rider on a gray horse jumping over an obstacle|a rider on a black horse jumping over an obstacle|horse|horse|灰马变黑马
attribute|kid-football|a boy in a yellow shirt playing with a football|a boy in a blue shirt playing with a football|shirt|shirt|黄衣变蓝衣
attribute|koala|a gray koala sitting among leafy branches|a golden koala sitting among leafy branches|koala|koala|灰色考拉变金色
attribute|longboard|a person in a yellow shirt riding a longboard on a road|a person in a red shirt riding a longboard on a road|shirt|shirt|黄衣变红衣
attribute|night-race|a racing car driving inside a dark tunnel|a golden racing car driving inside a dark tunnel|car|car|赛车改为金色
attribute|scooter-gray|a person riding a gray scooter on a city street|a person riding a red scooter on a city street|scooter|scooter|灰色踏板车变红色
attribute|sheep|sheep standing on grass under a tree|pink sheep standing on grass under a tree|sheep|sheep|绵羊改为粉色
attribute|stroller|a woman pushing a blue stroller along a sidewalk|a woman pushing a red stroller along a sidewalk|stroller|stroller|蓝色婴儿车变红色
attribute|tennis|a tennis player wearing a white shirt on a clay court|a tennis player wearing a green shirt on a clay court|shirt|shirt|白色球衣变绿色
attribute|car-roundabout|a gray car driving on a street beside stone buildings|a yellow car driving on a street beside stone buildings|car|car|灰车变黄车
attribute|lab-coat|people wearing white coats standing on grass|people wearing blue coats standing on grass|coats|coats|白色外套变蓝色
background|hike|a hiker walking along a path with rocky mountains in the background|a hiker walking along a path with snowy mountains in the background|mountains|mountains|岩石山景变雪山
background|lucia|a woman walking on a path in a green park|a woman walking on a path in an autumn park|park|park|绿地公园变秋日公园
background|motorbike|a person riding a motorcycle on a road with a forest in the background|a person riding a motorcycle on a road with a desert in the background|forest|desert|森林背景变沙漠
background|paragliding|a paraglider flying above a green valley|a paraglider flying above a snowy valley|valley|valley|绿色山谷变雪谷
background|swing|a woman swinging on a swing in a grassy playground|a woman swinging on a swing in a snowy playground|playground|playground|草地游乐场变雪地游乐场
background|bmx-trees|a cyclist riding a bicycle beside a wall with graffiti|a cyclist riding a bicycle beside a wall with flowers|wall|wall|涂鸦墙变花墙
background|dogs-jump|a person and dogs on grass beneath a cloudy sky|a person and dogs on grass beneath a sunset sky|sky|sky|阴云天空变日落天空
background|horsejump-high|a rider on a horse jumping over an obstacle beneath a blue sky|a rider on a horse jumping over an obstacle beneath a sunset sky|sky|sky|蓝天变日落天空
background|kite-surf|a person kitesurfing on the sea with a coastline in the background|a person kitesurfing on the sea with snowy mountains in the background|coastline|mountains|海岸背景变雪山
background|libby|a dog running beside a fence in a green garden|a dog running beside a fence in an autumn garden|garden|garden|绿色花园变秋日花园
background|parkour|a man performing parkour on a walkway beside apartment buildings|a man performing parkour on a walkway beside stone castles|buildings|castles|公寓建筑变石头城堡
background|scooter-black|a person riding a black scooter along a street with city buildings in the background|a person riding a black scooter along a street with snowy mountains in the background|buildings|mountains|城市建筑背景变雪山
background|walking|a man walking outdoors with a city street in the background|a man walking outdoors with a bamboo forest in the background|street|forest|城市街景变竹林
background|car-shadow|a silver car driving on a road beside city buildings|a silver car driving on a road beside autumn trees|buildings|trees|城市建筑变秋日树木
background|dance-twirl|a woman dancing on a street in front of a crowd|a woman dancing on a street in front of a castle|crowd|castle|人群背景变城堡'''

def sha(b): return hashlib.sha256(b).hexdigest()
def build():
 z=zipfile.ZipFile(ARCHIVE)
 split={s:k for k in ['train','val'] for s in z.read(f'DAVIS/ImageSets/2017/{k}.txt').decode().split()}
 rows=[]
 for idx,line in enumerate(SPEC.splitlines(),1):
  cat,seq,source,target,focus,newfocus,zh=line.split('|')
  names=sorted(n for n in z.namelist() if n.startswith(f'DAVIS/JPEGImages/480p/{seq}/') and n.endswith('.jpg'))
  start=(len(names)-8)//2
  selected=names[start:start+8]
  task=f'{idx:03d}_{cat}_{seq}'
  path=ROOT/'data'/seq;path.mkdir(parents=True,exist_ok=True)
  # Preserve original DAVIS JPEG bytes; FateZero performs its own resize/crop.
  # Choose a fixed horizontal crop from foreground mask union across the 8 frames.
  boxes=[]
  for n in selected:
   m=Image.open(io.BytesIO(z.read(n.replace('JPEGImages','Annotations').replace('.jpg','.png')))).convert('L')
   b=m.getbbox()
   if b: boxes.append(b)
  im=Image.open(io.BytesIO(z.read(selected[0])))
  w,h=im.size; side=min(w,h)
  if boxes:
   x0=min(b[0] for b in boxes);x1=max(b[2] for b in boxes)
   cx=(x0+x1)/2
  else: cx=w/2
  left=max(0,min(w-side,round(cx-side/2))); top=(h-side)//2
  offset=dict(left=left,right=w-left-side,top=top,bottom=h-top-side)
  records=[]
  for j,n in enumerate(selected):
   b=z.read(n);dest=path/f'{j:05d}.jpg';dest.write_bytes(b)
   records.append(dict(file=str(dest.relative_to(ROOT)),original_frame=Path(n).name,sha256=sha(b)))
  pc0=dict(is_replace_controller=False,cross_replace_steps={'default_':0.8},self_replace_steps=0.9)
  pc1=dict(is_replace_controller=False,cross_replace_steps={'default_':0.8},self_replace_steps=0.8)
  if cat=='style':pc1['eq_params']={'words':[newfocus],'values':[10]}
  elif cat=='object':
   pc1.update(is_replace_controller=True,cross_replace_steps={'default_':0.5},self_replace_steps=0.5,
     blend_words=[[focus],[newfocus]],blend_self_attention=True,blend_th=[0.3,0.3])
  elif cat=='attribute':pc1.update(cross_replace_steps={'default_':0.7},self_replace_steps=0.7)
  elif cat=='background':pc1.update(cross_replace_steps={'default_':0.6},self_replace_steps=0.5)
  cfg=dict(pretrained_model_path='./ckpt/stable-diffusion-v1-4',disk_store=True,
   dataset_config=dict(path=f'data/davis60_8f/{seq}',prompt=source,start_sample_frame=0,n_sample_frame=8,sampling_rate=1,stride=80,image_size=512,crop='center',offset=offset),
   editing_config=dict(use_invertion_latents=True,use_inversion_attention=True,guidance_scale=7.5,editing_prompts=[source,target],p2p_config={0:pc0,1:pc1},clip_length=8,sample_seeds=[0],num_inference_steps=50,prompt2prompt_edit=True),
   model_config=dict(lora=160,SparseCausalAttention_index=['mid'],least_sc_channel=640),
   test_pipeline_config=dict(target='video_diffusion.pipelines.p2p_ddim_spatial_temporal.P2pDDIMSpatioTemporalPipeline'),seed=0)
  config=ROOT/'config'/cat/f'{task}.yaml';config.parent.mkdir(exist_ok=True)
  config.write_text('# Custom DAVIS60 editing task; FateZero-compatible, not an official FateZero evaluation item.\n'+yaml.safe_dump(cfg,sort_keys=False))
  rows.append(dict(task_id=task,category=cat,sequence=seq,davis_split=split[seq],source_prompt=source,target_prompt=target,edit_zh=zh,source_focus=focus,target_focus=newfocus,config=str(config.relative_to(ROOT)),source_total_frames=len(names),start_index=start,original_frames=[Path(x).name for x in selected],offset=offset,frames=records))
  prev=ROOT/'preview'/cat;prev.mkdir(parents=True,exist_ok=True)
  strip=Image.new('RGB',(8*128,150),'white');draw=ImageDraw.Draw(strip)
  for j,n in enumerate(selected):
   frame=Image.open(io.BytesIO(z.read(n))).convert('RGB').crop((left,top,left+side,top+side)).resize((128,128),Image.Resampling.BILINEAR)
   strip.paste(frame,(j*128,0));draw.text((j*128+2,132),Path(n).stem,fill='black')
  strip.save(prev/f'{task}.jpg',quality=90)
 assert len(rows)==len({r['sequence'] for r in rows})==60
 assert Counter(r['category'] for r in rows)==dict(style=15,object=15,attribute=15,background=15)
 (ROOT/'manifest.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
 fields=['task_id','category','sequence','davis_split','source_prompt','target_prompt','edit_zh','config','source_total_frames','start_index']
 with (ROOT/'tasks.csv').open('w',encoding='utf-8-sig',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
 for category in ['style','object','attribute','background']:
  group=[r for r in rows if r['category']==category]
  sheet=Image.new('RGB',(1120,15*155),'white');draw=ImageDraw.Draw(sheet)
  for i,r in enumerate(group):
   strip=Image.open(ROOT/'preview'/category/(r['task_id']+'.jpg'))
   sheet.paste(strip,(96,i*155));draw.text((2,i*155+8),r['task_id'][:3]+' '+r['sequence'][:12],fill='black')
  sheet.save(ROOT/'preview'/f'{category}_contact_sheet.jpg',quality=90)
 for n in ['README.md','SOURCES.md']:
  if 'DAVIS/'+n in z.namelist():(ROOT/'docs'/('DAVIS_'+n)).write_bytes(z.read('DAVIS/'+n))
 (ROOT/'docs'/'provenance.json').write_text(json.dumps(dict(dataset_url='https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip',dataset_archive_sha256=sha(ARCHIVE.read_bytes()),retrieved='2026-12-06',sampling='8 consecutive original frames, start=floor((N-8)/2)',crop='fixed square crop per sequence, centered on union of nonzero DAVIS foreground masks over selected 8 frames, clipped to image bounds; masks are used offline only for crop selection, not supplied to the model',image_processing='original JPEG bytes preserved; standard FateZero offset_crop then short_size_scale bilinear antialias to 512, center_crop 512',prompts='new manually authored prompts, not official FateZero prompts',source_config_reference='FateZero + user C-BDIA snapshot aeaa8c7b6fe1c5fd24dd2f3c3099edf28afb83a1; Dec 6 result archive',input_frames=480,independent_source_sequences=60,inference_run=False),indent=2)+'\n')
 print('Built',len(rows),'tasks and',sum(len(r['frames']) for r in rows),'frames')

if __name__=='__main__':build()
