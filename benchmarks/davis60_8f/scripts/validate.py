"""Validate all task files, input hashes, dimensions and attention-word references."""
import hashlib,json
from collections import Counter
from pathlib import Path
from PIL import Image
import yaml

root=Path(__file__).resolve().parents[1]
rows=json.loads((root/'manifest.json').read_text())
assert len(rows)==len({r['sequence'] for r in rows})==60
assert Counter(r['category'] for r in rows)==dict(style=15,object=15,attribute=15,background=15)
assert len(list((root/'config').rglob('*.yaml')))==60
count=0
for r in rows:
    c=yaml.safe_load((root/r['config']).read_text());d=c['dataset_config'];e=c['editing_config']
    assert d['n_sample_frame']==e['clip_length']==8
    assert d['sampling_rate']==1 and d['start_sample_frame']==0
    assert d['image_size']==512 and e['num_inference_steps']==50
    assert e['editing_prompts']==[r['source_prompt'],r['target_prompt']]
    assert d['prompt']==r['source_prompt']
    assert len(list((root/'data'/r['sequence']).glob('*.jpg')))==8
    assert list(map(int,[Path(x).stem for x in r['original_frames']]))==list(range(r['start_index'],r['start_index']+8))
    for frame in r['frames']:
        f=root/frame['file'];assert hashlib.sha256(f.read_bytes()).hexdigest()==frame['sha256']
        with Image.open(f) as im:
            im.load();w,h=im.size;o=d['offset']
            assert w-o['left']-o['right']==h-o['top']-o['bottom']>0
        count+=1
    assert set(e['p2p_config'])=={0,1}
    for settings in e['p2p_config'].values():
        if settings.get('is_replace_controller'):assert len(r['source_prompt'].split())==len(r['target_prompt'].split())
        if 'blend_words' in settings:
            for prompt,words in zip(e['editing_prompts'],settings['blend_words']):
                assert all(w in prompt.split() for w in words)
        if 'eq_params' in settings:
            assert all(w in r['target_prompt'].split() for w in settings['eq_params']['words'])
assert count==480
report=dict(status='passed',unique_videos=60,frames=480,yaml_files=60,categories=dict(Counter(r['category'] for r in rows)),
    checks=['all source frame SHA256 hashes','frame counts and JPEG decode','square crop bounds','YAML parse and required fields',
    'prompt consistency','replacement word counts','attention focus words','original frame order'],
    gpu_inference_tested=False,tokenizer_validation='runtime check in run_one.py',
    visual_review='all 60 eight-frame contact strips inspected during preparation')
(root/'validation_report.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
