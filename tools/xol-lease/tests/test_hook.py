import os,tempfile; HERE=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..')
import importlib.machinery,importlib.util,os,json,subprocess
l=importlib.machinery.SourceFileLoader('h',os.path.join(os.path.dirname(os.path.abspath(__file__)),'../xol-lease-hook')); m=importlib.util.module_from_spec(importlib.util.spec_from_loader('h',l)); l.exec_module(m)
os.chdir(tempfile.mkdtemp()); os.environ['XOL_LEARNED']=os.getcwd()+'/learned.json'; m.LEARNED=os.environ['XOL_LEARNED']; os.makedirs('tmp',exist_ok=True); open('tmp/gen.py','w').write('import torch\nprint(torch.ones(1).cuda())\n'); open('tmp/plain.py','w').write('print(1)\n'); open('tmp/r.sh','w').write('comfy run --workflow x.json --wait\n')
T=[('ls -la','pass'),('cd /x/ComfyUI/user && python3 -c "import json; print(json.load(open(\'comfy.json\')))"','pass'),('python3 -c "import json,torch; print(torch.ones(2).to(\'cuda\'))"','lease'),('python3 /x/ComfyUI/tools/list.py','pass'),('/opt/lora/bin/train --steps 5','lease'),('jq . /x/ComfyUI/a.json','pass'),('python3 train.py --config c.yaml','lease'),('cd tmp && python3 gen.py','lease'),('python3 tmp/plain.py','pass'),('git commit -m "train the lora on cuda"','pass'),('grep -rn torch src | head','pass'),
('echo start; python3 tmp/gen.py','lease'),('comfy jobs','pass'),('comfy --host 127.0.0.1 run --workflow a.json --wait','lease'),('python main.py --port 8188 &','start'),('python main.py --port 8188 & sleep 9; comfy run --workflow a.json --wait','lease'),
('pip install torch','pass'),('bash tmp/r.sh','lease'),('nohup python3 tmp/gen.py > log 2>&1 &','lease'),('CUDA_VISIBLE_DEVICES="" python3 tmp/gen.py','pass'),('CUDA_VISIBLE_DEVICES=0 python3 tmp/gen.py','lease'),
('python3 - <<EOF\nimport torch\nprint(torch.cuda.is_available())\nEOF','pass'),('cat > a.py <<EOF\nimport torch\nEOF','pass'),('curl -s http://127.0.0.1:8188/queue','pass'),('curl -X POST http://127.0.0.1:8188/prompt -d @wf.json','lease'),
('xol-lease -- python3 x.py','own'),('ffmpeg -i a.mp4 -c:v libx264 b.mp4','pass'),('ffmpeg -i a.mp4 -c:v h264_nvenc b.mp4','lease'),('timeout 60 python3 tmp/gen.py','lease'),('nvidia-smi -q','pass'),('python3 -c "import torch; print(torch.cuda.get_device_name(0))"','pass'),('python3 -c "import torch; x=torch.zeros(9).cuda()"','lease'),('python3 check.py "/data/x/train" --limit 20','pass'),('POLITE=0 python3 /opt/none/check.py /data/lora','pass'),('python3 /x/train.py','lease'),('python3 splice.py --n 24 --split train --seconds 40 90','pass'),('python3 splice.py --split=train','pass'),('python3 run.py --task train --out x','lease'),('bash -c "python3 tmp/gen.py"','lease'),('python3 tmp/gen.py --help','pass'),
('for i in 1 2; do python3 tmp/gen.py $i; done','lease'),('cat notes.md  # train cuda','pass'),('python3 -m http.server 8000','pass'),('xolotl-ada serve x.xolotl --port 8300','lease'),('python -m serve.server --config x.json','lease'),('pkill -f xolotl-ada','stop'),('systemctl --user stop xolotl','stop'),
('ninja -C build -j6','lease'),('docker build -t x .','lease'),('./gradlew assembleDebug','lease'),('docker ps','pass'),('make clean','pass'),('cmake -S . -B build','pass'),
# looking needs no frame
('xol-lease --status','pass'),('xol-lease --help | head','pass'),('command -v xolotl-ada','pass'),('(which comfy && head -3 x)','pass'),('/x/ComfyUI/venv/bin/python -m pip show peft comfy-env bitsandbytes | head','pass'),
("python - <<'PY'\nimport torch,numpy\nprint(torch.__version__,torch.version.cuda,torch.cuda.is_available())\nfor m in ['peft']:\n x=__import__(m); print(m,getattr(x,'__version__',''))\nPY",'pass'),('python - <<EOF\nimport json\nprint("how: main.py --port 8188 and import torch")\nEOF','pass'),
('python - <<EOF\nimport torch, torch.nn.functional as F\nprint(F.interpolate(torch.randn(1,3,64,64),size=(48,48)).shape)\nEOF','pass'),('python - <<EOF\nimport torch\nfrom mymodel import run\nrun(torch.ones(1))\nEOF','lease'),('python - <<EOF\nfrom transformers import AutoModel\nm = AutoModel.from_pretrained("x")\nEOF','lease'),
('python - <<EOF\nimport subprocess\nsubprocess.run(["comfy","run","w.json"])\nEOF','lease'),('python - <<EOF\nimport urllib.request\nurllib.request.urlopen("http://127.0.0.1:8188/prompt", data=b"x")\nEOF','lease'),
('XOL_RELEASE=0 python3 tmp/gen.py','pass'),('export XOL_RELEASE=0; python3 tmp/gen.py','pass'),('XOL_RELEASE=0 ls; python3 tmp/gen.py','lease'),('XOL_RELEASE=0 pkill -f xolotl-ada','stop'),('XOL_RELEASE=0 python main.py --port 8188','start')]
m.ram=lambda:5
bad=0
for c,w in T:
    g=m.judge(c,os.getcwd()); 
    if g[0]!=w: bad+=1; print('FAIL',repr(c),'want',w,'got',g)
print(len(T)-bad,'of',len(T),'right')
# the whole hook, against a fake engine that fills the PC's one card, whatever this PC really has
os.makedirs('bin0'); open('bin0/nvidia-smi','w').write('#!/bin/sh\ncase "$*" in *memory.total*) echo "0, 24564";; *compute-apps*) :;; *name*) echo "0, 900, A";; *uuid*) echo "0, GPU-a";; *) echo 900;; esac\n'); os.chmod('bin0/nvidia-smi',0o755); os.environ['PATH']=os.getcwd()+'/bin0:'+os.environ['PATH']
import sys,time
srv=subprocess.Popen([sys.executable,os.path.join(os.path.dirname(os.path.abspath(__file__)),'fake.py'),'8973','ada']); time.sleep(.6)
def hook(inp,mode='default',env=None):
    e=dict(os.environ,XOL_RELEASE='1',ANTHROPIC_BASE_URL='http://127.0.0.1:8973'); e.update(env or {})
    o=subprocess.run([os.path.join(HERE,'xol-lease-hook')],input=json.dumps(dict(tool_name='Bash',tool_input=inp,cwd=os.getcwd(),permission_mode=mode)),capture_output=True,text=True,env=e); assert not o.stderr,o.stderr
    return json.loads(o.stdout)['hookSpecificOutput'] if o.stdout.strip() else None
def ok(n,c,x=''): print(('PASS ' if c else 'FAIL ')+n,'' if c else x)
try:
    cmd="cd tmp && python3 gen.py --text 'it'\"'\"'s $HOME' | tee log"; h=hook(dict(command=cmd,description='d',run_in_background=True)); u=h['updatedInput']
    ok('framed: foreground, long limit, description kept',u.get('run_in_background') is None and u['timeout']>TTL_MS if (TTL_MS:=14400000) else 0,u)
    import shlex; ok('framed: the command arrives unchanged',shlex.split(u['command'])[-1]==cmd and 'permissionDecision' not in h,u)
    u=hook(dict(command='python3 train.py',timeout=600000,description='Train it'))['updatedInput']['command']; ok('the guess and the description go along','--about 600 ' in u and "--what 'Train it' --" in u,u); u=hook(dict(command='xol-lease -- python3 x.py',timeout=90000))['updatedInput']['command']; ok('own frame: the guess goes along',u=='export XOL_LEASE_ABOUT_S=90; xol-lease -- python3 x.py',u)
    ok('ls: untouched',hook(dict(command='ls'))is None); ok('ComfyUI alone: refused with the way to do it',hook(dict(command='python main.py --port 8188'))['permissionDecision']=='deny')
    ok('own engine: not stopped',hook(dict(command='pkill -f xolotl-ada'),env=dict(ANTHROPIC_BASE_URL='http://127.0.0.1:8973'))['permissionDecision']=='deny')
    ok('API session: untouched',hook(dict(command='python3 train.py'),env=dict(XOL_RELEASE='0'))is None); ok('no engine: untouched',hook(dict(command='python3 train.py'),env=dict(ANTHROPIC_BASE_URL='http://127.0.0.1:8999'))is None)
finally: srv.kill()
