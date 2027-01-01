"""Where GPU work goes: beside the model, to a service, in a frame, or nowhere. Fake cards and a fake engine; no real card is looked at."""
import json, os, subprocess, sys, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__)); HOOK, MAP = (os.path.join(HERE, '..', x) for x in ('xol-lease-hook', 'xol-cardmap'))
os.chdir(tempfile.mkdtemp()); os.makedirs('bin'); bad = 0
SMALL, BIG = 'GPU-small', 'GPU-big'


def ok(name, c, x=''):
    global bad
    bad += not c
    print('PASS' if c else 'FAIL', name, '' if c else x)


def smi(free, apps=(), total=(12288, 24564)):
    """The PC: card 0 is the small one, card 1 (if there) the big one. apps: (pid, MiB, uuid)"""
    n = range(len(free)); j = '\\n'.join
    with open('bin/nvidia-smi', 'w') as f:
        f.write('#!/bin/sh\ncase "$*" in\n*memory.total*) printf "%s\\n";;\n*compute-apps*pid,used*) printf "%s";;\n*name*) printf "%s\\n";;\n*uuid*) printf "%s\\n";;\n*) printf "%s\\n";;\nesac\n' % (
            j('%d, %d' % (i, total[i]) for i in n), ''.join('%d, %d, %s\\n' % a for a in apps), j('%d, %d, Card %s' % (i, free[i], 'AB'[i]) for i in n), j('%d, %s' % (i, (SMALL, BIG)[i]) for i in n), j(str(x) for x in free)))
    os.chmod('bin/nvidia-smi', 0o755)


ENV = dict(os.environ, PATH=os.getcwd() + '/bin:' + os.environ['PATH'], XOL_RELEASE='1', XOL_LEARNED=os.getcwd() + '/learned.json', XOL_CUDA_ORDER='1,0')
for k in ('XOL_URL', 'XOL_NEED_GIB', 'CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER'): ENV.pop(k, None)


def run(d, port):
    o = subprocess.run([HOOK], input=json.dumps(dict(tool_name='Bash', cwd=os.getcwd(), **d)), capture_output=True, text=True, env=dict(ENV, ANTHROPIC_BASE_URL='http://127.0.0.1:%d' % port))
    assert not o.stderr, o.stderr
    return json.loads(o.stdout)['hookSpecificOutput'] if o.stdout.strip() else {}


def went(cmd, port=8974):
    """('beside'|'frame'|'refused'|'untouched', the command that runs, what the model is told)"""
    h = run(dict(tool_input=dict(command=cmd)), port)
    if h.get('permissionDecision') == 'deny': return 'refused', '', h['permissionDecisionReason']
    c = h.get('updatedInput', {}).get('command', '')
    return ('untouched' if not h else 'frame' if c.startswith('xol-lease') else 'beside'), c, h.get('additionalContext', '')


def start(port, *a, **env):
    return subprocess.Popen([sys.executable, os.path.join(HERE, 'fake.py'), str(port), 'ada', *a], env=dict(ENV, **env))


procs = [start(8974, '--gpu', '0', CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='0'), start(8975), start(8976, '--gpu', '0')]
time.sleep(.8)
T = 'python3 train.py'; FREE = 'export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1; '
try:
    # the model is on the small card, the big one is free
    smi((600, 21000)); w = went(T); ok('big card free: beside the model, on that card', w[:2] == ('beside', FREE + T) and 'Beside your model' in w[2], w)
    w = went('python main.py --port 8188'); ok('big card free: ComfyUI may start there', w[:2] == ('beside', FREE + 'python main.py --port 8188'), w)
    w = went('CUDA_VISIBLE_DEVICES=0 ' + T); ok("work that names the model's card: a frame", w[0] == 'frame' and 'CUDA_DEVICE_ORDER=PCI_BUS_ID' in w[1], w)
    w = went('CUDA_VISIBLE_DEVICES=1 ' + T); ok("a typed number is nvidia-smi's: the order is set", w[0] == 'beside' and w[1].startswith('export CUDA_DEVICE_ORDER=PCI_BUS_ID; '), w)
    open('s0.sh', 'w').write('CUDA_VISIBLE_DEVICES=0 python3 train.py\n'); w = went('bash s0.sh'); ok("a script's own 0 is CUDA's 0, here the big card: beside, unchanged", w[:2] == ('beside', 'bash s0.sh'), w)
    w = went('XOL_NEED_GIB=23 ' + T); ok('needs more than any card could give: refused', w[0] == 'refused', w)
    ok('plain commands: untouched', went('ls -la')[0] == 'untouched' and went('xol-cardmap --wait 12 -- python3 train.py')[0] == 'untouched')
    h = run(dict(hook_event_name='SessionStart'), 8974).get('additionalContext', ''); ok('the session is told its place', 'card 0 (Card A)' in h and 'not yours' in h.lower(), h)
    # somebody else has the big card
    smi((600, 300), [(os.getpid(), 21000, BIG)]); w = went(T); ok('big card taken: no pointless frame, the ways out are named', w[0] == 'refused' and 'xol-cardmap --wait' in w[2] and str(os.getpid()) in w[2], w)
    w = went('CUDA_VISIBLE_DEVICES=1 ' + T); ok('big card taken: also when it is named', w[0] == 'refused', w)
    smi((600, 300), [(procs[0].pid, 11000, SMALL)]); w = went('XOL_NEED_GIB=8 ' + T); ok("a known need that fits the model's own card: a frame, on that card", w[0] == 'frame' and 'CUDA_VISIBLE_DEVICES=0' in w[1], w)
    smi((9000, 300)); w = went('XOL_NEED_GIB=6 ' + T); ok("a known need that fits beside the model on its own card: beside", w[0] == 'beside' and 'CUDA_VISIBLE_DEVICES=0' in w[1], w)
    # a service on the other card
    s = subprocess.Popen([sys.executable, '-c', 'import socket,time;s=socket.socket();s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1);s.bind(("127.0.0.1",8979));s.listen();time.sleep(60)'], env=ENV); procs.append(s); time.sleep(.4)
    smi((600, 300), [(s.pid, 22000, BIG), (procs[0].pid, 11000, SMALL)]); w = went('python3 train.py --api http://127.0.0.1:8979/run'); ok('a service on the full big card does the work: no frame', w[0] == 'beside' and w[1].startswith('python3') and 'port 8979' in w[2], w)
    m = json.loads(subprocess.run([MAP, '--json', '--url', 'http://127.0.0.1:8974'], capture_output=True, text=True, env=ENV).stdout); ok('map: the engine, the service and the verdict', m['engine']['cards'] == [0] and {'port': 8979, 'cards': [1]}.items() <= {k: v for k, v in next(x for x in m['services'] if x['port'] == 8979).items()}.items() and m['place']['how'] == 'blocked', m)
    t = subprocess.run([MAP, '--url', 'http://127.0.0.1:8974/v1'], capture_output=True, text=True, env=ENV); ok('map: readable', '<- your engine' in t.stdout and not t.stderr, t)
    o = json.loads(subprocess.run([MAP, '--port', '8979'], capture_output=True, text=True, env=ENV).stdout); ok('map: the card of a port', o['cards'] == [1], o)
    # an engine without --gpu: its cards are where the driver sees it
    smi((600, 21000), [(procs[1].pid, 11000, SMALL)]); w = went(T, 8975); ok('no --gpu: the driver says where it is', w[0] == 'beside' and w[1].startswith(FREE), w)
    smi((600, 21000)); w = went(T, 8975); ok('no --gpu and the driver says nothing: a frame, as before', w[0] == 'frame', w)
    smi((11000, 900)); w = went(T, 8976); ok("--gpu 0 without an order is CUDA's 0, the big card", w[0] == 'beside' and 'CUDA_VISIBLE_DEVICES=0;' in w[1], w)
    # learning from a job that ran out of memory
    smi((600, 8000)); c = 'python3 big.py --device cuda'; w = went(c); ok('out of memory: the first time beside', w[0] == 'beside', w)
    post = lambda c, out: run(dict(hook_event_name='PostToolUse', tool_input=dict(command=c), tool_response=dict(stdout=out, stderr='')), 8974)
    ok('out of memory: explained', 'xol-lease' in post(c, 'torch.OutOfMemoryError: CUDA out of memory').get('additionalContext', '')); w = went(c); ok('out of memory: not sent to the same room again', w[0] == 'refused', w)
    smi((600, 21000)); w = went(c); ok('out of memory: but there once it has more', w[0] == 'beside', w)
    ok('reading a log teaches nothing', not post('tail -5 run.log', 'CUDA out of memory') and list(json.load(open('learned.json'))) == ['big.py'])
    smi((600, 21000)); r = subprocess.run([MAP, '--url', 'http://127.0.0.1:8974', '--wait', '12', '--', 'sh', '-c', 'echo on $CUDA_VISIBLE_DEVICES'], capture_output=True, text=True, env=ENV, timeout=40); ok('wait: runs on the card with the room', r.stdout.strip() == 'on 1' and r.returncode == 0, r)
    # a frame leaves the ComfyUI on somebody else's card alone
    import importlib.machinery, importlib.util
    os.environ.update({k: ENV[k] for k in ('PATH', 'XOL_LEARNED', 'XOL_CUDA_ORDER')}); sys.dont_write_bytecode = True
    l = importlib.machinery.SourceFileLoader('lease', os.path.join(HERE, '..', 'xol-lease')); L = importlib.util.module_from_spec(importlib.util.spec_from_loader('lease', l)); l.exec_module(L)
    C, me = 'http://127.0.0.1:8979', ['http://127.0.0.1:8974']
    def left(job): L.COMFY[:] = [C]; L.other_cards_comfy(me, job); return L.COMFY == []
    smi((600, 300), [(s.pid, 22000, BIG), (procs[0].pid, 11000, SMALL)]); ok('frame: a ComfyUI on a card the model does not hold is left alone', left(['python3', 'train.py']))
    ok('frame: not when the job uses it', not left(['comfy', 'run', 'w.json']) and not left(['python3', 'x.py', '--url', C]))
    smi((600, 300), [(s.pid, 5000, SMALL), (procs[0].pid, 6000, SMALL)]); ok("frame: not when it is on the model's card", not left(['python3', 'train.py']))
    # one card, and none that nvidia-smi knows
    smi((900,), total=(24564,)); w = went(T); ok('one card: a frame', w[0] == 'frame' and 'CUDA_VISIBLE_DEVICES' not in w[1], w); w = went('python main.py --port 8188'); ok('one card: ComfyUI alone is refused', w[0] == 'refused' and 'xol-lease' in w[2], w)
    open('bin/nvidia-smi', 'w').write('#!/bin/sh\nexit 9\n'); w = went(T); ok('no nvidia-smi: a frame, as before', w[0] == 'frame', w)
    r = subprocess.run([MAP], capture_output=True, text=True, env=ENV); ok('no nvidia-smi: the map says so', 'no card found' in r.stdout and not r.stderr, r)
finally:
    for p in procs: p.kill()
print('all right' if not bad else '%d wrong' % bad)
sys.exit(bool(bad))
