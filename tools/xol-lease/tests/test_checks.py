"""What xol-lease checks before the model steps off, and what it says afterwards. Fakes only, no card is touched.
Three parts that do not depend on each other run at the same time (under a minute); one alone: test_checks.py 1"""
import subprocess,os,time,json,urllib.request,sys,tempfile,shutil,threading
from http.server import *
H=os.path.dirname(os.path.abspath(__file__)); X=os.environ.get('XOL_LEASE_BIN') or next(p for p in(H+'/../xol-lease',H+'/../../xol-lease') if os.path.isfile(p)); P=int((sys.argv[1:] or ['0'])[0]); A='http://127.0.0.1:%d'%(8973+P); CP=str(8983+P)
if not P: sys.exit(max([p.wait() for p in [subprocess.Popen([sys.executable,'-B',os.path.abspath(__file__),str(i)]) for i in(1,2,3)]]))
W=tempfile.mkdtemp(prefix='xl-checks-',dir=os.path.expanduser('~')); D=W+'/run'; J=W+'/job'; os.makedirs(D); os.makedirs(J); os.chmod(D,0o700); R=os.environ['XDG_RUNTIME_DIR']
for n in('systemd','bus'): os.path.exists(R+'/'+n) and os.symlink(R+'/'+n,D+'/'+n)       # leases and failures of its own, the same systemd
[os.environ.pop(k,None) for k in('ANTHROPIC_BASE_URL','XOL_URL','QUETZA_ENDPOINT','XOL_LEASE_ID','XOL_LEASE_ABOUT_S')]
os.environ.update(XDG_RUNTIME_DIR=D,XOL_LEASE_FREE_POLLS='1',XOL_LEASE_IDLE_S='2',COMFYUI_PORT=CP,XOL_COMFY_PORTS=CP,XOL_URL=A)
HIST={}
def broke(node,why): return {'status':{'status_str':'error','messages':[['execution_start',{}],['execution_error',{'node_id':node,'node_type':'KSampler','exception_type':'ValueError','exception_message':why}]]}}
class C(BaseHTTPRequestHandler):
    def log_message(s,*a): pass
    def do_GET(s):
        b=json.dumps(HIST if s.path.startswith('/history') else {'queue_running':[],'queue_pending':[]}).encode(); s.send_response(200); s.send_header('Content-Length',str(len(b))); s.end_headers(); s.wfile.write(b)
    def do_POST(s): s.rfile.read(int(s.headers.get('Content-Length') or 0)); s.send_response(200); s.send_header('Content-Length','2'); s.end_headers(); s.wfile.write(b'{}')
srv=subprocess.Popen([sys.executable,H+'/fake.py',str(8973+P),'ada']); time.sleep(.7)
log=lambda: json.load(urllib.request.urlopen(A+'/log',timeout=5))
def run(*a,**k): r=subprocess.run([X,*a],capture_output=True,text=True,cwd=k.get('cwd',J)); return r.returncode,r.stdout.strip(),r.stderr
bad=0
def ok(n,c,x=''): global bad; bad+=not c; print(('PASS ' if c else 'FAIL ')+n,x if not c else '',flush=True)
def put(f,t): open(J+'/'+f,'w').write(t); return f
def refused(n,a,want):
    b=log()['log']; r=run(*a); ok('refused, model untouched: '+n,r[0]==2 and want in r[2] and log()['log']==b,r)
def runs(n,a,want=0,said=''): r=run(*a); ok(n,r[0]==want and said in r[2],r); return r
sh=lambda c,*o:(*o,'--','bash','-c',c)
def part1():
    put('wf.json','{"a": 1,}')
    refused('the line does not parse',sh('for i in 1 2; do echo $i'),'does not parse')
    put('bad.sh','echo a\nif true; then\n'); refused('a shell script that does not parse',sh('bash bad.sh'),'bad.sh does not parse')
    put('bad.py','x = 1\nprint((x)\n'); refused('a Python script that does not parse',('--','python3','-u','bad.py'),'line 2'); refused('the same inside a longer line',sh('echo hi; python3 -u bad.py | tee x.log'),'bad.py does not parse')
    refused('a script that is not there',sh('python3 nope.py'),'nope.py does not exist'); refused('a program that is not there',sh('no-such-program-7 --x'),'no command no-such-program-7')
    put('plain.sh','#!/bin/bash\ntrue\n'); refused('a script without the x bit',('--','./plain.sh'),'not executable')
    put('wf.json','{"a": 1,}'); refused('JSON that does not load',sh('python3 -m json.tool wf.json'),'no valid JSON')
    refused('--check fails, its output is shown',('--check','echo no lora here; false','--','true'),'no lora here')
def part2():
    put('wf.json','{}'); put('bad.sh','if true; then\n')
    runs('--check holds: runs',('--check','test -e wf.json','--','true')); runs('--force runs it all the same',('--force','--check','false','--','bash','bad.sh'),2)
    runs('a script written by the same line',sh('cat > new.sh <<X\necho hi > made.txt\nX\nbash new.sh')); runs('a script in another folder',sh('mkdir -p sub && cd sub && echo "print(1)" > y.py && python3 y.py'))
    runs('builtins, variables, pipes, comments',sh('A=1 true')); runs('  a longer one',sh("# don't stop\nset -e; x=wf.txt; [ ! -e $x ] && echo \"http://a/b#c\" | grep -q b")); runs('  JSON it is about to write',sh('echo "{}" > fresh.json; python3 -m json.tool fresh.json'))
    r=runs('nested with a --check that fails',sh(X+' --check false -- echo inner; echo outer $?')); ok('  only the step is refused',r[1]=='outer 2',r)
    # what it says afterwards
    r=runs('error in the output, exit 0, no file: probably failed',sh('python3 -c "raise ValueError(\'no such lora\')"; true'),0,'PROBABLY FAILED'); ok('  the error line is quoted','error: ValueError: no such lora' in r[2],r)
    r=runs('error in the output but a file came out',sh('echo "ValueError: one of them"; echo x > pic.png'),0,'LOOK AT THESE ERRORS'); ok('  the new file is named','new file: '+J+'/pic.png' in r[2],r)
    r=runs('harmless words are left alone',sh('echo "0 errors, Error: 0.013"; echo "ErrorHandler ready"; echo "no exceptions raised"; echo "error rate 3%"'),0,'closed: done after'); ok('  no error line','error:' not in r[2],r)
    r=runs('--expect written: named as written, once',('--expect','pic2.png','--','bash','-c','echo x > pic2.png'),0,'written: pic2.png'); ok('  and not as a new file too','new file' not in r[2],r)
    runs('a directory is not an expected file',sh('mkdir folder.png','--expect','folder.png'),77,'MISSING: folder.png')
    runs('a dangling link is missing',sh('ln -s absent broken.png','--expect','broken.png'),77,'MISSING: broken.png')
    runs('a glob can still find a file beside a dangling link',sh('ln -s absent job-1.png; echo x > job-2.png','--expect','job-*.png'),0,'written: job-2.png')
    # ComfyUI's own word
    HIST['old']=broke('3','from before'); c=ThreadingHTTPServer(('127.0.0.1',int(CP)),C); threading.Thread(target=c.serve_forever,daemon=True).start()
    threading.Timer(4,lambda:HIST.update(new=broke('12','size mismatch for lora'))).start()
    r=runs('ComfyUI reports a failed node, the job ends with 0',sh('sleep 9'),0,'PROBABLY FAILED'); ok('  node and reason, not the old one','node 12 (KSampler)' in r[2] and 'size mismatch' in r[2] and 'from before' not in r[2],r)
def part3():
    # the same failure again and again
    put('fail.sh','python3 helper.py\n'); put('helper.py','raise SystemExit("no input")\n'); f=sh('bash fail.sh')
    runs('fails once',f,1); runs('fails twice',f,1); refused('the third unchanged try',f,'failed the last 2 times'); ok('  with the reason','no input' in run(*f)[2])
    runs('--force: a third try',('--force',)+f,1); runs('another time limit is another try',('--ttl','60')+f,1)
    put('helper.py','print("fixed")\n'); runs('the helper was edited: runs',f); put('helper.py','raise SystemExit("no input")\n'); refused('back to the broken one',f,'failed the last')
    put('flip.sh','test -e '+W+'/there\n'); f=sh('bash flip.sh'); runs('fails, fails',f,1); runs('  (second)',f,1); open(W+'/there','w').close(); runs('--force once the cause is gone',('--force',)+f); runs('  success wipes the count',f)
try: (part1,part2,part3)[P-1]()
finally: srv.kill(); shutil.rmtree(W,ignore_errors=True)
print('part %d: '%P+('all passed' if not bad else '%d FAILED'%bad)); sys.exit(bool(bad))
