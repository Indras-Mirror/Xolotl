"""the way back, against fake engines on ports of its own"""
import subprocess,os,shutil,tempfile,time,json,sys,urllib.request
T=os.path.dirname(os.path.abspath(__file__)); X=T+'/../xol-lease'; A='http://127.0.0.1:8981'
R=tempfile.mkdtemp(prefix='xol-back-')
for n in('bus','systemd'):
    if not os.path.lexists(R+'/'+n): os.symlink('/run/user/1000/'+n,R+'/'+n)
os.environ.update(XOL_LEASE_FREE_POLLS='1',XOL_LEASE_IDLE_S='2',COMFYUI_PORT='8989',XDG_RUNTIME_DIR=R); [os.environ.pop(k,None) for k in('QUETZA_ENDPOINT','ANTHROPIC_BASE_URL','XOL_URL')]
srv=subprocess.Popen([sys.executable,T+'/fake.py','8981','ada']); time.sleep(.6)
def st(): r=json.load(urllib.request.urlopen(A+'/log',timeout=5)); return r['loaded'],r['paused']
def lease():
    f=[x for x in os.listdir(R+'/xol-lease') if x.startswith('lease-') and x.endswith('.json')] if os.path.isdir(R+'/xol-lease') else []
    return json.load(open(R+'/xol-lease/'+f[0])) if f else None
def ok(n,c,x=''): print(('PASS ' if c else 'FAIL ')+n,'' if c else x)
def until(f,s=20):
    e=time.time()+s
    while time.time()<e:
        if f(): return True
        time.sleep(.2)
    return False
go=lambda *a: subprocess.Popen([X,'--url',A,*a],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,start_new_session=True)
try:
    p=go('--what','t','--about','600','--','bash','-c','for i in $(seq 14); do echo $i; sleep 1; done'); ok('light job: beside is known',until(lambda:(lease() or {}).get('beside') is True),lease()); L=lease(); ok('stage and guess in the record',L['phase']=='off' and L['about']==600 and L['what']=='t',L)
    r=subprocess.run([X,'back'],capture_output=True,text=True)
    ok('back: the request succeeded',r.returncode==0,r.stderr)
    ok('back: the model is there, the job still runs',until(lambda:st()==(True,False) and lease() is None) and p.poll() is None,(st(),lease(),p.poll()))
    o,e=p.communicate(timeout=40); ok('the job ran to its end, the model stayed',p.returncode==0 and o.split()[-1]=='14' and 'goes on beside' in e and st()==(True,False),(p.returncode,o,e))
    p=go('--','python3','-c','import time; x=bytearray(400<<20); time.sleep(60)'); until(lambda:(lease() or {}).get('beside') is True)
    subprocess.run([X,'back'],capture_output=True); until(lambda:lease() is None); os.killpg(p.pid,9); p.wait(); time.sleep(1); n=subprocess.run(['pgrep','-f','bytearray.400<<20'],capture_output=True,text=True).stdout.split(); ok('SIGKILL after coming back: no job left',not n and st()==(True,False),n); [os.kill(int(x),9) for x in n]
    p=go('--','sleep','77'); until(lambda:(lease() or {}).get('phase')=='off'); subprocess.run([X,'back'],capture_output=True); ok('back right after the start',until(lambda:st()==(True,False),25),st()); os.killpg(p.pid,2); p.wait(15)
    ok('Ctrl+C after coming back: model stays',st()==(True,False) and lease() is None,(st(),lease()))
finally: srv.kill(); shutil.rmtree(R,ignore_errors=True)
