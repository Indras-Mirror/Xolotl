"""Frames against fake engines, with cards that stand still (a fake nvidia-smi): it does not matter what else the PC does.
Four parts at the same time, about a minute; one alone: test_frames.py 1"""
import subprocess,os,time,json,signal,urllib.request,sys,tempfile,shutil
P=int((sys.argv[1:] or ['0'])[0])
if not P: sys.exit(max([p.wait() for p in [subprocess.Popen([sys.executable,'-B',os.path.abspath(__file__),str(i)]) for i in(1,2,3,4)]]))
N=str(P+6) if P<4 else '6'      # ports, process names and files of this part
W=tempfile.mkdtemp(prefix='xl-frames-'); R0=os.environ['XDG_RUNTIME_DIR']; D0=W+'/run'; os.makedirs(D0); os.chmod(D0,0o700); os.makedirs(W+'/bin'); os.makedirs(W+'/job')
for n in('systemd','bus'): os.path.exists(R0+'/'+n) and os.symlink(R0+'/'+n,D0+'/'+n)
with open(W+'/bin/nvidia-smi','w') as f: f.write('#!/bin/sh\ncase "$*" in *compute-apps*) ;; *utilization*) echo 0;; *) echo 100;; esac\n')
os.chmod(W+'/bin/nvidia-smi',0o755); os.chdir(W+'/job'); os.environ.update(PATH=W+'/bin:'+os.environ['PATH'],XDG_RUNTIME_DIR=D0,XOL_LEASE_MEM_WAIT_S='2')
H=os.path.dirname(os.path.realpath(__file__)); X=os.path.join(H,'../xol-lease'); A='http://127.0.0.1:8%s71'%N; B='http://127.0.0.1:8%s72'%N
os.environ.update(XOL_LEASE_FREE_POLLS='1',XOL_LEASE_IDLE_S='2',COMFYUI_PORT='8%s79'%N,XDG_RUNTIME_DIR=os.environ['XDG_RUNTIME_DIR']); [os.environ.pop(k,None) for k in('ANTHROPIC_BASE_URL','XOL_URL')]
srv=[subprocess.Popen([sys.executable,os.path.join(H,'fake.py'),p,k]) for p,k in(('8%s71'%N,'ada'),('8%s72'%N,'strata'))]; time.sleep(.7)
g=lambda u:json.load(urllib.request.urlopen(u,timeout=5)); st=lambda u:(lambda r:(r['loaded'],r['paused'],r['log'][-4:]))(g(u+'/log'))
def run(*a,**k): t=time.time(); r=subprocess.run([X,*a],capture_output=True,text=True,**k); return r.returncode,r.stdout.strip(),r.stderr,round(time.time()-t,1)
def ok(n,c,x=''): global bad; bad+=not c; print(('PASS ' if c else 'FAIL ')+n,x if not c else '',flush=True)
nolease=lambda: run('holder')[1]=='no lease held'
bad=0
def part1():
    r=run('--url',A,'--','bash','-c','echo hi; exit 7'); ok('ada: exit code, output, restored',r[0]==7 and r[1]=='hi' and st(A)[:2]==(True,False) and nolease(),(r,st(A)))
    r=run('--url',A+'/v1/','--','bash','-c','curl -s -o /dev/null -w "%{http_code}" -X POST -d "{}" '+A+'/v1/messages; curl -s '+A+'/health | grep -o "loaded.: false"'); ok('ada: requests refused while the job runs',r[1].startswith('503') and 'false' in r[1],r)
    r=run('--url',B,'--','true'); ok('strata: sleep refused -> unload, load',r[0]==0 and st(B)[0] and st(B)[2][-2:]==['/unload','/load'],(r,st(B)))
    g(A+'/busy/3'); r=run('--url',A,'--','echo','x'); ok('busy turn: waits, then runs',r[0]==0 and r[3]>3 and st(A)[:2]==(True,False),r)
    g(A+'/busy/6'); r=run('--url',A,'--wait','1','--','echo','x'); time.sleep(5); s=st(A); ok('busy too long: exit 5, job not run',r[0]==5 and r[1]=='' and nolease(),(r,s)); print('   state after refusal',s)
    # SIGKILL the lease as agents do (whole tree)
    urllib.request.urlopen(urllib.request.Request(A+'/wake',b'{}'))
    p=subprocess.Popen([X,'--url',A,'--cleanup','touch '+D0+'/xl-clean','--','bash','-c','sleep 971 & sleep 972'],stderr=subprocess.PIPE,start_new_session=True); time.sleep(2.5); mid=st(A)[:2]
    os.killpg(p.pid,signal.SIGKILL); c=D0+'/xl-clean'
    for _ in range(60):
        if st(A)[:2]==(True,False) and nolease(): break
        time.sleep(.25)
    left=subprocess.run(['pgrep','-f','^sleep 97[12]$'],capture_output=True,text=True).stdout.split(); ok('SIGKILL: guard restores, cleanup ran, nothing left',mid==(False,True) and st(A)[:2]==(True,False) and os.path.exists(c) and not left and nolease(),(mid,st(A),left)); os.path.exists(c) and os.unlink(c)
    p=subprocess.Popen([X,'--url',A,'--','sleep','62'],stderr=subprocess.PIPE,start_new_session=True); time.sleep(2); os.killpg(p.pid,signal.SIGINT); p.wait(20); ok('Ctrl+C: restored',st(A)[:2]==(True,False) and nolease(),st(A))
    r=run('--url',A,'--ttl','2','--','sleep','63'); ok('ttl: stopped with 124',r[0]==124 and st(A)[:2]==(True,False),r)
def part2():
    p=subprocess.Popen([X,'--url',A,'--','sleep','3'],stderr=subprocess.DEVNULL); time.sleep(1.5); r=run('--url',A,'--','echo','second'); ok('two at once: the second waits',r[1]=='second' and r[0]==0 and p.wait()==0,r)
    r=run('--url',A,'--',X,'--url',A,'--','echo','inner'); ok('nested on the same engine: just runs',r[1]=='inner' and r[0]==0 and r[2].count('released in')==1,r)
    F=D0+'/xl-left'; os.path.exists(F) and os.unlink(F)
    r=run('--url',A,'--','bash','-c','setsid nohup sleep 984 >/dev/null 2>&1 & echo served'); n=subprocess.run(['pgrep','-f','^sleep 984$'],capture_output=True,text=True).stdout.split(); ok('leftovers: a server the job started is stopped, and named',r[0]==0 and not n and 'left running: sleep 984' in r[2] and st(A)[:2]==(True,False),(r,n))
    r=run('--url',A,'--','bash','-c','(timeout 6 sh -c "while :; do :; done"; touch '+F+') >/dev/null 2>&1 & true'); ok('leftovers: work in the background may finish',r[0]==0 and os.path.exists(F) and 'waiting for it' in r[2],r); os.path.exists(F) and os.unlink(F)
    r=run('--url',A,'--leave','--','bash','-c','sleep 985 >/dev/null 2>&1 & true'); n=subprocess.run(['pgrep','-f','^sleep 985$'],capture_output=True,text=True).stdout.split(); ok('--leave: it goes on',r[0]==0 and len(n)==1,(r,n)); [os.kill(int(x),9) for x in n]
    D=D0+'/xl-step'; os.path.exists(D) and os.unlink(D)
    r=run('--url',A,'--','bash','-c','sleep 978 & b=$!; '+X+' --url '+A+' --goal tiles --every 1 --done-when "test -e '+D+'" -- bash -c "sleep 1; touch '+D+'; sleep 979 & sleep 980"; echo first $?; '+X+' --url '+A+' --fail-on nan -- bash -c "echo loss nan; sleep 981"; echo second $?; '+X+' --url '+A+' --expect /nowhere -- true; echo third $?; pgrep -f "^sleep 9(79|80|81)$"; pgrep -cf "^sleep 978$"; kill $b'); os.unlink(D)
    ok('steps: own conditions in one swap, the rest of the job left alone',r[1].split('\n')==['first 0','loss nan','second 76','third 77','1'] and r[2].count('released in')==1 and r[2].count('step closed')==3 and 'goal was: tiles' in r[2] and st(A)[:2]==(True,False) and nolease(),r)
    p=subprocess.Popen([X,'--url',A,'--',X,'--url',A,'--goal','x','--','bash','-c','sleep 982 & sleep 983'],stderr=subprocess.DEVNULL,start_new_session=True); time.sleep(4); up=len(subprocess.run(['pgrep','-f','^sleep 98[23]$'],capture_output=True,text=True).stdout.split()); os.killpg(p.pid,signal.SIGKILL); time.sleep(8)
    left=subprocess.run(['pgrep','-f','^sleep 98[23]$'],capture_output=True,text=True).stdout.split(); ok('step: gone with its frame after SIGKILL',up==2 and not left and st(A)[:2]==(True,False) and nolease(),(up,left,st(A)))
    r=run('--url',A,'--',X,'--url',B,'--','echo','stacked'); ok('nested on another engine: both released and restored',r[1]=='stacked' and r[0]==0 and st(A)[:2]==(True,False) and st(B)[0] and nolease(),r)
    r=run('--url',A,'--also',B,'--','echo','both'); ok('--also: both',r[0]==0 and st(B)[2][-1]=='/load',(r,st(B)))
    r=run('acquire','--url',A); a=st(A)[:2]; h=nolease(); q=run('release'); ok('acquire / release',r[0]==0 and a==(False,True) and not h and q[0]==0 and st(A)[:2]==(True,False) and nolease(),(r,a,h,q))
    r=run('--url',A,'--no-restore','--','true'); ok('--no-restore: unloaded, not paused',st(A)[:2]==(False,False),st(A)); urllib.request.urlopen(urllib.request.Request(A+'/load',b'{}'))
    T=D0+'/xl-out'
    r=run('--url',A,'--about','600','--','bash','-c','echo boom; exit 0'); ok('about: over at once with exit 0 is pointed out, with its last lines',r[0]==0 and 'over early' in r[2] and 'boom' in r[2],r)
    r=run('--url',A,'--about','600','--expect',T,'--','bash','-c','echo data > '+T); ok('about: quick but the file is there: nothing to point out',r[0]==0 and 'over early' not in r[2],r)
def part3():
    T=D0+'/xl-out'
    r=run('--url',A,'--expect',T,'--','bash','-c','echo data > '+T); ok('expect: written',r[0]==0 and 'written: '+T in r[2],r)
    r=run('--url',A,'--expect',T,'--','true'); os.path.exists(T) and time.sleep(2.2); r=run('--url',A,'--expect',T,'--','true'); ok('expect: an old file does not count, 77',r[0]==77 and 'MISSING' in r[2],r); os.unlink(T)
    r=run('--url',A,'--stall','6','--','bash','-c','echo starting; sleep 973'); ok('stall: 75, told why, last lines',r[0]==75 and 'stalled' in r[2] and 'starting' in r[2] and st(A)[:2]==(True,False),r)
    r=run('--url',A,'--stall','6','--','bash','-c','for i in $(seq 1 11); do echo $i; sleep 1; done'); ok('stall: slow but alive is left alone',r[0]==0,r)
    r=run('--url',A,'--fail-on','OutOfMemory|Traceback','--','bash','-c','echo ok; echo "CUDA OutOfMemoryError"; sleep 974'); ok('fail-on: 76 at once',r[0]==76 and r[3]<12 and 'OutOfMemoryError' in r[2],r)
    r=run('--url',A,'--every','1','--while','test ! -e '+T,'--','bash','-c','sleep 2; touch '+T+'; sleep 975'); ok('while: 76 when no longer true',r[0]==76 and 'no longer true' in r[2],r)
    os.path.exists(T) and os.unlink(T); r=run('--url',A,'--every','1','--done-when','test -e '+T,'--','bash','-c','sleep 2; touch '+T+'; sleep 976'); os.unlink(T); ok('done-when: closes as done',r[0]==0 and 'goal is reached' in r[2],r)
    open(T,'w').close(); n=st(A)[2]; r=run('--url',A,'--done-when','test -e '+T,'--','echo','ran'); os.unlink(T); ok('done-when: true before the start is refused, model untouched',r[0]==2 and r[1]=='' and 'true already' in r[2] and st(A)[2]==n and nolease(),r)
    r=run('--url',A,'--goal','then crop it','--','bash','-c',X+' tell note "two of three worked"; '+X+' tell done "good enough"; sleep 977'); ok('tell: note, done, goal comes back',r[0]==0 and 'two of three' in r[2] and 'good enough' in r[2] and 'then crop it' in r[2] and r[3]<12,r)
    r=run('--url',A,'--','bash','-c',X+' tell fail "no input image"; sleep 988'); ok('tell fail: 76 with the reason',r[0]==76 and 'no input image' in r[2],r)
    r=run('--url',A,'--ttl','3','--','bash','-c',X+' tell extend 20; sleep 5; echo made it'); ok('tell extend: past the first limit',r[0]==0 and 'made it' in r[1],r)
    r=run('--url',A,'--','bash','-c','kill %d'%srv[0].pid); ok('server gone: says so, no hang',r[0]==0 and 'gone' in r[2] and nolease(),r)
def part4():
    """services: systemd-run and systemctl start put them outside the job's scope"""
    U='xl-svc-%d'%os.getpid(); up=lambda u=U: subprocess.run(['systemctl','--user','is-active','-q',u]).returncode==0; SR='systemd-run --user --quiet --collect --unit='+U
    r=run('--url',A,'--','bash','-c',SR+' sleep 611'); ok('service: stopped with the frame, and named',r[0]==0 and not up() and 'stopping the service the job started: '+U in r[2] and st(A)[:2]==(True,False),r)
    with open('up.sh','w') as f: f.write('#!/bin/bash\nexec '+SR+' python3 -m http.server 8%s78 --bind 127.0.0.1\n'%N)
    os.chmod('up.sh',0o755); r=run('--url',A,'--','bash','-c','./up.sh; echo ready'); ok('service: started by a script of the job, a server',r[0]==0 and not up() and U in r[2],r)
    F=D0+'/xl-svc-done'; r=run('--url',A,'--','bash','-c',SR+' bash -c "timeout 7 sh -c \'while :; do :; done\'; touch '+F+'"'); ok('service: one that works may finish before the model is back',r[0]==0 and os.path.exists(F) and not up(),r)
    r=run('--url',A,'--leave','--','bash','-c',SR+' sleep 612'); ok('service: --leave keeps one that is off the cards',r[0]==0 and up(),r); subprocess.run(['systemctl','--user','stop',U])
    V=U+'-other'; p=subprocess.Popen([X,'--url',A,'--','sleep','3'],stderr=subprocess.PIPE,text=True); time.sleep(1.5); subprocess.run(['systemd-run','--user','--quiet','--collect','--unit='+V,'sleep','613']); e=p.communicate()[1]; ok("service: somebody else's, started meanwhile, is left alone",up(V) and V not in e,e); subprocess.run(['systemctl','--user','stop',V])
    r=run('--url',A,'--','bash','-c','systemd-run --user --quiet --collect sleep 614'); n=subprocess.run(['pgrep','-f','^/usr/bin/sleep 614$|^sleep 614$'],capture_output=True,text=True).stdout.split(); ok('service: one without a name is found by its program',r[0]==0 and not n,(r,n))
try: (part1,part2,part3,part4)[P-1]()
finally: [s.kill() for s in srv]; os.chdir('/'); shutil.rmtree(W,ignore_errors=True)
print('part %d: '%P+('all passed' if not bad else '%d FAILED'%bad)); sys.exit(bool(bad))
