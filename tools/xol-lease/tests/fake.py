"""fake.py PORT KIND: a Xolotl server without a model; GET /log lists the control calls; busy until /tmp-free file says so"""
import sys,json,time,threading
from http.server import *
port,kind=int(sys.argv[1]),sys.argv[2]; S=dict(loaded=True,paused=False,busy=0,log=[])
class H(BaseHTTPRequestHandler):
    def j(s,c,o):
        b=json.dumps(o).encode(); s.send_response(c); s.send_header('Content-Type','application/json'); s.send_header('Content-Length',str(len(b))); s.end_headers(); s.wfile.write(b)
    def log_message(s,*a): pass
    def do_GET(s):
        if s.path=='/health': return s.j(200,dict(status='ok',model='fake-'+kind,loaded=S['loaded'],loading=False,service={'ada':'xolotl','strata':'strata'}[kind]))
        if s.path=='/log': return s.j(200,dict(log=S['log'],loaded=S['loaded'],paused=S['paused']))
        if s.path.startswith('/busy/'): S['busy']=time.time()+float(s.path[6:]); return s.j(200,{})
        s.j(404,{})
    def do_POST(s):
        n=int(s.headers.get('Content-Length') or 0); r=json.loads(s.rfile.read(n) or b'{}'); p=s.path.split('?')[0]; S['log'].append(p); b=time.time()<S['busy']
        if kind=='ada':
            if p=='/pause': S['paused']=True; u='busy' if b else ('unloaded' if S['loaded'] else 'not loaded'); S['loaded']=S['loaded'] and b; return s.j(200,{'status':'paused','unload':u})
            if p=='/unload':
                if b: return s.j(409,{'status':'busy'})
                r='unloaded' if S['loaded'] else 'not loaded'; S['loaded']=False; return s.j(200,{'status':r})
            if p=='/wake':
                if b: return s.j(409,{'status':'busy'})
                S['paused']=False; return s.j(200,{'status':'awake'})
            if p=='/load':
                if S['paused']: return s.j(503,{'error':{'message':'paused'}})
                time.sleep(.5); S['loaded']=True; return s.j(200,{'status':'loaded'})
        else:
            if p=='/sleep': return s.j(501,{'status':'unsupported'})
            if p=='/unload': r='busy' if b else 'unloaded'; S['loaded']=b and S['loaded']; return s.j(409 if b else 200,{'status':r})
            if p in('/load','/wake'): S['loaded']=True; return s.j(200,{'status':'loaded'})
        if p=='/v1/messages': return s.j(503 if S['paused'] else 200,{})
        s.j(404,{})
ThreadingHTTPServer(('127.0.0.1',port),H).serve_forever()
