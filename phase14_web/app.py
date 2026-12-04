from flask import Flask, request, jsonify, send_file, render_template
from pathlib import Path
import threading, uuid, os, secrets
import engine
from result_summary import final_result
app=Flask(__name__)
app.config['MAX_CONTENT_LENGTH']=101*1024**2
TOKEN=secrets.token_urlsafe(32)
LOCK=threading.Lock()
@app.after_request
def secure(r):
    r.headers['Cache-Control']='no-store'; r.headers['X-Content-Type-Options']='nosniff'; r.headers['X-Frame-Options']='DENY'; r.headers['Referrer-Policy']='no-referrer'; return r
@app.get('/')
def home(): return render_template('index.html',token=TOKEN)
@app.post('/api/analyze')
def analyze():
    if request.headers.get('X-Local-Token')!=TOKEN: return jsonify(error='Invalid local session'),403
    f=request.files.get('audio')
    if request.form.get('approved')!='yes' or not f or Path(f.filename).suffix.lower() not in {'.wav','.mp3','.m4a'}: return jsonify(error='Choose an approved WAV, MP3 or M4A demo.'),400
    if not LOCK.acquire(blocking=False): return jsonify(error='Another analysis is running.'),409
    p=None
    try:
        engine.INBOX.mkdir(parents=True,exist_ok=True,mode=0o700)
        engine.require(engine.INBOX.resolve()==engine.INBOX.absolute(),'Unsafe inbox')
        p=engine.INBOX/(uuid.uuid4().hex+Path(f.filename).suffix.lower())
        with os.fdopen(os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'wb') as out: f.save(out)
        report=engine.predict_file(p.name,approved_demo=True); folder=engine.export_report(report)
        return jsonify(report=report,id=folder.name,final_result=final_result(report))
    except Exception as e:
        print('Analysis failed:',type(e).__name__)
        return jsonify(error=str(e) if isinstance(e,ValueError) else 'Analysis failed. Check local model cache, FFmpeg and dependencies in Terminal.'),422
    finally:
        if p is not None: p.unlink(missing_ok=True)
        LOCK.release()
@app.get('/api/report/<rid>/<fmt>')
def download(rid,fmt):
    if request.headers.get('X-Local-Token')!=TOKEN: return '',403
    if len(rid)!=32 or any(c not in '0123456789abcdef' for c in rid) or fmt not in ('json','html'): return '',404
    p=engine.OUT/rid/f'review.{fmt}'
    if not p.is_file() or p.resolve()!=p.absolute(): return '',404
    return send_file(p,as_attachment=True,download_name=f'dual-asr-review.{fmt}')
if __name__=='__main__': app.run(host='127.0.0.1',port=5050,debug=False,threaded=True)
