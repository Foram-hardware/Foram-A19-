import os,subprocess,multiprocessing as mp,render4kd as r
C=48
def job(a):
    out=f'seg/{a:04d}.mkv'
    if os.path.exists(out): return
    p=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s','2160x3840','-r','60','-i','-','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv444p','-c:v','libx264','-crf','8','-preset','ultrafast','-threads','1',out+'.part.mkv'],stdin=subprocess.PIPE)
    for i in range(a,a+C): p.stdin.write(r.frame(i).tobytes())
    p.stdin.close(); assert p.wait()==0; os.rename(out+'.part.mkv',out); print('ok',a,flush=True)
if __name__=='__main__':
    os.makedirs('seg',exist_ok=True)
    with mp.get_context('fork').Pool(4) as q: q.map(job,range(0,720,C),chunksize=1)
    print('ALL DONE')
