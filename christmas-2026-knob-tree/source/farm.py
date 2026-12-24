import os,subprocess,render as r
from multiprocessing import get_context
C=30
def job(a):
    o=f'seg/{a:04d}.mkv'
    p=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s','1080x1920','-r','60','-i','-','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv444p10le','-c:v','libx264','-crf','4','-preset','ultrafast','-threads','1',o],stdin=subprocess.PIPE)
    for i in range(a,a+C): p.stdin.write(r.frame(i).tobytes())
    p.stdin.close(); assert p.wait()==0
if __name__=='__main__':
    with get_context('fork').Pool(4) as q: q.map(job,range(0,600,C),chunksize=1)
