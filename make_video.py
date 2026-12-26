# Needs: pip install numpy opencv-python, plus ffmpeg. Build black_hole_video.so first.
# Test one frame: python3 make_video.py test 0   Full video: python3 make_video.py full
import ctypes as C,numpy as np,cv2,sys,time,subprocess,os
W,H,S=1920,1080,2; F=int(os.environ.get('F',300)); TURNS=2.0; EX=.62
l=C.CDLL('./black_hole_video.so'); fp=np.ctypeslib.ndpointer(np.float32); up=np.ctypeslib.ndpointer(np.uint8); f=C.c_float
l.setup.restype=C.c_double; l.setup.argtypes=[C.c_int]*3+[f]*6; l.frame.argtypes=[f,f,fp]; l.tone.argtypes=[fp,fp,f,C.c_uint32,up]
t=time.time(); n=l.setup(W,H,S,8,-11,40,40,0,-.02); print('samples M',n/1e6,'setup',time.time()-t,flush=True)
im=np.zeros((H,W,3),np.float32); o=np.zeros((H,W,3),np.uint8)
def draw(i):
    l.frame(i/F,TURNS,im); s=cv2.resize(im,(W//4,H//4),interpolation=cv2.INTER_AREA); b=np.zeros_like(s)
    for sg,w in((.0012,.10),(.005,.06),(.016,.035),(.05,.02)): b+=w*cv2.GaussianBlur(s,(0,0),sg*W/4)
    l.tone(im,cv2.resize(b,(W,H),interpolation=cv2.INTER_LINEAR),EX,i+1,o); return o
if sys.argv[1]=='test':
    for i in map(int,sys.argv[2:]):
        t=time.time(); draw(i); print(i,time.time()-t,flush=True); cv2.imwrite(f't{i}.png',o[...,::-1])
else:
    p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','30','-i','-','-vf','scale=out_color_matrix=bt709:out_range=tv','-c:v','libx264','-crf','17','-preset','fast','-pix_fmt','yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-movflags','+faststart','tmp.mp4'],stdin=subprocess.PIPE)
    for i in range(F):
        p.stdin.write(draw(i).tobytes())
        if i%20==0: print(i,round(time.time()-t),flush=True)
    p.stdin.close()
    if p.wait()==0: os.rename('tmp.mp4','black-hole-loop.mp4'); print('DONE',flush=True)
