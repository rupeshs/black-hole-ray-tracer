# Adds glow, adjusts brightness and saves a PNG. Needs: pip install numpy opencv-python
import numpy as np,cv2,sys
f,W,H,out,ex=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4],float(sys.argv[5])
im=np.fromfile(f,np.float32).reshape(H,W,3)*ex
s=cv2.resize(im,(W//4,H//4),interpolation=cv2.INTER_AREA)
b=np.zeros_like(s)
for sg,w in((.0012,.10),(.005,.06),(.016,.035),(.05,.02)): b+=w*cv2.GaussianBlur(s,(0,0),sg*W/4)
im=im*.86+cv2.resize(b,(W,H),interpolation=cv2.INTER_CUBIC)
# filmic (ACES fit, Hill) keeps highlights rolling to white
A=np.array([[.59719,.35458,.04823],[.076,.90834,.01566],[.0284,.13383,.83777]],np.float32)
B=np.array([[1.60475,-.53108,-.07367],[-.10208,1.10813,-.00605],[-.00327,-.07276,1.07602]],np.float32)
v=im@A.T; v=(v*(v+.0245786)-.000090537)/(v*(.983729*v+.432951)+.238081); v=np.clip(v@B.T,0,1)
v=np.where(v<.0031308,12.92*v,1.055*np.power(v,1/2.4)-.055)
v+=np.random.default_rng(1).normal(0,.0045,(H,W,1)).astype(np.float32)
cv2.imwrite(out,(np.clip(v,0,1)*255+.5).astype(np.uint8)[...,::-1])
