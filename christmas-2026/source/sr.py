import cv2,numpy as np,onnxruntime as ort,time
im=cv2.imread('notext.png')[:,:,::-1].astype('f4')/255; H,W=im.shape[:2]
s=ort.InferenceSession('models/esr.onnx',providers=['CPUExecutionProvider']); P=12;B=200
x=np.pad(im,((P,P),(P,P),(0,0)),mode='reflect'); out=np.zeros((H*2,W*2,3),'f4'); t=time.time()
for y in range(0,H,B):
    for a in range(0,W,B):
        h,w=min(B,H-y),min(B,W-a); r=s.run(None,{'x':x[y:y+h+2*P,a:a+w+2*P].transpose(2,0,1)[None]})[0][0].transpose(1,2,0)
        out[2*y:2*y+2*h,2*a:2*a+2*w]=cv2.resize(r,((w+2*P)*2,(h+2*P)*2),interpolation=cv2.INTER_AREA)[2*P:2*P+2*h,2*P:2*P+2*w]
    print(y,round(time.time()-t),flush=True)
np.save('sr2.npy',(out[:,:,::-1].clip(0,1)*255).astype('f4')); print('done')
