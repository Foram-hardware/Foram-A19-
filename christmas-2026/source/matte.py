import sys,numpy as np,cv2,onnxruntime as ort
im=cv2.imread('notext.png',1)

m=sys.argv[1]
o=ort.SessionOptions(); o.intra_op_num_threads=int(sys.argv[2])
s=ort.InferenceSession(f'models/{m}.onnx',o,providers=['CPUExecutionProvider'])
x=cv2.resize(im,(1024,1024),interpolation=cv2.INTER_AREA)[:,:,::-1].astype('f4')/255
x=(x-[.485,.456,.406])/[.229,.224,.225] if m=='birefnet' else x-.5
y=s.run(None,{s.get_inputs()[0].name:x.transpose(2,0,1)[None].astype('f4')})[0].squeeze()
y=1/(1+np.exp(-y)) if m=='birefnet' else (y-y.min())/(y.max()-y.min())
y=cv2.resize(y,(1194,1600),interpolation=cv2.INTER_CUBIC).clip(0,1)
cv2.imwrite(f'mask_{m}.png',(y*255).astype('u1'))
g=np.full_like(im,(0,200,0)); a=y[...,None]
cv2.imwrite(f'cut_{m}.jpg',cv2.resize((im*a+g*(1-a)).astype('u1'),None,fx=.6,fy=.6))
