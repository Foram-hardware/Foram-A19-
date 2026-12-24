# weights -> ONNX without executing the pickle: only tensor rebuilds are allowed
import zipfile,pickle,collections,numpy as np,onnx
from onnx import helper as h,numpy_helper as nh,TensorProto as T
z=zipfile.ZipFile('models/esr.pth'); root=z.namelist()[0].split('/')[0]
class U(pickle.Unpickler):
    def find_class(s,m,n):
        if n=='OrderedDict': return collections.OrderedDict
        if n=='_rebuild_tensor_v2': return lambda st,off,size,stride,*a: st[off:off+int(np.prod(size))].reshape(size)
        if n=='FloatStorage': return 'f4'
        raise pickle.UnpicklingError(m+'.'+n)
    def persistent_load(s,p): return np.frombuffer(z.read(f'{root}/data/{p[2]}'),'<f4')
d=U(z.open(f'{root}/data.pkl')).load(); d=d.get('params_ema',d.get('params',d)); print(len(d))
N=[];I=[nh.from_array(np.array(.2,'f4'),'k2'),nh.from_array(np.array([1,1,2,2],'f4'),'sc')]; c=[0]
def nm(): c[0]+=1; return f'v{c[0]}'
def conv(x,k):
    for s in('weight','bias'): I.append(nh.from_array(d[f'{k}.{s}'].copy(),f'{k}.{s}'))
    o=nm(); N.append(h.make_node('Conv',[x,k+'.weight',k+'.bias'],[o],pads=[1]*4,kernel_shape=[3,3])); return o
def op(t,xs,**a): o=nm(); N.append(h.make_node(t,xs,[o],**a)); return o
lr=lambda x:op('LeakyRelu',[x],alpha=.2)
f0=conv('x','conv_first'); f=f0
for b in range(23):
    r=f
    for q in(1,2,3):
        xs=[f]
        for i in(1,2,3,4,5):
            o=conv(op('Concat',xs,axis=1) if len(xs)>1 else f,f'body.{b}.rdb{q}.conv{i}'); 
            if i<5: xs.append(lr(o))
        f=op('Add',[f,op('Mul',[o,'k2'])])
    f=op('Add',[r,op('Mul',[f,'k2'])])
f=op('Add',[f0,conv(f,'conv_body')])
for k in('conv_up1','conv_up2'): f=lr(conv(op('Resize',[f,'','sc'],mode='nearest',nearest_mode='floor',coordinate_transformation_mode='asymmetric'),k))
f=conv(lr(conv(f,'conv_hr')),'conv_last'); N[-1].output[0]='y'
g=h.make_graph(N,'e',[h.make_tensor_value_info('x',T.FLOAT,[1,3,None,None])],[h.make_tensor_value_info('y',T.FLOAT,[1,3,None,None])],I)
m=h.make_model(g,opset_imports=[h.make_opsetid('',13)]); m.ir_version=8; onnx.save(m,'models/esr.onnx')
