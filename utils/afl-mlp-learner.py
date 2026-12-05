#!/usr/bin/env python3
"""Single actor learner, or one fenced central learner per cooperative group.

The training network uses ordinary dropout. Export exposes its two scaled masks
as inputs, so actors control independent RNG streams without changing weights.
"""
import csv
import math
import os
import re
import signal
import tempfile
import time
import uuid
from pathlib import Path
import onnx
import redis
import torch
from torch import nn

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

class SeedModel(nn.Module):
    def __init__(self, input_dim=6):
        super().__init__()
        self.fc1=nn.Linear(input_dim,64);self.fc2=nn.Linear(64,32);self.fc3=nn.Linear(32,1)
        self.dropout1=nn.Dropout(.2);self.dropout2=nn.Dropout(.2)
    def forward(self,x):
        x=self.dropout1(torch.relu(self.fc1(x)))
        x=self.dropout2(torch.relu(self.fc2(x)))
        return torch.sigmoid(self.fc3(x))

class MaskedModel(nn.Module):
    def __init__(self, model):
        super().__init__();self.fc1=model.fc1;self.fc2=model.fc2;self.fc3=model.fc3
    def forward(self,x,mask1,mask2):
        x=torch.relu(self.fc1(x))*mask1
        x=torch.relu(self.fc2(x))*mask2
        return torch.sigmoid(self.fc3(x))

def export_model(model,path):
    torch.onnx.export(MaskedModel(model).eval(),(torch.zeros(1,6),torch.ones(1,64),torch.ones(1,32)),
        str(path),dynamo=False,opset_version=18,do_constant_folding=False,
        input_names=['input','mask1','mask2'],output_names=['output'])
    doc=onnx.load(str(path));doc.ir_version=min(doc.ir_version,9)
    onnx.checker.check_model(doc)
    return doc.SerializeToString()

RENEW="if redis.call('GET',KEYS[1])==ARGV[1] then return redis.call('PEXPIRE',KEYS[1],10000) end return 0"
RELEASE="if redis.call('GET',KEYS[1])==ARGV[1] then return redis.call('DEL',KEYS[1]) end return 0"
PUBLISH="if redis.call('GET',KEYS[1])~=ARGV[1] then return 0 end redis.call('MSET',KEYS[2],ARGV[2],KEYS[3],ARGV[3]);return 1"

def main():
    def stop(_signum,_frame):raise SystemExit(0)
    signal.signal(signal.SIGTERM,stop)
    group=os.getenv('AFL_COOP_GROUP')
    prefix=os.getenv('AFL_MLP_PREFIX','')
    if group is not None:
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,80}',group):raise ValueError('Invalid AFL_COOP_GROUP')
        derived=f'mlpaco:{{{group}}}:'
        if prefix and prefix!=derived:raise ValueError('AFL_MLP_PREFIX conflicts with group')
        prefix=derived
    r=redis.Redis(host=os.getenv('AFL_MLP_REDIS_HOST','127.0.0.1'),
        port=int(os.getenv('AFL_MLP_REDIS_PORT',os.getenv('AFL_REDIS_PORT','6379'))),
        socket_timeout=1,socket_connect_timeout=1)
    r.ping();token=uuid.uuid4().hex;lock=prefix+'learner_lease';owned=False
    if group is not None:
        if not r.set(lock,token,nx=True,px=10000):
            print('[Learner] Central learner already active for this group.',flush=True);return 2
        owned=True
    metrics=None
    try:
        if os.getenv('AFL_TORCH_SEED'):torch.manual_seed(int(os.environ['AFL_TORCH_SEED']))
        model=SeedModel();model.train();optimizer=torch.optim.Adam(model.parameters(),lr=.0001)
        criterion=nn.BCELoss();step=0;warmup=int(os.getenv('AFL_LEARNER_WARMUP_STEPS','500'))
        interval=float(os.getenv('AFL_MODEL_EXPORT_SECONDS','60'))
        if warmup<0 or not math.isfinite(interval) or interval<=0:raise ValueError('Invalid training configuration')
        if os.getenv('AFL_LEARNER_METRICS'):
            metrics=open(os.environ['AFL_LEARNER_METRICS'],'w',newline='',buffering=1)
            writer=csv.writer(metrics);writer.writerow(['unix_time','step','samples','positives','loss'])
        last_export=time.monotonic();last_renew=0
        print(f'[Learner] Ready. group={group!r}, prefix={prefix!r}, explicit MC masks, batch<=64',flush=True)
        with tempfile.TemporaryDirectory(prefix='aflpp-mlp-') as temporary:
            path=Path(temporary)/'model.onnx'
            while True:
                try:
                    if owned and time.monotonic()-last_renew>=.5:
                        if not r.eval(RENEW,1,lock,token):raise RuntimeError('Central learner lease lost; refusing publication')
                        last_renew=time.monotonic()
                    pipe=r.pipeline(transaction=False)
                    for _ in range(64):pipe.lpop(prefix+'train_queue')
                    raw=pipe.execute()
                except redis.RedisError as exc:
                    print(f'[Learner] Redis unavailable: {exc}',flush=True);time.sleep(1);continue
                features=[];labels=[]
                for item in raw:
                    if item is None:continue
                    try:
                        a,b=item.decode().split('|');f=list(map(float,a.split(',')));label=float(b)
                        if len(f)!=6 or not all(math.isfinite(x) for x in f) or label not in (0,1):continue
                        features.append(f);labels.append([label])
                    except (ValueError,UnicodeError):continue
                if not features:time.sleep(.01);continue
                optimizer.zero_grad();loss=criterion(model(torch.tensor(features)),torch.tensor(labels,dtype=torch.float32))
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
                loss.backward();optimizer.step();step+=1
                if metrics:writer.writerow([time.time(),step,len(features),sum(x[0] for x in labels),loss.item()])
                if step>=warmup and time.monotonic()-last_export>=interval:
                    body=export_model(model,path);version=f'{token}:{step}'
                    try:
                        if owned:
                            if not r.eval(PUBLISH,3,lock,prefix+'global_model_main',prefix+'global_model_version',token,body,version):
                                raise RuntimeError('Central learner lease expired during export')
                        else:r.mset({prefix+'global_model_main':body,prefix+'global_model_version':version})
                        print(f'[Learner] Published {version}, loss={loss.item():.6f}',flush=True)
                    except redis.RedisError as exc:print(f'[Learner] Publication deferred: {exc}',flush=True)
                    last_export=time.monotonic()
    finally:
        if metrics:metrics.close()
        if owned:
            try:r.eval(RELEASE,1,lock,token)
            except redis.RedisError:pass
    return 0

if __name__=='__main__':raise SystemExit(main())
