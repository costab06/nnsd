#!/usr/bin/env python3
"""End-to-end NNSD classification validation; Python standard library only."""
import argparse, csv, hashlib, json, math, random, secrets, socket, struct, time
from collections import Counter, defaultdict
from pathlib import Path

TRAIN, TEST, RUN, STATS, ERROR, FINISHED = 102, 104, 101, 105, 107, 108

def receive(s):
    def exact(n):
        b = bytearray()
        while len(b) < n:
            chunk = s.recv(n-len(b))
            if not chunk: raise EOFError('short NNSD packet')
            b.extend(chunk)
        return bytes(b)
    n, = struct.unpack('!I', exact(4))
    if not 0 < n <= 16*1024*1024: raise ValueError('invalid packet size')
    return json.loads(exact(n))

def send(s, p):
    b = json.dumps(p, allow_nan=False).encode()
    s.sendall(struct.pack('!I', len(b))+b)

def rows(path, header, width, classes=None):
    with path.open(newline='') as f:
        r = csv.reader(f)
        if header: next(r)
        for i, row in enumerate(r, 1):
            if len(row) != width + (classes is not None):
                raise ValueError(f'{path}:{i}: wrong width {len(row)}')
            if classes is not None and row[0] not in [str(j) for j in range(classes)]:
                raise ValueError(f'{path}:{i}: invalid label')
            yield row

def write(path, data):
    with path.open('w', newline='') as f: csv.writer(f, lineterminator='\n').writerows(data)

def fingerprint(row):
    return hashlib.sha256(','.join(row[1:]).encode()).digest()

def split(source, header, width, classes, dest, seed, fraction):
    # Keep identical feature vectors together, including conflicting labels.
    groups = defaultdict(list)
    for row in rows(source, header, width, classes): groups[fingerprint(row)].append(row)
    buckets = defaultdict(list)
    for group in groups.values(): buckets[tuple(sorted(set(r[0] for r in group)))].append(group)
    rng = random.Random(seed); train=[]; val=[]
    for bucket in buckets.values():
        rng.shuffle(bucket)
        target = round(sum(map(len,bucket))*fraction); count=0
        for group in bucket:
            if count < target: val.extend(group); count+=len(group)
            else: train.extend(group)
    rng.shuffle(train); rng.shuffle(val)
    if set(r[0] for r in train) != set(r[0] for r in val) or len(set(r[0] for r in train)) != classes:
        raise ValueError('split missing a class')
    write(dest/'train.csv',train); write(dest/'validation.csv',val)
    return { 'train':dict(Counter(r[0] for r in train)), 'validation':dict(Counter(r[0] for r in val)), 'source_hashes':set(groups) }

def metrics(y,p,k):
    if len(y)!=len(p) or not y: raise ValueError('prediction count mismatch')
    cm=[[0]*k for _ in range(k)]
    for a,b in zip(y,p): cm[a][b]+=1
    div=lambda a,b:a/b if b else 0.0
    recall=[div(cm[i][i],sum(cm[i])) for i in range(k)]
    precision=[div(cm[i][i],sum(r[i] for r in cm)) for i in range(k)]
    f1=[div(2*a*b,a+b) for a,b in zip(precision,recall)]
    result=dict(rows=len(y),accuracy=sum(cm[i][i] for i in range(k))/len(y),balanced_accuracy=sum(recall)/k,macro_f1=sum(f1)/k,precision=precision,recall=recall,f1=f1,confusion_matrix=cm,majority_baseline=max(map(sum,cm))/len(y))
    if k==2:
        (tn,fp),(fn,tp)=cm
        result.update(sensitivity=recall[1],specificity=recall[0],positive_precision=precision[1],positive_f1=f1[1],mcc=div(tp*tn-fp*fn,math.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))))
    return result

class Client:
    def __init__(self,args,folder): self.a=args; self.folder=folder
    def rel(self,p): return '/'+str(p.resolve().relative_to(self.a.root.resolve()))
    def job(self,kind,source,arch,tag,header=False):
        a=self.a; d=self.folder; out=d/(tag+'_output.csv'); netid=secrets.randbelow(1000000000)+100000000
        with socket.socket() as listener:
            listener.bind((a.callback_ip,0)); listener.listen(32)
            packet=dict(packetType=kind,netID=netid,ccode=0,status='',src=a.callback_ip,dest=a.host,neurons=arch+[0]*(8-len(arch)),layers=len(arch),callbackPort=listener.getsockname()[1],infile=self.rel(source),mtxfile=self.rel(d/'model.mtx'),outfile=self.rel(out),stsfile=self.rel(d/(tag+'_stats.csv')),failedfactsfile=self.rel(d/(tag+'_failed.csv')),inputFileHasHeader=int(header),groundTruthFirst=int(kind!=RUN),categoricalOutput=int(getattr(a,'categorical',True)),outputLabelFirst=1,activationFunction=0,learningRate=a.lr,momentum=0.0,trainingSuccessPercentage=a.target,trainingTimeout=a.seconds,useAdam=1,adamBeta1=0.9,adamBeta2=0.999,adamEpsilon=1e-8,dropoutRate=0.0,weightDecay=0.0,nudgeAmount=0.0)
            if kind == TRAIN and not packet['categoricalOutput']:
                packet['outputTolerances'] = [a.output_tolerance] * arch[-1]
            (d/(tag+'_request.json')).write_text(json.dumps(packet,indent=2))
            with socket.create_connection((a.host,a.port),timeout=300) as s:
                send(s,packet); ack=receive(s)
            if ack.get('ccode')!=0: raise RuntimeError(f'{tag} rejected: {ack}')
            deadline=time.monotonic()+a.seconds+600
            with (d/(tag+'_callbacks.jsonl')).open('w') as log:
                while True:
                    listener.settimeout(max(0.001,deadline-time.monotonic()))
                    with listener.accept()[0] as s:
                        s.settimeout(30); p=receive(s); send(s,p)
                    if p.get('netID')!=netid: continue
                    log.write(json.dumps(p)+'\n'); log.flush()
                    print(tag,p.get('packetType'),p.get('numberOfPasses'),p.get('percentFactsCorrect'),flush=True)
                    if p.get('packetType')==ERROR or p.get('ccode',0)!=0: raise RuntimeError(f'{tag} failed: {p}')
                    if p.get('packetType')==FINISHED: break
                    if time.monotonic()>=deadline: raise TimeoutError(tag)
            return out,p

def evaluate(client,source,arch,tag,header=False):
    out,packet=client.job(TEST,source,arch,tag,header)
    y=[]; pred=[]; k=arch[-1] if arch[-1]>1 else 2
    with out.open(newline='') as f:
        reader=csv.reader(f)
        # NNSD writes a header; tolerate headerless output too, but never skip a numeric row.
        first=next(reader,None)
        if first is None: raise ValueError('empty output')
        import itertools
        try: int(first[0]); int(first[1]); data=itertools.chain([first],reader)
        except ValueError: data=reader
        from itertools import zip_longest
        for original, result in zip_longest(rows(source,header,arch[0],k),data):
            if original is None or result is None or len(result)!=arch[0]+2: raise ValueError('output row count/width mismatch')
            p,t=map(int,result[:2]); truth=int(original[0])
            if t!=truth or not 0<=p<k: raise ValueError('output label mismatch')
            if any(not math.isclose(float(x), float(z), rel_tol=1e-6, abs_tol=1e-6) for x,z in zip(original[1:],result[2:])): raise ValueError('output feature mismatch')
            y.append(truth); pred.append(p)
    m=metrics(y,pred,k); m['server_accuracy']=packet.get('percentFactsCorrect')
    if m['server_accuracy'] is not None and abs(m['server_accuracy']-100*m['accuracy'])>0.02: raise ValueError(f'server accuracy disagrees: {m}')
    return m

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('dataset',choices=['mnist','tox21']); p.add_argument('--root',type=Path,default=Path('/opt/neural/data')); p.add_argument('--host',default='127.0.0.1'); p.add_argument('--port',type=int,required=True); p.add_argument('--callback-ip',default='127.0.0.1'); p.add_argument('--endpoint',default='sr_mmp'); p.add_argument('--seconds',type=int,default=600); p.add_argument('--target',type=float,default=None); p.add_argument('--lr',type=float,default=.001); p.add_argument('--seed',type=int,default=42); p.add_argument('--arch',type=lambda s:list(map(int,s.split(',')))); p.add_argument('--prepare-only',action='store_true'); p.add_argument('--final-test',action='store_true',help='evaluate untouched test set after validation; do not tune on it'); p.add_argument('--resume', type=Path,
                   help='reuse an existing trained experiment')
    a=p.parse_args()
    if a.seconds<=0: p.error('seconds must be positive')
    mn=a.dataset=='mnist'; base=a.root/('MNIST' if mn else 'tox21'); name='mnist' if mn else a.endpoint
    if not mn and (not name.replace('_','').isalnum()): p.error('invalid endpoint')
    arch=a.arch or ([784,256,128,10] if mn else [2048,128,32,1]); k=10 if mn else 2
    if not 2<=len(arch)<=8 or min(arch)<=0 or arch[0]!=(784 if mn else 2048) or arch[-1]!=(10 if mn else 1): p.error('invalid architecture')
    a.target=a.target if a.target is not None else (98.0 if mn else 95.0)
    source=base/(name+'_train.csv'); test=base/(name+'_test.csv')
    if a.final_test and not test.is_file(): p.error(f'missing held-out test file: {test}')
    if a.resume:
        if a.prepare_only:
            p.error('--resume and --prepare-only are incompatible')

        d = a.resume.resolve()

        for filename in ('report.json', 'model.mtx',
                         'train.csv', 'validation.csv',
                         'train_callbacks.jsonl'):
            if not (d / filename).is_file():
                p.error(f'missing resume artifact: {d / filename}')

        report = json.loads((d / 'report.json').read_text())

        if report['dataset'] != name:
            p.error('resume dataset mismatch')

        arch = report['architecture']

        if a.arch is not None and a.arch != arch:
            p.error('resume architecture mismatch')

        a.seed = report['seed']
        a.seconds = report['training_seconds']
        a.target = report['target']
        a.lr = report['learning_rate']

        packets = [
            json.loads(line)
            for line in
            (d / 'train_callbacks.jsonl').read_text().splitlines()
        ]

        if not packets or packets[-1].get('packetType') != FINISHED:
            p.error('original training did not complete')

        if packets[-1].get('ccode', 0) != 0:
            p.error('original training failed')

        report['training_completion'] = packets[-1]

        # Preserve previous evaluation artifacts.
        import shutil

        archive = d / 'evaluation_history' / (
            time.strftime('%Y%m%d_%H%M%S') +
            '_' + secrets.token_hex(3)
        )
        archive.mkdir(parents=True)

        shutil.copy2(d / 'report.json', archive / 'report.json')

        for tag in ('validation', 'test', 'run'):
            for artifact in d.glob(tag + '_*'):
                if artifact.is_file():
                    artifact.rename(archive / artifact.name)

        for key in ('validation', 'test',
                    'test_feature_overlap_rows',
                    'unlabeled_run_rows'):
            report.pop(key, None)

        hashes = set()

        if a.final_test:
            for partition in ('train.csv', 'validation.csv'):
                hashes.update(
                    fingerprint(r)
                    for r in rows(d / partition, False, arch[0], k)
                )

        print('Previous evaluation archived:', archive, flush=True)
        print('Resuming trained model:', d / 'model.mtx', flush=True)

    else:
        d = base / 'validation_runs' / (
            name + '_' + time.strftime('%Y%m%d_%H%M%S') +
            '_' + secrets.token_hex(3)
        )
        d.mkdir(parents=True)

        info = split(source, mn, arch[0], k, d, a.seed,
                     1/6 if mn else .2)
        hashes = info.pop('source_hashes')

        report = dict(
            dataset=name, architecture=arch, seed=a.seed,
            training_seconds=a.seconds, target=a.target,
            learning_rate=a.lr, split=info
        )

    def save():
        (d / 'report.json').write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2), flush=True)

    save()
    print('Artifacts:', d, flush=True)

    if a.prepare_only:
        return

    c = Client(a, d)

    if not a.resume:
        _, packet = c.job(TRAIN, d / 'train.csv', arch, 'train')
        report['training_completion'] = packet
        save()

    report['validation']=evaluate(c,d/'validation.csv',arch,'validation'); save()
    if a.final_test:
        report['test_feature_overlap_rows']=sum(fingerprint(r) in hashes for r in rows(test,mn,arch[0],k))
        report['test']=evaluate(c,test,arch,'test',header=mn); save()
    if mn:
        run=base/'mnist_run.csv'; out,_=c.job(RUN,run,arch,'run',True)
        with out.open(newline='') as f:
            reader=csv.reader(f); first=next(reader); import itertools
            try: int(first[0]); data=itertools.chain([first],reader)
            except ValueError: data=reader
            from itertools import zip_longest
            count=0
            for original,result in zip_longest(rows(run,True,784),data):
                if original is None or result is None or len(result)!=785 or not 0<=int(result[0])<10: raise ValueError('invalid RUN output')
                if any(not math.isclose(float(x), float(z), rel_tol=1e-6, abs_tol=1e-6) for x,z in zip(original,result[1:])): raise ValueError('RUN feature mismatch')
                count+=1
            report['unlabeled_run_rows']=count
        save()
if __name__=='__main__': main()
