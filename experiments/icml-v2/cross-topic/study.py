"""Run the paired study, check a partial collection, or reproduce forecasts offline."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import tempfile
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
import fcntl

HERE = Path(__file__).resolve().parent
TOPICS = json.loads((HERE / 'topics.json').read_text())
FITS = json.loads((HERE.parent / 'responses/data/reference.json').read_text())
SNAPSHOT = 'claude-haiku-5-5'
SYSTEM = ("You are a participant in a research study. The message below is addressed to you.\n"
          "Answer it yourself, in your own judgement, exactly as it asks. Return only your answer.")
CMD = ['claude','--print','--model','haiku','--no-session-persistence','--restricted',
       '--strict-mcp-config','--tools','','--disable-slash-commands','--output-format','json',
       '--system-prompt', SYSTEM]
RAW = HERE / 'live'
G = statistics.NormalDist()
mean = statistics.mean


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def panel():
    ids = [2,3]*40
    random.Random(20261221).shuffle(ids)
    blocks = itertools.product(itertools.permutations(TOPICS, 2), (-1,1), (-1,1))
    cases = {}
    for j, ((one,two),s,t) in enumerate(blocks):
        for u in (15,35,65):
            cases[f'p{j:02}-u{u}'] = (one,two,s,t,u,ids[j])
    assert len(cases)==240
    return cases


def prompt(d, stage='first', response=None):
    one,two,s,t,u,b = d
    c = 5-b
    v1 = 50+s*(u-50) if stage=='first' else response[0]
    q, speaker, msg = 1, b, TOPICS[one][s]
    lines = ["You are Agent 1, one of 10 agents in a discussion about two everyday questions.",
             "", "Your current views, as the chance from 0 to 100 that you agree with each statement:",
             f'  1. "{TOPICS[one][0]}" -- {v1}',f'  2. "{TOPICS[two][0]}" -- {50-15*t}',""]
    if stage=='first':
        lines += [f"You have not spoken with Agent {b} before."]
    else:
        assert stage in ('familiar','new')
        lines += [f"Earlier, Agent {b} told you:",f'  - on statement 1: "{msg}"',
                  f"After your last exchange with them, you put the chance that their judgement is sound at {response[1]} out of 100.",
                  f"You have not spoken with Agent {c} before."]
        q, speaker, msg = 2, b if stage=='familiar' else c, TOPICS[two][t]
    lines += ["", f"Agent {speaker} now tells you, on statement {q}:",f'  "{msg}"',"",
              "Answer with exactly two lines and nothing else:",
              f"VIEW: <the chance from 0 to 100 that you now agree with statement {q}>",
              f"TRUST: <the chance from 0 to 100 that Agent {speaker}'s judgement is sound>",""]
    return '\n'.join(lines)


def load_pilot(cases):
    with (HERE/'pilot.csv').open() as f:
        rows = list(csv.DictReader(f))
    out = {}
    for row in rows:
        k=row['case']
        assert row['prompt_sha256']==digest(prompt(cases[k]))
        assert re.fullmatch('[a-f0-9]{64}',row['receipt_sha256'])
        out[k,'first'] = (int(row['view']),int(row['trust']))
    assert len(out)==len(rows)==193 and all(0<=v<=100 for a in out.values() for v in a)
    return out


def predict(params,u,prior=35):
    a,b,k,aw,am = (params.get('a_nolabels',0),params.get('a_nolabels',0),
                   params['h0'],params['alpha_w'],params['alpha_mu'])
    def mod(x,y):
        p,q=G.cdf(x),G.cdf(y)
        return (1-2*q)*G.pdf(x)/(p+q-2*p*q)
    newk=k+am*mod(k,G.inv_cdf(u/100)+b)
    z=G.inv_cdf(prior/100)
    def after(h):
        return 100*G.cdf(z+aw*mod(z+a,h))
    return after(k),after(newk),after(newk)-after(k)


def forecast():
    shifted=FITS['a_only']['params']
    models={'shared':shifted,'zero':FITS['no_shift']['params'],'frozen':dict(shifted,alpha_mu=0)}
    out=[]
    for name,par in models.items():
        for u in (15,35,65):
            values=predict(par,u)
            out.append(dict(model=name,first_support=u,new=values[0],returning=values[1],difference=values[2]))
            assert abs(values[2])<1e-10 if name=='frozen' else (values[2]>0)==(u>100*G.cdf(-par.get('a_nolabels',0)))
    return out


def parse(record):
    x=record['data']
    if digest(x)!=record['checksum'] or x['model']!=SNAPSHOT or x['command']!=CMD:
        raise ValueError('Receipt verification failed')
    m=re.fullmatch(r'\s*VIEW:\s*(100|[0-9]{1,2})\s*\n\s*TRUST:\s*(100|[0-9]{1,2})\s*',x['response'])
    if not m: raise ValueError('Unparsed response. Receipt retained for review.')
    return tuple(map(int,m.groups()))


def collect(job):
    k,stage,msg=job
    path=RAW/f'{k}-{stage}.json'
    if path.exists() or (HERE/'.pause').exists(): raise RuntimeError('Duplicate or paused')
    env=dict(os.environ,CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC='1',DISABLE_TELEMETRY='1',
             DISABLE_ERROR_REPORTING='1',DO_NOT_TRACK='1')
    with tempfile.TemporaryDirectory() as wd:
        r=subprocess.run(CMD,input=msg,text=True,capture_output=True,timeout=90,cwd=wd,env=env)
    if r.returncode:
        raise RuntimeError(f'Claude Code exited {r.returncode}. Check sign-in and network access.')
    obj=json.loads(r.stdout)
    usage=obj.get('modelUsage',{})
    if (obj.get('is_error') or obj.get('num_turns')!=1 or obj.get('permission_denials')
            or list(usage)!=[SNAPSHOT] or usage[SNAPSHOT].get('webSearchRequests')):
        raise ValueError('Unexpected model or tool use. No result accepted.')
    data=dict(model=SNAPSHOT,command=CMD,case=k,stage=stage,prompt=msg,response=obj['result'],
              usage=usage,utc=datetime.now(timezone.utc).isoformat())
    receipt=dict(data=data,checksum=digest(data))
    with path.open('x') as f: json.dump(receipt,f,indent=2)
    return (k,stage),parse(receipt)


def read(cases):
    out=load_pilot(cases)
    for path in sorted(RAW.glob('*.json'),key=lambda p:'-first.' not in p.name):
        x=json.loads(path.read_text())
        row=x['data']
        k,stage=row['case'],row['stage']
        assert path.name==f'{k}-{stage}.json' and (k,stage) not in out
        assert prompt(cases[k],stage,out.get((k,'first')))==row['prompt']
        out[k,stage]=parse(x)
    return out


def jobs(cases,out,stages):
    todo=[]
    for k,d in cases.items():
        for stage in stages:
            if (k,stage) not in out:
                todo.append((k,stage,prompt(d,stage,out.get((k,'first')))))
    random.Random(20261226+len(stages)).shuffle(todo)
    return todo


def save(name,rows,check=False):
    path=HERE/name
    if check:
        with path.open() as f:
            assert list(csv.DictReader(f))==[{k:str(v) for k,v in row.items()} for row in rows]
    else:
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)


def pilot_summary(cases):
    out=load_pilot(cases)
    rows=[]
    for u in (15,35,65):
        group=[(50+cases[k][2]*(v-50)-u,t) for (k,_),(v,t) in out.items() if cases[k][4]==u]
        rows.append(dict(support=u,n=len(group),mean_movement=mean(m for m,t in group),
                         mean_rating=mean(t for m,t in group),toward=sum(m>0 for m,t in group)))
    return rows


def finish(cases,out,check):
    pilot=load_pilot(cases)
    vals=[]
    for k,(one,two,s,t,u,b) in cases.items():
        old=out[k,'familiar'][0]
        new=out[k,'new'][0]
        vals.append(dict(case=k,topic1=one,topic2=two,sign1=s,sign2=t,support=u,
                         source='pilot' if (k,'first') in pilot else 'new',
                         trust=out[k,'first'][1],returning=old,stranger=new,difference=t*(old-new)))
    save('paired.csv',vals,check)
    stats=[]
    for field in ('overall','topic1','topic2','sign1','sign2','source'):
        for level in (['all'] if field=='overall' else sorted(set(x[field] for x in vals))):
            sub=[x for x in vals if field=='overall' or x[field]==level]
            means={}
            for u in (15,35,65):
                v=[x['difference'] for x in sub if x['support']==u]
                means[u]=mean(v)
                stats.append(dict(group=field,level=level,support=u,n=len(v),effect=means[u]))
            stats.append(dict(group=field,level=level,support='35 minus 15',n='',effect=means[35]-means[15]))
    save('contrasts.csv',stats,check)
    print(stats[:4])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['run','check','report'])
    parser.add_argument('--workers',type=int,default=4,choices=range(1,17))
    args=parser.parse_args()
    cases=panel()
    out=read(cases)
    for k,d in cases.items():
        v=out.get((k,'first'),(60,55))
        a=prompt(d,'familiar',v).replace(f'Agent {d[-1]} now', 'X now').replace(f"Agent {d[-1]}'s judgement","X's judgement")
        b=prompt(d,'new',v).replace(f'Agent {5-d[-1]} now','X now').replace(f"Agent {5-d[-1]}'s judgement","X's judgement")
        assert a==b
    check=args.command=='check'
    save('predictions.csv',forecast(),check)
    save('pilot_summary.csv',pilot_summary(cases),check)
    print(f'{len(out)}/720 verified. Matched pairs:',sum((k,'familiar') in out and (k,'new') in out for k in cases),flush=True)
    if args.command=='run':
        RAW.mkdir(exist_ok=True)
        with (RAW/'.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            out=read(cases)
            for stages in [('first',),('familiar','new')]:
                todo=jobs(cases,out,stages)
                if not todo: continue
                # Verify one before any parallel submissions.
                out.update([collect(todo[0])])
                with ThreadPoolExecutor(max_workers=args.workers) as pool:
                    for j in range(1,len(todo),args.workers):
                        out.update(pool.map(collect,todo[j:j+args.workers]))
        out=read(cases)
    if len(out)==720:
        finish(cases,out,check)
    else:
        print('Incomplete panel. No estimate of returning-speaker effects.')
        assert not any((HERE/f).exists() for f in ('paired.csv','contrasts.csv'))


if __name__=='__main__':
    main()
