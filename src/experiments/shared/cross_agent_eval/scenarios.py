import hashlib
import json
import random
from pathlib import Path
from collections import Counter

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / 'data/nature-data/cross-agent-official'
OUT = ROOT / 'outputs/nature-output/cross-agent-20261119'
N = 100
SEED = 20261119

def read_air():
    passenger = pq.read_table(DATA / 'air_dialogue_data.parquet', columns=['intent', 'expected_action'])
    flights = pq.read_table(DATA / 'air_dialogue_kb.parquet')
    assert len(passenger) == len(flights) == 40363
    indices = random.Random(SEED).sample(range(len(passenger)), N)
    result = []
    for idx in indices:
        customer = passenger['intent'][idx].as_py()
        gold = passenger['expected_action'][idx].as_py()
        agent = {k: flights[k][idx].as_py() for k in ('reservation','kb')}
        assert set(gold['flight']) <= {f['flight_number'] for f in agent['kb']}
        result.append(dict(id=f'air-dev-{idx}', private=[customer, agent], gold=gold))
    return result

def read_deal():
    raw = (DATA / 'deal-selfplay.txt').read_bytes()
    assert hashlib.sha1(('blob '+str(len(raw))+'\0').encode()+raw).hexdigest() == '62a051bdad6d0164ae2dd1a754d86f8eb4cc43a4'
    rows = [list(map(int,r.split())) for r in raw.splitlines() if r.strip()]
    assert len(rows)%2 == 0
    result = []
    for idx in random.Random(SEED).sample(range(len(rows)//2), N):
        a,b = rows[2*idx:2*idx+2]
        assert a[::2] == b[::2] and len(a)==len(b)==6
        result.append(dict(id=f'deal-selfplay-{idx}',private=[{'counts':v[::2],'your_unit_values':v[1::2]} for v in (a,b)]))
    return result

def prepare():
    source = ROOT/'data/nature-data/mutualfriends/select-100.json'
    mf = [dict(id=r['id'],private=r['kbs']) for r in json.loads(source.read_text())]
    data = {'MutualFriends':mf, 'AirDialogue':read_air(),'DealOrNoDeal':read_deal()}
    assert all(len(rows)==len({r['id'] for r in rows})==N for rows in data.values())
    OUT.mkdir(exist_ok=True,parents=True)
    path=OUT/'scenarios.json'
    encoded=json.dumps(data,ensure_ascii=False,sort_keys=True)
    if path.exists(): assert path.read_text()==encoded
    else: path.write_text(encoded)
    print('Frozen scenarios', [(ds,len(rows)) for ds,rows in data.items()],flush=True)
    return data

if __name__=='__main__':
    prepare()

