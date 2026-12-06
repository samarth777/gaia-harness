"""Exercise every shipped task's tool service, oracle analysis and verifier using Unix sockets."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import socket
import tempfile
from threading import Thread

from grade import verify
from reference import interpret
from server import open_server
from tools_gaia import TOOLS

ROOT=Path(__file__).resolve().parent.parent
def test_one(row):
    folder=ROOT/"tasks"/row["task"]
    family=row["family"]
    with tempfile.TemporaryDirectory(prefix="gh",dir="/tmp") as tmp:
        tmp=Path(tmp); address=str(tmp/"sock"); log=tmp/"audit"; out=tmp/"answer"
        tools=TOOLS[family]
        with open_server(folder/"environment/packet.json",address,log) as service:
            def responses():
                for _ in tools:service.handle_request()
            worker=Thread(target=responses,daemon=True);worker.start()
            events=[]
            for tool in tools:
                with socket.socket(socket.AF_UNIX) as s:
                    s.settimeout(30);s.connect(address);s.sendall((tool+"\n").encode())
                    with s.makefile("r") as f:events.append(json.load(f))
            worker.join(30)
            assert not worker.is_alive()
        fields,decision=interpret(family,{e["tool"]:e["result"] for e in events})
        answer={"results":fields,"decision":decision,"evidence":[e["evidence_id"] for e in events]}
        def check(value):
            out.write_text(json.dumps(value))
            return verify(folder/"tests/key.json",out,log)
        assert check(answer)==1,row
        assert check(dict(answer,evidence=["invented"]))==0,row
        assert check(dict(answer,evidence=[]))==0,row
        assert check(dict(answer,results={k:-1e28 for k in fields},decision="incorrect"))==0,row
        assert check(dict(answer,decision="incorrect"))==.75,row
        assert check({})==0,row
    return decision

if __name__=="__main__":
    rows=list(map(json.loads,(ROOT/'manifest.jsonl').read_text().splitlines()))
    assert len(rows)==len({r['source_id'] for r in rows})==len({r['task'] for r in rows})==2000
    assert all(i==250 for i in Counter(r['family'] for r in rows).values())
    train={r['task'] for r in rows if r['split']=='train'}
    hold={r['task'] for r in rows if r['split']=='holdout'}
    assert len(train)==1800 and len(hold)==200 and not train&hold
    with ThreadPoolExecutor(4) as pool: decisions=list(pool.map(test_one,rows))
    result={'tasks':len(rows),'distinct_source_ids':len(rows),'families':dict(Counter(r['family'] for r in rows)),
            'train':len(train),'holdout':len(hold),'native_oracle_full_credit':len(decisions),
            'wrong_answer_zero':len(decisions),'missing_evidence_zero':len(decisions),
            'forged_evidence_zero':len(decisions),'wrong_decision_partial':len(decisions),
            'invalid_schema_zero':len(decisions),'decisions':dict(Counter(decisions))}
    (ROOT/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
