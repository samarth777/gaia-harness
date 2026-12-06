"""One independent tool-use episode per worked Gaia demo case."""
import ast
from concurrent.futures import ThreadPoolExecutor
import getpass
import json
import math
import operator
import os
from pathlib import Path
import socket
import sys
import tempfile
from threading import Thread
import time

import requests

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "gaia-harbor-2000"
sys.path.insert(0, str(BASE / "implementation"))
from server import open_server
from grade import verify

MODEL = "thinkingmachines/inkling-2-mini"
CASES = ["gaia-4ee98d01c68296", "gaia-047ba7d1e105cf", "gaia-001a8cbc6d6613",
         "gaia-00001fe814ebd0", "gaia-419c837f285fc9"]
SYSTEM = """Solve the user task using the Gaia tool. Call inspect_case first. You may use the calculator for arithmetic (Python ** for powers, sqrt, log, exp, abs, pi). When finished, return only the JSON object that should be written to /work/answer.json. The driver will save your final message to that file. No verifier feedback is available."""
def tool(name, description, field):
    return {"type":"function","function":{"name":name,"description":description,
            "parameters":{"type":"object","properties":{field:{"type":"string"}},"required":[field]}}}

TOOLS = [tool("gaia","Execute gaia OPERATION in the task's local harness. Supply only the operation name.","operation"),
         tool("calculator","Evaluate one numerical arithmetic expression.","expression")]

EXTRA_CALCULATOR_FUNCTIONS = {}

def calculate(expression):
    ops={ast.Add:operator.add,ast.Sub:operator.sub,ast.Div:operator.truediv,
         ast.Mult:operator.mul,ast.Pow:math.pow}
    funcs={"abs":abs,"sqrt":math.sqrt,"log":math.log,"exp":math.exp, **EXTRA_CALCULATOR_FUNCTIONS}
    def value(n):
        if isinstance(n,ast.Constant) and type(n.value) in (float,int):
            return float(n.value)
        if isinstance(n,ast.Name) and n.id=="pi":
            return math.pi
        if isinstance(n,ast.UnaryOp) and isinstance(n.op,(ast.UAdd,ast.USub)):
            return value(n.operand)*(-1 if isinstance(n.op,ast.USub) else 1)
        if isinstance(n,ast.BinOp) and type(n.op) in ops:
            return ops[type(n.op)](value(n.left),value(n.right))
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in funcs and len(n.args)==1 and not n.keywords:
            return funcs[n.func.id](value(n.args[0]))
        raise ValueError("Unsupported calculator syntax")
    if len(expression)>1200:
        raise ValueError("Expression too long")
    result=value(ast.parse(expression,mode="eval").body)
    if not math.isfinite(result):raise ValueError("Non-finite result")
    return result

def run(case):
    task=BASE/"tasks"/case
    out=RUN/case
    out.mkdir()
    messages=[{"role":"system","content":SYSTEM},{"role":"user","content":(task/"instruction.md").read_text()}]
    trace=[]
    status="turn_limit"
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        addr=tmp+"/gaia.sock"
        with open_server(task/"environment/packet.json",addr,out/"events.jsonl") as service:
            worker=Thread(target=service.serve_forever,daemon=True)
            worker.start()
            try:
                for turn in range(20):
                    payload={"model":MODEL,"messages":messages,"tools":TOOLS,"temperature":0,"max_tokens":4096}
                    for attempt in range(3):
                        resp=requests.post("https://openrouter.ai/api/v1/chat/completions",headers={"Authorization":"Bearer "+KEY},json=payload,timeout=180,allow_redirects=False)
                        if resp.status_code not in (429,502,503,504) or attempt==2:break
                        time.sleep(2**attempt)
                    body=resp.json()
                    if not resp.ok or "choices" not in body or body.get("error"):
                        raise RuntimeError(f"OpenRouter {resp.status_code}: {str(body.get('error',{}).get('message','missing completion'))[:240]}")
                    if body.get("model")!=MODEL and not (body.get("model") or "").startswith(MODEL+"-"):
                        raise RuntimeError("Unexpected returned model "+str(body.get("model")))
                    choice=body["choices"][0]
                    msg=choice["message"]
                    calls=msg.get("tool_calls") or []
                    trace.append({"turn":turn+1,"generation":body.get("id"),"model":body["model"],"provider":body.get("provider"),"usage":body.get("usage"),"finish_reason":choice.get("finish_reason"),"tool_calls":calls})
                    if choice.get("finish_reason")=="error":raise RuntimeError("Provider generation error")
                    if not calls:
                        (out/"answer.json").write_text(msg.get("content") or "")
                        status="submitted" if choice.get("finish_reason")=="stop" else str(choice.get("finish_reason"))
                        break
                    messages.append({k:v for k,v in msg.items() if k in ("role","content","tool_calls","reasoning_details")})
                    for c in calls:
                        try:
                            f=c["function"];args=json.loads(f["arguments"])
                            if f["name"]=="gaia":
                                op=args["operation"]
                                if not op.isidentifier() or len(op)>100:raise ValueError("Expected one operation name")
                                with socket.socket(socket.AF_UNIX) as sock:
                                    sock.connect(addr);sock.sendall((op+"\n").encode())
                                    result=json.load(sock.makefile("r"))
                            elif f["name"]=="calculator":result={"value":calculate(args["expression"])}
                            else:raise ValueError("Unknown tool")
                        except (ValueError,KeyError,ArithmeticError,TypeError,SyntaxError) as error:
                            result={"error":str(error)}
                        messages.append({"role":"tool","tool_call_id":c["id"],"content":json.dumps(result)})
                        trace.append({"tool_call_id":c["id"],"result":result})
            except (requests.RequestException,RuntimeError,KeyError,IndexError,ValueError) as error:
                status="infrastructure_error";trace.append({"error":str(error)})
            finally:service.shutdown();worker.join()
    (out/"trajectory.json").write_text(json.dumps(trace,indent=2))
    score=None if status=="infrastructure_error" else verify(task/"tests/key.json",out/"answer.json",out/"events.jsonl")
    result=dict(task=case,status=status,reward=score)
    print(result,flush=True)
    return result

if __name__=="__main__":
    KEY=os.environ.get("OPENROUTER_API_KEY") or getpass.getpass("OpenRouter credential: ")
    RUN=HERE/time.strftime("run-%Y%m%d-%H%M%S")
    RUN.mkdir()
    with ThreadPoolExecutor(5) as pool: results=list(pool.map(run,CASES))
    (RUN/"results.json").write_text(json.dumps({"model":MODEL,"results":results},indent=2))
    print(RUN)
