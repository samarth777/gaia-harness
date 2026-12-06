"""Fixed-operation local tool service, with a verifier-owned event log."""
import json
import os
import secrets
import socketserver
import sys
from pathlib import Path
from tools_gaia import TOOLS, measure

def open_server(packet_path, socket_path, log_path):
    packet=json.loads(Path(packet_path).read_text())
    cache={}
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            self.connection.settimeout(5)
            tool=self.rfile.readline(128).decode().strip()
            if tool=="list":
                response={"tools":TOOLS[packet["family"]]}
            elif tool in TOOLS[packet["family"]]:
                if tool not in cache:
                    value=measure(packet,tool)
                    record={"tool":tool,"evidence_id":secrets.token_hex(12),"result":value}
                    with open(log_path,"a") as log:
                        log.write(json.dumps(record,allow_nan=False)+"\n")
                    cache[tool]=record
                response=cache[tool]
            else:
                response={"error":"Use gaia list for available operations."}
            self.wfile.write(json.dumps(response,allow_nan=False).encode()+b"\n")
    server=socketserver.UnixStreamServer(socket_path,Handler)
    os.chmod(socket_path,0o666)
    return server
if __name__=="__main__":
    with open_server(*sys.argv[1:4]) as server:
        server.serve_forever()
