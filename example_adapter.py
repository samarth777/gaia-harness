"""Protocol demonstration only. Reads a packet, requests one check, then abstains."""
import json
import sys

packet = json.load(sys.stdin)
if packet["history"]:
    print(json.dumps({"verdict":"abstain","reason":"The photocentre mass function alone cannot distinguish a dark companion from a luminous binary or a false fit."}))
else:
    print(json.dumps({"tool":"physics"}))
