#!/bin/bash
mkdir -p /logs/verifier
python3 /tests/grade.py /app/answer.json /tests/expected.json /logs/verifier || echo 0 > /logs/verifier/reward.txt
