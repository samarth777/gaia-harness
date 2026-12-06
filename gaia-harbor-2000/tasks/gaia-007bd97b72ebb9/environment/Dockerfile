FROM python:3.12-slim
RUN pip install --no-cache-dir numpy==2.5.5 scipy==1.18.1 astropy==8.0.3 && useradd -m -s /bin/bash observer && mkdir -p /work /opt/gaia /run/gaia-audit && chown observer:observer /work && chmod 700 /run/gaia-audit
COPY server.py tools_gaia.py science.py triage.py /opt/gaia/
COPY gaia /usr/local/bin/gaia
COPY packet.json /opt/gaia/packet.json
RUN chmod 600 /opt/gaia/packet.json && chmod 755 /usr/local/bin/gaia
ENV OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /work
ENTRYPOINT ["python","/opt/gaia/server.py","/opt/gaia/packet.json","/run/gaia.sock","/run/gaia-audit/events.jsonl"]
