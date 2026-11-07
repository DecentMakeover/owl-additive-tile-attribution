FROM --platform=linux/amd64 ubuntu:22.04
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl python3 python3-pip \
 && curl -sSL -o /tmp/asap.deb "https://github.com/computationalpathologygroup/ASAP/releases/download/ASAP-2.2-%28Nightly%29/ASAP-2.2-Ubuntu2204.deb" \
 && apt-get install -y --no-install-recommends /tmp/asap.deb && rm /tmp/asap.deb \
 && pip3 install --no-cache-dir numpy==1.26.4 tifffile==2024.8.30 imagecodecs==2024.9.22
