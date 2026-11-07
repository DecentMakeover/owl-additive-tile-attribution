FROM --platform=linux/amd64 pytorch/pytorch:2.13.0-cuda12.6-cudnn9-runtime AS owl_algorithm_amd64
# Organizer template base (cuda12.6 for the T4 instances on Grand Challenge).

ENV PYTHONUNBUFFERED=1
ENV MPLCONFIGDIR=/tmp/matplotlib

RUN groupadd -r user && useradd -m --no-log-init -r -g user user
USER user
WORKDIR /opt/app

RUN python -m venv --system-site-packages --without-pip /home/user/venv
ENV PATH="/home/user/venv/bin:$PATH"

COPY --chown=user:user requirements.txt /opt/app/
RUN python -m pip install --no-cache-dir --no-color --requirement /opt/app/requirements.txt

COPY --chown=user:user app.py inference.py owl_pipeline.py /opt/app/

# Required: tells Grand Challenge the container implements the invoke API.
LABEL org.grand-challenge.api-method="invoke"

ENTRYPOINT ["python", "app.py"]
