FROM python:3.13-slim

WORKDIR /submission

RUN pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cu126 \
        torch==2.13.0+cu126 \
        torchvision==0.28.0+cu126

COPY requirements.txt /submission/requirements.txt
RUN pip install --no-cache-dir -r /submission/requirements.txt

COPY tools/fetch_checkpoints.py /tmp/fetch_checkpoints.py
RUN python /tmp/fetch_checkpoints.py /submission/models

COPY model.py data_loading.py image_transforms.py utils.py /submission/
COPY plate_ot.py label_sets.json submission.py /submission/
COPY third_party/ /submission/third_party/

ENV PYTHONPATH=/submission
