# Deployment Guide

## Docker

```bash
docker build -t tensorforge .
docker run --device /dev/kfd --device /dev/dri \
  -p 8000:8000 -p 9090:9090 \
  tensorforge serve --model meta-llama/Llama-3-8B
```

## Docker Compose

```bash
docker-compose up -d
```

## Kubernetes

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: tensorforge
spec:
  replicas: 2
  selector:
    matchLabels:
      app: tensorforge
  template:
    spec:
      containers:
      - name: tensorforge
        image: tensorforge:latest
        resources:
          limits:
            amd.com/gpu: 1
        ports:
        - containerPort: 8000
```

## Systemd Service

```ini
[Unit]
Description=TensorForge GPU Inference
After=network.target

[Service]
ExecStart=/usr/bin/forge serve --model meta-llama/Llama-3-8B
Restart=always
Environment=ROCR_VISIBLE_DEVICES=0

[Install]
WantedBy=multi-user.target
```
