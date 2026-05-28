FROM rocm/pytorch:rocm6.2_ubuntu22.04_py3.10_pytorch_2.4.0

WORKDIR /app
COPY setup.py pyproject.toml README.md ./
COPY tensorforge/ tensorforge/
RUN pip install --no-cache-dir .[serve]

EXPOSE 8000 9090
ENTRYPOINT ["forge"]
CMD ["serve", "--model", "meta-llama/Llama-3-8B"]
