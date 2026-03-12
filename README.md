# Chatterbox CPU Fast v3

> High-quality multilingual Text-to-Speech on CPU — optimized for older hardware

A fast, lightweight TTS solution powered by [onnx-community/chatterbox-multilingual-ONNX](https://huggingface.co/onnx-community/chatterbox-multilingual-ONNX). Run production-quality speech synthesis on modest CPUs like an Intel i7-4790.

---

## Features

- **23+ Languages** — Multilingual support out of the box
- **CPU Optimized** — Runs smoothly on older hardware with chunked synthesis
- **OpenAI-Compatible API** — Drop-in replacement for OpenAI TTS in Open WebUI and other apps
- **CLI + Server** — Use from command line or deploy as a service
- **Docker Ready** — Containerized deployment with docker-compose
- **OpenVINO Support** — Optional Intel acceleration

---

## Quick Start

```bash
# Clone and install
git clone https://github.com/YOUR_USERNAME/chatterbox-cpu-fast.git
cd chatterbox-cpu-fast
chmod +x install_ubuntu.sh && ./install_ubuntu.sh

# Run your first synthesis
source .venv/bin/activate
python chatterbox_cpu_fast_v3.py \
  --text "Hello! This is a test of Chatterbox TTS on CPU." \
  --language en --provider cpu --lm q4 \
  --output out.wav
```

---

## Usage

### CLI Synthesis

```bash
# Short text
python chatterbox_cpu_fast_v3.py \
  --text "Hola. Esta es una prueba." \
  --language es --provider cpu --lm q4 \
  --output out.wav

# Long text with chunking (recommended for weak CPUs)
python chatterbox_cpu_fast_v3.py \
  --text-file ./input.txt \
  --language es --provider cpu --lm q4 \
  --chunked --target-chars 110 --max-chars 160 \
  --output long.wav
```

### API Server

```bash
source .venv/bin/activate
cp .env.example .env
python chatterbox_cpu_fast_v3.py --serve --host 0.0.0.0 --port 8000
```

**Open WebUI Configuration:**

| Setting | Value |
|---------|-------|
| Engine | OpenAI-compatible |
| Base URL | `http://YOUR_SERVER:8000/v1` |
| API Key | (leave blank) |
| Model | `chatterbox-multilingual-q4-cpu` or `tts-1` |
| Voice | `alloy` or any custom alias |

---

## Deployment

### Docker

```bash
docker compose up --build
```

### systemd (Linux Service)

```bash
sudo cp chatterbox-tts.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now chatterbox-tts
```

---

## Recommended Settings (i7-4790 / Older CPUs)

| Parameter | Value |
|-----------|-------|
| `--provider` | `cpu` |
| `--lm` | `q4` |
| `--chunked` | (enable) |
| `--target-chars` | `100-120` |
| `--max-chars` | `150-170` |
| `--max-new-tokens` | `64-72` |

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/v1/models` | List available models |
| `POST` | `/v1/audio/speech` | Synthesize speech |

Compatible with OpenAI's TTS API format.

---

## Requirements

- Python 3.9+
- `ffmpeg` (for mp3/aac/opus output)
- See `requirements-cpu.txt` or `requirements-openvino.txt`

---

## Files

| File | Description |
|------|-------------|
| `chatterbox_cpu_fast_v3.py` | Main script (CLI + server) |
| `requirements-cpu.txt` | CPU dependencies |
| `requirements-openvino.txt` | OpenVINO dependencies |
| `Dockerfile.cpu` | Docker image |
| `docker-compose.yml` | Compose configuration |
| `chatterbox-tts.service` | systemd unit |
| `install_ubuntu.sh` | Ubuntu installer |
| `start_server.sh` | Server launcher |

---

## License

MIT

---

## Credits

- Model: [onnx-community/chatterbox-multilingual-ONNX](https://huggingface.co/onnx-community/chatterbox-multilingual-ONNX)
- Original Chatterbox TTS by [Resemble AI](https://github.com/resemble-ai/chatterbox)
