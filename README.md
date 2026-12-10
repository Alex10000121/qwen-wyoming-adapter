# Qwen TTS OpenAI API → Wyoming TTS

Wyoming TTS bridge for an already running OpenAI-compatible Qwen TTS API. This project does not load Qwen, download model weights, or require a GPU.

## DGX Spark

Build for ARM64:

```bash
docker build --platform linux/arm64 -t qwen-wyoming-adapter .
docker run --rm -p 10200:10200 \
  -e API_BASE_URL=http://192.168.4.111:8003/v1 \
  -e MODEL=Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice qwen-wyoming-adapter
```

Configure the Home Assistant Wyoming TTS integration with the DGX Spark address and port `10200`.

## Voices

The Qwen3 CustomVoice family includes these speaker IDs (availability depends on the serving backend):

- Vivian
- Serena
- Uncle_Fu
- Dylan
- Eric
- Ryan
- Aiden
- Ono_Anna
- Sohee

The adapter exposes them in Wyoming `Info` and maps the requested Wyoming voice name to the OpenAI-compatible `voice` field. Configure the list with `VOICES` and the default with `DEFAULT_VOICE`.

## API compatibility

Default request: `POST /audio/speech` with `model`, `input`, `voice`, and `response_format=wav`. Some Qwen serving stacks use a different voice parameter or response format. The parameter names, response format, and endpoint are configurable through environment variables. Validate against your server's `/openapi.json` before production use.

## Configuration

See `.env.example`.
