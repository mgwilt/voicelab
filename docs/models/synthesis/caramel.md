# Caramel 2

[Cloudy](https://cloudy.so) released Caramel 2 for English text to speech.
Voice Lab runs it locally with MLX on Apple Silicon macOS.
The first run downloads about 2.4 GB. Output is 48 kHz mono audio.

## Generate speech

In **Direct run**, select **Caramel 2**. Enter one to three short sentences.
Choose a voice, tone, and delivery mode. Select **Generate speech**.

```sh
./voicelab run caramel --text 'Take a breath. <p:500> Now start again.'
./voicelab run caramel --stream --voice caramel-2-male --tone happy --text 'We made it!'
```

| Delivery | CLI | Default steps | Audio |
| --- | --- | ---: | --- |
| Best of four | Default | 16 | Ranks four takes and masters the selected take. |
| One mastered take | `--best-of 1` | 16 | Skips ranking. |
| Stream one take | `--stream` | 7 | Sends audio every two frames, without ranking or mastering. |

Use `--best-of 2` or `--best-of 3` to rank fewer takes.
Streaming accepts only one take. Each chunk contains 320 ms of audio. The last can contain 160 ms.
For mastered takes, install FFmpeg with `libopus` to include the reference Opus processing step.
If FFmpeg is absent, the runtime still filters and normalizes the audio.

[Conversation](../../usage/conversations.md) defaults to **Stream one take**.
Whisper transcribes your speech. Qwen writes the reply. Caramel speaks it.

## Adjust the voice

- `--voice` selects `caramel-2-female` (default) or `caramel-2-male`. The checkpoint provides preset voices only.
- `--tone` selects `normal` (default), `thinking`, `happy`, `excited`, `serious`, or `shout`.
- Use `<p:200>`, `<p:500>`, or `<p:900>` at phrase breaks. Pause lengths vary.
- Write hesitations and stutters as spoken. There is no dedicated laughter tag.

Open **Generation controls** or run `./voicelab run caramel --help`.
The first seed defaults to `697`. Each additional take increments the seed by one.
Use `--seed` to change it. Use `--steps` for 2 to 64 flow steps.
The default guidance schedule is `cosine125_180`.
Use `--schedule` to select `cosine130_185`, `linear120_185`, or `flat125`.

## Read the measurements

The CLI saves a 16-bit WAV and a run report. Use `--warmup --trials 3` to repeat a measurement.
[Output RTF](../../usage/measurements.md) includes text processing, generation, decoding, selection, mastering, and delivery when applicable.
The denominator uses only the selected audio. Loading is separate.
First PCM measures the first decoded audio ready for delivery. Buffered runs wait for the whole take.

Each frame represents 160 ms. Use `--max-frames` to lower the 4096-frame ceiling.
The text length and remaining context can impose a lower limit.
If the selected take reaches a limit without a stop signal, the CLI keeps partial audio and reports no RTF.

## Source and verification

Voice Lab adapts the [reference implementation](https://huggingface.co/naklecha/caramel-2/blob/c9d3330b16626cbbf49339387c67386326aed792/caramel.py)
and uses [checkpoint revision `c9d3330b`](https://huggingface.co/naklecha/caramel-2/tree/c9d3330b16626cbbf49339387c67386326aed792).
The inference package includes Cloudy's [Apache-2.0 license](../../../packages/voicelab-inference/src/voicelab_inference/caramel/mlx/LICENSE)
and [notice](../../../packages/voicelab-inference/src/voicelab_inference/caramel/mlx/NOTICE).

Local checks covered both presets, all six tones, all four schedules, one to four takes, frame limits, cancellation, failure, and reuse.
The CLI and browser produced streamed and mastered audio. Local WebRTC calls returned speech after interruption and reconnection.
Short seeded streams matched the reference after 16-bit conversion.
Short mastered samples differed by at most one 16-bit level. Longer takes use bounded decoding blocks and can differ more.

Whisper recovered the expected words in both calls and in three tests with a single pause between sentences.
One short sentence with three internal pauses produced a transcription mismatch in both implementations.
Physical phone playback and subjective voice quality remain unverified.
