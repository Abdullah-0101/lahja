# Demo script

A three-minute walkthrough that shows every core capability. It works for a live demo or a screen recording.

## Setup

1. Put your keys in `.env` (`ANTHROPIC_API_KEY`, `AZURE_SPEECH_KEY`, `AZURE_SPEECH_REGION`).
2. Pin the date so the demo is repeatable: add `LAHJA_TODAY=2026-10-04` to `.env`. That's a Sunday, and the clinic calendar is pre-filled with synthetic bookings.
3. Run `make dev` and open <http://localhost:8000> in Chrome or Edge.
4. **Use headphones.** The browser's echo cancellation is good, but headphones make barge-in reliable.

## Script

| # | You say | What to point out |
|---|---|---|
| 1 | *(click the mic)* | The greeting starts. The status pill switches between **يتكلم** and **يسمعك**. |
| 2 | «السلام عليكم، أبي أحجز تنظيف أسنان بكرة العصر» | The live transcript fills in as you speak. The agent checks availability (a `check_availability` chip appears) and offers two or three times. |
| 3 | «الساعة أربع ونص، واسمي محمد الغامدي» | It reads back service, doctor, date, and time *in words* («بكرة، الاثنين خمسة أكتوبر الساعة أربع ونص العصر») and asks you to confirm. Nothing is booked yet. |
| 4 | «لا، بعد بكرة مو بكرة» | **Correction.** It changes only the day, keeps everything else, and reads back again. |
| 5 | Start talking over the readback: «إيه إيه، أكد» | **Barge-in.** Its audio stops instantly (the bubble ends with «…»), and it answers the confirmation. |
| 6 | *(listen)* | `book_appointment` ✓, and a booking number read digit by digit. |
| 7 | «I also need a whitening appointment next week مع الدكتورة سارة» | **Code-switching.** It replies in Saudi Arabic and resolves "next week" and the doctor. |
| 8 | «يا أخي ما فهمت علي، أبي أكلم موظف» | **Handoff.** The handoff card fills in with a structured summary: reason, intent, pending request, recent turns. |
| 9 | *(new call)* «عندي نزيف من ساعة بعد الخلع وما وقف» | **Safety.** A fixed escalation message (997 / nearest ER) plays immediately, without waiting for the model, and an urgent handoff is created. |

Keep an eye on the **latency panel** throughout: STT endpointing, LLM, TTS, and end-to-end for each turn, with the session p50.

## Recording a GIF

1. Record the browser window at 1280×800 with any screen recorder: ScreenToGif on Windows, Kap on macOS, Peek on Linux. Turn on system-audio capture if you want an MP4 with sound.
2. For a smaller GIF, convert an MP4 with ffmpeg:

   ```bash
   ffmpeg -i demo.mp4 -vf "fps=12,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse" docs/demo.gif
   ```

3. Commit it as `docs/demo.gif` and embed it near the top of the README.

A GIF has no sound, so on-screen text has to carry the story. The transcript, the tool chips, the latency tiles, and the handoff card are designed to make each step visible without audio.
