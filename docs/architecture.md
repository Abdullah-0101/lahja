# Lahja — Architecture

Lahja is a real-time voice agent that books dental appointments in Saudi Arabic. The user talks to it in the browser. It understands Saudi dialect with some English mixed in, calls booking tools, and speaks back. It stops talking as soon as the user interrupts.

## 1. System overview

```mermaid
flowchart LR
    subgraph Browser
        MIC[Mic + AudioWorklet<br/>16 kHz PCM] --> WS
        WS --> PLAY[Player worklet<br/>flushable queue]
        WS --> UI[Transcript +<br/>latency readout]
    end
    WS <-->|WebSocket<br/>binary audio + JSON events| SESSION

    subgraph Server [FastAPI]
        SESSION[VoiceSession] --> STT[STT stream<br/>Azure / Deepgram / faster-whisper]
        STT -->|partial / final| SESSION
        SESSION -->|final text + hints| AGENT[Agent<br/>history + tool loop]
        AGENT <-->|stream| LLM[LLM client<br/>Claude]
        AGENT --> TOOLS[Tool executor]
        TOOLS --> CAL[(Calendar backend<br/>SQLite)]
        AGENT -->|text deltas| CHUNK[Phrase chunker] --> TTS[TTS stream<br/>Azure / ElevenLabs]
        TTS -->|PCM chunks| SESSION
        NORM[Arabic normalization] -.-> AGENT
        NORM -.-> TOOLS
        NORM -.-> CHUNK
        HAND[Handoff + safety] -.-> AGENT
    end
```

Every stage streams:

1. **Mic → STT.** The browser sends 20 ms frames of 16 kHz mono PCM16. The STT stream sends back *partial* results (used for the live transcript and barge-in) and *final* results (which end the user's turn).
2. **STT → Agent.** The final text is annotated with deterministic hints from the normalization layer, such as `"بكرة" → 2026-10-01 (الخميس)`. The hints are added to the text, never substituted for it.
3. **Agent → LLM.** Claude streams text deltas and tool calls. The agent runs the tools and loops until the model stops calling them.
4. **LLM → TTS.** Text deltas go through a phrase chunker. The first phrase is released as soon as it forms a natural boundary, so speech starts before the LLM finishes. Before synthesis, each phrase is rewritten for speech: digits and times become Saudi spoken forms.
5. **TTS → speaker.** PCM chunks go straight to the WebSocket. The browser's player worklet keeps a queue that can be flushed instantly for barge-in.

## 2. Provider-agnostic interfaces

| Interface | Methods | Implementations |
|---|---|---|
| `STTProvider` (`stt/base.py`) | `open_stream() -> STTStream` (`send_audio`, `events`, `close`); events are `speech_started`, `partial`, and `final` (with confidence and speech-end offset) | `AzureSTT` (Speech SDK push stream, ar-SA, phrase list), `DeepgramSTT` (raw WebSocket), `WhisperSTT` (local faster-whisper + energy VAD) |
| `LLMClient` (`llm/base.py`) | `stream(system, messages, tools) -> AsyncIterator[TextDelta \| ToolCallStarted \| LLMResponse]` | `ClaudeLLM` (Messages API, streaming, tools), `OllamaLLM` (local model through Ollama's `/api/chat`, streaming, tools) |
| `TTSProvider` (`tts/base.py`) | `synthesize(text) -> AsyncIterator[bytes]` (PCM16) | `AzureTTS` (REST streaming, ar-SA neural voice), `ElevenLabsTTS` (REST streaming, flash model) |
| `CalendarBackend` (`booking/calendar.py`) | `free_slots`, `book`, `find_appointments`, `reschedule`, `cancel` | `SqlCalendar` (SQLAlchemy/SQLite); Google Calendar can be added later |

Providers are chosen by config (`STT_PROVIDER`, `TTS_PROVIDER`, `LLM_PROVIDER`) through small factory functions. Chat messages use neutral dataclasses (`UserMessage`, `AssistantMessage`, `ToolResultsMessage`). An assistant message also carries the provider's raw content, so the provider can replay it exactly (Claude needs thinking blocks passed back unchanged).

### LLM configuration

- Model `claude-opus-5-5`, set by `LLM_MODEL`. Thinking is always on for this model, so `effort: low` keeps time-to-first-token small for voice.
- Streaming with client tools uses `eager_input_streaming`. Every tool input is validated with a pydantic model before it runs.
- The system prompt has two parts: a static block that is prompt-cached (persona, rules, clinic catalog), then a small per-session block (today's date in Gregorian and Hijri, and the greeting). History is append-only, which keeps the cache warm and keeps thinking blocks valid.
- Server-side refusal fallback (`fallbacks: "default"`) is on, so a false-positive classifier decline doesn't break a call.

## 3. Dialog design

### Tools

| Tool | Purpose |
|---|---|
| `check_availability(date, time_from?, time_to?, doctor?, service?)` | Free slots on a date. If there are none, it returns the nearest alternatives on the following days. |
| `book_appointment(patient_name, date, time, service, doctor?, phone?, confirmed)` | **Two-phase.** `confirmed=false` returns a deterministic Saudi-Arabic readback and records a pending proposal. `confirmed=true` commits, but only if it matches a pending proposal. |
| `reschedule_appointment(patient_name, booking_ref?, current_date?, new_date, new_time, confirmed)` | Two-phase, same as booking. |
| `cancel_appointment(patient_name, booking_ref?, date?, confirmed)` | Two-phase, same as booking. |
| `get_clinic_info(topic)` | Hours, location, services, prices, insurance, payment, parking, policy, doctors. |
| `handoff_to_human(reason, summary, ...)` | Ends automation and produces a structured `HandoffSummary`. |

The two-phase commit is how the rule "always read back and confirm before booking" is enforced in code, not only in the prompt. Nothing gets written until the exact name, date, and time have been read back to the user.

### Arabic normalization (`normalization/`)

- **Digits:** Arabic-Indic `٠-٩` and Persian `۰-۹` become ASCII.
- **Orthography for matching:** alef variants, taa marbuta/haa, alef maqsura/yaa, tatweel, and diacritics are unified.
- **Spoken numbers:** `ثلاث`, `ثنتين`, `احدعش`, `اطنعش`, `خمسة وعشرين` and similar become integers, and integers become Saudi words for speech.
- **Dates:** `اليوم`, `بكرة/باكر`, `بعد بكرة`, `بعد يومين`, bare weekdays including the Saudi `الثلوث`/`الربوع`, `الخميس الجاي`, `الأسبوع الجاي`, `١٥ أكتوبر`, `١٠/١٥`, and Hijri dates (`٣ ربيع الآخر`) through the Umm al-Qura calendar. English forms are supported too (`tomorrow`, `next Thursday`). The week starts on Sunday, as in Saudi Arabia.
- **Times:** `الساعة أربع العصر`, `أربع ونص`, `خمس إلا ربع`, `الظهر`, `بالليل`, `4:30 pm`, `16:30`. A bare hour is resolved against clinic hours: `4` becomes 16:00 and `10` becomes 10:00.
- **For speech:** `16:30` becomes `أربع ونص العصر` and `2026-10-01` becomes `الخميس، واحد أكتوبر`.

### Barge-in

The session tracks when the agent is speaking. It uses a wall-clock estimate of queued playback built from the PCM bytes it has sent. If the STT stream emits a partial with at least `BARGE_IN_MIN_CHARS` characters during that window, the session does four things:

1. Cancels the running agent turn (LLM stream and TTS task).
2. Sends `clear_audio` so the browser flushes its player queue within one audio frame.
3. Records what was actually said, so the next user message carries `[interrupted after: "..."]`.
4. Keeps listening. The final transcript of the interruption starts the next turn.

Tool execution is shielded from cancellation, and each tool call and its result are appended to history together. An interruption can't leave a booking half-written.

The browser enables `echoCancellation`, so the agent's own voice mostly doesn't trigger a barge-in. Headphones are still recommended for demos.

### Corrections and code-switching

Corrections like "لا، الخميس مو الأربعاء" work naturally because the model sees the whole history plus fresh hints for the corrected date. A new `book_appointment(confirmed=false)` call replaces the pending proposal, so the flow never restarts. For code-switching, the STT phrase list includes English dental terms, the normalization parsers accept both languages, and the prompt tells the agent to answer in Saudi Arabic unless the user speaks entirely in English.

### Handoff and safety

- `handoff/detector.py` scores each user turn for: an explicit request for a human (`أبي أكلم موظف`, `agent`), frustration cues (`ما فهمت`, `زهقت`, repeated corrections), and low STT confidence (two turns in a row below the threshold). Any signal adds a hint that tells the agent to hand off. The agent then calls `handoff_to_human`.
- `HandoffSummary` merges what the model provides (intent, one-paragraph summary) with session state (pending proposal, collected slots, reason, last turns). The result is JSON a human agent can read in five seconds.
- `handoff/safety.py` detects emergencies deterministically: severe bleeding, swelling that affects breathing or swallowing, facial trauma. For those it skips the LLM, speaks a fixed escalation message (997 / nearest ER), and opens a handoff with reason `emergency`. Mild cues like "bleeding gums when brushing" don't trigger it.
- The prompt forbids diagnoses and medication advice.
- All clinic data, doctors, and patients are synthetic. Transcripts are held in memory only. Nothing about a caller is persisted except the synthetic booking row.

## 4. Latency budget (target: under 1.5 s to first audio)

| Stage | Budget | Technique |
|---|---|---|
| Endpointing (speech end → STT final) | ~400–600 ms | Azure segmentation silence 500 ms; Deepgram `endpointing=300` |
| LLM first speakable phrase | ~500–800 ms | `effort: low`, cached system prompt and tools (pre-warmed with a `max_tokens: 0` request while the greeting plays), short-reply style, warm HTTP pool |
| TTS first chunk | ~150–300 ms | REST streaming with keep-alive; phrase-level chunking (first phrase ≥ 2 words) |
| Transport and playback | < 50 ms | 20 ms frames, no client-side buffering beyond one frame |

`pipeline/latency.py` timestamps every stage for every turn. Speech end comes from the STT result offset, mapped through an `AudioClock` to the moment that audio reached the server. The browser shows the per-turn breakdown and the session p50. When a tool call comes before any text, a cached filler (`لحظة أشيك لك`) plays while the tool runs.

## 5. Evaluation

See `docs/evaluation.md`. In short: 60+ JSONL scenarios. Each runs against a fresh, deterministically seeded database with a fixed "today". Every scenario runs in text mode, and a 15-scenario subset also runs in audio mode: user turns are synthesized with TTS, optionally mixed with noise, and streamed through the real `VoiceSession` in real time. Grading is fully deterministic (final DB state, tool calls, response assertions); there is no LLM judge. `make eval` writes `report.md`, `results.json`, and a chart. `make eval-check` fails when the success rate drops below the threshold.

## 6. Repository layout

```
src/lahja/
  api/            FastAPI app, WebSocket endpoint, static web
  pipeline/       VoiceSession (orchestration, barge-in), phrase chunker, latency, audio clock
  stt/            STT interface + Azure, Deepgram, faster-whisper
  llm/            LLM interface + Anthropic client, Agent (history + tool loop), prompts
  tts/            TTS interface + Azure, ElevenLabs
  tools/          Tool specs, argument models, executor, clinic FAQ data
  booking/        SQLAlchemy models, calendar backend, synthetic seed data
  normalization/  Digits, orthography, numbers, dates, times, Hijri, hint annotation, speech forms
  handoff/        Signal detection, emergency safety, structured summary
  config/         Settings (pydantic-settings, .env)
web/              index.html, app.js, worklets, styles
evals/            scenarios/*.jsonl, runner/, metrics/, reports/
tests/            unit tests (no network, fake LLM/STT/TTS)
```

## 7. Milestones

| # | Scope | Done when |
|---|---|---|
| M1 | Skeleton, config, interfaces, booking backend | `make test` passes booking and calendar tests |
| M2 | Text agent with tool calling, normalization layer | Tests cover normalization, tools, and the agent loop (fake LLM); a CLI chat works against Claude |
| M3 | Streaming STT/TTS pipeline, browser UI | `make dev`, open the page, and talk to the agent |
| M4 | Barge-in, corrections, code-switching, handoff and safety | Session tests cover barge-in cancellation and handoff summaries |
| M5 | Eval harness, 60+ scenarios, report generation | `make eval` produces `report.md`, `results.json`, and a chart |
| M6 | Latency tuning, Docker, CI, README | `docker compose up` works; CI runs lint, tests, and the eval regression gate |

## 8. Key decisions

- **Azure Speech is the default for STT and TTS.** It has a real `ar-SA` recognition locale and Saudi neural voices, and a single key covers both. Deepgram and ElevenLabs are implemented behind the same interfaces. faster-whisper is the offline STT fallback.
- **Hints instead of rewriting.** The model always sees the user's original words, plus deterministic resolutions of dates, times, and numbers. The model does the language understanding; the code does the calendar arithmetic.
- **Two-phase tools.** Readback and confirmation are guaranteed by the tool contract, not by a prompt instruction the model might skip.
- **Deterministic grading.** Eval results reproduce exactly and cost nothing beyond the agent's own calls.
- **Synchronous SQLite behind an interface.** Every query takes well under a millisecond, so a thread pool would add complexity with no benefit at this scale. A Postgres or Google Calendar backend would replace `SqlCalendar`.
