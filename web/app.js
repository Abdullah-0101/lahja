// Lahja browser client: mic capture, WebSocket transport, playback, and the UI.
const $ = (id) => document.getElementById(id);
const ui = {
  status: $("status"),
  mic: $("mic"),
  hint: $("hint"),
  hangup: $("hangup"),
  notice: $("notice"),
  transcript: $("transcript"),
  composer: $("composer"),
  text: $("text"),
  handoff: $("handoff"),
  handoffFields: $("handoff-fields"),
  handoffJson: $("handoff-json"),
};

const STT_RATE = 16000;
const STATUS_TEXT = {
  offline: "غير متصل",
  connecting: "يتصل…",
  listening: "يسمعك",
  muted: "المايك مقفل",
  thinking: "يفكر…",
  speaking: "يتكلم",
};

let ws = null;
let ready = null; // Promise resolved with the server "ready" message
let audio = null; // { ctx, player, capture, stream }
let micOn = false;
let serverState = "idle";
let playing = false;
let callerBubble = null;
let agentBubble = null;

// --- status ---------------------------------------------------------------

function renderStatus() {
  let state = "offline";
  if (ws && ws.readyState === WebSocket.CONNECTING) state = "connecting";
  else if (ws && ws.readyState === WebSocket.OPEN) {
    if (playing) state = "speaking";
    else if (serverState === "thinking") state = "thinking";
    else state = micOn ? "listening" : "muted";
  }
  ui.status.dataset.state = state;
  ui.status.textContent = STATUS_TEXT[state];
}

function notice(text) {
  ui.notice.hidden = !text;
  ui.notice.textContent = text || "";
}

// --- transcript -----------------------------------------------------------

function bubble(role) {
  const li = document.createElement("li");
  li.className = `msg ${role}`;
  const body = document.createElement("span");
  body.className = "body";
  li.append(body);
  ui.transcript.append(li);
  li.scrollIntoView({ block: "end", behavior: "smooth" });
  return li;
}

function setText(li, text) {
  li.querySelector(".body").textContent = text;
  li.scrollIntoView({ block: "end" });
}

function appendText(li, text) {
  li.querySelector(".body").textContent += text;
  li.scrollIntoView({ block: "end" });
}

function addChip(li, name, ok) {
  let chips = li.querySelector(".chips");
  if (!chips) {
    chips = document.createElement("span");
    chips.className = "chips";
    li.append(chips);
  }
  const chip = document.createElement("span");
  chip.className = `chip ${ok ? "ok" : "err"}`;
  chip.textContent = name;
  chips.append(chip);
}

// --- server events --------------------------------------------------------

const handlers = {
  ready(msg) {
    const missing = [];
    if (!msg.voice_in) missing.push("التعرف على الكلام");
    if (!msg.voice_out) missing.push("الصوت");
    if (!msg.llm_ready) notice("ANTHROPIC_API_KEY غير موجود في ‎.env — المساعد ما يقدر يرد.");
    else notice(missing.length ? `وضع نصي: ${missing.join(" و")} غير مفعّل (مفاتيح Azure ناقصة في ‎.env).` : "");
  },
  transcript(msg) {
    if (!callerBubble) callerBubble = bubble("caller");
    setText(callerBubble, msg.text);
    callerBubble.classList.toggle("partial", msg.kind === "partial");
    if (msg.kind === "final") {
      if (msg.confidence != null && msg.confidence < 0.55) {
        const meta = document.createElement("small");
        meta.className = "meta";
        meta.textContent = `ثقة التعرف ${Math.round(msg.confidence * 100)}٪`;
        callerBubble.append(meta);
      }
      callerBubble = null;
      agentBubble = null;
    }
  },
  agent_text(msg) {
    if (!agentBubble) agentBubble = bubble("agent");
    appendText(agentBubble, msg.delta);
  },
  agent_done(msg) {
    if (agentBubble && !agentBubble.querySelector(".body").textContent && msg.text) {
      setText(agentBubble, msg.text);
    }
    agentBubble = null;
  },
  tool(msg) {
    if (!agentBubble) agentBubble = bubble("agent");
    addChip(agentBubble, msg.name, msg.ok);
  },
  clear_audio() {
    audio?.player.port.postMessage({ type: "clear" });
    const last = [...ui.transcript.querySelectorAll(".msg.agent")].pop();
    last?.classList.add("interrupted");
    agentBubble = null;
  },
  state(msg) {
    serverState = msg.value;
    renderStatus();
  },
  latency(msg) {
    for (const tile of document.querySelectorAll(".tile")) {
      const stage = tile.dataset.stage;
      const value = msg.turn[stage];
      const p50 = msg.session[stage]?.p50;
      tile.querySelector("strong").textContent = value == null ? "—" : `${Math.round(value)} ms`;
      tile.querySelector("small").textContent = `p50 ${p50 == null ? "—" : Math.round(p50) + " ms"}`;
      if (stage === "e2e_ms" && value != null) {
        tile.dataset.grade = value < 1500 ? "good" : value < 2500 ? "warn" : "bad";
      }
    }
  },
  handoff(msg) {
    const s = msg.summary;
    const rows = [
      ["السبب", s.reason],
      ["الأولوية", s.priority === "urgent" ? "عاجل" : "عادي"],
      ["الطلب", s.intent],
      ["الاسم", s.patient_name || "—"],
      ["الملخص", s.summary],
    ];
    ui.handoffFields.replaceChildren(
      ...rows.flatMap(([k, v]) => {
        const dt = document.createElement("dt");
        const dd = document.createElement("dd");
        dt.textContent = k;
        dd.textContent = v;
        return [dt, dd];
      }),
    );
    ui.handoffJson.textContent = JSON.stringify(s, null, 2);
    ui.handoff.hidden = false;
  },
  error(msg) {
    notice(`خطأ: ${msg.message}`);
  },
};

// --- audio ----------------------------------------------------------------

function makePlayer(ctx, rate) {
  const player = new AudioWorkletNode(ctx, "player", {
    numberOfInputs: 0,
    outputChannelCount: [1],
    processorOptions: { inRate: rate },
  });
  player.connect(ctx.destination);
  player.port.onmessage = (event) => {
    if (event.data.type === "playing") {
      playing = event.data.value;
      renderStatus();
    }
  };
  return player;
}

async function ensureAudio(ttsRate) {
  const rate = ttsRate || 24000;
  if (audio) {
    if (audio.rate !== rate) {
      audio.player.disconnect();
      audio.player = makePlayer(audio.ctx, rate);
      audio.rate = rate;
    }
    return audio;
  }
  const ctx = new AudioContext();
  await ctx.audioWorklet.addModule("audio/capture-worklet.js");
  await ctx.audioWorklet.addModule("audio/player-worklet.js");
  audio = { ctx, rate, player: makePlayer(ctx, rate), capture: null, stream: null };
  return audio;
}

async function startCapture() {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
  });
  const source = audio.ctx.createMediaStreamSource(stream);
  const capture = new AudioWorkletNode(audio.ctx, "capture", {
    processorOptions: { outRate: STT_RATE },
  });
  capture.port.onmessage = (event) => {
    if (event.data instanceof ArrayBuffer) {
      if (ws?.readyState === WebSocket.OPEN) ws.send(event.data);
    } else if (event.data.type === "level") {
      ui.mic.style.setProperty("--level", Math.min(1, event.data.rms * 8).toFixed(3));
    }
  };
  source.connect(capture);
  audio.capture = capture;
  audio.stream = stream;
}

function setMic(on) {
  micOn = on;
  audio?.capture?.port.postMessage({ type: "enable", value: on });
  ui.mic.dataset.muted = String(!on);
  ui.mic.setAttribute("aria-label", on ? "اقفل المايك" : "افتح المايك");
  if (!on) ui.mic.style.setProperty("--level", "0");
  renderStatus();
}

// --- connection -----------------------------------------------------------

function connect() {
  if (ready) return ready;
  const scheme = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${scheme}://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  ready = new Promise((resolve, reject) => {
    ws.onmessage = async (event) => {
      if (event.data instanceof ArrayBuffer) {
        audio?.player.port.postMessage({ type: "audio", pcm: event.data }, [event.data]);
        return;
      }
      const msg = JSON.parse(event.data);
      if (msg.type === "ready") {
        await ensureAudio(msg.tts_sample_rate);
        resolve(msg);
      }
      handlers[msg.type]?.(msg);
    };
    ws.onerror = () => reject(new Error("connection failed"));
  });
  ws.onclose = () => {
    ws = null;
    ready = null;
    notice("انقطع الاتصال. اضغط المايك للمحاولة مرة ثانية.");
    hangupUi();
  };
  renderStatus();
  return ready;
}

async function startCall() {
  // Create the AudioContext inside the click handler so browsers allow playback.
  await ensureAudio();
  const msg = await connect();
  ui.hangup.hidden = false;
  ui.mic.setAttribute("aria-pressed", "true");
  if (msg.voice_in && !audio.capture) {
    try {
      await startCapture();
      setMic(true);
    } catch {
      notice("ما قدرنا نوصل للمايك. تقدر تكتب رسالتك تحت.");
      setMic(false);
    }
  }
  ui.hint.textContent = "اضغط المايك لقفله أو فتحه";
}

function hangupUi() {
  audio?.stream?.getTracks().forEach((t) => t.stop());
  audio?.ctx.close();
  audio = null;
  micOn = false;
  playing = false;
  ui.mic.setAttribute("aria-pressed", "false");
  ui.mic.setAttribute("aria-label", "ابدأ المكالمة");
  ui.hangup.hidden = true;
  ui.hint.textContent = "اضغط وتكلم بالسعودي — تقدر تقاطع المساعد في أي وقت";
  renderStatus();
}

ui.mic.addEventListener("click", async () => {
  if (!ws) {
    try {
      await startCall();
    } catch (error) {
      notice(`تعذر الاتصال: ${error.message}`);
    }
  } else if (audio?.capture) {
    setMic(!micOn);
  }
});

ui.hangup.addEventListener("click", () => {
  ws?.close();
  notice("");
});

ui.composer.addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = ui.text.value.trim();
  if (!text) return;
  ui.text.value = "";
  try {
    if (!ws) await startCall();
    await ready;
    ws.send(JSON.stringify({ type: "text", text }));
  } catch (error) {
    notice(`تعذر الإرسال: ${error.message}`);
  }
});

renderStatus();
