// Lahja browser client: mic capture, WebSocket transport, playback, and the UI.
const $ = (id) => document.getElementById(id);
const ui = {
  console: $("demo"),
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
const HINT = {
  offline: "اضغط المايك وتكلم بالسعودي",
  connecting: "يتصل…",
  listening: "يسمعك، تكلم براحتك",
  muted: "المايك مقفل، اضغطه عشان تتكلم",
  typing: "اكتب رسالتك تحت",
  thinking: "يفكر…",
  speaking: "يتكلم، تقدر تقاطعه متى ما بغيت",
};
const TOOL_LABELS = {
  check_availability: "بحث عن مواعيد",
  book_appointment: "حجز",
  reschedule_appointment: "تعديل موعد",
  cancel_appointment: "إلغاء موعد",
  get_clinic_info: "معلومات العيادة",
  handoff_to_human: "تحويل لموظف",
};
const REASONS = {
  user_request: "المتصل طلب موظف",
  frustration: "المتصل منزعج",
  low_confidence: "الصوت غير واضح",
  emergency: "حالة طارئة",
  out_of_scope: "طلب خارج اختصاص المساعد",
  other: "سبب آخر",
};
const INTENTS = {
  book: "حجز موعد",
  reschedule: "تعديل موعد",
  cancel: "إلغاء موعد",
  question: "استفسار",
  emergency: "طارئ",
  complaint: "شكوى",
  other: "غير ذلك",
};

let ws = null;
let ready = null; // Promise resolved with the server "ready" message
let audio = null; // { ctx, player, capture, stream }
let micOn = false;
let serverState = "idle";
let playing = false;
let callerBubble = null;
let agentBubble = null;
let endedByUser = false;

// --- status ---------------------------------------------------------------

function renderStatus() {
  let state = "offline";
  if (ws && ws.readyState === WebSocket.CONNECTING) state = "connecting";
  else if (ws && ws.readyState === WebSocket.OPEN) {
    if (playing) state = "speaking";
    else if (serverState === "thinking") state = "thinking";
    else if (!audio?.capture) state = "typing";
    else state = micOn ? "listening" : "muted";
  }
  ui.console.dataset.state = state;
  ui.hint.textContent = HINT[state];
}

function notice(text) {
  ui.notice.hidden = !text;
  ui.notice.textContent = text || "";
}

// --- transcript -----------------------------------------------------------

function clearExample() {
  if (ui.transcript.dataset.example === undefined) return;
  delete ui.transcript.dataset.example;
  ui.transcript.replaceChildren();
}

function bubble(role) {
  clearExample();
  const li = document.createElement("li");
  li.className = `msg ${role}`;
  const body = document.createElement("span");
  body.className = "body";
  li.append(body);
  ui.transcript.append(li);
  li.scrollIntoView({ block: "end", behavior: "smooth" });
  return li;
}

function scrollDown() {
  ui.transcript.scrollTop = ui.transcript.scrollHeight;
}

function untype(li) {
  if (!li.classList.contains("typing")) return;
  li.classList.remove("typing");
  li.querySelector(".body").replaceChildren();
}

function typingBubble() {
  const li = bubble("agent");
  li.classList.add("typing");
  const dot = document.createElement("span");
  dot.className = "dot";
  li.querySelector(".body").append(dot);
  scrollDown();
  return li;
}

function dropEmptyTyping() {
  if (agentBubble?.classList.contains("typing") && !agentBubble.querySelector(".chips")) {
    agentBubble.remove();
    agentBubble = null;
  }
}

function setText(li, text) {
  untype(li);
  li.querySelector(".body").textContent = text;
  scrollDown();
}

function appendText(li, text) {
  untype(li);
  li.querySelector(".body").textContent += text;
  scrollDown();
}

function addChip(li, name, ok) {
  untype(li);
  let chips = li.querySelector(".chips");
  if (!chips) {
    chips = document.createElement("span");
    chips.className = "chips";
    li.append(chips);
  }
  const chip = document.createElement("span");
  chip.className = `chip ${ok ? "ok" : "err"}`;
  chip.textContent = TOOL_LABELS[name] || name;
  chip.title = name;
  chips.append(chip);
  scrollDown();
}

// --- server events --------------------------------------------------------

const handlers = {
  ready(msg) {
    const missing = [];
    if (!msg.voice_in) missing.push("التعرف على الكلام");
    if (!msg.voice_out) missing.push("الصوت");
    if (!msg.llm_ready) notice("النموذج غير مُعدّ (راجع إعدادات LLM في ملف ‎.env)، فالمساعد ما يقدر يرد.");
    else notice(missing.length ? `وضع نصي: ${missing.join(" و")} غير مفعّل لأن مفاتيح Azure ناقصة في ‎.env.` : "");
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
    if (agentBubble && msg.text && (agentBubble.classList.contains("typing") || !agentBubble.querySelector(".body").textContent)) {
      setText(agentBubble, msg.text);
    }
    dropEmptyTyping();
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
    if (msg.value === "thinking" && !agentBubble) agentBubble = typingBubble();
    if (msg.value === "idle") dropEmptyTyping();
    renderStatus();
  },
  handoff(msg) {
    const s = msg.summary;
    const rows = [
      ["السبب", REASONS[s.reason] || s.reason],
      ["الأولوية", s.priority === "urgent" ? "عاجل" : "عادي"],
      ["الطلب", INTENTS[s.intent] || s.intent],
      ["الاسم", s.patient_name || "غير معروف"],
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
    ui.handoff.scrollIntoView({ block: "nearest", behavior: "smooth" });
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
    notice(endedByUser ? "انتهت المكالمة. اضغط المايك لمكالمة جديدة." : "انقطع الاتصال. اضغط المايك للمحاولة مرة ثانية.");
    endedByUser = false;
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
  renderStatus();
}

function hangupUi() {
  audio?.stream?.getTracks().forEach((t) => t.stop());
  audio?.ctx.close();
  audio = null;
  micOn = false;
  playing = false;
  serverState = "idle";
  dropEmptyTyping();
  callerBubble = null;
  agentBubble = null;
  ui.mic.setAttribute("aria-pressed", "false");
  ui.mic.setAttribute("aria-label", "ابدأ المكالمة");
  ui.hangup.hidden = true;
  renderStatus();
}

async function begin() {
  if (ws) return;
  try {
    await startCall();
  } catch (error) {
    notice(`تعذر الاتصال: ${error.message}`);
  }
}

async function sendText(text) {
  try {
    if (!ws) await startCall();
    await ready;
    ws.send(JSON.stringify({ type: "text", text }));
  } catch (error) {
    notice(`تعذر الإرسال: ${error.message}`);
  }
}

ui.mic.addEventListener("click", () => {
  if (!ws) begin();
  else if (audio?.capture) setMic(!micOn);
});

ui.hangup.addEventListener("click", () => {
  endedByUser = true;
  ws?.close();
});

ui.composer.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = ui.text.value.trim();
  if (!text) return;
  ui.text.value = "";
  sendText(text);
});

for (const button of document.querySelectorAll("[data-say]")) {
  button.addEventListener("click", () => sendText(button.dataset.say));
}

for (const button of document.querySelectorAll("[data-start]")) {
  button.addEventListener("click", () => {
    ui.console.scrollIntoView({ behavior: "smooth", block: "center" });
    begin();
  });
}

renderStatus();
