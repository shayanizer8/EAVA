// Microphone capture with energy-based voice activity detection (VAD).
// The caller speaks; once they pause for SILENCE_MS the utterance is committed as a WAV and
// handed to onUtterance. Capture is paused while the agent speaks so it never hears itself.

const SILENCE_MS = 900;
const MIN_SPEECH_MS = 350;
const MAX_UTTERANCE_MS = 20000;
const PRE_ROLL_MS = 300;
const START_CHUNKS = 3; // consecutive loud chunks needed to start an utterance

export async function requestMicrophone() {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
  });
  return stream;
}

export class VoiceCapture {
  constructor({ onUtterance, onLevel, onSpeechStart }) {
    this.onUtterance = onUtterance;
    this.onLevel = onLevel || (() => {});
    this.onSpeechStart = onSpeechStart || (() => {});
    this.paused = true;
    this.reset();
  }

  reset() {
    this.chunks = [];
    this.preRoll = [];
    this.speaking = false;
    this.loudRun = 0;
    this.silentMs = 0;
    this.speechMs = 0;
  }

  async start() {
    this.stream = await requestMicrophone();
    this.context = new AudioContext();
    await this.context.audioWorklet.addModule("/recorder-worklet.js");
    this.source = this.context.createMediaStreamSource(this.stream);
    this.node = new AudioWorkletNode(this.context, "recorder-processor");
    this.node.port.onmessage = (event) => this.handle(event.data);
    this.source.connect(this.node);
    // Route through a muted gain to the output so browsers keep the worklet running.
    const mute = this.context.createGain();
    mute.gain.value = 0;
    this.node.connect(mute).connect(this.context.destination);
    this.rate = this.context.sampleRate;
    this.noiseFloor = 0.005;
  }

  pause() { this.paused = true; this.reset(); }
  resume() { this.reset(); this.paused = false; }

  stop() {
    this.paused = true;
    try { this.source && this.source.disconnect(); } catch { /* already gone */ }
    if (this.stream) this.stream.getTracks().forEach((track) => track.stop());
    if (this.context && this.context.state !== "closed") this.context.close();
  }

  handle(chunk) {
    let sum = 0;
    for (let i = 0; i < chunk.length; i++) sum += chunk[i] * chunk[i];
    const rms = Math.sqrt(sum / chunk.length);
    this.onLevel(this.paused ? 0 : rms);
    if (this.paused) return;

    const chunkMs = (chunk.length / this.rate) * 1000;
    const threshold = Math.max(0.012, this.noiseFloor * 3.5);
    const loud = rms > threshold;

    if (!this.speaking) {
      // Track background noise while nobody is talking.
      this.noiseFloor = 0.95 * this.noiseFloor + 0.05 * Math.min(rms, 0.05);
      this.preRoll.push(chunk);
      while (this.preRoll.length * chunkMs > PRE_ROLL_MS) this.preRoll.shift();
      this.loudRun = loud ? this.loudRun + 1 : 0;
      if (this.loudRun >= START_CHUNKS) {
        this.speaking = true;
        this.chunks = [...this.preRoll];
        this.speechMs = this.loudRun * chunkMs;
        this.silentMs = 0;
        this.onSpeechStart();
      }
      return;
    }

    this.chunks.push(chunk);
    if (loud) { this.speechMs += chunkMs; this.silentMs = 0; } else { this.silentMs += chunkMs; }
    const totalMs = this.chunks.length * chunkMs;
    if (this.silentMs >= SILENCE_MS || totalMs >= MAX_UTTERANCE_MS) {
      const chunks = this.chunks;
      const enough = this.speechMs >= MIN_SPEECH_MS;
      this.reset();
      if (enough) {
        this.paused = true; // the page resumes capture after the agent replies
        this.onUtterance(encodeWav(chunks, this.rate));
      }
    }
  }
}

export function encodeWav(chunks, rate) {
  const length = chunks.reduce((n, c) => n + c.length, 0);
  const buffer = new ArrayBuffer(44 + length * 2);
  const view = new DataView(buffer);
  const write = (offset, text) => { for (let i = 0; i < text.length; i++) view.setUint8(offset + i, text.charCodeAt(i)); };
  write(0, "RIFF"); view.setUint32(4, 36 + length * 2, true); write(8, "WAVE");
  write(12, "fmt "); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, rate, true); view.setUint32(28, rate * 2, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  write(36, "data"); view.setUint32(40, length * 2, true);
  let offset = 44;
  for (const chunk of chunks) {
    for (let i = 0; i < chunk.length; i++, offset += 2) {
      const s = Math.max(-1, Math.min(1, chunk[i]));
      view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    }
  }
  return new Blob([buffer], { type: "audio/wav" });
}

// Play the agent's reply: the server's WAV if there is one, else the browser's own voice.
export function playReply(text, audioB64, onLevel, mime = "audio/wav") {
  return new Promise((resolve) => {
    if (audioB64) {
      const bytes = Uint8Array.from(atob(audioB64), (c) => c.charCodeAt(0));
      const url = URL.createObjectURL(new Blob([bytes], { type: mime || "audio/wav" }));
      const audio = new Audio(url);
      let timer = setInterval(() => onLevel && onLevel(audio.paused ? 0 : 0.03 + Math.random() * 0.05), 80);
      const done = () => { clearInterval(timer); timer = null; URL.revokeObjectURL(url); onLevel && onLevel(0); resolve(); };
      audio.onended = done;
      audio.onerror = done;
      playReply.current = { stop: () => { audio.pause(); done(); } };
      audio.play().catch(done);
      return;
    }
    if (!("speechSynthesis" in window) || !text) { resolve(); return; }
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = "en-US";
    let timer = setInterval(() => onLevel && onLevel(0.03 + Math.random() * 0.05), 80);
    const done = () => { clearInterval(timer); onLevel && onLevel(0); resolve(); };
    utterance.onend = done;
    utterance.onerror = done;
    playReply.current = { stop: () => { window.speechSynthesis.cancel(); done(); } };
    window.speechSynthesis.cancel();
    window.speechSynthesis.speak(utterance);
  });
}

export function stopReply() {
  if (playReply.current) playReply.current.stop();
  playReply.current = null;
}
