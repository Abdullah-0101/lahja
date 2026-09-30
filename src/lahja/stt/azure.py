"""Azure Speech streaming recognition (ar-SA by default) via the Speech SDK push stream."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import Sequence

import azure.cognitiveservices.speech as speechsdk

from lahja.stt.base import QueuedSTTStream, STTProvider, STTStream, TranscriptEvent, TranscriptKind

log = logging.getLogger(__name__)
_TICKS_PER_SECOND = 10_000_000


class AzureSTT(STTProvider):
    def __init__(
        self, *, key: str, region: str, languages: Sequence[str], segmentation_silence_ms: int
    ) -> None:
        self._key = key
        self._region = region
        self._languages = list(languages)
        self._silence_ms = segmentation_silence_ms

    async def open_stream(self, *, sample_rate: int, phrases: Sequence[str] = ()) -> STTStream:
        stream = _AzureStream(self._config(), sample_rate, self._languages, phrases)
        await stream.start()
        return stream

    def _config(self) -> speechsdk.SpeechConfig:
        config = speechsdk.SpeechConfig(subscription=self._key, region=self._region)
        config.output_format = speechsdk.OutputFormat.Detailed
        config.set_property(
            speechsdk.PropertyId.Speech_SegmentationSilenceTimeoutMs, str(self._silence_ms)
        )
        if len(self._languages) == 1:
            config.speech_recognition_language = self._languages[0]
        else:
            config.set_property(
                speechsdk.PropertyId.SpeechServiceConnection_LanguageIdMode, "Continuous"
            )
        return config


class _AzureStream(QueuedSTTStream):
    def __init__(
        self,
        config: speechsdk.SpeechConfig,
        sample_rate: int,
        languages: list[str],
        phrases: Sequence[str],
    ) -> None:
        super().__init__()
        fmt = speechsdk.audio.AudioStreamFormat(
            samples_per_second=sample_rate, bits_per_sample=16, channels=1
        )
        self._push = speechsdk.audio.PushAudioInputStream(stream_format=fmt)
        audio = speechsdk.audio.AudioConfig(stream=self._push)
        if len(languages) > 1:
            detect = speechsdk.languageconfig.AutoDetectSourceLanguageConfig(languages=languages)
            self._recognizer = speechsdk.SpeechRecognizer(
                speech_config=config, audio_config=audio, auto_detect_source_language_config=detect
            )
        else:
            self._recognizer = speechsdk.SpeechRecognizer(speech_config=config, audio_config=audio)
        grammar = speechsdk.PhraseListGrammar.from_recognizer(self._recognizer)
        for phrase in phrases:
            grammar.addPhrase(phrase)
        self._recognizer.speech_start_detected.connect(
            lambda _: self.emit_threadsafe(TranscriptEvent(TranscriptKind.SPEECH_STARTED))
        )
        self._recognizer.recognizing.connect(self._on_recognizing)
        self._recognizer.recognized.connect(self._on_recognized)
        self._recognizer.canceled.connect(self._on_canceled)
        self._recognizer.session_stopped.connect(lambda _: self.emit_threadsafe(None))

    async def start(self) -> None:
        await asyncio.to_thread(lambda: self._recognizer.start_continuous_recognition_async().get())

    async def send_audio(self, pcm: bytes) -> None:
        self._push.write(pcm)

    async def close(self) -> None:
        self._push.close()
        await asyncio.to_thread(lambda: self._recognizer.stop_continuous_recognition_async().get())

    def _on_recognizing(self, evt: speechsdk.SpeechRecognitionEventArgs) -> None:
        if evt.result.text:
            self.emit_threadsafe(TranscriptEvent(TranscriptKind.PARTIAL, evt.result.text))

    def _on_recognized(self, evt: speechsdk.SpeechRecognitionEventArgs) -> None:
        result = evt.result
        if result.reason != speechsdk.ResultReason.RecognizedSpeech or not result.text:
            return
        confidence = None
        with contextlib.suppress(KeyError, IndexError, ValueError, TypeError):
            confidence = float(json.loads(result.json)["NBest"][0]["Confidence"])
        end = (result.offset + result.duration) / _TICKS_PER_SECOND
        self.emit_threadsafe(
            TranscriptEvent(TranscriptKind.FINAL, result.text, confidence, audio_end_s=end)
        )

    def _on_canceled(self, evt: speechsdk.SpeechRecognitionCanceledEventArgs) -> None:
        if evt.reason == speechsdk.CancellationReason.Error:
            log.error("Azure STT error: %s", evt.error_details)
        self.emit_threadsafe(None)
