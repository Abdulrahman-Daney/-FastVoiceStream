import os
import json
import asyncio
import base64
from typing import Optional, Any
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
import websockets
import uvicorn

# Using OpenAI's Realtime API for voice streaming
# the newest OpenAI model is "gpt-5" which was released August 7, 2025.
# For Realtime API, we use gpt-4o-realtime-preview model
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
OPENAI_REALTIME_URL = "wss://api.openai.com/v1/realtime?model=gpt-4o-realtime-preview-2024-10-01"

app = FastAPI(title="OpenAI Realtime Voice Streaming Server")

class RealtimeSession:
    def __init__(self, client_ws: WebSocket):
        self.client_ws = client_ws
        self.openai_ws: Any = None
        self.is_connected = False
        
    async def connect_to_openai(self):
        headers = {
            "Authorization": f"Bearer {OPENAI_API_KEY}",
            "OpenAI-Beta": "realtime=v1"
        }
        
        try:
            print(f"Connecting to OpenAI Realtime API...")
            print(f"API Key present: {bool(OPENAI_API_KEY)}, length: {len(OPENAI_API_KEY) if OPENAI_API_KEY else 0}")
            
            self.openai_ws = await websockets.connect(
                OPENAI_REALTIME_URL,
                additional_headers=headers
            )
            self.is_connected = True
            print("Successfully connected to OpenAI Realtime API")
            
            session_update = {
                "type": "session.update",
                "session": {
                    "modalities": ["text", "audio"],
                    "instructions": "You are a helpful AI assistant. Respond naturally in voice conversations. Be concise but friendly.",
                    "voice": "alloy",
                    "input_audio_format": "pcm16",
                    "output_audio_format": "pcm16",
                    "input_audio_transcription": {
                        "model": "whisper-1"
                    },
                    "turn_detection": {
                        "type": "server_vad",
                        "threshold": 0.5,
                        "prefix_padding_ms": 300,
                        "silence_duration_ms": 500
                    }
                }
            }
            await self.openai_ws.send(json.dumps(session_update))
            print("Session configuration sent")
            
            return True
        except Exception as e:
            import traceback
            print(f"Failed to connect to OpenAI: {e}")
            print(f"Full traceback: {traceback.format_exc()}")
            return False
    
    async def disconnect(self):
        self.is_connected = False
        if self.openai_ws:
            await self.openai_ws.close()
            
    async def forward_client_to_openai(self):
        try:
            while self.is_connected and self.openai_ws:
                data = await self.client_ws.receive_text()
                message = json.loads(data)
                
                if message.get("type") == "audio":
                    audio_event = {
                        "type": "input_audio_buffer.append",
                        "audio": message.get("audio", "")
                    }
                    await self.openai_ws.send(json.dumps(audio_event))
                    
                elif message.get("type") == "commit_audio":
                    commit_event = {
                        "type": "input_audio_buffer.commit"
                    }
                    await self.openai_ws.send(json.dumps(commit_event))
                    
                elif message.get("type") == "text":
                    text_event = {
                        "type": "conversation.item.create",
                        "item": {
                            "type": "message",
                            "role": "user",
                            "content": [
                                {
                                    "type": "input_text",
                                    "text": message.get("text", "")
                                }
                            ]
                        }
                    }
                    await self.openai_ws.send(json.dumps(text_event))
                    
                    response_event = {
                        "type": "response.create"
                    }
                    await self.openai_ws.send(json.dumps(response_event))
                    
        except WebSocketDisconnect:
            print("Client disconnected")
        except Exception as e:
            print(f"Error forwarding to OpenAI: {e}")
        finally:
            self.is_connected = False
            
    async def forward_openai_to_client(self):
        try:
            while self.is_connected and self.openai_ws:
                response = await self.openai_ws.recv()
                event = json.loads(response)
                event_type = event.get("type", "")
                
                if event_type == "response.audio.delta":
                    await self.client_ws.send_json({
                        "type": "audio",
                        "audio": event.get("delta", "")
                    })
                    
                elif event_type == "response.audio_transcript.delta":
                    await self.client_ws.send_json({
                        "type": "transcript",
                        "text": event.get("delta", ""),
                        "role": "assistant"
                    })
                    
                elif event_type == "conversation.item.input_audio_transcription.completed":
                    await self.client_ws.send_json({
                        "type": "transcript",
                        "text": event.get("transcript", ""),
                        "role": "user"
                    })
                    
                elif event_type == "response.done":
                    await self.client_ws.send_json({
                        "type": "response_done"
                    })
                    
                elif event_type == "error":
                    await self.client_ws.send_json({
                        "type": "error",
                        "message": event.get("error", {}).get("message", "Unknown error")
                    })
                    
                elif event_type == "session.created":
                    await self.client_ws.send_json({
                        "type": "session_created",
                        "session_id": event.get("session", {}).get("id", "")
                    })
                    
                elif event_type == "session.updated":
                    await self.client_ws.send_json({
                        "type": "session_updated"
                    })
                    
        except websockets.exceptions.ConnectionClosed:
            print("OpenAI connection closed")
        except Exception as e:
            print(f"Error receiving from OpenAI: {e}")
        finally:
            self.is_connected = False


@app.get("/", response_class=HTMLResponse)
async def root():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>OpenAI Realtime Voice Streaming</title>
        <style>
            body { font-family: Arial, sans-serif; max-width: 800px; margin: 50px auto; padding: 20px; }
            h1 { color: #333; }
            .status { padding: 10px; margin: 10px 0; border-radius: 5px; }
            .connected { background: #d4edda; color: #155724; }
            .disconnected { background: #f8d7da; color: #721c24; }
            button { padding: 10px 20px; margin: 5px; cursor: pointer; border: none; border-radius: 5px; }
            .start { background: #28a745; color: white; }
            .stop { background: #dc3545; color: white; }
            #transcript { border: 1px solid #ddd; padding: 15px; min-height: 200px; margin: 20px 0; border-radius: 5px; }
            .user-msg { color: #007bff; margin: 5px 0; }
            .assistant-msg { color: #28a745; margin: 5px 0; }
            .system-msg { color: #dc3545; margin: 5px 0; font-style: italic; }
        </style>
    </head>
    <body>
        <h1>OpenAI Realtime Voice Streaming</h1>
        <div id="status" class="status disconnected">Disconnected</div>
        <button class="start" onclick="startSession()">Start Voice Session</button>
        <button class="stop" onclick="stopSession()">Stop Session</button>
        <h3>Conversation Transcript:</h3>
        <div id="transcript"></div>
        
        <script>
            let ws = null;
            let audioContext = null;
            let mediaStream = null;
            let processor = null;
            let isRecording = false;
            let audioQueue = [];
            let isPlaying = false;
            
            async function startSession() {
                try {
                    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
                    ws = new WebSocket(`${protocol}//${window.location.host}/ws/voice`);
                    
                    ws.onopen = async () => {
                        updateStatus('Connected - Speak now!', true);
                        await startAudio();
                    };
                    
                    ws.onmessage = (event) => {
                        const data = JSON.parse(event.data);
                        handleServerMessage(data);
                    };
                    
                    ws.onclose = () => {
                        updateStatus('Disconnected', false);
                        stopAudio();
                    };
                    
                    ws.onerror = (error) => {
                        console.error('WebSocket error:', error);
                        updateStatus('Error - Check console', false);
                        addTranscript('Connection error. Make sure OPENAI_API_KEY is configured.', 'system');
                    };
                } catch (e) {
                    console.error('Failed to start session:', e);
                }
            }
            
            async function startAudio() {
                try {
                    audioContext = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 24000 });
                    mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
                    
                    const source = audioContext.createMediaStreamSource(mediaStream);
                    processor = audioContext.createScriptProcessor(4096, 1, 1);
                    
                    processor.onaudioprocess = (e) => {
                        if (ws && ws.readyState === WebSocket.OPEN && isRecording) {
                            const inputData = e.inputBuffer.getChannelData(0);
                            const pcm16 = floatTo16BitPCM(inputData);
                            const base64Audio = arrayBufferToBase64(pcm16.buffer);
                            ws.send(JSON.stringify({ type: 'audio', audio: base64Audio }));
                        }
                    };
                    
                    source.connect(processor);
                    processor.connect(audioContext.destination);
                    isRecording = true;
                } catch (e) {
                    console.error('Failed to start audio:', e);
                    addTranscript('Failed to access microphone. Please allow microphone access.', 'system');
                }
            }
            
            function stopAudio() {
                isRecording = false;
                if (processor) processor.disconnect();
                if (mediaStream) mediaStream.getTracks().forEach(track => track.stop());
                if (audioContext && audioContext.state !== 'closed') audioContext.close();
                audioQueue = [];
                isPlaying = false;
            }
            
            function stopSession() {
                if (ws) ws.close();
                stopAudio();
            }
            
            function handleServerMessage(data) {
                if (data.type === 'audio') {
                    queueAudio(data.audio);
                } else if (data.type === 'transcript') {
                    addTranscript(data.text, data.role);
                } else if (data.type === 'error') {
                    console.error('Server error:', data.message);
                    addTranscript('Error: ' + data.message, 'system');
                } else if (data.type === 'session_created') {
                    console.log('Session created:', data.session_id);
                } else if (data.type === 'session_updated') {
                    console.log('Session updated');
                }
            }
            
            function queueAudio(base64Audio) {
                audioQueue.push(base64Audio);
                if (!isPlaying) {
                    playNextAudio();
                }
            }
            
            async function playNextAudio() {
                if (audioQueue.length === 0 || !audioContext) {
                    isPlaying = false;
                    return;
                }
                
                isPlaying = true;
                const base64Audio = audioQueue.shift();
                
                try {
                    const arrayBuffer = base64ToArrayBuffer(base64Audio);
                    const pcm16 = new Int16Array(arrayBuffer);
                    const float32 = new Float32Array(pcm16.length);
                    for (let i = 0; i < pcm16.length; i++) {
                        float32[i] = pcm16[i] / 32768.0;
                    }
                    
                    const audioBuffer = audioContext.createBuffer(1, float32.length, 24000);
                    audioBuffer.getChannelData(0).set(float32);
                    
                    const source = audioContext.createBufferSource();
                    source.buffer = audioBuffer;
                    source.connect(audioContext.destination);
                    source.onended = () => playNextAudio();
                    source.start();
                } catch (e) {
                    console.error('Failed to play audio:', e);
                    playNextAudio();
                }
            }
            
            function addTranscript(text, role) {
                const transcript = document.getElementById('transcript');
                let className, prefix;
                if (role === 'user') {
                    className = 'user-msg';
                    prefix = 'You: ';
                } else if (role === 'assistant') {
                    className = 'assistant-msg';
                    prefix = 'AI: ';
                } else {
                    className = 'system-msg';
                    prefix = '';
                }
                transcript.innerHTML += '<p class="' + className + '">' + prefix + text + '</p>';
                transcript.scrollTop = transcript.scrollHeight;
            }
            
            function updateStatus(text, connected) {
                const status = document.getElementById('status');
                status.textContent = text;
                status.className = 'status ' + (connected ? 'connected' : 'disconnected');
            }
            
            function floatTo16BitPCM(float32Array) {
                const buffer = new Int16Array(float32Array.length);
                for (let i = 0; i < float32Array.length; i++) {
                    const s = Math.max(-1, Math.min(1, float32Array[i]));
                    buffer[i] = s < 0 ? s * 0x8000 : s * 0x7FFF;
                }
                return buffer;
            }
            
            function arrayBufferToBase64(buffer) {
                let binary = '';
                const bytes = new Uint8Array(buffer);
                for (let i = 0; i < bytes.byteLength; i++) {
                    binary += String.fromCharCode(bytes[i]);
                }
                return btoa(binary);
            }
            
            function base64ToArrayBuffer(base64) {
                const binary = atob(base64);
                const bytes = new Uint8Array(binary.length);
                for (let i = 0; i < binary.length; i++) {
                    bytes[i] = binary.charCodeAt(i);
                }
                return bytes.buffer;
            }
        </script>
    </body>
    </html>
    """


@app.websocket("/ws/voice")
async def websocket_voice_endpoint(websocket: WebSocket):
    await websocket.accept()
    
    if not OPENAI_API_KEY:
        await websocket.send_json({
            "type": "error",
            "message": "OpenAI API key not configured"
        })
        await websocket.close()
        return
    
    session = RealtimeSession(websocket)
    
    if not await session.connect_to_openai():
        await websocket.send_json({
            "type": "error",
            "message": "Failed to connect to OpenAI Realtime API"
        })
        await websocket.close()
        return
    
    try:
        await asyncio.gather(
            session.forward_client_to_openai(),
            session.forward_openai_to_client()
        )
    except Exception as e:
        print(f"Session error: {e}")
    finally:
        await session.disconnect()


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "openai_configured": bool(OPENAI_API_KEY)
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=5000)
