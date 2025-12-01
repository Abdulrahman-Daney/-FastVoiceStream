import asyncio
import json
import base64
import sys
import os
import struct
from typing import Optional, Any
import numpy as np
import websockets

PYAUDIO_AVAILABLE = False
pyaudio_module: Any = None
FORMAT: Optional[int] = None

try:
    import pyaudio as pyaudio_module
    PYAUDIO_AVAILABLE = True
    FORMAT = pyaudio_module.paInt16
except ImportError:
    print("PyAudio not available. Audio features will be limited.")

SAMPLE_RATE = 24000
CHANNELS = 1
CHUNK_SIZE = 4096


class VoiceClient:
    def __init__(self, server_url: str):
        self.server_url = server_url
        self.ws: Any = None
        self.is_connected = False
        self.is_recording = False
        self.audio: Any = None
        self.input_stream: Any = None
        self.output_stream: Any = None
        self.audio_queue: asyncio.Queue[bytes] = asyncio.Queue()
        
        if PYAUDIO_AVAILABLE and pyaudio_module:
            self.audio = pyaudio_module.PyAudio()
            
    async def connect(self):
        try:
            self.ws = await websockets.connect(self.server_url)
            self.is_connected = True
            print(f"Connected to server: {self.server_url}")
            return True
        except Exception as e:
            print(f"Failed to connect: {e}")
            return False
            
    async def disconnect(self):
        self.is_connected = False
        self.is_recording = False
        
        if self.input_stream:
            self.input_stream.stop_stream()
            self.input_stream.close()
            
        if self.output_stream:
            self.output_stream.stop_stream()
            self.output_stream.close()
            
        if self.ws:
            await self.ws.close()
            
        if self.audio:
            self.audio.terminate()
            
        print("Disconnected from server")
        
    def start_audio_streams(self):
        if not PYAUDIO_AVAILABLE:
            print("PyAudio not available, skipping audio stream initialization")
            return False
            
        try:
            self.input_stream = self.audio.open(
                format=FORMAT,
                channels=CHANNELS,
                rate=SAMPLE_RATE,
                input=True,
                frames_per_buffer=CHUNK_SIZE
            )
            
            self.output_stream = self.audio.open(
                format=FORMAT,
                channels=CHANNELS,
                rate=SAMPLE_RATE,
                output=True,
                frames_per_buffer=CHUNK_SIZE
            )
            
            print("Audio streams initialized")
            return True
        except Exception as e:
            print(f"Failed to initialize audio streams: {e}")
            return False
            
    async def send_audio(self):
        if not PYAUDIO_AVAILABLE or not self.input_stream:
            return
            
        print("Starting audio capture... Press Ctrl+C to stop.")
        self.is_recording = True
        
        try:
            while self.is_connected and self.is_recording:
                try:
                    audio_data = self.input_stream.read(CHUNK_SIZE, exception_on_overflow=False)
                    base64_audio = base64.b64encode(audio_data).decode('utf-8')
                    
                    message = {
                        "type": "audio",
                        "audio": base64_audio
                    }
                    await self.ws.send(json.dumps(message))
                    
                    await asyncio.sleep(0.01)
                except Exception as e:
                    if self.is_connected:
                        print(f"Error capturing audio: {e}")
                    break
        except asyncio.CancelledError:
            pass
            
    async def receive_messages(self):
        try:
            while self.is_connected:
                try:
                    message = await self.ws.recv()
                    data = json.loads(message)
                    await self.handle_message(data)
                except websockets.exceptions.ConnectionClosed:
                    print("Connection closed by server")
                    break
                except Exception as e:
                    if self.is_connected:
                        print(f"Error receiving message: {e}")
                    break
        except asyncio.CancelledError:
            pass
            
    async def handle_message(self, data: dict):
        message_type = data.get("type", "")
        
        if message_type == "audio":
            await self.play_audio(data.get("audio", ""))
            
        elif message_type == "transcript":
            role = data.get("role", "unknown")
            text = data.get("text", "")
            prefix = "You: " if role == "user" else "AI: "
            print(f"\n{prefix}{text}", end="", flush=True)
            
        elif message_type == "response_done":
            print()  # New line after response
            
        elif message_type == "session_created":
            print(f"Session created: {data.get('session_id', '')}")
            
        elif message_type == "session_updated":
            print("Session configuration updated")
            
        elif message_type == "error":
            print(f"\nError: {data.get('message', 'Unknown error')}")
            
    async def play_audio(self, base64_audio: str):
        if not PYAUDIO_AVAILABLE or not self.output_stream:
            return
            
        try:
            audio_data = base64.b64decode(base64_audio)
            self.output_stream.write(audio_data)
        except Exception as e:
            print(f"Error playing audio: {e}")
            
    async def send_text(self, text: str):
        if not self.ws or not self.is_connected:
            print("Not connected to server")
            return
            
        message = {
            "type": "text",
            "text": text
        }
        await self.ws.send(json.dumps(message))
        print(f"Sent: {text}")
        
    async def run_voice_session(self):
        if not await self.connect():
            return
            
        if not self.start_audio_streams():
            print("Running in text-only mode")
            await self.run_text_session()
            return
            
        try:
            await asyncio.gather(
                self.send_audio(),
                self.receive_messages()
            )
        except KeyboardInterrupt:
            print("\nStopping session...")
        finally:
            await self.disconnect()
            
    async def run_text_session(self):
        if not self.is_connected:
            if not await self.connect():
                return
                
        print("Text mode: Type your messages (press Enter to send, 'quit' to exit)")
        
        receive_task = asyncio.create_task(self.receive_messages())
        
        try:
            while self.is_connected:
                try:
                    user_input = await asyncio.get_event_loop().run_in_executor(
                        None, input, "> "
                    )
                    
                    if user_input.lower() in ['quit', 'exit', 'q']:
                        break
                        
                    if user_input.strip():
                        await self.send_text(user_input)
                        
                except EOFError:
                    break
                    
        except KeyboardInterrupt:
            print("\nStopping session...")
        finally:
            receive_task.cancel()
            await self.disconnect()


async def main():
    server_url = os.environ.get("SERVER_URL", "ws://localhost:5000/ws/voice")
    
    if len(sys.argv) > 1:
        server_url = sys.argv[1]
        
    print(f"OpenAI Realtime Voice Client")
    print(f"Connecting to: {server_url}")
    print("-" * 40)
    
    client = VoiceClient(server_url)
    
    if PYAUDIO_AVAILABLE:
        print("Audio mode available. Starting voice session...")
        await client.run_voice_session()
    else:
        print("Running in text-only mode...")
        await client.run_text_session()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nGoodbye!")
