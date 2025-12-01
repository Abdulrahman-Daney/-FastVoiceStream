# OpenAI Realtime Voice Streaming

## Overview
A Python project that implements real-time voice streaming using OpenAI's Realtime API. The project consists of a FastAPI backend server and a Python client for bidirectional audio communication.

## Project Structure
```
├── main.py              # Entry point for the FastAPI server
├── src/
│   ├── __init__.py      # Package initialization
│   ├── server.py        # FastAPI server with WebSocket endpoints
│   └── client.py        # Python client for voice/text communication
├── pyproject.toml       # Python dependencies
└── replit.md            # This file
```

## Features
- **FastAPI Server**: WebSocket-based server that proxies audio between clients and OpenAI's Realtime API
- **Web Interface**: Browser-based voice chat interface with microphone input and audio playback
- **Python Client**: Standalone client supporting both voice and text modes
- **Real-time Transcription**: Shows live transcription of both user and AI speech
- **Session Management**: Handles multiple concurrent voice conversations

## Requirements
- Python 3.11+
- OpenAI API key with Realtime API access

## Environment Variables
- `OPENAI_API_KEY`: Your OpenAI API key (required)

## Running the Server
```bash
python main.py
```
The server will start on `http://0.0.0.0:5000`

## Running the Client
```bash
python src/client.py [server_url]
```
Default server URL: `ws://localhost:5000/ws/voice`

## API Endpoints
- `GET /`: Web interface for voice chat
- `GET /health`: Health check endpoint
- `WS /ws/voice`: WebSocket endpoint for voice streaming

## Audio Configuration
- Sample Rate: 24000 Hz
- Channels: 1 (mono)
- Format: PCM16 (16-bit signed integer)

## User Preferences
- None documented yet

## Recent Changes
- Initial project setup with FastAPI and OpenAI Realtime API integration
