#!/usr/bin/env python3
"""
Audio Streaming Client - Streams microphone audio to the ASR server in real-time.

Usage:
    ./venv/bin/python audio_client.py --server <IP> --port 9999
    ./venv/bin/python audio_client.py --list-devices
    ./venv/bin/python audio_client.py --server <IP> --device 2
"""

import sys
import socket
import struct
import signal
import argparse
import threading
import queue
import time
import numpy as np

try:
    import sounddevice as sd
except OSError as e:
    print(f"Error: {e}")
    print("\nInstall PortAudio:")
    print("  Linux:   sudo apt-get install -y libportaudio2 portaudio19-dev")
    print("  macOS:   brew install portaudio")
    print("  Windows: Should work automatically")
    sys.exit(1)

# Audio settings
TARGET_SAMPLE_RATE = 16000  # Server expects 16kHz
CHANNELS = 1
CHUNK_DURATION = 0.1  # 100ms chunks

# Global state
running = True
audio_queue = queue.Queue()
stats = {'sent': 0, 'bytes': 0}
audio_level = 0.0  # Current audio level (0.0 to 1.0)


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Simple linear interpolation resampling."""
    if orig_sr == target_sr:
        return audio

    duration = len(audio) / orig_sr
    target_length = int(duration * target_sr)

    # Linear interpolation
    indices = np.linspace(0, len(audio) - 1, target_length)
    resampled = np.interp(indices, np.arange(len(audio)), audio.flatten())

    return resampled.astype(np.float32)


def get_device_sample_rate(device_id: int | None) -> int:
    """Get the default sample rate for a device."""
    if device_id is None:
        return 44100  # Common default

    try:
        device_info = sd.query_devices(device_id)
        return int(device_info['default_samplerate'])
    except Exception:
        return 44100


def list_audio_devices():
    """List available audio input devices."""
    print("\nAvailable audio input devices:")
    print("-" * 70)
    devices = sd.query_devices()
    default_input = sd.default.device[0] if sd.default.device[0] is not None else -1

    for i, dev in enumerate(devices):
        if dev['max_input_channels'] > 0:
            marker = " <-- default" if i == default_input else ""
            sr = int(dev['default_samplerate'])
            print(f"  [{i}] {dev['name']} ({sr} Hz){marker}")
    print("-" * 70)


def find_default_input() -> int | None:
    """Find default input device."""
    try:
        return sd.default.device[0]
    except Exception:
        return None


def audio_capture_thread(device_id: int | None, device_sample_rate: int):
    """Capture audio from microphone and put in queue."""
    global running, audio_level

    chunk_size = int(device_sample_rate * CHUNK_DURATION)

    def callback(indata, frames, time_info, status):
        global audio_level
        if status:
            print(f"\n[Audio] {status}", file=sys.stderr)
        if running:
            # Calculate RMS level (0.0 to 1.0)
            rms = np.sqrt(np.mean(indata ** 2))
            audio_level = min(1.0, rms * 5)  # Scale up for visibility

            # Resample to target rate
            audio = indata.flatten()
            if device_sample_rate != TARGET_SAMPLE_RATE:
                audio = resample_audio(audio, device_sample_rate, TARGET_SAMPLE_RATE)
            audio_queue.put(audio)

    try:
        with sd.InputStream(
            device=device_id,
            samplerate=device_sample_rate,
            channels=CHANNELS,
            dtype='float32',
            callback=callback,
            blocksize=chunk_size
        ):
            while running:
                sd.sleep(100)
    except Exception as e:
        print(f"\n[Audio Error] {e}")
        running = False


def network_send_thread(sock: socket.socket):
    """Send audio data from queue to server."""
    global running

    try:
        while running:
            try:
                # Get audio chunk with timeout
                audio_data = audio_queue.get(timeout=0.5)

                # Convert to bytes
                data = audio_data.astype(np.float32).tobytes()

                # Send header: length (4 bytes) + timestamp (8 bytes) + data
                timestamp = time.time()
                header = struct.pack('>I', len(data)) + struct.pack('>d', timestamp)
                sock.sendall(header + data)

                # Update stats
                stats['sent'] += 1
                stats['bytes'] += len(data)

            except queue.Empty:
                continue
            except (BrokenPipeError, ConnectionResetError):
                print("\n[Network] Server disconnected")
                running = False
                break

    except Exception as e:
        print(f"\n[Network Error] {e}")
        running = False


def print_stats():
    """Print streaming statistics with audio level meter."""
    kb = stats['bytes'] / 1024

    # Create level bar (20 chars wide)
    bar_width = 20
    filled = int(audio_level * bar_width)
    bar = "█" * filled + "░" * (bar_width - filled)

    print(f"\rMic [{bar}] | Chunks: {stats['sent']} | {kb:.1f} KB", end="", flush=True)


def main():
    global running

    parser = argparse.ArgumentParser(
        description='Audio Streaming Client - Send microphone to ASR server',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    Stream to server:     %(prog)s --server 192.168.1.100
    List audio devices:   %(prog)s --list-devices
    Use specific device:  %(prog)s --server 192.168.1.100 --device 2
        """
    )
    parser.add_argument('--server', '-s', type=str, default='192.168.1.2',
                        help='Server IP address (default: 192.168.1.2)')
    parser.add_argument('--port', '-p', type=int, default=9999,
                        help='Server port (default: 9999)')
    parser.add_argument('--device', '-d', type=int, default=28,
                        help='Audio input device ID (default: 28)')
    parser.add_argument('--list-devices', '-l', action='store_true',
                        help='List audio devices and exit')
    args = parser.parse_args()

    if args.list_devices:
        list_audio_devices()
        return


    print("=" * 60)
    print("Audio Streaming Client")
    print("=" * 60)

    # List and select device
    list_audio_devices()

    device_id = args.device
    if device_id is None:
        device_id = find_default_input()

    # Get device sample rate
    device_sample_rate = get_device_sample_rate(device_id)

    if device_id is not None:
        device_info = sd.query_devices(device_id)
        print(f"\nUsing device: [{device_id}] {device_info['name']}")
        print(f"Device sample rate: {device_sample_rate} Hz -> resampling to {TARGET_SAMPLE_RATE} Hz")
    else:
        print("\nUsing system default device")

    # Setup signal handler
    def signal_handler(sig, frame):
        global running
        print("\n\nStopping...")
        running = False

    signal.signal(signal.SIGINT, signal_handler)

    # Connect to server
    print(f"\nConnecting to {args.server}:{args.port}...")

    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)  # Disable Nagle for low latency
        sock.connect((args.server, args.port))
        print("Connected!")
    except ConnectionRefusedError:
        print(f"Error: Cannot connect to {args.server}:{args.port}")
        print("Make sure the server is running with: --input network")
        return
    except Exception as e:
        print(f"Connection error: {e}")
        return

    # Start threads
    print("\nStreaming audio... Press Ctrl+C to stop.\n")

    capture_thread = threading.Thread(
        target=audio_capture_thread,
        args=(device_id, device_sample_rate)
    )
    capture_thread.daemon = True
    capture_thread.start()

    send_thread = threading.Thread(target=network_send_thread, args=(sock,))
    send_thread.daemon = True
    send_thread.start()

    # Main loop - print stats
    try:
        while running:
            print_stats()
            threading.Event().wait(0.5)
    except KeyboardInterrupt:
        pass

    # Cleanup
    running = False
    sock.close()

    print(f"\n\nSession ended.")
    print(f"Total: {stats['sent']} chunks, {stats['bytes'] / 1024:.1f} KB sent")


if __name__ == "__main__":
    main()
