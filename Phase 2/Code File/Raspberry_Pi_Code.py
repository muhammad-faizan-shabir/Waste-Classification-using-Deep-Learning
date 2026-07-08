import serial
import time
import subprocess
import requests
import base64
import os

# ── Config ────────────────────────────────────────────────────────────────────
SERIAL_PORT = "/dev/ttyACM0"   # change to /dev/ttyACM0 if USB0 doesn't work
BAUD_RATE   = 9600
API_URL     = "https://muhammad-faizan-shabir-waste-classifier-mobilenet.hf.space/classify"
IMAGE_PATH  = "waste_capture.jpg"

# ── Serial Connection ─────────────────────────────────────────────────────────
def connect_arduino():
    print("Connecting to Arduino...")
    while True:
        try:
            ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=5)
            time.sleep(2)           # wait for Arduino to reset after serial connect
            ser.reset_input_buffer()

            # Wait for READY message from Arduino
            print("  Waiting for Arduino READY signal...")
            deadline = time.time() + 10
            while time.time() < deadline:
                if ser.in_waiting:
                    msg = ser.readline().decode("utf-8").strip()
                    if msg == "READY":
                        print("  Arduino is READY!")
                        return ser
            print("  No READY signal. Retrying...")
            ser.close()

        except serial.SerialException as e:
            print(f"  Serial error: {e}. Retrying in 3s...")
            time.sleep(3)

def send_command(ser, command):
    """Send a command to Arduino and wait for acknowledgement."""
    ser.reset_input_buffer()
    ser.write((command + "\n").encode("utf-8"))
    ser.flush()

def wait_for_done(ser, timeout=10):
    """
    Wait for DONE from Arduino after servo completes.
    Returns True if DONE received, False on timeout.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        if ser.in_waiting:
            msg = ser.readline().decode("utf-8").strip()
            print(f"  Arduino: {msg}")
            if msg == "DONE":
                return True
        time.sleep(0.05)
    print("  Timed out waiting for DONE from Arduino.")
    return False

def ping_arduino(ser):
    """Check if Arduino is still responding."""
    try:
        send_command(ser, "PING")
        deadline = time.time() + 3
        while time.time() < deadline:
            if ser.in_waiting:
                msg = ser.readline().decode("utf-8").strip()
                if msg == "PONG":
                    return True
        return False
    except:
        return False

# ── Camera Capture ────────────────────────────────────────────────────────────
def capture_image():
    print("  Capturing image...")
    result = subprocess.run(["rpicam-still","--output", IMAGE_PATH,"--timeout", "1000","--width", "2100","--height", "2000"], capture_output=True, text=True)

    if result.returncode != 0:
        print(f"  Camera error: {result.stderr}")
        return False

    print(f"  Image saved: {IMAGE_PATH}")
    return True

# ── API Classification ────────────────────────────────────────────────────────
def classify_image():
    try:
        with open(IMAGE_PATH, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")

        print("  Sending to API...")
        response = requests.post(
            API_URL,
            json={"image": b64},
            timeout=15
        )

        if response.status_code == 200:
            result     = response.json()
            label      = result["label"]
            confidence = result["confidence"]
            print(f"  Result: {label.upper()} ({confidence*100:.1f}% confidence)")
            return label
        else:
            print(f"  API error: {response.status_code}")
            return None

    except requests.exceptions.Timeout:
        print("  API timed out.")
        return None
    except Exception as e:
        print(f"  Classification error: {e}")
        return None

# ── Read Serial Line ──────────────────────────────────────────────────────────
def read_line(ser, timeout=0.5):
    """
    Non-blocking read. Returns stripped string or None.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        if ser.in_waiting:
            try:
                return ser.readline().decode("utf-8").strip()
            except:
                return None
        time.sleep(0.02)
    return None

# ── Main Loop ─────────────────────────────────────────────────────────────────
def main():
    print("=" * 48)
    print("   SmartSort — Raspberry Pi Controller")
    print("=" * 48)

    # Connect to Arduino
    ser = connect_arduino()
    print("\nSystem ready. Waiting for waste item...\n")

    try:
        while True:

            # ── Step 1: Read from Arduino ──────────────────────────────────────
            line = read_line(ser, timeout=0.3)

            if line is None:
                continue          # nothing received, keep polling

            print(f"Arduino says: {line}")

            # ── Step 2: Check if object detected ──────────────────────────────
            if not line.startswith("DETECTED:"):
                continue          # ignore anything else (debug msgs etc.)

            # Parse distance
            try:
                dist = float(line.split(":")[1])
            except:
                dist = 0.0

            print(f"\n✅ Object detected at {dist} cm!")

            # ── Step 3: Wait 2.5s then capture ────────────────────────────────
            print("  Waiting 2.5 seconds before capture...")
            time.sleep(2.5)

            if not capture_image():
                print("  Camera failed. Sending RESET to Arduino.\n")
                send_command(ser, "RESET")
                wait_for_done(ser, timeout=3)
                continue

            # ── Step 4: Classify via API ───────────────────────────────────────
            label = classify_image()

            # Clean up image file
            if os.path.exists(IMAGE_PATH):
                os.remove(IMAGE_PATH)

            if label is None:
                print("  Classification failed. Sending RESET to Arduino.\n")
                send_command(ser, "RESET")
                wait_for_done(ser, timeout=3)
                continue

            # ── Step 5: Send command to Arduino ───────────────────────────────
            command = "ORGANIC" if label == "organic" else "INORGANIC"
            print(f"  Sending {command} to Arduino...")
            send_command(ser, command)

            # ── Step 6: Wait for Arduino to finish servo movement ──────────────
            print("  Waiting for servo to complete...")
            done = wait_for_done(ser, timeout=10)

            if not done:
                print("  Arduino didn't respond. Checking connection...")
                if not ping_arduino(ser):
                    print("  Arduino disconnected! Reconnecting...")
                    ser.close()
                    ser = connect_arduino()
                else:
                    send_command(ser, "RESET")

            print("\nDone. Waiting for next item...\n")

    except KeyboardInterrupt:
        print("\n\nStopping SmartSort...")
        try:
            send_command(ser, "RESET")
            time.sleep(1)
        except:
            pass

    finally:
        ser.close()
        print("Serial closed. Bye!")

if __name__ == "__main__":
    main()
