import serial

PORT = "/dev/cu.usbmodem1101"
BAUD_RATE = 115200

ser = serial.Serial(PORT, BAUD_RATE, timeout=1)

try:
    while True:
        line = ser.readline().decode(
            "utf-8", errors="ignore"
        ).strip()

        try:
            red, ir = map(int, line.split(","))
        except ValueError:
            continue

        print(f"Red: {red}    IR: {ir}")

except KeyboardInterrupt:
    print("Stopped")

finally:
    ser.close()