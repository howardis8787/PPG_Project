import serial
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.signal import butter, sosfilt, sosfilt_zi
from collections import deque

# Serial 設定
PORT = "/dev/cu.usbmodem1101"
BAUD_RATE = 115200

# 取樣設定
FS = 50
WINDOW = 10
N = FS * WINDOW

# 開啟 Serial
ser = serial.Serial(PORT, BAUD_RATE, timeout=0)
ser.reset_input_buffer()

# 儲存最近 10 秒資料
red_buffer = deque(maxlen=N)
ir_buffer = deque(maxlen=N)
time_buffer = deque(maxlen=N)

# Butterworth Band-pass Filter
sos = butter(
    2,
    [0.5, 5],
    btype="bandpass",
    fs=FS,
    output="sos"
)

red_state = None
ir_state = None

red_dc = None
ir_dc = None
alpha = 0.97

sample_count = 0
rx_buffer = bytearray()

# 建立圖表
fig, axes = plt.subplots(3, 1, figsize=(12, 9))

fig.suptitle("MAX30102 - Real-Time PPG Monitor")

for ax in axes:
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-WINDOW, 0)

axes[0].set_title("Raw Signal")
axes[1].set_title("AC Signal (DC Removed)")
axes[2].set_title("Butterworth Band-pass (0.5 - 5 Hz)")
axes[2].set_xlabel("Time (seconds)")

# 建立曲線
lines = []

for ax in axes:
    red_line, = ax.plot([], [], color="red", label="Red")
    ir_line, = ax.plot([], [], color="blue", label="IR")

    ax.legend(loc="upper right")
    lines.append((red_line, ir_line))

# 資料緩衝區
red_ac_buffer = deque(maxlen=N)
ir_ac_buffer = deque(maxlen=N)

red_filtered_buffer = deque(maxlen=N)
ir_filtered_buffer = deque(maxlen=N)


def update(frame):
    global sample_count
    global red_dc, ir_dc
    global red_state, ir_state

    # 讀取 Serial 資料
    if ser.in_waiting:
        rx_buffer.extend(ser.read(ser.in_waiting))

    while b"\n" in rx_buffer:
        raw_line, _, remainder = rx_buffer.partition(b"\n")
        rx_buffer[:] = remainder

        try:
            red, ir = map(int, raw_line.strip().split(b","))
        except ValueError:
            continue

        # 初始化 DC
        if red_dc is None:
            red_dc = float(red)
            ir_dc = float(ir)

            red_state = sosfilt_zi(sos) * red
            ir_state = sosfilt_zi(sos) * ir

        # DC Removal
        red_dc = alpha * red_dc + (1 - alpha) * red
        ir_dc = alpha * ir_dc + (1 - alpha) * ir

        red_ac = red - red_dc
        ir_ac = ir - ir_dc

        # Band-pass Filter
        red_filtered, red_state = sosfilt(
            sos, [red], zi=red_state
        )

        ir_filtered, ir_state = sosfilt(
            sos, [ir], zi=ir_state
        )

        # 儲存資料
        red_buffer.append(red)
        ir_buffer.append(ir)

        red_ac_buffer.append(red_ac)
        ir_ac_buffer.append(ir_ac)

        red_filtered_buffer.append(red_filtered[0])
        ir_filtered_buffer.append(ir_filtered[0])

        sample_count += 1

    if not red_buffer:
        return

    # 時間軸
    size = len(red_buffer)
    t = (np.arange(size) - size + 1) / FS

    # 更新曲線
    datasets = [
        (red_buffer, ir_buffer),
        (red_ac_buffer, ir_ac_buffer),
        (red_filtered_buffer, ir_filtered_buffer)
    ]

    for ax, (red_line, ir_line), (r, i) in zip(
        axes, lines, datasets
    ):
        red_line.set_data(t, list(r))
        ir_line.set_data(t, list(i))

        ax.relim()
        ax.autoscale_view(scalex=False, scaley=True)


ani = FuncAnimation(
    fig,
    update,
    interval=50,
    cache_frame_data=False
)

plt.tight_layout(rect=[0, 0, 1, 0.96])

try:
    plt.show()
finally:
    ser.close()