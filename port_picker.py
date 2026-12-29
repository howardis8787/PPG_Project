"""共用硬體選單。僅測試使用者選定的埠，正式量測另開連線。"""
from concurrent.futures import ThreadPoolExecutor
import time

from serial_reader import ports, open_port, Decoder


def probe(port):
    # 等待 USB 重置與第一批完整 CSV，避免把其他裝置當成 PPG。
    decoder = Decoder()
    with open_port(port) as device:
        end = time.monotonic() + 5
        while time.monotonic() < end:
            if any(decoder.feed(device.read(128), time.monotonic())):
                return
    raise TimeoutError("No Red,IR data (115200). Check cable or firmware.")


def choose_port():
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Button

    fig = plt.figure(figsize=(7, 4), facecolor="#091522")
    fig.canvas.manager.set_window_title("PPG  /  Serial connection")
    controls = []
    items = []
    selected = result = future = None
    page = 0
    expanded = False
    pool = ThreadPoolExecutor(1)

    def button(rect, label, action, primary=False):
        b = Button(fig.add_axes(rect), label, color="#10796e" if primary else "#20384f",
                   hovercolor="#326683")
        b.label.set_color("white")
        b.on_clicked(lambda event: action() if future is None else None)
        controls.append(b)

    def select(port):
        nonlocal selected, expanded
        selected, expanded = port, False
        draw()

    def refresh():
        nonlocal items, page
        page = 0
        try:
            items = ports()
        except OSError as exc:
            draw(str(exc))
            return
        select(selected if selected in items else (items[0] if len(items)==1 else None))

    def toggle():
        nonlocal expanded
        expanded = not expanded
        draw()

    def move(delta):
        nonlocal page
        page += delta
        draw()

    def connect():
        nonlocal future, expanded
        if selected:
            expanded = False
            future = pool.submit(probe, selected)
            draw("Checking Red,IR stream ...")
        else:
            draw("Select a port first.")

    def poll():
        nonlocal result, future
        if future and future.done():
            err = future.exception()
            future = None
            if err:
                draw(str(err))
            else:
                result = selected
                plt.close(fig)

    def draw(message=""):
        for b in controls:
            b.disconnect_events()
        controls.clear()
        fig.clear()
        fig.text(.05,.9,"PPG   /   Serial port      115200", color="#54ddc6", size=15)
        button([.05,.72,.54,.12], (selected or "Select port")+"    v", toggle)
        button([.61,.72,.15,.12],"Refresh",refresh)
        button([.78,.72,.17,.12],"Connect",connect,True)
        if expanded:
            for i,p in enumerate(items[page*5:page*5+5]):
                button([.05,.61-i*.105,.54,.10],p,lambda p=p:select(p))
            if page:
                button([.62,.5,.14,.1],"Previous",lambda:move(-1))
            if (page+1)*5<len(items):
                button([.78,.5,.14,.1],"Next",lambda:move(1))
        if not items:
            message = message or "No ports. Plug in ESP32 and click Refresh."
        fig.text(.05,.045,message[:84],color="#ffca76",size=9)
        fig.canvas.draw_idle()

    timer = fig.canvas.new_timer(interval=100)
    timer.add_callback(poll)
    refresh()
    timer.start()
    try:
        plt.show(block=True)
    finally:
        timer.stop()
        pool.shutdown(wait=False)
    return result
