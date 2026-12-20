#lagd av Claude men bruker nettverket fra tutorialen.

import os
import pickle
import tkinter as tk

import numpy as np

import mnist_loader
import network

WEIGHTS_FILE = "trained_network.pkl"
SIZES = [784, 30, 10]
EPOCHS = 30
MINI_BATCH_SIZE = 10
ETA = 3.0

CANVAS_SIZE = 280   # 10x the size of an MNIST image
BRUSH_RADIUS = 10

# ---------------------------------------------------------------- network ---

def get_network():
    """Load saved weights if they exist, otherwise train and save them."""
    net = network.Network(SIZES)
    if os.path.exists(WEIGHTS_FILE):
        with open(WEIGHTS_FILE, "rb") as f:
            net.weights, net.biases = pickle.load(f)
        print("Loaded trained network from", WEIGHTS_FILE)
        return net

    print("No saved network found, training (this takes a while)...")
    training_data, validation_data, test_data = mnist_loader.load_data_wrapper()
    net.SGD(training_data, EPOCHS, MINI_BATCH_SIZE, ETA, test_data=test_data)
    with open(WEIGHTS_FILE, "wb") as f:
        pickle.dump((net.weights, net.biases), f)
    print("Saved trained network to", WEIGHTS_FILE)
    return net


# ---------------------------------------------------------- preprocessing ---

def resize_area(a, n):
    """Shrink/stretch a square array to n x n by averaging blocks."""
    s = a.shape[0]
    edges = np.linspace(0, s, n + 1)
    out = np.zeros((n, n))
    for i in range(n):
        r0 = int(edges[i])
        r1 = max(int(np.ceil(edges[i + 1])), r0 + 1)
        for j in range(n):
            c0 = int(edges[j])
            c1 = max(int(np.ceil(edges[j + 1])), c0 + 1)
            out[i, j] = a[r0:r1, c0:c1].mean()
    return out


def preprocess(canvas_array):
    """Turn the 280x280 drawing into a 28x28 image that looks like MNIST:
    digit scaled to fit a 20x20 box, centred by centre of mass in 28x28."""
    ys, xs = np.nonzero(canvas_array > 0.1)
    if len(ys) == 0:
        return None

    crop = canvas_array[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    s = max(h, w)
    square = np.zeros((s, s))
    top, left = (s - h) // 2, (s - w) // 2
    square[top:top + h, left:left + w] = crop

    small = resize_area(square, 20)
    img = np.zeros((28, 28))
    img[4:24, 4:24] = small

    total = img.sum()
    if total == 0:
        return None
    idx = np.arange(28)
    cy = (img.sum(axis=1) * idx).sum() / total
    cx = (img.sum(axis=0) * idx).sum() / total
    img = np.roll(img, (int(round(13.5 - cy)), int(round(13.5 - cx))), axis=(0, 1))

    return img / img.max()


# -------------------------------------------------------------------- app ---

class DigitApp:
    def __init__(self, root, net):
        self.root = root
        self.net = net
        self.pixels = np.zeros((CANVAS_SIZE, CANVAS_SIZE))
        self.last = None

        root.title("Digit recogniser")

        self.canvas = tk.Canvas(root, width=CANVAS_SIZE, height=CANVAS_SIZE,
                                bg="black", cursor="cross")
        self.canvas.grid(row=0, column=0, rowspan=3, padx=10, pady=10)
        self.canvas.bind("<Button-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)

        self.result = tk.Label(root, text="Draw a digit", font=("Arial", 28))
        self.result.grid(row=0, column=1, padx=10, sticky="s")

        self.details = tk.Label(root, text="", font=("Courier", 11),
                                justify="left", width=22, anchor="nw")
        self.details.grid(row=1, column=1, padx=10, sticky="n")

        tk.Button(root, text="Clear", width=12, command=self.clear).grid(
            row=2, column=1, pady=10)

    # drawing -------------------------------------------------------------

    def stamp(self, x, y):
        r = BRUSH_RADIUS
        y0, y1 = max(y - r, 0), min(y + r + 1, CANVAS_SIZE)
        x0, x1 = max(x - r, 0), min(x + r + 1, CANVAS_SIZE)
        if y0 >= y1 or x0 >= x1:
            return
        yy, xx = np.ogrid[y0:y1, x0:x1]
        mask = (yy - y) ** 2 + (xx - x) ** 2 <= r * r
        self.pixels[y0:y1, x0:x1][mask] = 1.0

    def draw_segment(self, x0, y0, x1, y1):
        self.canvas.create_line(x0, y0, x1, y1, fill="white",
                                width=BRUSH_RADIUS * 2, capstyle=tk.ROUND)
        steps = max(abs(x1 - x0), abs(y1 - y0), 1)
        for i in range(steps + 1):
            t = i / steps
            self.stamp(int(x0 + (x1 - x0) * t), int(y0 + (y1 - y0) * t))

    def on_press(self, event):
        self.last = (event.x, event.y)
        self.draw_segment(event.x, event.y, event.x, event.y)

    def on_drag(self, event):
        if self.last is not None:
            self.draw_segment(self.last[0], self.last[1], event.x, event.y)
        self.last = (event.x, event.y)

    def on_release(self, event):
        self.last = None
        self.predict()

    def clear(self):
        self.canvas.delete("all")
        self.pixels[:] = 0
        self.result.config(text="Draw a digit")
        self.details.config(text="")

    # prediction ----------------------------------------------------------

    def predict(self):
        img = preprocess(self.pixels)
        if img is None:
            return
        output = self.net.feedforward(img.reshape(784, 1)).flatten()
        digit = int(np.argmax(output))
        self.result.config(text=f"I see a {digit}")
        lines = [f"{d}: {output[d]:.2f}" for d in np.argsort(-output)[:3]]
        self.details.config(text="Top guesses:\n" + "\n".join(lines))


if __name__ == "__main__":
    net = get_network()
    root = tk.Tk()
    DigitApp(root, net)
    root.mainloop()
