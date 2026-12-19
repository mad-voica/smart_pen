import tkinter as tk
import csv
from pathlib import Path

WIDTH, HEIGHT = 800, 500
SCALE = 100

root = tk.Tk()
root.title("Smart Pen")

canvas = tk.Canvas(root, width=WIDTH, height=HEIGHT,
                   bg="#fffef8")
canvas.pack()

x, y = 200, 200
timer = None

# read the predictions saved by the tcn
data = []

with open(Path(__file__).parent / "pen_data.csv") as f:
    reader = csv.DictReader(f)

    for row in reader:
        data.append((
            float(row["dx"]),
            float(row["dy"]),
            float(row["pen_down"])
        ))


def draw_paper():
    # add notebook lines
    for i in range(20, HEIGHT, 25):
        canvas.create_line(0, i, WIDTH, i, fill="#d3e0ee")

    canvas.create_line(50, 0, 50, HEIGHT, fill="#e9a3a3")


def draw_pen(dx, dy, pen_down):
    global x, y

    # get the next position
    new_x = x + dx * SCALE
    new_y = y - dy * SCALE

    # only draw if the pen is down
    if pen_down:
        canvas.create_line(x, y, new_x, new_y,
                           fill="#243b64", width=2,
                           capstyle=tk.ROUND)

    x, y = new_x, new_y


def play(i=0):
    global timer

    # draw 5 points every 50 ms
    for point in data[i:i+5]:
        draw_pen(*point)

    if i + 5 < len(data):
        timer = root.after(50, play, i + 5)
    else:
        timer = None


def clear():
    global x, y, timer

    if timer is not None:
        root.after_cancel(timer)
        timer = None

    canvas.delete("all")
    x, y = 200, 200
    draw_paper()


def start():
    clear()
    play()


tk.Button(root, text="Play", command=start).pack()
tk.Button(root, text="Clear", command=clear).pack()

draw_paper()
root.mainloop()
