"""
This is a special demo that takes input over serial (not BLE) and shows that the pen 
can transmit data and write on a writing surface. 

Serial Input Taken:
    x, y, z, gx, gy, gz, magx, magy, magz

Somehow turn that into handwriting, probably on OpenCV display

@author Rishaan Bansal, Gauri Mutha
"""

#@TODO: @Gauri Mutha or @Rishaan Bansal - Use py_bluetooth.py to integrate into this script and call it py_demo3.py and change the description above lol

import serial
import cv2
import numpy as np
from datetime import datetime
from time import sleep

timelast = datetime.now()
timedelta = datetime.now()

## IGNORE THIS THIS IS USELESS
accelx = 0; # 0
accely = 0; # 1
accelz = 0; # 2
gx = 0; # 3
gy = 0; # 4
gz = 0; # 5
magx = 13; # 6
magy = -33; # 7
magz = 0; # 8

still = []
right = []
left = []
up = []
down = []
tiltl = []
tiltr = []
tiltu = []
tiltd = []

## NOW ITS USEFUL AGAIN

IMG_LEN = 1024
IMG_WIDTH = 1024

ser = serial.Serial('/dev/cu.usbmodem1101', 112500, timeout=1)

image = np.zeros((IMG_LEN, IMG_WIDTH, 3), dtype=np.uint8)


color = (0, 255, 0)
thickness = 2


SCALE = 10  # pixels per meter, tune this

def instructions_image(text):
    image = np.zeros((IMG_LEN, IMG_WIDTH, 3), dtype=np.uint8) # reset image
    position = (IMG_LEN//2, IMG_WIDTH//2)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1
    color = (255, 255, 255)
    thickness = 2
    cv2.putText(image, text, position, font, font_scale, color, thickness, cv2.LINE_AA)
    cv2.imshow("Image with Text", image)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        cv2.destroyAllWindows()
    print("DISPLAY SHOULD SHOW")

def five_countdown(text):
    for i in range(5):
        instruction = text + f" in {5 - i}"
        instructions_image(instruction)
        sleep(1)

def calibrate_dir(text):
    arr = np.zeros(9)
    # display that the user should hold pen in certain way
    five_countdown(text)
    # store that in arr
    for i in range(50):
        readings = read_line()
        for j in range(len(arr)):
            arr[j] += readings[j]
    arr = [a/50 for a in arr]
    # print(still)
    print(arr)
    return arr

def calibrate():
    # still calibration
    still = calibrate_dir("Please Hold Pen Still")
    # display that user should move pen to the right, holding upright, in 3, 2, 1...
    right = calibrate_dir("Please draw to the right")
    # display that user should move pen left, in 3, 2, 1...
    left = calibrate_dir("Please draw to the left")
    # repeat up/down
    up = calibrate_dir("Please Draw Upwards, Away from you")
    down = calibrate_dir("Please draw downwards, towards you")

    return still, right, left, up, down

def read_line():
    line = ser.readline()
    if not line:
        return None
    try:
        values = [float(v) for v in line.decode('utf-8', errors='ignore').strip().split(',')]
        return values if len(values) == 9 else None
    except ValueError:
        return None

def calc_rms(arr1, arr2):
    diff = np.subtract(arr1, arr2)
    return np.linalg.norm(diff)

def main():
    still, right, left, up, down = calibrate()
    pos = np.array([256.0, 256.0])   # pen position in pixels
    vel = np.zeros(2)                # m/s
    timelast = datetime.now()
    init_line = read_line()
    vals_last = np.array([init_line[6], init_line[7]])

    while True:
        values = read_line()
        print("---------------------------------------")
        if values is None:
            continue

        now = datetime.now()
        dt = (now - timelast).total_seconds()
        timelast = now

        # Is it going left or right?
        lateral_rms_left = calc_rms(values, left)
        lateral_rms_right = calc_rms(values, right)
        if (lateral_rms_left < lateral_rms_right):
            print("Left")
            left = lateral_rms_left # @TODO: @Gauri Mutha - figure out, based on the lateral_rms, gyro vs. accel, how much left if it is left - interesting
            # approach may be to take difference in only magnetometer x correction and use that for left magnitude
        else:
            print("Right")
        # And by how much
        # @TODO: @Gauri Mutha 
        # Is it going up or down?
        longitudinal_rms_up = calc_rms(values, up)
        longitudinal_rms_down = calc_rms(values, down)
        if (longitudinal_rms_up < longitudinal_rms_down):
            print("Up")
        else:
            print("Down")
        # And by how much
        # @TODO: @Gauri Mutha


        # accel = np.array([values[6], values[7]]) - vals_last  # x, y
        # vals_last = [values[6], values[7]]
        #vel += accel * dt                          # 1st integral
        # new = pos + accel * SCALE               # 2nd integral

        #### THIS IS THE WAY THAT LINES/DIFFERENCES ARE DISPLAYED ON OPENCV WINDOW - COMMENTED OUT BUT YOU NEED TO UPDATE "NEW"

        #cv2.line(image, tuple(pos.astype(int)), tuple(new.astype(int)), color, thickness)
        #pos = new

        #cv2.imshow('Line', image)
        #if cv2.waitKey(1) & 0xFF == ord('q'):
         #   break

    # cv2.destroyAllWindows()

    # get accelerometer data over time, integrate twice at sampling rate to get position



main()
