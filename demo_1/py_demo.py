"""
This demo version takes input over BLE and shows that the pen can transmit data and write
on a writing surface over BLE.

Problems to Fix:
    1. Frequency of sending IMU updates - maybe see how often IMU actually
    updates values
    2. Latency - include before/after timestamps as a test, then do a blank test with no
    function to see time delay in order to see if latency matches specs

Serial Input Taken:
    accelx, accely, accelz, gx, gy, gz, magx, magy, magz
"""

import asyncio
import queue
import struct
import threading
from time import sleep

import cv2
import numpy as np
from datetime import datetime
from bleak import BleakScanner, BleakClient
import math

DEVICE_NAME = "SmartPen"  # must match BLE.setLocalName() on the Arduino
CHAR_UUID = "19b10001-e8f2-537e-4f6c-d104768a1214"  # your characteristic's UUID

readings = []

def on_notify(sender, data: bytearray):
    global readings
    readings = struct.unpack("<9f", data)  # little-endian float, global variable updates I think


# Parameters, feel free to change, this is kinda arbitrary
IMG_LEN = 1024
IMG_WIDTH = 1024

image = np.zeros((IMG_LEN, IMG_WIDTH, 3), dtype=np.uint8)

color = (0, 255, 0)
thickness = 2


class PenStream:
    def __init__(self, name, char_uuid):
        self.name, self.uuid = name, char_uuid
        self.q = queue.Queue()
        self.first_sample = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=lambda: asyncio.run(self._run()), daemon=True)

    def start(self, timeout=20.0):
        self._thread.start()
        if not self.first_sample.wait(timeout):
            raise RuntimeError("Nano not found. Is it advertising?")

    def stop(self):
        self._stop.set()
        self._thread.join()

    async def _run(self):
        device = await BleakScanner.find_device_by_name(self.name, timeout=10.0)
        if device is None:
            print("SmartPen not found"); return
        async with BleakClient(device) as client:
            # print(client.mtu_size)
            await client.start_notify(self.uuid, self._on_notify)
            while not self._stop.is_set() and client.is_connected:
                await asyncio.sleep(0.05)
            if client.is_connected:
                await client.stop_notify(self.uuid)

    def _on_notify(self, sender, data):
        on_notify(sender, data)
        self.q.put(readings)
        self.first_sample.set()



def drain(q):
    while True:
        try:
            q.get_nowait()
        except queue.Empty:
            break

######### HELPER FUNCTIONS ##################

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
    # print("DISPLAY SHOULD SHOW")

def five_countdown(text):
    for i in range(5):
        instruction = text + f" in {5 - i}"
        instructions_image(instruction)
        sleep(1)

def calibrate_dir(text, pen):
    arr = np.zeros(9)
    # display that the user should hold pen in certain way
    five_countdown(text)
    drain(pen.q) # tosses out stale values from user reading instruction
    # store that in arr
    for i in range(50): 
        vals = pen.q.get()
        for j in range(len(arr)):
            arr[j] += vals[j]
    arr = [a/50 for a in arr] # averages it out in the end
    # print(still)
    print(arr) # prints it to make sure it's not ridiculous
    return arr

def calibrate(pen):
    # still calibration
    still = calibrate_dir("Please Hold Pen Still", pen)
    # display that user should move pen to the right, holding upright, in 3, 2, 1...
    right = calibrate_dir("Please draw to the right", pen)
    # display that user should move pen left, in 3, 2, 1...
    left = calibrate_dir("Please draw to the left", pen)
    # repeat up/down
    up = calibrate_dir("Please Draw Upwards, Away from you", pen)
    down = calibrate_dir("Please draw downwards, towards you", pen)

    return still, right, left, up, down

def calc_rms(arr1, arr2): 
    arr1_norm = arr1 / np.linalg.norm(arr1)
    arr2_norm = arr2 / np.linalg.norm(arr2)
    diff = np.subtract(arr1_norm, arr2_norm)
    return np.linalg.norm(diff)

########### MAIN FUNCTION ############


def main():
    pen = PenStream(DEVICE_NAME, CHAR_UUID)
    pen.start()  # blocks until the first sample arrives

    pos = np.array([IMG_LEN / 2, IMG_WIDTH / 2])

    try:
        still, right, left, up, down = calibrate(pen)
        pos = np.array([IMG_LEN/2, IMG_WIDTH/2])
        
        timelast = datetime.now()
        init_line = pen.q.get()

        image = np.zeros((IMG_LEN, IMG_WIDTH, 3), dtype=np.uint8)
        

        while True:
            lat = False # Left for False, Right For True
            long = False # Down for False, Up For True
            values = pen.q.get()
            print("----------------------- \n")
            if values is None:
                continue
            print(values)
            print("\n")


            # Magnitude of Still
            val_mag = np.linalg.norm(values)
            if(np.linalg.norm(still) - val_mag < 0.1): #@TODO: Tune this value a lot
                continue # that means that pen is probably still


            #Left or Right?
            lrms = calc_rms(values, left)
            rrms = calc_rms(values, right)
            if(lrms < rrms):
                lat = False
            else:
                lat = True

            # Up or Down?
            urms = calc_rms(values, up)
            drms = calc_rms(values, down)
            if(urms < drms):
                long = True
            else:
                long = False

            # And by how much to refine @TODO @Gauri Mutha - refine + test my crazy idea part 2

            rad = 0

            mag = np.linalg.norm(np.array([values[0], values[1], values[2]])) # magnitude based on accelerometer vector 

            # Think of the unit circle
            if(lat and long): # right and up, 1st quadrant
                rad = math.atan(urms / lrms) # in radians, be careful
            if((not lat) and long): # left and up, 2nd quadrant
                rad = math.pi - math.atan(urms / rrms)
            if((not lat) and (not long)): # left and down
                rad = math.atan(drms / rrms) + math.pi
            if(lat and (not long)): # right and down
                rad = 2 * math.pi - math.atan(drms / lrms)

            deltax = mag * np.cos(rad)
            deltay = mag * np.sin(rad)

            pos_new = np.subtract(pos, np.array([deltax, deltay]))
            
            # Draw a line to the new position
            cv2.line(image, tuple(pos.astype(int)), tuple(pos_new.astype(int)), color, thickness)
            # Update the new position
            pos = pos_new

            cv2.imshow('Draw', image)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cv2.destroyAllWindows()


    finally:
        pen.stop()






if __name__ == "__main__":
    main()
