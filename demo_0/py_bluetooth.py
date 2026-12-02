import asyncio
import struct
from bleak import BleakScanner, BleakClient

DEVICE_NAME = "Nano33"  # must match BLE.setLocalName() on the Arduino
CHAR_UUID = "19b10001-e8f2-537e-4f6c-d104768a1214"  # your characteristic's UUID

readings = []

def on_notify(sender, data: bytearray):
    value = struct.unpack("<f", data)[0]  # little-endian float
    readings.append(value)
    print(value)

async def main():
    device = await BleakScanner.find_device_by_name(DEVICE_NAME, timeout=10.0)
    if device is None:
        raise RuntimeError("Nano not found. Is it advertising?")

    async with BleakClient(device) as client:
        await client.start_notify(CHAR_UUID, on_notify)
        await asyncio.sleep(30)          # collect for 30 s
        await client.stop_notify(CHAR_UUID)

    # analyze `readings` here (numpy, pandas, etc.)

asyncio.run(main())
