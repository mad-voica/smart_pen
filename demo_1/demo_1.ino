#include <Arduino_LSM9DS1.h>
#include <ArduinoBLE.h>

struct Reading {
  float accelx;
  float accely;
  float accelz;
  float gx;
  float gy;
  float gz;
  float magx;
  float magy;
  float magz;
};

// UUIDs must match the Python script
BLEService sensorService("19b10000-e8f2-537e-4f6c-d104768a1214"); // @TODO: @Rishaan change these values to be more unique
BLECharacteristic sampleChar("19b10001-e8f2-537e-4f6c-d104768a1214", BLERead | BLENotify, sizeof(Reading));

/* Unnecessary for bluetooth version
float x, y, z;
float gx, gy, gz;
float magx, magy, magz;
unsigned long previousMillis = 0;
*/ 

unsigned long lastSend = 0;


void setup() {
  // put your setup code here, to run once:
  Serial.begin(115200); // baud rate is 115200 
  //while (!Serial);

  if (!IMU.begin()) {
    Serial.print("Failed to initialize IMU! Error");
    while(1);
  }

  if(!BLE.begin()) {
    Serial.print("Failed to initialize BLE! Error");
    while(1);
  }

  BLE.setLocalName("SmartPen");
  BLE.setDeviceName("Nano33");
  BLE.setAdvertisedService(sensorService);

  sensorService.addCharacteristic(sampleChar);
  BLE.addService(sensorService);

  BLE.advertise();
  Serial.println("Advertising...");


}

void loop() {
  // put your main code here, to run repeatedly:

  BLEDevice central = BLE.central(); 

  Reading curr;
  Reading onepast; // @TODO: @Rishaan: Use later for low pass filtering
  Reading twopast; // @TODO: @Rishaan: Use later for low pass filtering


  unsigned long currentMillis = millis();

  /*Serial Output Version Shown Below - Test With Bluetooth Version

  IMU.readAcceleration(x, y, z);
  IMU.readGyroscope(gx, gy, gz);
  IMU.readMagneticField(magx, magy, magz);

  
  //Serial.print("X Value: ");
  Serial.print(x);
  Serial.print(",");

  //Serial.print("Y Value: ");
  Serial.print(y);
  Serial.print(",");

  //Serial.print("Z Value: ");
  Serial.print(z);
  Serial.print(",");

  //Serial.print("Gyro X Value: ");
  Serial.print(gx);
  Serial.print(",");

  //Serial.print("Gyro Y Value: ");
  Serial.print(gy);
  Serial.print(",");

  //Serial.print("Gyro Z Value: ");
  Serial.print(gz);
  Serial.print(",");

  Serial.print(magx);
  Serial.print(",");
  Serial.print(magy);
  Serial.print(",");
  Serial.println(magz);
  //Serial.println(",");\ */ //End of serial version demo

  // Start of Bluetooth Version Demo

  if(central) {
    Serial.print("Connected to central: ");
    Serial.println(central.address());
  } 

  while(central.connected()){
    // Read IMU Values directly into the struct
    unsigned long now = millis();

    if(now - lastSend >= 10) { // sends every 10ms, can we shorten this?
      lastSend = now; // update time
      //sensor readings
      IMU.readAcceleration(curr.accelx, curr.accely, curr.accelz);
      IMU.readGyroscope(curr.gx, curr.gy, curr.gz);
      IMU.readMagneticField(curr.magx, curr.magy, curr.magz);
      //bluetooth
      sampleChar.writeValue((uint8_t*)&curr, sizeof(curr));
      

    }
    

  }

  //Serial.println("----------");

  delay(100);


}
