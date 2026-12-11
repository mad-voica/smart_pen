#include "stream.h"
#include <stdlib.h>
TCN model;
char line[320]; unsigned len=0; unsigned long sample=0;
void setup(){ 
  pinMode(3, INPUT_PULLDOWN); 
  pinMode(4, INPUT_PULLDOWN); 
  Serial.begin(115200); 
}
void loop(){
 while(Serial.available()) {
  char ch=Serial.read();
  if(ch=='\r') continue;
  if(ch!='\n'){ if(len<sizeof(line)-1) line[len++]=ch; else len=0; continue; }
  line[len]=0; len=0;
  if(strcmp(line,"RESET")==0){ model=TCN(); sample=0; Serial.println("READY"); continue; }
  float x[10],y[2]; char* p=line; bool ok=true;
  for(int i=0;i<10;i++){ char* end; x[i]=strtof(p,&end); if(end==p || (i<9 && *end!=',')){ok=false;break;} p=end+1; }
  if(!ok){Serial.println("ERROR");continue;}
  unsigned long start=micros(); model.step(x,y); unsigned long elapsed=micros()-start;
  Serial.print(sample++); Serial.print(','); Serial.print(y[0],9); Serial.print(','); Serial.print(y[1],9); Serial.print(','); Serial.println(elapsed);
 }
}
