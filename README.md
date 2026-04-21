# SDP Malicious Device Simulator

This workspace now contains a simple Expo / React Native app that sends **safe, dataset-derived attack records** to an edge or fog server over HTTP. The sender is designed for lab evaluation of your detection module and does **not** generate real exploit payloads or raw malware traffic.

## What the app does

- Runs on a single phone with Expo.
- Emulates multiple virtual nodes at once to reduce hardware cost.
- Alternates between `phone` and `vehicle` behavior, or you can force only one role.
- Simulates high mobility by changing speed, heading, network type, handovers, edge node hints, and fog node hints.
- At every time tick `t`, randomly selects an attack profile and POSTs it to your server as JSON.

## Paper and dataset grounding

The attack profiles in [`src/data/attackProfiles.js`](/Users/danielayepah/Desktop/Projects/sdp_malicious_devices/src/data/attackProfiles.js) are derived from the datasets mentioned in the bundled papers:

- [`1-s2.0-S0950705125008792-main.pdf`](/Users/danielayepah/Desktop/Projects/sdp_malicious_devices/1-s2.0-S0950705125008792-main.pdf): uses `IoT-23` and `CICIoT2023`.
- [`Zero-Day_Attack_Detection_in_IoT_Networks_Using_a_Residual_Vision_Transformer-Based_Approach_With_Zero-Shot_Learning.pdf`](/Users/danielayepah/Desktop/Projects/sdp_malicious_devices/Zero-Day_Attack_Detection_in_IoT_Networks_Using_a_Residual_Vision_Transformer-Based_Approach_With_Zero-Shot_Learning.pdf): discusses `IoT-23`, `CIC IoT 2023`, and `IoTID20`.
- [`Explainable_AI_for_zero-day_attack_detection_in_Io.pdf`](/Users/danielayepah/Desktop/Projects/sdp_malicious_devices/Explainable_AI_for_zero-day_attack_detection_in_Io.pdf): uses `Edge-IIoTset` and classes such as `DDoS_HTTP`, `DDoS_TCP`, `DDoS_UDP`, `Password`, `SQL_Injection`, `Port_Scanning`, `Vulnerability_Scanner`, `Backdoor`, `XSS`, and `MITM`.

## Should you bundle the full dataset on the phone?

Usually **no**.

For this use case, it is better to bundle only a **compact attack profile catalog** or a small pre-sampled JSON file rather than the raw full datasets:

- Full benchmark datasets are large and unnecessary on-device.
- The app only needs attack labels plus feature ranges or sampled feature rows.
- Keeping the phone lightweight helps battery life and demo stability.
- If you need offline operation, bundle only a reduced subset or summary statistics.

Recommended approach:

1. Keep the full dataset on your research workstation or fog node.
2. Pre-compute compact profile templates or a few thousand sampled rows.
3. Bundle only those templates on the device.

## File layout

- [`App.js`](/Users/danielayepah/Desktop/Projects/sdp_malicious_devices/App.js): Expo UI and HTTP sender.
- [`src/lib/attackGenerator.js`](/Users/danielayepah/Desktop/Projects/sdp_malicious_devices/src/lib/attackGenerator.js): random attack selection and payload creation.
- [`src/lib/mobility.js`](/Users/danielayepah/Desktop/Projects/sdp_malicious_devices/src/lib/mobility.js): high-mobility route and handover simulation.
- [`server/attackReceiver.js`](/Users/danielayepah/Desktop/Projects/sdp_malicious_devices/server/attackReceiver.js): server-side reader, Express handler, and custom-model packet-telemetry helpers.
- [`server/node/openaiClient.js`](/Users/danielayepah/Desktop/Projects/sdp_malicious_devices/server/node/openaiClient.js), [`server/python/openai_client.py`](/Users/danielayepah/Desktop/Projects/sdp_malicious_devices/server/python/openai_client.py), and [`server/java/OpenAiPacketClient.java`](/Users/danielayepah/Desktop/Projects/sdp_malicious_devices/server/java/OpenAiPacketClient.java): optional OpenAI Responses API example clients.

## Example payload

```json
{
  "simulatedAttack": true,
  "generatorMode": "dataset-derived-profile-replay",
  "virtualDeviceId": "virtual-1",
  "attack": {
    "label": "DDoS_HTTP",
    "sourceDatasets": ["Edge-IIoTset"],
    "features": {
      "requestRateRps": 71.12,
      "fanout": 9.24
    }
  },
  "mobility": {
    "simulatedHighMobility": true,
    "speedKph": 78.3,
    "edgeNodeHint": "edge-veh-2",
    "fogNodeHint": "fog-1"
  }
}
```

## Server-side reader function

Use the exported `readAttackRecord()` function to normalize a JSON body that arrives at your server:

```js
import express from "express";
import { createAttackIngestHandler } from "./server/attackReceiver.js";

const app = express();
app.use(express.json());

app.post(
  "/ingest/attack",
  createAttackIngestHandler({
    onRecord: async (record) => {
      console.log("attack received", record.attackType, record.virtualDeviceId);
      // Feed record.featureVector and record.mobility into your detector here.
    },
  }),
);

app.listen(3000, () => {
  console.log("Server listening on http://0.0.0.0:3000");
});
```

## Custom model packet-telemetry helper

The preferred wording in this repository is now **custom model** because students may plug in their own fine-tuned, local, or research models. The older `Llm` helper names are still exported for compatibility, but the custom-model aliases are the recommended ones.

Each backend includes matching helpers:

- Node.js in [`server/attackReceiver.js`](/Users/danielayepah/Desktop/Projects/sdp_malicious_devices/server/attackReceiver.js):
  `buildPacketTelemetryView(record)`, `buildCustomModelPacketInput(record)`, `analyzeAttackRecordWithCustomModel(record, analyzeWithModel)`
- Python in [`server/python/api.py`](/Users/danielayepah/Desktop/Projects/sdp_malicious_devices/server/python/api.py):
  `build_packet_telemetry_view(record)`, `build_custom_model_packet_input(record)`, `analyze_attack_record_with_custom_model(record, analyze_with_model)`
- Java in [`server/java/AttackRecordReader.java`](/Users/danielayepah/Desktop/Projects/sdp_malicious_devices/server/java/AttackRecordReader.java):
  `buildPacketTelemetryView(record)`, `buildCustomModelPacketInput(record)`, `analyzeAttackRecordWithCustomModel(record, analyzeWithModel)`

These helpers package the mobile sender output into a model-friendly structure. They expose packet-like and flow-like telemetry such as `packetRatePps`, `payloadBytes`, `flowDurationMs`, latency, jitter, handovers, and edge or fog hints.

Important: this Expo app sends **structured JSON telemetry**, not raw packet capture or PCAP files. If a student's model needs real packet bytes, you will need a different native capture pipeline outside Expo.

Example Node.js integration with a student custom model:

```js
import express from "express";
import {
  analyzeAttackRecordWithCustomModel,
  createAttackIngestHandler,
} from "./server/attackReceiver.js";

const app = express();
app.use(express.json());

app.post(
  "/ingest/attack",
  createAttackIngestHandler({
    onRecord: async (record) => {
      const { analysis } = await analyzeAttackRecordWithCustomModel(record, async (modelInput) => {
        // Replace this block with the student's model inference code.
        console.log("Send this telemetry to the custom model:", modelInput.packetView);

        return {
          summary: `${record.attackType} telemetry detected from ${record.virtualDeviceId}`,
          suspectedAttack: record.attackType,
          confidence: 0.92,
          indicators: Object.keys(modelInput.packetView.packetFeatures),
          mobilityImpact: "Frequent handovers may amplify jitter and packet loss.",
          recommendedAction: "Quarantine the device session and inspect the target edge node.",
        };
      });

      console.log("custom model analysis", analysis);
    },
  }),
);
```

If you only want the custom-model payload without running the model immediately:

```js
import { buildCustomModelPacketInput, readAttackRecord } from "./server/attackReceiver.js";

const record = readAttackRecord(req);
const modelInput = buildCustomModelPacketInput(record);

console.log(modelInput.packetView);
console.log(modelInput.messages);
```

Python example:

```python
from server.python.api import build_custom_model_packet_input, read_attack_record

record = read_attack_record(body)
model_input = build_custom_model_packet_input(record)

print(model_input["packetView"])
print(model_input["messages"])
```

Java example:

```java
Map<String, Object> record = AttackRecordReader.readAttackRecord(body);
Map<String, Object> modelInput = AttackRecordReader.buildCustomModelPacketInput(record);

System.out.println(modelInput.get("packetView"));
System.out.println(modelInput.get("messages"));
```

## Optional OpenAI example clients

If a student wants a ready-made reference implementation before wiring their own model, this repository also includes optional OpenAI-backed examples:

- Node.js: [`server/node/openaiClient.js`](/Users/danielayepah/Desktop/Projects/sdp_malicious_devices/server/node/openaiClient.js)
- Python: [`server/python/openai_client.py`](/Users/danielayepah/Desktop/Projects/sdp_malicious_devices/server/python/openai_client.py)
- Java: [`server/java/OpenAiPacketClient.java`](/Users/danielayepah/Desktop/Projects/sdp_malicious_devices/server/java/OpenAiPacketClient.java)

These example clients call the OpenAI **Responses API** using the same packet-telemetry payload built by the custom-model helpers. They are optional reference clients only. Students can ignore them and plug in their own models instead.

These repository examples call the HTTP API directly with built-in runtime libraries, so there is no extra OpenAI SDK package to install just to test the optional path.

Helpful official docs:

- Quickstart: [developers.openai.com/api/docs/quickstart](https://developers.openai.com/api/docs/quickstart)
- Text generation and Responses API usage: [developers.openai.com/api/docs/guides/text](https://developers.openai.com/api/docs/guides/text)
- Model selection: [developers.openai.com/api/docs/models](https://developers.openai.com/api/docs/models)

To use the optional OpenAI examples, export an API key first:

```bash
export OPENAI_API_KEY="your_api_key_here"
```

The example OpenAI clients in this repository default to:

- `OPENAI_MODEL=gpt-5.4-mini`
- `OPENAI_REASONING_EFFORT=low`

That default is a repository choice to keep student lab cost and latency lower. OpenAI's docs recommend `gpt-5.4` when you are not sure where to start, and smaller variants such as `gpt-5.4-mini` or `gpt-5.4-nano` when optimizing for latency or cost.

### Node.js OpenAI example

```js
import express from "express";
import {
  analyzeAttackRecordWithCustomModel,
  createAttackIngestHandler,
} from "./server/attackReceiver.js";
import { createOpenAiPacketAnalyzer } from "./server/node/openaiClient.js";

const analyzeWithOpenAi = createOpenAiPacketAnalyzer();
const app = express();
app.use(express.json());

app.post(
  "/ingest/attack",
  createAttackIngestHandler({
    onRecord: async (record) => {
      const { analysis } = await analyzeAttackRecordWithCustomModel(record, analyzeWithOpenAi);
      console.log("OpenAI analysis", analysis);
    },
  }),
);
```

### Python OpenAI example

```python
from fastapi import Body, FastAPI

from server.python.api import analyze_attack_record_with_custom_model, read_attack_record
from server.python.openai_client import create_openai_packet_analyzer

analyze_with_openai = create_openai_packet_analyzer()
app = FastAPI()


@app.post("/ingest/attack")
async def ingest_attack(body: dict = Body(...)):
    record = read_attack_record(body)
    result = await analyze_attack_record_with_custom_model(record, analyze_with_openai)
    return {"accepted": True, "analysis": result["analysis"]}
```

### Java OpenAI example

```java
OpenAiPacketClient openAiClient = new OpenAiPacketClient();

Map<String, Object> result =
    AttackRecordReader.analyzeAttackRecordWithCustomModel(
        record,
        openAiClient::analyzeForCustomModelCallback);

System.out.println(result.get("analysis"));
```

## Server APIs for Node.js, Python, and Java

You now have three server-side API examples in this workspace:

- [`server/node/api.js`](/Users/danielayepah/Desktop/Projects/sdp_malicious_devices/server/node/api.js) and [`server/node/openaiClient.js`](/Users/danielayepah/Desktop/Projects/sdp_malicious_devices/server/node/openaiClient.js): Express API plus optional OpenAI client example for Node.js
- [`server/python/api.py`](/Users/danielayepah/Desktop/Projects/sdp_malicious_devices/server/python/api.py) and [`server/python/openai_client.py`](/Users/danielayepah/Desktop/Projects/sdp_malicious_devices/server/python/openai_client.py): FastAPI API plus optional OpenAI client example for Python
- [`server/java/AttackIngestApplication.java`](/Users/danielayepah/Desktop/Projects/sdp_malicious_devices/server/java/AttackIngestApplication.java), [`server/java/AttackIngestController.java`](/Users/danielayepah/Desktop/Projects/sdp_malicious_devices/server/java/AttackIngestController.java), [`server/java/AttackRecordReader.java`](/Users/danielayepah/Desktop/Projects/sdp_malicious_devices/server/java/AttackRecordReader.java), and [`server/java/OpenAiPacketClient.java`](/Users/danielayepah/Desktop/Projects/sdp_malicious_devices/server/java/OpenAiPacketClient.java): Spring Boot API pieces plus optional OpenAI client example for Java

All three expose the same routes:

- `GET /health`
- `POST /ingest/attack`

### Node.js API

Install Express in the server project you want to use:

```bash
npm install express
```

Then run:

```bash
node /Users/danielayepah/Desktop/Projects/sdp_malicious_devices/server/node/api.js
```

### Python API

Install dependencies:

```bash
pip install -r /Users/danielayepah/Desktop/Projects/sdp_malicious_devices/server/python/requirements.txt
```

Then run:

```bash
python /Users/danielayepah/Desktop/Projects/sdp_malicious_devices/server/python/api.py
```

### Java API

Drop the Java files into an existing Spring Boot app under the package:

```text
com.sdp.maliciousdevices.api
```

Then start your Spring Boot application as usual. The controller will expose:

```text
POST /ingest/attack
GET /health
```

If you do not already have a Spring Boot app, I can scaffold the full Maven project for you next.

## Install and run on iPhone or Android

Install packages first:

```bash
npm install
```

Start the Expo development server:

```bash
npm run start
```

### Install on iPhone

1. Install **Expo Go** from the iPhone App Store.
2. Make sure the iPhone and your development computer are on the same Wi-Fi network.
3. Run `npm run start` in this project.
4. When the Expo QR code appears in the terminal or browser, scan it with the iPhone Camera app.
5. Open the link in **Expo Go** to launch **SDP Malicious Device Simulator**.

If you are testing on the iOS Simulator on a Mac, you can also run:

```bash
npm run ios
```

### Install on Android

1. Install **Expo Go** from the Google Play Store.
2. Make sure the Android phone and your development computer are on the same Wi-Fi network.
3. Run `npm run start` in this project.
4. Open **Expo Go** on the phone and scan the QR code shown by Expo.
5. The app will load on the device.

If you are testing on an Android emulator, you can also run:

```bash
npm run android
```

### Set the server URL in the app

On the phone, set the server URL to your edge or fog node endpoint, for example:

```text
http://192.168.1.10:3000/ingest/attack
```

Use your computer's local network IP address, not `localhost`, when the phone is sending data to a server running on your workstation.

### If you want a real installable app package

This repository is currently set up as an Expo project for development with Expo Go. If you want a standalone `.apk`, `.aab`, or iPhone build instead of opening it through Expo Go, the next step is to create an Expo EAS build.

## Notes

- This sender produces **labeled synthetic replay records** that are grounded in paper datasets.
- If your detector expects low-level packet capture instead of JSON events, you will need a different sender architecture outside Expo because React Native does not give direct raw packet generation APIs.
