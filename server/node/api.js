import express from "express";
import { buildCustomModelPacketInput, createAttackIngestHandler } from "../attackReceiver.js";

const app = express();
const port = Number(process.env.PORT ?? 3000);

app.use(express.json({ limit: "1mb" }));

app.get("/health", (req, res) => {
  res.json({
    status: "ok",
    service: "attack-ingest-node",
    time: new Date().toISOString(),
  });
});

app.post(
  "/ingest/attack",
  createAttackIngestHandler({
    onRecord: async (record) => {
      const modelInput = buildCustomModelPacketInput(record);

      console.log(
        JSON.stringify({
          message: "attack received",
          attackType: record.attackType,
          virtualDeviceId: record.virtualDeviceId,
          edgeNodeHint: record.mobility?.edgeNodeHint ?? null,
          fogNodeHint: record.mobility?.fogNodeHint ?? null,
          modelPacketFeatureKeys: Object.keys(modelInput.packetView.packetFeatures ?? {}),
        }),
      );

      // Plug the student's custom model in here.
      // Example:
      // const analysis = await yourCustomModel(modelInput, record);
      // console.log("custom model analysis", analysis);
      //
      // Optional OpenAI example:
      // import { createOpenAiPacketAnalyzer } from "./openaiClient.js";
      // const analyzeWithOpenAi = createOpenAiPacketAnalyzer();
      // const analysis = await analyzeWithOpenAi(modelInput, record);
    },
  }),
);

app.listen(port, "0.0.0.0", () => {
  console.log(`Node API listening on http://0.0.0.0:${port}`);
});
