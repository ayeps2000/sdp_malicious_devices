function assertObject(value, label) {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw new Error(`${label} must be an object`);
  }
}

function pruneNullish(input) {
  if (!input || typeof input !== "object" || Array.isArray(input)) {
    return {};
  }

  return Object.fromEntries(Object.entries(input).filter(([, value]) => value !== undefined && value !== null));
}

function isNormalizedAttackRecord(value) {
  return Boolean(
    value &&
      typeof value === "object" &&
      !Array.isArray(value) &&
      value.virtualDeviceId &&
      value.featureVector &&
      value.mobility,
  );
}

export function readAttackRecord(requestOrBody) {
  const body = requestOrBody?.body ?? requestOrBody;

  assertObject(body, "Request body");
  assertObject(body.attack, "attack");
  assertObject(body.mobility, "mobility");

  if (body.simulatedAttack !== true) {
    throw new Error("Expected simulatedAttack=true");
  }

  if (!body.virtualDeviceId) {
    throw new Error("virtualDeviceId is required");
  }

  if (!body.attack.label) {
    throw new Error("attack.label is required");
  }

  return {
    receivedAt: new Date().toISOString(),
    sessionId: body.sessionId ?? "unknown-session",
    virtualDeviceId: body.virtualDeviceId,
    attackType: body.attack.label,
    attackFamily: body.attack.family ?? "unknown-family",
    severity: body.attack.severity ?? "unknown-severity",
    datasets: body.attack.sourceDatasets ?? [],
    featureVector: body.attack.features ?? {},
    mobility: body.mobility,
    networkContext: body.networkContext ?? {},
    raw: body,
  };
}

export function buildPacketTelemetryView(recordOrBody) {
  const record = isNormalizedAttackRecord(recordOrBody) ? recordOrBody : readAttackRecord(recordOrBody);
  const raw = pruneNullish(record.raw);
  const sourceDevice = pruneNullish(raw.sourceDevice);
  const attack = pruneNullish(raw.attack);

  return {
    packetSourceNote:
      "Structured mobile telemetry derived from simulated packet and flow features. This is not a raw PCAP capture.",
    observedAt: raw.observedAt ?? record.receivedAt,
    receivedAt: record.receivedAt,
    sessionId: record.sessionId,
    virtualDeviceId: record.virtualDeviceId,
    sourceDevice: pruneNullish({
      physicalDeviceType: sourceDevice.physicalDeviceType ?? "phone",
      emulatedRole: sourceDevice.emulatedRole,
      budgetMode: sourceDevice.budgetMode,
    }),
    attack: pruneNullish({
      type: record.attackType,
      family: record.attackFamily,
      severity: record.severity,
      transport: attack.transport,
      semanticHint: attack.semanticHint,
    }),
    packetFeatures: pruneNullish(record.featureVector),
    mobility: pruneNullish(record.mobility),
    networkContext: pruneNullish(record.networkContext),
    sourceDatasets: Array.isArray(record.datasets) ? record.datasets : [],
    sourcePapers: Array.isArray(attack.sourcePapers) ? attack.sourcePapers : [],
  };
}

export function buildLlmPacketInput(
  recordOrBody,
  {
    question = "Analyze this mobile-device telemetry, explain the most likely malicious behavior, list the strongest indicators, describe any mobility impact, and recommend the next containment step.",
    responseFormat = "Return JSON with keys summary, suspectedAttack, confidence, indicators, mobilityImpact, and recommendedAction.",
  } = {},
) {
  const packetView = buildPacketTelemetryView(recordOrBody);
  const systemPrompt =
    "You analyze packet-like telemetry from a mobile attack simulator. The input is structured JSON, not raw packet capture. Treat packetFeatures as extracted flow and packet measurements, then combine them with mobility and network context.";
  const userPrompt = `${question}\n\n${responseFormat}\n\nMobile packet telemetry:\n${JSON.stringify(packetView, null, 2)}`;

  return {
    packetView,
    systemPrompt,
    userPrompt,
    developerPrompt: systemPrompt,
    messages: [
      { role: "developer", content: systemPrompt },
      { role: "user", content: userPrompt },
    ],
    suggestedResponseShape: {
      summary: "string",
      suspectedAttack: "string",
      confidence: "number between 0 and 1",
      indicators: ["string"],
      mobilityImpact: "string",
      recommendedAction: "string",
    },
  };
}

export async function analyzeAttackRecordWithLlm(recordOrBody, analyzeWithLlm, options) {
  if (typeof analyzeWithLlm !== "function") {
    throw new Error("analyzeWithLlm must be a function");
  }

  const record = isNormalizedAttackRecord(recordOrBody) ? recordOrBody : readAttackRecord(recordOrBody);
  const llmInput = buildLlmPacketInput(record, options);
  const analysis = await analyzeWithLlm(llmInput, record);

  return {
    record,
    llmInput,
    analysis,
  };
}

export function buildCustomModelPacketInput(recordOrBody, options) {
  return buildLlmPacketInput(recordOrBody, options);
}

export async function analyzeAttackRecordWithCustomModel(recordOrBody, analyzeWithModel, options) {
  return analyzeAttackRecordWithLlm(recordOrBody, analyzeWithModel, options);
}

export function createAttackIngestHandler({ onRecord } = {}) {
  return async function attackIngestHandler(req, res) {
    try {
      const normalized = readAttackRecord(req);

      if (onRecord) {
        await onRecord(normalized);
      }

      res.status(202).json({
        accepted: true,
        attackType: normalized.attackType,
        virtualDeviceId: normalized.virtualDeviceId,
        receivedAt: normalized.receivedAt,
      });
    } catch (error) {
      res.status(400).json({
        accepted: false,
        error: error instanceof Error ? error.message : "Unknown ingest error",
      });
    }
  };
}
