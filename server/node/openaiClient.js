import { buildCustomModelPacketInput } from "../attackReceiver.js";

function normalizeMessages(messages = []) {
  return messages.map((message) => ({
    role: message.role === "system" ? "developer" : message.role,
    content: message.content,
  }));
}

function tryParseJson(text) {
  if (!text || typeof text !== "string") {
    return null;
  }

  try {
    return JSON.parse(text);
  } catch {
    return null;
  }
}

function extractOutputText(responseBody) {
  if (typeof responseBody?.output_text === "string" && responseBody.output_text) {
    return responseBody.output_text;
  }

  const textParts = [];

  for (const outputItem of responseBody?.output ?? []) {
    if (typeof outputItem?.text === "string") {
      textParts.push(outputItem.text);
    }

    for (const contentPart of outputItem?.content ?? []) {
      if (typeof contentPart?.text === "string") {
        textParts.push(contentPart.text);
      }
    }
  }

  return textParts.join("\n").trim();
}

export function buildOpenAiResponsesBody(
  recordOrLlmInput,
  {
    model = process.env.OPENAI_MODEL ?? "gpt-5.4-mini",
    reasoningEffort = process.env.OPENAI_REASONING_EFFORT ?? "low",
  } = {},
) {
  const llmInput = recordOrLlmInput?.messages ? recordOrLlmInput : buildCustomModelPacketInput(recordOrLlmInput);

  return {
    model,
    reasoning: { effort: reasoningEffort },
    input: normalizeMessages(llmInput.messages ?? []),
  };
}

export async function analyzePacketWithOpenAi(
  recordOrLlmInput,
  {
    apiKey = process.env.OPENAI_API_KEY,
    baseUrl = process.env.OPENAI_BASE_URL ?? "https://api.openai.com/v1",
    model = process.env.OPENAI_MODEL ?? "gpt-5.4-mini",
    reasoningEffort = process.env.OPENAI_REASONING_EFFORT ?? "low",
    fetchImpl = fetch,
  } = {},
) {
  if (!apiKey) {
    throw new Error("OPENAI_API_KEY is required to use the optional OpenAI packet analyzer");
  }

  const requestBody = buildOpenAiResponsesBody(recordOrLlmInput, {
    model,
    reasoningEffort,
  });

  const response = await fetchImpl(`${baseUrl.replace(/\/$/, "")}/responses`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${apiKey}`,
    },
    body: JSON.stringify(requestBody),
  });

  const responseText = await response.text();
  const responseBody = tryParseJson(responseText) ?? {};

  if (!response.ok) {
    throw new Error(responseBody?.error?.message || responseText || `OpenAI request failed with HTTP ${response.status}`);
  }

  const outputText = extractOutputText(responseBody);

  return {
    provider: "openai",
    model,
    reasoningEffort,
    outputText,
    parsedJson: tryParseJson(outputText),
    rawResponse: responseBody,
  };
}

export function createOpenAiPacketAnalyzer(options = {}) {
  return async function analyzeWithOpenAi(llmInput, record) {
    const analysis = await analyzePacketWithOpenAi(llmInput ?? record, options);

    return {
      ...analysis,
      attackType: record?.attackType ?? null,
      virtualDeviceId: record?.virtualDeviceId ?? null,
    };
  };
}
