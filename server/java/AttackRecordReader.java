package com.sdp.maliciousdevices.api;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.time.Instant;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.BiFunction;

public final class AttackRecordReader {
  private static final ObjectMapper OBJECT_MAPPER = new ObjectMapper();
  private static final String DEFAULT_QUESTION =
      "Analyze this mobile-device telemetry, explain the most likely malicious behavior, "
          + "list the strongest indicators, describe any mobility impact, and recommend "
          + "the next containment step.";
  private static final String DEFAULT_RESPONSE_FORMAT =
      "Return JSON with keys summary, suspectedAttack, confidence, indicators, "
          + "mobilityImpact, and recommendedAction.";

  private AttackRecordReader() {}

  public static Map<String, Object> readAttackRecord(Map<String, Object> body) {
    Map<String, Object> safeBody = assertObject(body, "Request body");
    Map<String, Object> attack = assertObject(safeBody.get("attack"), "attack");
    Map<String, Object> mobility = assertObject(safeBody.get("mobility"), "mobility");

    if (!Boolean.TRUE.equals(safeBody.get("simulatedAttack"))) {
      throw new IllegalArgumentException("Expected simulatedAttack=true");
    }

    String virtualDeviceId = requireString(safeBody.get("virtualDeviceId"), "virtualDeviceId is required");
    String attackLabel = requireString(attack.get("label"), "attack.label is required");

    Map<String, Object> normalized = new LinkedHashMap<>();
    normalized.put("receivedAt", Instant.now().toString());
    normalized.put("sessionId", safeBody.getOrDefault("sessionId", "unknown-session"));
    normalized.put("virtualDeviceId", virtualDeviceId);
    normalized.put("attackType", attackLabel);
    normalized.put("attackFamily", attack.getOrDefault("family", "unknown-family"));
    normalized.put("severity", attack.getOrDefault("severity", "unknown-severity"));
    normalized.put("datasets", asList(attack.get("sourceDatasets")));
    normalized.put("featureVector", asMap(attack.get("features")));
    normalized.put("mobility", mobility);
    normalized.put("networkContext", asMap(safeBody.get("networkContext")));
    normalized.put("raw", safeBody);
    return normalized;
  }

  public static Map<String, Object> buildPacketTelemetryView(Map<String, Object> recordOrBody) {
    Map<String, Object> record = isNormalizedAttackRecord(recordOrBody) ? recordOrBody : readAttackRecord(recordOrBody);
    Map<String, Object> raw = pruneNullish(asMap(record.get("raw")));
    Map<String, Object> sourceDevice = pruneNullish(asMap(raw.get("sourceDevice")));
    Map<String, Object> attack = pruneNullish(asMap(raw.get("attack")));

    Map<String, Object> packetView = new LinkedHashMap<>();
    packetView.put(
        "packetSourceNote",
        "Structured mobile telemetry derived from simulated packet and flow features. "
            + "This is not a raw PCAP capture.");
    packetView.put("observedAt", raw.getOrDefault("observedAt", record.get("receivedAt")));
    packetView.put("receivedAt", record.get("receivedAt"));
    packetView.put("sessionId", record.get("sessionId"));
    packetView.put("virtualDeviceId", record.get("virtualDeviceId"));
    packetView.put(
        "sourceDevice",
        pruneNullish(
            mapOf(
                "physicalDeviceType", sourceDevice.getOrDefault("physicalDeviceType", "phone"),
                "emulatedRole", sourceDevice.get("emulatedRole"),
                "budgetMode", sourceDevice.get("budgetMode"))));
    packetView.put(
        "attack",
        pruneNullish(
            mapOf(
                "type", record.get("attackType"),
                "family", record.get("attackFamily"),
                "severity", record.get("severity"),
                "transport", attack.get("transport"),
                "semanticHint", attack.get("semanticHint"))));
    packetView.put("packetFeatures", pruneNullish(asMap(record.get("featureVector"))));
    packetView.put("mobility", pruneNullish(asMap(record.get("mobility"))));
    packetView.put("networkContext", pruneNullish(asMap(record.get("networkContext"))));
    packetView.put("sourceDatasets", asList(record.get("datasets")));
    packetView.put("sourcePapers", asList(attack.get("sourcePapers")));
    return packetView;
  }

  public static Map<String, Object> buildLlmPacketInput(Map<String, Object> recordOrBody) {
    return buildLlmPacketInput(recordOrBody, DEFAULT_QUESTION, DEFAULT_RESPONSE_FORMAT);
  }

  public static Map<String, Object> buildLlmPacketInput(
      Map<String, Object> recordOrBody, String question, String responseFormat) {
    Map<String, Object> packetView = buildPacketTelemetryView(recordOrBody);
    String systemPrompt =
        "You analyze packet-like telemetry from a mobile attack simulator. "
            + "The input is structured JSON, not raw packet capture. Treat packetFeatures as "
            + "extracted flow and packet measurements, then combine them with mobility and network context.";
    String userPrompt =
        question
            + "\n\n"
            + responseFormat
            + "\n\nMobile packet telemetry:\n"
            + toPrettyJson(packetView);

    Map<String, Object> responseShape = new LinkedHashMap<>();
    responseShape.put("summary", "string");
    responseShape.put("suspectedAttack", "string");
    responseShape.put("confidence", "number between 0 and 1");
    responseShape.put("indicators", List.of("string"));
    responseShape.put("mobilityImpact", "string");
    responseShape.put("recommendedAction", "string");

    Map<String, Object> llmInput = new LinkedHashMap<>();
    llmInput.put("packetView", packetView);
    llmInput.put("systemPrompt", systemPrompt);
    llmInput.put("userPrompt", userPrompt);
    llmInput.put("developerPrompt", systemPrompt);
    llmInput.put("messages", List.of(message("developer", systemPrompt), message("user", userPrompt)));
    llmInput.put("suggestedResponseShape", responseShape);
    return llmInput;
  }

  public static Map<String, Object> analyzeAttackRecordWithLlm(
      Map<String, Object> recordOrBody, BiFunction<Map<String, Object>, Map<String, Object>, Object> analyzeWithLlm) {
    return analyzeAttackRecordWithLlm(recordOrBody, analyzeWithLlm, DEFAULT_QUESTION, DEFAULT_RESPONSE_FORMAT);
  }

  public static Map<String, Object> buildCustomModelPacketInput(Map<String, Object> recordOrBody) {
    return buildLlmPacketInput(recordOrBody);
  }

  public static Map<String, Object> buildCustomModelPacketInput(
      Map<String, Object> recordOrBody, String question, String responseFormat) {
    return buildLlmPacketInput(recordOrBody, question, responseFormat);
  }

  public static Map<String, Object> analyzeAttackRecordWithLlm(
      Map<String, Object> recordOrBody,
      BiFunction<Map<String, Object>, Map<String, Object>, Object> analyzeWithLlm,
      String question,
      String responseFormat) {
    if (analyzeWithLlm == null) {
      throw new IllegalArgumentException("analyzeWithLlm must be a function");
    }

    Map<String, Object> record = isNormalizedAttackRecord(recordOrBody) ? recordOrBody : readAttackRecord(recordOrBody);
    Map<String, Object> llmInput = buildLlmPacketInput(record, question, responseFormat);
    Object analysis = analyzeWithLlm.apply(llmInput, record);

    Map<String, Object> result = new LinkedHashMap<>();
    result.put("record", record);
    result.put("llmInput", llmInput);
    result.put("analysis", analysis);
    return result;
  }

  public static Map<String, Object> analyzeAttackRecordWithCustomModel(
      Map<String, Object> recordOrBody,
      BiFunction<Map<String, Object>, Map<String, Object>, Object> analyzeWithModel) {
    return analyzeAttackRecordWithLlm(recordOrBody, analyzeWithModel);
  }

  public static Map<String, Object> analyzeAttackRecordWithCustomModel(
      Map<String, Object> recordOrBody,
      BiFunction<Map<String, Object>, Map<String, Object>, Object> analyzeWithModel,
      String question,
      String responseFormat) {
    return analyzeAttackRecordWithLlm(recordOrBody, analyzeWithModel, question, responseFormat);
  }

  @SuppressWarnings("unchecked")
  private static Map<String, Object> assertObject(Object value, String label) {
    if (!(value instanceof Map<?, ?> mapValue)) {
      throw new IllegalArgumentException(label + " must be an object");
    }
    return (Map<String, Object>) mapValue;
  }

  @SuppressWarnings("unchecked")
  private static Map<String, Object> asMap(Object value) {
    if (value instanceof Map<?, ?> mapValue) {
      return (Map<String, Object>) mapValue;
    }
    return Collections.emptyMap();
  }

  private static Map<String, Object> pruneNullish(Map<String, Object> value) {
    Map<String, Object> result = new LinkedHashMap<>();
    for (Map.Entry<String, Object> entry : value.entrySet()) {
      if (entry.getValue() != null) {
        result.put(entry.getKey(), entry.getValue());
      }
    }
    return result;
  }

  @SuppressWarnings("unchecked")
  private static List<Object> asList(Object value) {
    if (value instanceof List<?> listValue) {
      return (List<Object>) listValue;
    }
    return List.of();
  }

  private static boolean isNormalizedAttackRecord(Map<String, Object> value) {
    return value != null
        && value.get("virtualDeviceId") instanceof String
        && value.get("featureVector") instanceof Map<?, ?>
        && value.get("mobility") instanceof Map<?, ?>;
  }

  private static Map<String, Object> message(String role, String content) {
    Map<String, Object> message = new LinkedHashMap<>();
    message.put("role", role);
    message.put("content", content);
    return message;
  }

  private static Map<String, Object> mapOf(Object... values) {
    Map<String, Object> result = new LinkedHashMap<>();
    for (int index = 0; index < values.length; index += 2) {
      result.put((String) values[index], values[index + 1]);
    }
    return result;
  }

  private static String toPrettyJson(Map<String, Object> value) {
    try {
      return OBJECT_MAPPER.writerWithDefaultPrettyPrinter().writeValueAsString(value);
    } catch (JsonProcessingException error) {
      return value.toString();
    }
  }

  private static String requireString(Object value, String errorMessage) {
    if (value instanceof String stringValue && !stringValue.isBlank()) {
      return stringValue;
    }
    throw new IllegalArgumentException(errorMessage);
  }
}
