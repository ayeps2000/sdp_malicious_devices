package com.sdp.maliciousdevices.api;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

public final class OpenAiPacketClient {
  private static final ObjectMapper OBJECT_MAPPER = new ObjectMapper();

  private final HttpClient httpClient;
  private final String apiKey;
  private final String baseUrl;
  private final String model;
  private final String reasoningEffort;

  public OpenAiPacketClient() {
    this(
        System.getenv("OPENAI_API_KEY"),
        System.getenv().getOrDefault("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        System.getenv().getOrDefault("OPENAI_MODEL", "gpt-5.4-mini"),
        System.getenv().getOrDefault("OPENAI_REASONING_EFFORT", "low"));
  }

  public OpenAiPacketClient(String apiKey, String baseUrl, String model, String reasoningEffort) {
    if (apiKey == null || apiKey.isBlank()) {
      throw new IllegalArgumentException("OPENAI_API_KEY is required to use the optional OpenAI packet analyzer");
    }

    this.httpClient = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(20)).build();
    this.apiKey = apiKey;
    this.baseUrl = baseUrl.endsWith("/") ? baseUrl.substring(0, baseUrl.length() - 1) : baseUrl;
    this.model = model;
    this.reasoningEffort = reasoningEffort;
  }

  public Map<String, Object> analyze(Map<String, Object> recordOrLlmInput) throws IOException, InterruptedException {
    Map<String, Object> requestBody = buildRequestBody(recordOrLlmInput);
    String serializedBody = OBJECT_MAPPER.writeValueAsString(requestBody);

    HttpRequest request =
        HttpRequest.newBuilder()
            .uri(URI.create(baseUrl + "/responses"))
            .timeout(Duration.ofSeconds(60))
            .header("Content-Type", "application/json")
            .header("Authorization", "Bearer " + apiKey)
            .POST(HttpRequest.BodyPublishers.ofString(serializedBody))
            .build();

    HttpResponse<String> response = httpClient.send(request, HttpResponse.BodyHandlers.ofString());
    JsonNode responseJson =
        response.body() == null || response.body().isBlank() ? OBJECT_MAPPER.createObjectNode() : OBJECT_MAPPER.readTree(response.body());

    if (response.statusCode() >= 400) {
      throw new IllegalArgumentException("OpenAI request failed: " + extractErrorMessage(responseJson, response.statusCode()));
    }

    String outputText = extractOutputText(responseJson);
    Map<String, Object> result = new LinkedHashMap<>();
    result.put("provider", "openai");
    result.put("model", model);
    result.put("reasoningEffort", reasoningEffort);
    result.put("outputText", outputText);
    result.put("parsedJson", tryParseJson(outputText));
    result.put("rawResponse", OBJECT_MAPPER.convertValue(responseJson, new TypeReference<Map<String, Object>>() {}));
    return result;
  }

  public Map<String, Object> analyzeRecord(Map<String, Object> record) throws IOException, InterruptedException {
    return analyze(AttackRecordReader.buildCustomModelPacketInput(record));
  }

  public Map<String, Object> analyzeForCustomModelCallback(
      Map<String, Object> llmInput, Map<String, Object> record) {
    try {
      Map<String, Object> analysis = analyze(llmInput != null ? llmInput : record);
      analysis.put("attackType", record.get("attackType"));
      analysis.put("virtualDeviceId", record.get("virtualDeviceId"));
      return analysis;
    } catch (InterruptedException error) {
      Thread.currentThread().interrupt();
      throw new IllegalStateException("OpenAI request was interrupted", error);
    } catch (IOException error) {
      throw new IllegalStateException("OpenAI request failed", error);
    }
  }

  private Map<String, Object> buildRequestBody(Map<String, Object> recordOrLlmInput) {
    Map<String, Object> llmInput =
        hasMessages(recordOrLlmInput) ? recordOrLlmInput : AttackRecordReader.buildCustomModelPacketInput(recordOrLlmInput);

    Map<String, Object> body = new LinkedHashMap<>();
    body.put("model", model);
    body.put("reasoning", Map.of("effort", reasoningEffort));
    body.put("input", normalizeMessages(asListOfMaps(llmInput.get("messages"))));
    return body;
  }

  private static boolean hasMessages(Map<String, Object> value) {
    return value != null && value.get("messages") instanceof List<?>;
  }

  private static List<Map<String, Object>> normalizeMessages(List<Map<String, Object>> messages) {
    List<Map<String, Object>> normalized = new ArrayList<>();
    for (Map<String, Object> message : messages) {
      Map<String, Object> next = new LinkedHashMap<>();
      Object role = message.get("role");
      next.put("role", "system".equals(role) ? "developer" : role);
      next.put("content", message.get("content"));
      normalized.add(next);
    }
    return normalized;
  }

  private static String extractOutputText(JsonNode responseJson) {
    JsonNode outputTextNode = responseJson.get("output_text");
    if (outputTextNode != null && outputTextNode.isTextual()) {
      return outputTextNode.asText();
    }

    StringBuilder builder = new StringBuilder();
    JsonNode output = responseJson.get("output");
    if (output != null && output.isArray()) {
      for (JsonNode outputItem : output) {
        JsonNode directText = outputItem.get("text");
        if (directText != null && directText.isTextual()) {
          appendLine(builder, directText.asText());
        }

        JsonNode content = outputItem.get("content");
        if (content != null && content.isArray()) {
          for (JsonNode contentItem : content) {
            JsonNode text = contentItem.get("text");
            if (text != null && text.isTextual()) {
              appendLine(builder, text.asText());
            }
          }
        }
      }
    }

    return builder.toString().trim();
  }

  private static void appendLine(StringBuilder builder, String value) {
    if (value == null || value.isBlank()) {
      return;
    }

    if (builder.length() > 0) {
      builder.append('\n');
    }
    builder.append(value);
  }

  private static Object tryParseJson(String text) {
    if (text == null || text.isBlank()) {
      return null;
    }

    try {
      return OBJECT_MAPPER.readValue(text, new TypeReference<Map<String, Object>>() {});
    } catch (JsonProcessingException ignored) {
      try {
        return OBJECT_MAPPER.readValue(text, new TypeReference<List<Object>>() {});
      } catch (JsonProcessingException innerIgnored) {
        return null;
      }
    }
  }

  private static String extractErrorMessage(JsonNode responseJson, int statusCode) {
    JsonNode errorNode = responseJson.path("error").path("message");
    if (errorNode.isTextual()) {
      return errorNode.asText();
    }
    return "HTTP " + statusCode;
  }

  @SuppressWarnings("unchecked")
  private static List<Map<String, Object>> asListOfMaps(Object value) {
    if (!(value instanceof List<?> rawList)) {
      return List.of();
    }

    List<Map<String, Object>> result = new ArrayList<>();
    for (Object item : rawList) {
      if (item instanceof Map<?, ?> rawMap) {
        result.add((Map<String, Object>) rawMap);
      }
    }
    return result;
  }
}
