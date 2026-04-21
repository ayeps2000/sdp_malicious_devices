package com.sdp.maliciousdevices.api;

import java.time.Instant;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RestController;

@RestController
public class AttackIngestController {
  @GetMapping("/health")
  public Map<String, Object> health() {
    Map<String, Object> response = new LinkedHashMap<>();
    response.put("status", "ok");
    response.put("service", "attack-ingest-java");
    response.put("time", Instant.now().toString());
    return response;
  }

  @PostMapping("/ingest/attack")
  public ResponseEntity<Map<String, Object>> ingestAttack(@RequestBody Map<String, Object> body) {
    try {
      Map<String, Object> record = AttackRecordReader.readAttackRecord(body);
      Map<String, Object> modelInput = AttackRecordReader.buildCustomModelPacketInput(record);

      System.out.println(
          String.format(
              "attack received type=%s virtualDeviceId=%s edgeNode=%s fogNode=%s modelPacketFeatureKeys=%s",
              record.get("attackType"),
              record.get("virtualDeviceId"),
              extractNodeHint(record, "edgeNodeHint"),
              extractNodeHint(record, "fogNodeHint"),
              extractModelPacketFeatureKeys(modelInput)));

      // Plug the student's custom model in here.
      // Example:
      // Map<String, Object> result =
      //     AttackRecordReader.analyzeAttackRecordWithCustomModel(record, (input, normalizedRecord) -> {
      //       System.out.println(input.get("messages"));
      //       return Map.of("summary", normalizedRecord.get("attackType"));
      //     });
      // System.out.println("custom model analysis " + result.get("analysis"));
      //
      // Optional OpenAI example:
      // OpenAiPacketClient openAiClient = new OpenAiPacketClient();
      // Map<String, Object> result =
      //     AttackRecordReader.analyzeAttackRecordWithCustomModel(record, openAiClient::analyzeForCustomModelCallback);

      Map<String, Object> response = new LinkedHashMap<>();
      response.put("accepted", true);
      response.put("attackType", record.get("attackType"));
      response.put("virtualDeviceId", record.get("virtualDeviceId"));
      response.put("receivedAt", record.get("receivedAt"));
      return ResponseEntity.status(HttpStatus.ACCEPTED).body(response);
    } catch (IllegalArgumentException error) {
      Map<String, Object> response = new LinkedHashMap<>();
      response.put("accepted", false);
      response.put("error", error.getMessage());
      return ResponseEntity.status(HttpStatus.BAD_REQUEST).body(response);
    }
  }

  @SuppressWarnings("unchecked")
  private static Object extractNodeHint(Map<String, Object> record, String key) {
    Object mobilityObject = record.get("mobility");
    if (mobilityObject instanceof Map<?, ?> mobilityMap) {
      return ((Map<String, Object>) mobilityMap).get(key);
    }
    return null;
  }

  @SuppressWarnings("unchecked")
  private static Object extractModelPacketFeatureKeys(Map<String, Object> modelInput) {
    Object packetViewObject = modelInput.get("packetView");
    if (packetViewObject instanceof Map<?, ?> packetViewMap) {
      Object packetFeaturesObject = ((Map<String, Object>) packetViewMap).get("packetFeatures");
      if (packetFeaturesObject instanceof Map<?, ?> packetFeaturesMap) {
        return ((Map<String, Object>) packetFeaturesMap).keySet();
      }
    }
    return List.of();
  }
}
