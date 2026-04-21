import React, { useEffect, useRef, useState } from "react";
import {
  Pressable,
  SafeAreaView,
  ScrollView,
  StatusBar,
  StyleSheet,
  Text,
  TextInput,
  View,
} from "react-native";
import { buildAttackRecord } from "./src/lib/attackGenerator.js";

const MIX_OPTIONS = [
  { key: "mixed", label: "Mixed" },
  { key: "phone", label: "Phone Only" },
  { key: "vehicle", label: "Vehicle Only" },
];

async function postAttack(serverUrl, record) {
  const response = await fetch(serverUrl, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(record),
  });

  if (!response.ok) {
    const message = await response.text();
    throw new Error(message || `HTTP ${response.status}`);
  }

  return response.json().catch(() => ({ accepted: true }));
}

export default function App() {
  const [serverUrl, setServerUrl] = useState("http://192.168.1.10:3000/ingest/attack");
  const [intervalSeconds, setIntervalSeconds] = useState("5");
  const [virtualNodeCount, setVirtualNodeCount] = useState("8");
  const [deviceMix, setDeviceMix] = useState("mixed");
  const [running, setRunning] = useState(false);
  const [sentCount, setSentCount] = useState(0);
  const [failedCount, setFailedCount] = useState(0);
  const [clockTick, setClockTick] = useState(0);
  const [lastMessage, setLastMessage] = useState("Idle");
  const [lastRecord, setLastRecord] = useState(null);
  const sessionIdRef = useRef(`session-${Date.now()}`);
  const stateMapRef = useRef(new Map());
  const tickRef = useRef(0);

  useEffect(() => {
    if (!running) {
      return undefined;
    }

    const intervalMs = Math.max(1, Number(intervalSeconds) || 1) * 1000;
    const timer = setInterval(async () => {
      const totalNodes = Math.max(1, Number(virtualNodeCount) || 1);
      tickRef.current += 1;
      const nextTick = tickRef.current;
      setClockTick(nextTick);

      const records = Array.from({ length: totalNodes }, (_, index) => {
        const previousState = stateMapRef.current.get(index);
        const { record, mobilityState } = buildAttackRecord({
          deviceMix,
          deviceIndex: index,
          previousState,
          clockTick: nextTick,
          sessionId: sessionIdRef.current,
        });
        stateMapRef.current.set(index, mobilityState);
        return record;
      });

      const results = await Promise.allSettled(records.map((record) => postAttack(serverUrl, record)));
      const successful = results.filter((result) => result.status === "fulfilled").length;
      const failed = results.length - successful;
      const preview = records[records.length - 1];

      setSentCount((value) => value + successful);
      setFailedCount((value) => value + failed);
      setLastRecord(preview);
      setLastMessage(
        failed
          ? `Tick ${nextTick}: ${successful} accepted, ${failed} failed`
          : `Tick ${nextTick}: ${successful} accepted`,
      );
    }, intervalMs);

    return () => clearInterval(timer);
  }, [deviceMix, intervalSeconds, running, serverUrl, virtualNodeCount]);

  function startSimulation() {
    sessionIdRef.current = `session-${Date.now()}`;
    stateMapRef.current = new Map();
    tickRef.current = 0;
    setSentCount(0);
    setFailedCount(0);
    setClockTick(0);
    setLastRecord(null);
    setLastMessage("Starting simulation...");
    setRunning(true);
  }

  function stopSimulation() {
    setRunning(false);
    setLastMessage("Simulation stopped");
  }

  return (
    <SafeAreaView style={styles.safeArea}>
      <StatusBar barStyle="dark-content" />
      <ScrollView contentContainerStyle={styles.container}>
        <View style={styles.heroCard}>
          <Text style={styles.eyebrow}>Fog / Edge Lab Sender</Text>
          <Text style={styles.title}>Dataset-derived zero-day attack simulator</Text>
          <Text style={styles.subtitle}>
            One phone can emulate multiple fast-moving devices and send safe attack records to your edge or fog node
            over HTTP.
          </Text>
        </View>

        <View style={styles.panel}>
          <Text style={styles.sectionTitle}>Target server</Text>
          <TextInput
            autoCapitalize="none"
            autoCorrect={false}
            style={styles.input}
            value={serverUrl}
            onChangeText={setServerUrl}
            placeholder="http://192.168.1.10:3000/ingest/attack"
          />

          <Text style={styles.sectionTitle}>Interval (seconds)</Text>
          <TextInput
            keyboardType="numeric"
            style={styles.input}
            value={intervalSeconds}
            onChangeText={setIntervalSeconds}
            placeholder="5"
          />

          <Text style={styles.sectionTitle}>Virtual devices</Text>
          <TextInput
            keyboardType="numeric"
            style={styles.input}
            value={virtualNodeCount}
            onChangeText={setVirtualNodeCount}
            placeholder="8"
          />

          <Text style={styles.sectionTitle}>Emulation mix</Text>
          <View style={styles.segmentRow}>
            {MIX_OPTIONS.map((option) => (
              <Pressable
                key={option.key}
                onPress={() => setDeviceMix(option.key)}
                style={[styles.segmentButton, deviceMix === option.key && styles.segmentButtonActive]}
              >
                <Text style={[styles.segmentText, deviceMix === option.key && styles.segmentTextActive]}>
                  {option.label}
                </Text>
              </Pressable>
            ))}
          </View>

          <View style={styles.buttonRow}>
            <Pressable style={[styles.actionButton, styles.startButton]} onPress={startSimulation}>
              <Text style={styles.actionText}>Start</Text>
            </Pressable>
            <Pressable style={[styles.actionButton, styles.stopButton]} onPress={stopSimulation}>
              <Text style={styles.actionText}>Stop</Text>
            </Pressable>
          </View>
        </View>

        <View style={styles.panel}>
          <Text style={styles.sectionTitle}>Session</Text>
          <Text style={styles.metricValue}>{running ? "Running" : "Stopped"}</Text>
          <Text style={styles.metricLabel}>{lastMessage}</Text>

          <View style={styles.metricsGrid}>
            <View style={styles.metricCard}>
              <Text style={styles.metricNumber}>{sentCount}</Text>
              <Text style={styles.metricLabel}>Accepted sends</Text>
            </View>
            <View style={styles.metricCard}>
              <Text style={styles.metricNumber}>{failedCount}</Text>
              <Text style={styles.metricLabel}>Failed sends</Text>
            </View>
            <View style={styles.metricCard}>
              <Text style={styles.metricNumber}>{clockTick}</Text>
              <Text style={styles.metricLabel}>Clock tick</Text>
            </View>
          </View>
        </View>

        <View style={styles.panel}>
          <Text style={styles.sectionTitle}>Last attack sent</Text>
          {lastRecord ? (
            <>
              <Text style={styles.recordTitle}>
                {lastRecord.attack.label} on {lastRecord.virtualDeviceId}
              </Text>
              <Text style={styles.recordBody}>
                {lastRecord.attack.family} via {lastRecord.attack.transport} | {lastRecord.mobility.edgeNodeHint} |{" "}
                {lastRecord.mobility.speedKph} km/h
              </Text>
              <Text style={styles.recordBody}>Datasets: {lastRecord.attack.sourceDatasets.join(", ")}</Text>
              <Text style={styles.codePreview}>{JSON.stringify(lastRecord, null, 2)}</Text>
            </>
          ) : (
            <Text style={styles.recordBody}>No attack has been sent yet.</Text>
          )}
        </View>
      </ScrollView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  safeArea: {
    flex: 1,
    backgroundColor: "#f7f4ea",
  },
  container: {
    padding: 18,
    gap: 16,
  },
  heroCard: {
    borderRadius: 24,
    padding: 22,
    backgroundColor: "#16423c",
  },
  eyebrow: {
    color: "#f6f1e7",
    fontSize: 13,
    letterSpacing: 1.2,
    textTransform: "uppercase",
    marginBottom: 10,
  },
  title: {
    color: "#ffffff",
    fontSize: 28,
    fontWeight: "800",
    lineHeight: 34,
  },
  subtitle: {
    marginTop: 10,
    color: "#d4e6dd",
    fontSize: 15,
    lineHeight: 22,
  },
  panel: {
    backgroundColor: "#fffdf7",
    borderRadius: 20,
    padding: 18,
    borderWidth: 1,
    borderColor: "#e2d8c7",
  },
  sectionTitle: {
    color: "#3c2f2f",
    fontSize: 16,
    fontWeight: "700",
    marginBottom: 8,
  },
  input: {
    borderWidth: 1,
    borderColor: "#cabaa0",
    backgroundColor: "#fffaf2",
    borderRadius: 14,
    paddingHorizontal: 14,
    paddingVertical: 12,
    fontSize: 15,
    color: "#2d2424",
    marginBottom: 14,
  },
  segmentRow: {
    flexDirection: "row",
    gap: 10,
    marginBottom: 18,
  },
  segmentButton: {
    flex: 1,
    borderRadius: 14,
    paddingVertical: 12,
    alignItems: "center",
    backgroundColor: "#eee4d2",
  },
  segmentButtonActive: {
    backgroundColor: "#c95f38",
  },
  segmentText: {
    color: "#4a3c32",
    fontWeight: "700",
  },
  segmentTextActive: {
    color: "#ffffff",
  },
  buttonRow: {
    flexDirection: "row",
    gap: 12,
  },
  actionButton: {
    flex: 1,
    paddingVertical: 14,
    borderRadius: 16,
    alignItems: "center",
  },
  startButton: {
    backgroundColor: "#194d49",
  },
  stopButton: {
    backgroundColor: "#ae3b2d",
  },
  actionText: {
    color: "#ffffff",
    fontWeight: "800",
    fontSize: 15,
  },
  metricValue: {
    fontSize: 22,
    fontWeight: "800",
    color: "#1d3d36",
  },
  metricsGrid: {
    flexDirection: "row",
    gap: 10,
    marginTop: 14,
  },
  metricCard: {
    flex: 1,
    borderRadius: 16,
    padding: 14,
    backgroundColor: "#f3ebdc",
  },
  metricNumber: {
    fontSize: 24,
    fontWeight: "800",
    color: "#7f3d2a",
  },
  metricLabel: {
    marginTop: 4,
    color: "#5b4c40",
    lineHeight: 20,
  },
  recordTitle: {
    fontSize: 18,
    fontWeight: "800",
    color: "#283b38",
  },
  recordBody: {
    marginTop: 8,
    color: "#564b43",
    lineHeight: 22,
  },
  codePreview: {
    marginTop: 14,
    backgroundColor: "#10201f",
    color: "#d6efe7",
    borderRadius: 16,
    padding: 14,
    fontSize: 12,
    lineHeight: 18,
  },
});
