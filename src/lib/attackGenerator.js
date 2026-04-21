import { ATTACK_PROFILES, PAPER_SOURCES } from "../data/attackProfiles.js";
import { advanceMobilityState, createMobilityState } from "./mobility.js";

function randomBetween(min, max) {
  return min + Math.random() * (max - min);
}

function randomInt(min, max) {
  return Math.round(randomBetween(min, max));
}

function round(value, digits = 2) {
  const factor = 10 ** digits;
  return Math.round(value * factor) / factor;
}

function pickWeightedProfile(role) {
  const weighted = ATTACK_PROFILES.flatMap((profile) => {
    const copies = profile.roleWeights?.[role] ?? 1;
    return Array.from({ length: copies }, () => profile);
  });

  return weighted[randomInt(0, weighted.length - 1)];
}

function sampleFeatureSet(profile, mobilityState) {
  const featureEntries = Object.entries(profile.featureRanges ?? {}).map(([key, [min, max]]) => [
    key,
    round(randomBetween(min, max)),
  ]);
  const base = Object.fromEntries(featureEntries);
  const mobilityFactor = mobilityState.role === "vehicle" ? 1.35 : 1.0;

  if (base.packetRatePps) {
    base.packetRatePps = round(base.packetRatePps * mobilityFactor);
  }

  if (base.requestRateRps) {
    base.requestRateRps = round(base.requestRateRps * (mobilityState.networkType === "5g" ? 1.15 : 1.0));
  }

  base.deviceSpeedKph = round(mobilityState.speedKph);
  base.handoverCount = mobilityState.handoverCount;
  base.distanceSkewMeters = round((mobilityState.speedKph * 1000) / 3600, 3);

  return base;
}

function buildPaperMetadata(profile) {
  return (profile.sourcePapers ?? []).map((paperId) => {
    const paper = PAPER_SOURCES.find((item) => item.id === paperId);
    return paper
      ? {
          id: paper.id,
          title: paper.title,
          datasets: paper.datasets,
        }
      : { id: paperId };
  });
}

function buildRole(deviceMix, deviceIndex) {
  if (deviceMix === "vehicle") {
    return "vehicle";
  }

  if (deviceMix === "phone") {
    return "phone";
  }

  return deviceIndex % 2 === 0 ? "vehicle" : "phone";
}

export function createOrAdvanceState({ deviceMix, deviceIndex, previousState, clockTick }) {
  const role = buildRole(deviceMix, deviceIndex);
  const seededState = previousState ?? createMobilityState({ role, deviceIndex });

  if (seededState.role !== role) {
    return createMobilityState({ role, deviceIndex });
  }

  return advanceMobilityState(seededState, clockTick);
}

export function buildAttackRecord({
  deviceMix,
  deviceIndex,
  previousState,
  clockTick,
  sessionId,
}) {
  const mobilityState = createOrAdvanceState({
    deviceMix,
    deviceIndex,
    previousState,
    clockTick,
  });
  const role = mobilityState.role;
  const profile = pickWeightedProfile(role);
  const networkLatencyMs = round(randomBetween(role === "vehicle" ? 22 : 10, role === "vehicle" ? 95 : 45));
  const packetLossPct = round(randomBetween(role === "vehicle" ? 0.2 : 0.05, role === "vehicle" ? 2.4 : 0.8));

  const record = {
    schemaVersion: "1.0.0",
    simulatedAttack: true,
    generatorMode: "dataset-derived-profile-replay",
    sessionId,
    clockTick,
    observedAt: new Date().toISOString(),
    virtualDeviceId: `virtual-${deviceIndex + 1}`,
    sourceDevice: {
      physicalDeviceType: "phone",
      emulatedRole: role,
      budgetMode: "single-phone-multi-node",
    },
    attack: {
      id: profile.id,
      label: profile.label,
      family: profile.family,
      transport: profile.transport,
      severity: profile.severity,
      semanticHint: profile.semanticHint,
      sourceDatasets: profile.sourceDatasets,
      sourcePapers: buildPaperMetadata(profile),
      features: sampleFeatureSet(profile, mobilityState),
    },
    mobility: {
      simulatedHighMobility: role === "vehicle",
      latitude: round(mobilityState.latitude, 6),
      longitude: round(mobilityState.longitude, 6),
      speedKph: round(mobilityState.speedKph),
      headingDeg: round(mobilityState.headingDeg),
      handoverCount: mobilityState.handoverCount,
      edgeNodeHint: mobilityState.edgeNodeHint,
      fogNodeHint: mobilityState.fogNodeHint,
      cellId: mobilityState.cellId,
      networkType: mobilityState.networkType,
    },
    networkContext: {
      latencyMs: networkLatencyMs,
      jitterMs: round(randomBetween(2, 36)),
      packetLossPct,
      deliveryProtocol: "http",
      uploadPath: "/ingest/attack",
    },
  };

  return {
    record,
    mobilityState,
  };
}
