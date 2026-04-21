const EARTH_RADIUS_METERS = 6371000;

const ROLE_PRESETS = {
  phone: {
    speedRangeKph: [2, 18],
    stepSeconds: [3, 8],
    headingDriftDeg: 18,
    handoverChance: 0.12,
    networks: ["wifi", "lte", "5g"],
    zonePrefix: "edge-ped",
  },
  vehicle: {
    speedRangeKph: [35, 120],
    stepSeconds: [2, 6],
    headingDriftDeg: 32,
    handoverChance: 0.48,
    networks: ["5g", "lte", "vehicular-hotspot"],
    zonePrefix: "edge-veh",
  },
};

function randomBetween(min, max) {
  return min + Math.random() * (max - min);
}

function randomInt(min, max) {
  return Math.round(randomBetween(min, max));
}

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

function movePoint(lat, lon, distanceMeters, bearingDeg) {
  const bearing = (bearingDeg * Math.PI) / 180;
  const latRad = (lat * Math.PI) / 180;
  const lonRad = (lon * Math.PI) / 180;
  const angularDistance = distanceMeters / EARTH_RADIUS_METERS;

  const nextLat = Math.asin(
    Math.sin(latRad) * Math.cos(angularDistance) +
      Math.cos(latRad) * Math.sin(angularDistance) * Math.cos(bearing),
  );

  const nextLon =
    lonRad +
    Math.atan2(
      Math.sin(bearing) * Math.sin(angularDistance) * Math.cos(latRad),
      Math.cos(angularDistance) - Math.sin(latRad) * Math.sin(nextLat),
    );

  return {
    latitude: (nextLat * 180) / Math.PI,
    longitude: (nextLon * 180) / Math.PI,
  };
}

export function createMobilityState({ role, deviceIndex }) {
  const preset = ROLE_PRESETS[role] ?? ROLE_PRESETS.phone;
  const baseLatitude = 25.2048 + deviceIndex * 0.0015;
  const baseLongitude = 55.2708 + deviceIndex * 0.0012;
  const speedKph = randomBetween(...preset.speedRangeKph);

  return {
    role,
    latitude: baseLatitude,
    longitude: baseLongitude,
    headingDeg: randomBetween(0, 359),
    speedKph,
    stepSeconds: randomBetween(...preset.stepSeconds),
    handoverCount: 0,
    networkType: preset.networks[randomInt(0, preset.networks.length - 1)],
    edgeNodeHint: `${preset.zonePrefix}-${(deviceIndex % 3) + 1}`,
    fogNodeHint: `fog-${(deviceIndex % 2) + 1}`,
    cellId: `${role}-cell-${(deviceIndex % 4) + 1}`,
  };
}

export function advanceMobilityState(previousState, clockTick = 0) {
  const current = previousState ?? createMobilityState({ role: "phone", deviceIndex: 0 });
  const preset = ROLE_PRESETS[current.role] ?? ROLE_PRESETS.phone;
  const speedKph = clamp(
    current.speedKph + randomBetween(-8, 8),
    preset.speedRangeKph[0],
    preset.speedRangeKph[1],
  );
  const headingDeg =
    (current.headingDeg + randomBetween(-preset.headingDriftDeg, preset.headingDriftDeg) + 360) % 360;
  const seconds = current.stepSeconds;
  const distanceMeters = (speedKph * 1000 * seconds) / 3600;
  const nextPoint = movePoint(current.latitude, current.longitude, distanceMeters, headingDeg);

  let handoverCount = current.handoverCount;
  let edgeNodeHint = current.edgeNodeHint;
  let fogNodeHint = current.fogNodeHint;
  let cellId = current.cellId;
  let networkType = current.networkType;

  if (Math.random() < preset.handoverChance) {
    handoverCount += 1;
    const zoneNumber = ((handoverCount + clockTick) % 4) + 1;
    edgeNodeHint = `${preset.zonePrefix}-${zoneNumber}`;
    fogNodeHint = `fog-${((handoverCount + clockTick) % 3) + 1}`;
    cellId = `${current.role}-cell-${zoneNumber}`;
    networkType = preset.networks[randomInt(0, preset.networks.length - 1)];
  }

  return {
    ...current,
    latitude: nextPoint.latitude,
    longitude: nextPoint.longitude,
    speedKph,
    headingDeg,
    handoverCount,
    edgeNodeHint,
    fogNodeHint,
    cellId,
    networkType,
  };
}
