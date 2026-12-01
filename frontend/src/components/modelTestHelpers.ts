export interface DisplaySize {
  width: number;
  height: number;
}

export interface LabelPosition {
  x: number;
  y: number;
}

export const DETECTION_COLORS = [
  { stroke: "#16a34a", fill: "rgba(34,197,94,.18)" },
  { stroke: "#2563eb", fill: "rgba(59,130,246,.18)" },
  { stroke: "#d97706", fill: "rgba(245,158,11,.18)" },
  { stroke: "#9333ea", fill: "rgba(168,85,247,.18)" },
  { stroke: "#db2777", fill: "rgba(236,72,153,.18)" },
  { stroke: "#0891b2", fill: "rgba(6,182,212,.18)" },
  { stroke: "#4f46e5", fill: "rgba(99,102,241,.18)" },
  { stroke: "#ca8a04", fill: "rgba(234,179,8,.18)" },
] as const;

export function displaySizeForImage(imageWidth: number, imageHeight: number, availableWidth: number, maxHeight = 460): DisplaySize {
  if (![imageWidth, imageHeight, availableWidth, maxHeight].every(Number.isFinite)
    || imageWidth <= 0 || imageHeight <= 0 || maxHeight <= 0) return { width: 0, height: 0 };
  const widthLimit = availableWidth > 0 ? availableWidth : 620;
  const ratio = Math.min(widthLimit / imageWidth, maxHeight / imageHeight, 1);
  return { width: Math.max(1, Math.round(imageWidth * ratio)), height: Math.max(1, Math.round(imageHeight * ratio)) };
}

/** Place a one-line Konva label fully inside the displayed image. */
export function clampLabelPosition(x: number, y: number, label: string, canvasWidth: number, canvasHeight: number): LabelPosition {
  const labelWidth = Math.min(canvasWidth, Math.max(24, label.length * 7 + 8));
  const labelHeight = Math.min(canvasHeight, 20);
  return {
    x: Math.min(Math.max(0, x), Math.max(0, canvasWidth - labelWidth)),
    y: Math.min(Math.max(0, y), Math.max(0, canvasHeight - labelHeight)),
  };
}
