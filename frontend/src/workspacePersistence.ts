export type WorkspaceView =
  | "scene-training"
  | "paper-training"
  | "workspace"
  | "annotation"
  | "training"
  | "models"
  | "agent"
  | "settings-llm"
  | "settings-sam"
  | "settings-language"
  | "logs";

export interface WorkspaceState {
  datasetId?: string;
  imageId?: string;
  view: WorkspaceView;
}

export const WORKSPACE_STATE_KEY = "ywa.workspace.state.v1";

const VIEWS: WorkspaceView[] = [
  "scene-training",
  "paper-training",
  "workspace", "annotation", "training", "models", "agent",
  "settings-llm", "settings-sam", "settings-language", "logs",
];

export function parseWorkspaceState(raw: string | null): WorkspaceState {
  if (!raw) return { view: "workspace" };
  try {
    const value: unknown = JSON.parse(raw);
    if (!value || typeof value !== "object") return { view: "workspace" };
    const item = value as Record<string, unknown>;
    return {
      ...(typeof item.datasetId === "string" && item.datasetId ? { datasetId: item.datasetId } : {}),
      ...(typeof item.imageId === "string" && item.imageId ? { imageId: item.imageId } : {}),
      view: VIEWS.includes(item.view as WorkspaceView) ? item.view as WorkspaceView : "workspace",
    };
  } catch {
    return { view: "workspace" };
  }
}

export function serializeWorkspaceState(state: WorkspaceState): string {
  return JSON.stringify(state);
}

export function readWorkspaceState(): WorkspaceState {
  try {
    return parseWorkspaceState(window.localStorage.getItem(WORKSPACE_STATE_KEY));
  } catch {
    return { view: "workspace" };
  }
}

export function writeWorkspaceState(state: WorkspaceState): void {
  try {
    window.localStorage.setItem(WORKSPACE_STATE_KEY, serializeWorkspaceState(state));
  } catch {
    // Browser storage can be unavailable; server-side dataset and task data remains persisted.
  }
}
