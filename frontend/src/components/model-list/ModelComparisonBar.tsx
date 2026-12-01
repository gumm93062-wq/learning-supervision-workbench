import type { ModelVersion } from "../../types";

interface Props {
  selectedIds: string[];
  models: ModelVersion[];
  compareBusy: boolean;
  busy: boolean;
  onCompareSelected: () => void;
  onCompareWithBest: () => void;
  onArchiveSelected: () => void;
  onRestoreSelected: () => void;
  onDeleteSelected: () => void;
  onDismiss: () => void;
}

export function ModelComparisonBar({
  selectedIds,
  models,
  compareBusy,
  busy,
  onCompareSelected,
  onCompareWithBest,
  onArchiveSelected,
  onRestoreSelected,
  onDeleteSelected,
  onDismiss,
}: Props) {
  if (!selectedIds.length) return null;
  const selectedModels = models.filter((item) => selectedIds.includes(item.id));
  const activeCount = selectedModels.filter((item) => item.status === "active").length;
  const archivedCount = selectedModels.filter((item) => item.status === "archived").length;

  return (
    <div className="comparison-bar">
      <div className="selection-info">
        <div className="selection-avatars">
          {selectedIds.slice(0, 3).map((id, index) => (
            <div key={id} className="avatar-mini" style={{ zIndex: 10 - index }}>
              {(models.find((item) => item.id === id)?.name ?? "?").slice(0, 2).toUpperCase()}
            </div>
          ))}
        </div>
        <div>
          <strong style={{ display: "block", fontSize: 14 }}>已选择 {selectedIds.length} 个模型</strong>
          <span style={{ fontSize: 12, color: "#9ca3af" }}>可对比、归档、恢复或删除所选模型</span>
        </div>
      </div>
      <div style={{ display: "flex", gap: 12, alignItems: "center", flexWrap: "wrap" }}>
        <button type="button" className="dismiss-btn" disabled={compareBusy || busy} onClick={onCompareWithBest}>
          与最佳对比
        </button>
        <button
          type="button"
          className="compare-btn-premium"
          disabled={compareBusy || busy || selectedIds.length !== 2}
          onClick={onCompareSelected}
        >
          {compareBusy ? "对比中…" : "对比所选"}
        </button>
        <button type="button" className="dismiss-btn" disabled={busy || !activeCount} onClick={onArchiveSelected}>
          归档启用项 ({activeCount})
        </button>
        <button type="button" className="dismiss-btn" disabled={busy || !archivedCount} onClick={onRestoreSelected}>
          恢复归档项 ({archivedCount})
        </button>
        <button type="button" className="dismiss-btn" style={{ color: "#fecaca" }} disabled={busy} onClick={onDeleteSelected}>
          删除所选
        </button>
        <button type="button" className="dismiss-btn" onClick={onDismiss}>取消</button>
      </div>
    </div>
  );
}
