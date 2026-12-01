import { useEffect, useState } from "react";

import type { Dataset, SplitName } from "../types";

type ScanResult = { total_found: number; imported: number; skipped: number; invalid: number };

export function LocalDirectoryImportModal({
  dataset,
  importRoot,
  onClose,
  onScan,
  onCompleted,
}: {
  dataset: Dataset;
  importRoot: string;
  onClose: () => void;
  onScan: (datasetId: string, path: string, split: SplitName, recursive: boolean) => Promise<ScanResult>;
  onCompleted: () => Promise<void>;
}) {
  const [path, setPath] = useState(importRoot);
  const [split, setSplit] = useState<SplitName>("train");
  const [recursive, setRecursive] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<ScanResult>();

  useEffect(() => {
    setPath((current) => current || importRoot);
  }, [importRoot]);

  const scan = async () => {
    if (!path.trim() || busy) return;
    setBusy(true);
    setError("");
    setResult(undefined);
    try {
      const next = await onScan(dataset.id, path.trim(), split, recursive);
      setResult(next);
      try {
        await onCompleted();
      } catch (reason) {
        setError(`图片已导入，但数据集列表刷新失败：${reason instanceof Error ? reason.message : String(reason)}`);
      }
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setBusy(false);
    }
  };

  return <div className="modal-backdrop data-exchange-backdrop" role="presentation" onMouseDown={() => !busy && onClose()}>
    <section className="dataset-dialog data-exchange-dialog" role="dialog" aria-modal="true" aria-labelledby="local-scan-title" onMouseDown={(event) => event.stopPropagation()}>
      <header className="data-exchange-header"><div><span className="eyebrow">LOCAL IMAGE IMPORT</span><h2 id="local-scan-title">扫描本机图片目录</h2><p>把目录中的图片导入“{dataset.name}”，原文件不会移动或修改。</p></div><button className="icon-button" onClick={onClose} aria-label="关闭" disabled={busy}>×</button></header>
      <div className="exchange-fields">
        <label>目录路径<input value={path} onChange={(event) => setPath(event.target.value)} placeholder={importRoot || "输入本机目录完整路径"} autoFocus /></label>
        <label>导入到 split<select value={split} onChange={(event) => setSplit(event.target.value as SplitName)}><option value="train">train · 训练集</option><option value="val">val · 验证集</option><option value="test">test · 测试集</option></select></label>
      </div>
      <label className="local-scan-recursive"><input type="checkbox" checked={recursive} onChange={(event) => setRecursive(event.target.checked)} />包含子目录</label>
      <p className="local-scan-root">允许扫描的根目录：<code>{importRoot || "正在读取…"}</code></p>
      {error && <p className="local-scan-error" role="alert">扫描失败：{error}</p>}
      {result && <section className="local-scan-result" aria-live="polite"><strong>扫描完成</strong><div><span>发现 <b>{result.total_found}</b></span><span>已导入 <b>{result.imported}</b></span><span>已跳过 <b>{result.skipped}</b></span><span>无效 <b>{result.invalid}</b></span></div></section>}
      <footer className="data-exchange-footer"><span>仅能扫描上方根目录内的文件。</span><div><button className="button" onClick={onClose} disabled={busy}>关闭</button><button className="button primary" onClick={() => void scan()} disabled={busy || !path.trim()}>{busy ? "正在扫描…" : "扫描并导入图片"}</button></div></footer>
    </section>
  </div>;
}
