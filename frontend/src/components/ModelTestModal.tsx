import { Fragment, useEffect, useMemo, useRef, useState } from "react";
import { Image as KonvaImage, Layer, Line, Rect, Stage, Text } from "react-konva";

import { api } from "../api/client";
import type { InferenceResult, ModelTestRecord, ModelVersion } from "../types";
import { clampLabelPosition, DETECTION_COLORS, displaySizeForImage } from "./modelTestHelpers";
import { confirmedStudyMaterialDetections, studyAreaAssessment } from "./studyAreaAssessment";

export function ModelTestModal({ model, onClose }: { model: ModelVersion; onClose: () => void }) {
  const [file, setFile] = useState<File>();
  const [url, setUrl] = useState("");
  const [image, setImage] = useState<HTMLImageElement>();
  const [result, setResult] = useState<InferenceResult>();
  const [selectedDetectionIndex, setSelectedDetectionIndex] = useState<number | null>(null);
  const [history, setHistory] = useState<ModelTestRecord[]>([]);
  const [confidence, setConfidence] = useState(0.25);
  const [iou, setIou] = useState(0.45);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const ref = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ width: 620, height: 420 });

  useEffect(() => {
    if (!url.startsWith("blob:")) return;
    return () => URL.revokeObjectURL(url);
  }, [url]);

  useEffect(() => {
    if (!url) return;
    const next = new Image();
    next.onload = () => {
      setImage(next);
      setSize(displaySizeForImage(next.width, next.height, ref.current?.clientWidth ?? 620));
    };
    next.onerror = () => setError("无法读取这张测试图片。");
    next.src = url;
  }, [url]);

  useEffect(() => {
    let current = true;
    api.listModelTests(model.id)
      .then((records) => { if (current) setHistory(records); })
      .catch((reason: unknown) => { if (current) setError(reason instanceof Error ? reason.message : "无法读取测试历史"); });
    return () => { current = false; };
  }, [model.id]);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas || !image || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(() => setSize(displaySizeForImage(image.width, image.height, canvas.clientWidth)));
    observer.observe(canvas);
    return () => observer.disconnect();
  }, [image]);

  const assessment = useMemo(() => result ? studyAreaAssessment(result, confidence, model.name === "学习区域识别") : null, [result, confidence, model.name]);
  const filtered = useMemo(() => result
    ? confirmedStudyMaterialDetections(result, confidence, assessment !== null)
    : { confirmed: [], withheldCount: 0 }, [result, confidence, assessment]);
  const visible = filtered.confirmed;
  const scale = image ? size.width / image.width : 1;

  const select = (next?: File) => {
    if (!next) return;
    setFile(next);
    setUrl(URL.createObjectURL(next));
    setResult(undefined);
    setSelectedDetectionIndex(null);
    setError("");
  };

  const openRecord = (record: ModelTestRecord) => {
    setFile(undefined);
    setUrl(api.modelTestImageUrl(model.id, record.id));
    setResult(record.result_json);
    setSelectedDetectionIndex(null);
    setError("");
  };

  const run = async () => {
    if (!file || busy) return;
    setBusy(true);
    setError("");
    try {
      const response = await api.testModel(model.id, file, confidence, iou);
      setResult(response);
      setSelectedDetectionIndex(null);
      try { setHistory(await api.listModelTests(model.id)); } catch { /* Keep the completed result visible if refreshing history fails. */ }
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "推理失败");
    } finally {
      setBusy(false);
    }
  };

  return <div className="modal-backdrop" onMouseDown={onClose}>
    <section className="model-test-modal" role="dialog" aria-modal="true" aria-labelledby="model-test-title" onMouseDown={(event) => event.stopPropagation()}>
      <header>
        <div><span className="eyebrow">MODEL QUICK TEST</span><h2 id="model-test-title">测试 {model.name}</h2><p>上传桌面图片，在本机识别学习用品并判断是否为学习区域；测试结果保存在此设备。</p></div>
        <button className="icon-button" onClick={onClose} aria-label="关闭">×</button>
      </header>
      <div className="model-test-body">
        <aside className="model-test-controls">
          <label className="import-file-picker">
            <input type="file" accept="image/*" hidden onChange={(event) => select(event.target.files?.[0])} />
            <span>⇧</span><strong>{file?.name ?? "选择测试图片"}</strong><small>图片保存在本机测试历史中</small>
          </label>
          <label>置信度 <strong>{confidence.toFixed(2)}</strong><input type="range" min="0.01" max="0.99" step="0.05" value={confidence} onChange={(event) => setConfidence(Number(event.target.value))} /></label>
          <label>IoU <strong>{iou.toFixed(2)}</strong><input type="range" min="0" max="0.99" step="0.05" value={iou} onChange={(event) => setIou(Number(event.target.value))} /></label>
          <button className="button primary wide" disabled={!file || busy} onClick={() => void run()}>{busy ? "正在推理…" : "运行本地测试"}</button>
          {error && <div className="validation invalid" role="alert"><span>{error}</span></div>}
          {assessment && <div className={`study-area-result ${result?.human_review === "not_study_area" ? "is-other" : assessment.verdict === "study_area" ? "is-learning" : assessment.verdict === "uncertain" ? "is-uncertain" : "is-other"}`} role="status">
            <strong>{result?.human_review === "not_study_area" ? "人工确认：非学习区域" : assessment.verdict === "study_area" ? "学习区域" : assessment.verdict === "uncertain" ? "待确认：可能是学习区域" : "暂判定：非学习区域"}</strong>
            <span>{result?.human_review === "not_study_area"
              ? "这张图片已由人工确认不是学习区域；模型预测仍需复核。"
              : assessment.verdict === "study_area"
              ? `分割到学习用品：${assessment.matched_items.join("、")}`
              : assessment.verdict === "uncertain"
                ? `仅有低把握的学习用品候选（${assessment.matched_items.join("、")}）；可能是其他物品，请复核图片。`
                : "当前阈值下未分割到教材、笔记本或文具。"}</span>
            <small>{result?.human_review === "not_study_area" ? `模型判断：${assessment.verdict === "study_area" ? "学习区域（误判）" : assessment.verdict === "uncertain" ? "待确认" : "非学习区域"}` : `根据整张图片的分割结果判断 · 显示门槛：教材/笔记本 ${assessment.specific_threshold.toFixed(2)}，文具 ${assessment.stationery_threshold.toFixed(2)}`}</small>
          </div>}
          {result && <div className="test-results">
            <strong>{visible.length} 个较可靠结果 · {result.inference_time_ms.toFixed(1)} ms</strong>
            {filtered.withheldCount > 0 && <small>{filtered.withheldCount} 个低把握或无关类别候选未作为正式标注显示；需要更多负例训练才能减少误检。</small>}
            {visible.length ? visible.map(({ item, index }) => {
              const color = DETECTION_COLORS[item.class_index % DETECTION_COLORS.length].stroke;
              return <button
                key={`${item.class_index}-${index}`}
                type="button"
                className="test-result-row"
                aria-pressed={selectedDetectionIndex === index}
                onClick={() => setSelectedDetectionIndex((current) => current === index ? null : index)}
              >
                <i style={{ background: color }} aria-hidden />
                <span>{item.class_name}</span>
                <b>{(item.confidence * 100).toFixed(1)}%</b>
              </button>;
            }) : <p>当前没有足够可靠的已知物品分割结果。</p>}
            {result.task_type === "classify" && <small>分类结果按置信度展示，不包含位置框。</small>}
          </div>}
          {!!history.length && <section className="model-test-history" aria-label="快速测试历史">
            <strong>最近测试</strong>
            {history.slice(0, 8).map((record) => <button key={record.id} type="button" className="model-test-history-item" onClick={() => openRecord(record)}>
              <span>{record.file_name}</span>
              <small>{new Date(record.created_at).toLocaleString()} · {record.result_json.inference_time_ms.toFixed(1)} ms · {record.result_json.detections.length} 个结果</small>
            </button>)}
          </section>}
        </aside>
        <div className="test-canvas" ref={ref}>
          {image ? <Stage width={size.width} height={size.height}>
            <Layer>
              <KonvaImage image={image} width={size.width} height={size.height} />
              {result?.task_type === "classify" ? null : visible.map(({ item, index }) => {
                const polygon = item.polygon?.flatMap((point) => [point[0] * scale, point[1] * scale]);
                const obb = item.obb_points?.flatMap((point) => [point[0] * scale, point[1] * scale]);
                const x = polygon?.[0] ?? obb?.[0] ?? item.x * scale;
                const y = polygon?.[1] ?? obb?.[1] ?? item.y * scale;
                const label = `${item.class_name} ${(item.confidence * 100).toFixed(0)}%`;
                const labelPosition = clampLabelPosition(x, y - 20, label, size.width, size.height);
                const palette = DETECTION_COLORS[item.class_index % DETECTION_COLORS.length];
                const faded = selectedDetectionIndex !== null && selectedDetectionIndex !== index;
                return <Fragment key={`${item.class_index}-${index}`}>
                  {polygon ? <Line points={polygon} closed stroke={palette.stroke} fill={palette.fill} strokeWidth={selectedDetectionIndex === index ? 3 : 2} opacity={faded ? 0.2 : 1} /> : obb ? <Line points={obb} closed stroke={palette.stroke} fill={palette.fill} strokeWidth={selectedDetectionIndex === index ? 3 : 2} opacity={faded ? 0.2 : 1} /> : item.width > 0 ? <Rect x={item.x * scale} y={item.y * scale} width={item.width * scale} height={item.height * scale} stroke={palette.stroke} strokeWidth={selectedDetectionIndex === index ? 3 : 2} opacity={faded ? 0.2 : 1} /> : null}
                  <Text x={labelPosition.x} y={labelPosition.y} text={label} fill="#fff" fontSize={12} padding={4} background={palette.stroke} opacity={faded ? 0.35 : 1} />
                </Fragment>;
              })}
            </Layer>
          </Stage> : <div className="empty-state"><strong>选择一张图片开始测试</strong><span>检测、分割、OBB 与分类模型均使用上游同款测试工作流。</span></div>}
        </div>
      </div>
    </section>
  </div>;
}
