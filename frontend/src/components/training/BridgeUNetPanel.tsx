import { useEffect, useState } from "react";
import "./bridge-unet.css";

interface BridgeUNetSummary {
  name: string;
  status: string;
  model: string;
  parameters: number;
  input: string;
  train: number;
  val: number;
  test: number;
  epoch: number;
  train_loss: number | null;
  val_loss: number | null;
  val_dice: number;
  val_iou: number;
  note: string;
}

const asset = (name: string) => `/bridge-unet/${name}`;

export function BridgeUNetPanel() {
  const [summary, setSummary] = useState<BridgeUNetSummary>();
  const [error, setError] = useState("");

  useEffect(() => {
    fetch(asset("summary.json"))
      .then((response) => {
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        return response.json() as Promise<BridgeUNetSummary>;
      })
      .then(setSummary)
      .catch((reason) => setError(`无法读取 Tiny U-Net 实验：${String(reason)}`));
  }, []);

  if (error) return <div className="bridge-unet-error">{error}</div>;
  if (!summary) return <div className="bridge-unet-panel">正在读取 Tiny U-Net 实验…</div>;

  return (
    <section className="bridge-unet-panel" aria-label="Tiny U-Net 光斑分割实验">
      <div className="bridge-unet-heading">
        <div>
          <span className="eyebrow">BRIDGE SPOT SEGMENTATION</span>
          <h2>{summary.name}</h2>
          <p>{summary.model} · {summary.input} · {summary.parameters.toLocaleString()} 参数</p>
        </div>
        <span className="bridge-unet-status">{summary.status}</span>
      </div>

      <div className="bridge-unet-grid">
        <div className="bridge-unet-samples">
          <figure>
            <img src={asset("sample.png")} alt="128×128 灰度光斑训练样本" />
            <figcaption>灰度 ROI</figcaption>
          </figure>
          <figure>
            <img className="bridge-unet-mask" src={asset("sample-mask.png")} alt="光斑二值初始掩膜" />
            <figcaption>自动初标掩膜</figcaption>
          </figure>
        </div>

        <dl className="bridge-unet-metrics">
          <div><dt>数据划分</dt><dd>{summary.train} / {summary.val} / {summary.test}</dd></div>
          <div><dt>当前轮次</dt><dd>{summary.epoch}</dd></div>
          <div><dt>训练损失</dt><dd>{summary.train_loss === null ? "—" : summary.train_loss.toFixed(4)}</dd></div>
          <div><dt>验证损失</dt><dd>{summary.val_loss === null ? "—" : summary.val_loss.toFixed(4)}</dd></div>
          <div><dt>Dice</dt><dd>{summary.val_dice.toFixed(4)}</dd></div>
          <div><dt>IoU</dt><dd>{summary.val_iou.toFixed(4)}</dd></div>
        </dl>
      </div>

      <p className="bridge-unet-note">{summary.note}</p>
      <div className="bridge-unet-actions">
        <a className="button secondary" href={asset("history.csv")} download>下载训练记录</a>
        <a className="button" href={asset("best.pt")} download>下载 best.pt</a>
      </div>
    </section>
  );
}
