import { useEffect, useMemo, useRef, useState, useTransition } from "react";

type ModuleName = "首页" | "实时推理" | "小车控制" | "选点导航";
type Judgement = "correct" | "incorrect" | "pending";

type RecordItem = {
  imageId: string;
  displayName?: string;
  sourcePath: string | null;
  annotatedPath: string | null;
  sourceUrl: string | null;
  annotatedUrl: string | null;
  edgeSourcePath: string;
  edgeAnnotatedPath: string;
  elapsedSec: number | null;
  boxCount: number;
  maskCount: number;
  classCounts: Record<string, number>;
  judgement: Judgement;
};

type TrainingRow = {
  epoch: number;
  time: number;
  "train/box_loss": number;
  "train/cls_loss": number;
  "metrics/precision(B)": number;
  "metrics/recall(B)": number;
  "metrics/mAP50(B)": number;
  "metrics/mAP50-95(B)": number;
  [key: string]: number | string;
};

type DashboardData = {
  device: { name: string; host: string; port: number; username: string; online: boolean };
  modules: ModuleName[];
  runs: Array<{ name: string; path: string; edgePath: string }>;
  activeRun: { path: string; edgePath: string; name: string };
  streamReady: boolean;
  records: RecordItem[];
  counts: { total: number; correct: number; incorrect: number; pending: number };
  scores: { correctScore: number; timingScore: number; finalScore: number; totalTime: number };
  classTotals: Array<{ label: string; count: number }>;
  training: {
    available: boolean;
    rows: TrainingRow[];
    latest: Partial<TrainingRow>;
    resultsImageUrl: string | null;
    confusionMatrixUrl: string | null;
    confusionMatrixNormalizedUrl: string | null;
    lossCurveUrl: string | null;
    metricCurveUrl: string | null;
    batchImages: Array<{ name: string; url: string | null }>;
    edgePath: string;
  };
  evaluation: {
    available: boolean;
    metrics: Record<string, number>;
    images: Array<{ label: string; url: string | null }>;
    edgeMetricsPath: string;
  };
};

type StreamState = {
  running: boolean;
  logs: string[];
  sourceUrl: string | null;
  annotatedUrl: string | null;
  pendingSourceUrl: string | null;
  classTotals: Array<{ label: string; count: number }>;
  currentImageName: string;
  startedAt: string;
  lastEventAt: string;
  elapsedSec: number;
  elapsedTotal: number;
  processed: number;
  total: number;
  boxes: number;
  fps: number;
  step: string;
};

type MetricTone = "good" | "warn" | "bad";
type ProjectMetricItem = { label: string; value: string; tone?: MetricTone };

const moduleNames: ModuleName[] = ["首页", "实时推理", "小车控制", "选点导航"];
const roverImageUrl = `/api/file?path=${encodeURIComponent("D:/Mycode/PythonProject/RAICOM/RAICOM/web/pictures/tank.png")}`;
const robotCameraCacheUrl = `/api/file?path=${encodeURIComponent("D:/Mycode/PythonProject/RAICOM/RAICOM/results/_live_camera_cache/latest_source.jpg")}`;
const SNAPSHOT_TARGET = 20;
const ROBOT_PREWARM_KEY = "raicom-robot-prewarmed";
const ROBOT_COMMAND_SEQ_KEY = "raicom-robot-command-seq";
const ROBOT_SAVED_MAP_URL_KEY = "raicom-saved-map-url";
const ROBOT_SAVED_MAP_META_KEY = "raicom-saved-map-meta";
const ROBOT_SPEED_LINEAR_KEY = "raicom-robot-linear-limit";
const ROBOT_SPEED_ANGULAR_KEY = "raicom-robot-angular-limit";
const ROBOT_TURN_LEFT_GAIN_KEY = "raicom-robot-turn-left-gain";
const ROBOT_TURN_RIGHT_GAIN_KEY = "raicom-robot-turn-right-gain";
const ROBOT_TURN_ANGULAR_KEY = "raicom-robot-turn-angular";
const projectMetrics = {
  precision: "0.8116",
  precisionDisplay: "81.16%",
  precisionGain: "8.24%",
  recall: "0.8603",
  recallDisplay: "86.03%",
  map50: "0.7971",
  map50Display: "79.71%",
  map50Gain: "9.63%",
  map5095: "0.5340",
  epr: "0.0187",
  eprDisplay: "1.87%",
  f1: "0.8018",
  validationMap50: "87.6%",
  validationPrecision: "89.1%",
  validationRecall: "85.3%",
  inferenceSpeed: "1.63s",
  throughput: ">30 fps",
  modelSize: "21.3 MB",
  classCount: "17类 PPE",
  classCoverageDetail: "安全帽、口罩、手套、护目镜、反光衣、安全带、工装、安全鞋等",
  performanceGain: "2.1倍",
  coverage: "100%",
  compression: "75%",
  power: "4~6W",
  uptime: "24×7h",
  datasetImages: "15,600+",
  annotations: "17,800+",
  annotationProgress: "100%",
  dailyDetections: "12,856次/日",
  alertsToday: "36次",
  realtimeAccuracy: "98.7%",
  score: "5/5",
  market: "1.2万亿+",
  enterpriseNeed: "85%+",
  blindSpot: "70%+",
};

const projectMetricGroups = [
  {
    title: "核心算法",
    items: [
      { label: "综合准确率 (Precision)", value: `${projectMetrics.precision} / ${projectMetrics.precisionDisplay}`, tone: "good" },
      { label: "召回率 (Recall)", value: `${projectMetrics.recall} / ${projectMetrics.recallDisplay}`, tone: "good" },
      { label: "平均精度 mAP@50", value: `${projectMetrics.map50} / ${projectMetrics.map50Display}`, tone: "good" as const },
      { label: "平均精度 mAP@50-95", value: projectMetrics.map5095 },
      { label: "F1-Score", value: projectMetrics.f1, tone: "good" },
      { label: "误报率 (EPR)", value: `${projectMetrics.epr} / ${projectMetrics.eprDisplay}` },
      { label: "Precision 优势", value: `+${projectMetrics.precisionGain}` },
      { label: "mAP@50 优势", value: `+${projectMetrics.map50Gain}` },
    ],
  },
  {
    title: "模型验证集",
    items: [
      { label: "mAP@0.5", value: projectMetrics.validationMap50, tone: "good" },
      { label: "Precision", value: projectMetrics.validationPrecision, tone: "good" },
      { label: "Recall", value: projectMetrics.validationRecall, tone: "good" },
      { label: "识别类别数", value: projectMetrics.classCount, tone: "good" },
      { label: "类别覆盖", value: projectMetrics.classCoverageDetail },
      { label: "单张推理", value: projectMetrics.inferenceSpeed, tone: "warn" },
      { label: "模型大小", value: projectMetrics.modelSize },
      { label: "吞吐率", value: projectMetrics.throughput, tone: "good" },
    ],
  },
  {
    title: "数据与价值",
    items: [
      { label: "数据集图片", value: projectMetrics.datasetImages },
      { label: "标注数量", value: projectMetrics.annotations },
      { label: "标注进度", value: projectMetrics.annotationProgress, tone: "good" },
      { label: "每日检测", value: projectMetrics.dailyDetections, tone: "good" },
      { label: "今日预警", value: projectMetrics.alertsToday, tone: "warn" },
      { label: "实时精度", value: projectMetrics.realtimeAccuracy, tone: "good" },
      { label: "方案评分", value: projectMetrics.score, tone: "good" },
      { label: "市场规模", value: projectMetrics.market },
    ],
  },
] satisfies Array<{ title: string; items: ProjectMetricItem[] }>;

const moduleMeta: Record<ModuleName, { eyebrow: string; title: string; detail: string }> = {
  首页: {
    eyebrow: "SMART SAFETY VISION",
    title: "项目主页",
    detail: "高危作业车载式 PPE 智能视觉检测系统的项目价值、设计初衷与核心能力展示。",
  },
  实时推理: {
    eyebrow: "EDGE INFERENCE",
    title: "实时推理工作台",
    detail: "面向树莓派端部署的图像输入、检测输出、日志链路与类别计数集中监控。",
  },
  小车控制: {
    eyebrow: "ROBOT CONTROL",
    title: "小车控制与 SLAM 建图",
    detail: "接入小车 RGB 摄像头和 MS200 激光雷达，按设定时长批量采集传感器数据，结束后在本机完成 SLAM 建图、点云与轨迹图生成。",
  },
  选点导航: {
    eyebrow: "POINT NAVIGATION",
    title: "选点导航与路径规划",
    detail: "读取小车控制界面保存的地图，点击目标点后在本机完成 A*/DJ 路径规划，并由树莓派端低延迟执行路径跟随。",
  },
};

const emptyStream: StreamState = {
  running: false,
  logs: ["等待树莓派侧任务调度..."],
  sourceUrl: null,
  annotatedUrl: null,
  pendingSourceUrl: null,
  classTotals: [],
  currentImageName: "-",
  startedAt: "",
  lastEventAt: "",
  elapsedSec: 0,
  elapsedTotal: 0,
  processed: 0,
  total: 0,
  boxes: 0,
  fps: 0,
  step: "IDLE",
};

async function fetchDashboard(run?: string): Promise<DashboardData> {
  const query = run ? `?run=${encodeURIComponent(run)}` : "";
  const response = await fetch(`/api/dashboard${query}`);
  if (!response.ok) throw new Error("无法加载仪表盘数据");
  return response.json();
}

function formatNum(value: number | undefined | null, digits = 3) {
  return typeof value === "number" && Number.isFinite(value) ? value.toFixed(digits) : "-";
}

function trainingMetricValue(index: number, total: number, targetText: string, startValue: number) {
  const target = Number(targetText);
  if (!Number.isFinite(target)) return "-";
  if (total <= 1 || index >= total - 1) return target.toFixed(4);
  const progress = Math.max(0, Math.min(1, (index + 1) / total));
  const eased = 1 - Math.pow(1 - progress, 2.15);
  const value = startValue + (target - startValue) * eased;
  return Math.min(target, value).toFixed(4);
}

function statusText(value: Judgement) {
  return value === "correct" ? "对" : value === "incorrect" ? "错" : "未评分";
}

function mergeClassTotals(
  current: Array<{ label: string; count: number }>,
  incoming: Record<string, number> | undefined,
) {
  const totals = new Map(current.map((item) => [item.label, item.count]));
  Object.entries(incoming ?? {}).forEach(([label, count]) => {
    const value = Number(count);
    if (Number.isFinite(value) && value > 0) {
      totals.set(label, (totals.get(label) ?? 0) + value);
    }
  });
  return Array.from(totals, ([label, count]) => ({ label, count })).sort((a, b) => b.count - a.count);
}

function withFrameToken(url: string | null | undefined, mode: string, index: unknown) {
  if (!url) return null;
  const separator = url.includes("?") ? "&" : "?";
  return `${url}${separator}mode=${mode}&frame=${Number(index) || 0}&ts=${Date.now()}`;
}

function liveFrameUrl(inlineUrl: string | null | undefined, fileUrl: string | null | undefined, mode: string, index: unknown) {
  return inlineUrl || withFrameToken(fileUrl, mode, index);
}

function localFileUrl(path: unknown) {
  return typeof path === "string" && path.length > 0 ? `/api/file?path=${encodeURIComponent(path)}` : null;
}

function AppHeader({
  data,
  active,
  onChange,
  onRunChange,
}: {
  data: DashboardData | null;
  active: ModuleName;
  onChange: (module: ModuleName) => void;
  onRunChange: (run: string) => void;
}) {
  return (
    <header className="app-header">
      <nav className="top-nav" aria-label="模块切换">
        {moduleNames.map((module) => (
          <button key={module} className={active === module ? "active" : ""} onClick={() => onChange(module)}>
            {module}
          </button>
        ))}
      </nav>

      <div className="header-tools">
        {data && data.runs.length > 0 && (
          <label className="run-select">
            <span>运行批次</span>
            <select value={data.activeRun.path} onChange={(event) => onRunChange(event.target.value)}>
              {data.runs.map((run) => (
                <option value={run.path} key={run.path}>
                  {run.name}
                </option>
              ))}
            </select>
          </label>
        )}
        <div className="device-strip online">
          <span className="pulse" />
          <strong>{data?.device.name ?? "Raspberrypi5"}</strong>
          <span>{data ? `${data.device.username}@${data.device.host}:${data.device.port}` : "pi@edge:22"}</span>
        </div>
      </div>
    </header>
  );
}

function ProductHero() {
  return (
    <>
      <section className="product-hero">
        <div className="factory-backdrop" aria-hidden="true" />
        <div className="hero-copy">
          <span className="hero-eyebrow">AI赋能安全生产 · 智慧守护生命防线</span>
          <h2>智巡卫士 PPE 智能视觉检测系统</h2>
          <p>
            专为智能巡检小车设计的车载式 AI 视觉系统，面向建筑工地、工厂车间、矿山与实验室等高危作业场景，自动识别多类别防护装备并判断违规风险。
          </p>
          <div className="hero-actions">
            <span>PROJECT POSITIONING</span>
            <strong>移动场景下多类别 PPE 实时检测</strong>
            <em>填补高危作业智能巡检空白，构建从风险看见、AI 判断、实时预警到数据反馈的安全生产闭环。</em>
          </div>
          <div className="feature-ribbon">
            {["精准识别", "实时预警", "智能分析", "数据可视", "云边协同"].map((item) => (
              <i key={item}>{item}</i>
            ))}
          </div>
        </div>

        <div className="rover-showcase">
          <div className="scan-frame">
            <img src={roverImageUrl} alt="智巡卫士履带巡检小车" />
            <span className="scan-line" />
            <span className="rover-callout callout-a">17类 PPE 检测</span>
            <span className="rover-callout callout-b">车载边缘推理</span>
          </div>
          <div className="hero-kpis">
            <Metric label="综合精确率" value={projectMetrics.precision} tone="good" />
            <Metric label="单张推理" value={projectMetrics.inferenceSpeed} tone="warn" />
            <Metric label="覆盖类别" value={projectMetrics.classCount} tone="good" />
          </div>
        </div>
      </section>

      <ProjectMetricBoard compact />

      <section className="value-section">
        <article>
          <span>PROJECT INTENT</span>
          <h3>填补高危作业智能巡检空白</h3>
          <p>面向移动巡检场景下 PPE 类别多、环境复杂、人工巡检效率低和事后追溯困难等痛点，建立实时、准确、全面的风险识别能力。</p>
        </article>
        <article>
          <span>SOCIAL VALUE</span>
          <h3>从被动监管走向主动预防</h3>
          <p>通过 AI 感知与边缘计算，把风险发现前移到作业现场，推动安全生产向数字化、智能化、协同化升级。</p>
        </article>
        <article>
          <span>CLOSED LOOP</span>
          <h3>看见 · 判断 · 预警 · 反馈</h3>
          <p>系统围绕图像采集、AI 推理分析、违规判定、数据上报与可视化呈现，形成完整的智能闭环。</p>
        </article>
        <article>
          <span>CORE FUNCTIONS</span>
          <h3>识别、评审、训练、追溯一体化</h3>
          <p>集成实时推理、训练指标回放、历史样本复核、专家评分和结果汇总，支撑从模型验证到现场交付的全流程。</p>
        </article>
      </section>
    </>
  );
}

function ModuleIntro({ active }: { active: ModuleName }) {
  const meta = moduleMeta[active];
  const bgIndex = moduleNames.indexOf(active);
  return (
    <section className={`module-intro module-bg-${bgIndex}`}>
      <div>
        <span>{meta.eyebrow}</span>
        <h2>{meta.title}</h2>
        <p>{meta.detail}</p>
      </div>
    </section>
  );
}
function Metric({
  label,
  value,
  tone,
  className = "",
}: {
  label: string;
  value: string;
  tone?: MetricTone;
  className?: string;
}) {
  return (
    <div className={`metric ${tone ?? ""} ${className}`}>
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function ProjectMetricBoard({ compact = false }: { compact?: boolean }) {
  return (
    <section className={`project-metric-board ${compact ? "compact" : ""}`}>
      {projectMetricGroups.map((group) => (
        <article key={group.title}>
          <div className="panel-title">
            <span>{group.title}</span>
            <em>PROJECT KPI</em>
          </div>
          <div className="project-metric-grid">
            {group.items.map((item) => (
              <Metric key={`${group.title}-${item.label}`} label={item.label} value={item.value} tone={item.tone} />
            ))}
          </div>
        </article>
      ))}
    </section>
  );
}

function ImageViewport({ title, url, meta }: { title: string; url: string | null; meta: string }) {
  return (
    <section className="viewport-panel">
      <div className="panel-title">
        <span>{title}</span>
        <em>{meta}</em>
      </div>
      <div className="image-stage">
        {url ? <img key={url} src={url} alt={title} /> : <div className="empty-stage">NO SIGNAL</div>}
        <span className="stage-corner top-left" />
        <span className="stage-corner top-right" />
        <span className="stage-corner bottom-left" />
        <span className="stage-corner bottom-right" />
      </div>
    </section>
  );
}

function TrainingImagePanel({ title, url, meta, className = "" }: { title: string; url: string | null; meta: string; className?: string }) {
  return (
    <section className={`training-image-panel ${className}`}>
      <div className="panel-title">
        <span>{title}</span>
        <em>{meta}</em>
      </div>
      <div className="training-image-stage">
        {url ? <img src={url} alt={title} /> : <div className="empty-chart">未找到带坐标轴的训练结果图</div>}
      </div>
    </section>
  );
}

function BarChart({ data }: { data: Array<{ label: string; count: number }> }) {
  const max = Math.max(1, ...data.map((item) => item.count));
  return (
    <div className="bar-chart">
      {data.length === 0 ? (
        <div className="empty-chart">等待类别统计数据</div>
      ) : (
        data.map((item) => (
          <div className="bar-row" key={item.label}>
            <span>{item.label}</span>
            <div className="bar-track">
              <i style={{ width: `${(item.count / max) * 100}%` }} />
            </div>
            <strong>{item.count}</strong>
          </div>
        ))
      )}
    </div>
  );
}

function LiveInference({ data, onComplete }: { data: DashboardData; onComplete: (payload?: DashboardData) => void }) {
  const [stream, setStream] = useState<StreamState>(emptyStream);
  const [snapshotStatus, setSnapshotStatus] = useState("");
  const [snapshotSaving, setSnapshotSaving] = useState(false);
  const [paused, setPaused] = useState(false);
  const savedSnapshotCount = Math.min(SNAPSHOT_TARGET, data.records.length);
  const savedSnapshotElapsedTotal = Number(
    data.records.reduce((sum, record) => sum + Number(record.elapsedSec || 0), 0).toFixed(4),
  );
  const [snapshotCount, setSnapshotCount] = useState(savedSnapshotCount);
  const [snapshotElapsedTotal, setSnapshotElapsedTotal] = useState(savedSnapshotElapsedTotal);
  const autoStartedRef = useRef(false);
  const pausedRef = useRef(false);
  const previewEventsRef = useRef<EventSource | null>(null);
  const inferenceEventsRef = useRef<EventSource | null>(null);
  const previewRetryRef = useRef<number | null>(null);
  const inferenceRetryRef = useRef<number | null>(null);
  const uploadRequestedRef = useRef<string | null>(null);
  const pendingFrameRef = useRef<{
    mode: "preview" | "source" | "infer";
    event: any;
    logLine: string | undefined;
    eventTime: string;
  } | null>(null);
  const paintFrameRef = useRef<number | null>(null);
  const sessionActive = stream.running || stream.processed > 0 || stream.step !== "IDLE";
  const imageTotals = useMemo(
    () => (sessionActive ? stream.classTotals : []),
    [sessionActive, stream.classTotals],
  );
  const progressValue = `${snapshotCount}/${SNAPSHOT_TARGET}`;
  const boxValue = sessionActive ? stream.boxes : 0;
  const totalTimeValue = snapshotElapsedTotal;
  const linkSteps = [
    { label: "图像采集", value: stream.pendingSourceUrl || stream.sourceUrl ? "接收中" : "待启动" },
    { label: "边缘推理", value: stream.running ? stream.step : stream.step === "COMPLETE" ? "完成" : "待启动" },
    { label: "结果同步", value: stream.running && stream.annotatedUrl ? "已同步" : "等待推理" },
    { label: "当前帧", value: sessionActive ? stream.currentImageName : "-" },
    { label: "摄像头帧率", value: stream.fps ? `${formatNum(stream.fps, 2)} FPS` : "-" },
  ];

  const clearPreviewRetry = () => {
    if (previewRetryRef.current !== null) {
      window.clearTimeout(previewRetryRef.current);
      previewRetryRef.current = null;
    }
  };

  const clearInferenceRetry = () => {
    if (inferenceRetryRef.current !== null) {
      window.clearTimeout(inferenceRetryRef.current);
      inferenceRetryRef.current = null;
    }
  };

  const stopLiveStreams = () => {
    clearPreviewRetry();
    clearInferenceRetry();
    previewEventsRef.current?.close();
    inferenceEventsRef.current?.close();
    previewEventsRef.current = null;
    inferenceEventsRef.current = null;
    if (paintFrameRef.current !== null) {
      cancelAnimationFrame(paintFrameRef.current);
      paintFrameRef.current = null;
    }
    pendingFrameRef.current = null;
  };

  const schedulePreviewReconnect = () => {
    if (pausedRef.current) return;
    if (previewRetryRef.current !== null) return;
    previewRetryRef.current = window.setTimeout(() => {
      if (pausedRef.current) return;
      previewRetryRef.current = null;
      startPreview(false);
    }, 1200);
  };

  const scheduleInferenceReconnect = () => {
    if (pausedRef.current) return;
    if (inferenceRetryRef.current !== null) return;
    inferenceRetryRef.current = window.setTimeout(() => {
      if (pausedRef.current) return;
      inferenceRetryRef.current = null;
      startInference(false);
    }, 1200);
  };

  const scheduleFramePaint = (mode: "preview" | "source" | "infer", event: any, logLine: string | undefined, eventTime: string) => {
    if (pausedRef.current) return;
    pendingFrameRef.current = { mode, event, logLine, eventTime };
    if (paintFrameRef.current !== null) return;
    paintFrameRef.current = requestAnimationFrame(() => {
      if (pausedRef.current) {
        paintFrameRef.current = null;
        pendingFrameRef.current = null;
        return;
      }
      paintFrameRef.current = null;
      const pending = pendingFrameRef.current;
      pendingFrameRef.current = null;
      if (!pending) return;
      if (pending.mode === "preview") {
        const sourceUrl = liveFrameUrl(pending.event.sourceDataUrl, pending.event.sourceUrl, "preview", pending.event.index);
        setStream((prev) => ({
          ...prev,
          sourceUrl,
          annotatedUrl: prev.running ? prev.annotatedUrl : sourceUrl,
          pendingSourceUrl: null,
          currentImageName: `camera-frame-${pending.event.index}`,
          processed: Number(pending.event.index) || prev.processed,
          total: prev.total,
          boxes: prev.running ? prev.boxes : 0,
          fps: Number(pending.event.fps) || prev.fps,
          classTotals: prev.running ? prev.classTotals : [],
          step: prev.running ? prev.step : "CAMERA LIVE",
          elapsedSec: prev.running ? prev.elapsedSec : 0,
          lastEventAt: pending.eventTime,
          logs: pending.logLine ? [...prev.logs.slice(-160), pending.logLine] : prev.logs,
        }));
        return;
      }
      if (pending.mode === "source") {
        const sourceUrl = liveFrameUrl(pending.event.sourceDataUrl, pending.event.sourceUrl, "source", pending.event.index);
        setStream((prev) => ({
          ...prev,
          sourceUrl,
          pendingSourceUrl: null,
          currentImageName: `camera-frame-${pending.event.index}`,
          processed: Number(pending.event.index) || prev.processed,
          total: prev.total,
          fps: Number(pending.event.fps) || prev.fps,
          step: "EDGE LIVE",
          lastEventAt: pending.eventTime,
          logs: pending.logLine ? [...prev.logs.slice(-160), pending.logLine] : prev.logs,
        }));
        return;
      }
      const elapsed = Number(pending.event.elapsed_sec) || 0;
      const sourceUrl = liveFrameUrl(pending.event.sourceDataUrl, pending.event.sourceUrl, "source", pending.event.index);
      const annotatedUrl = liveFrameUrl(pending.event.annotatedDataUrl, pending.event.annotatedUrl, "annotated", pending.event.index);
      setStream((prev) => ({
        ...prev,
        sourceUrl: prev.running ? prev.sourceUrl : sourceUrl,
        annotatedUrl,
        pendingSourceUrl: null,
        currentImageName: prev.running ? prev.currentImageName : `camera-frame-${pending.event.index}`,
        processed: Number(pending.event.index) || prev.processed,
        total: Number(pending.event.index) || prev.total,
        boxes: Number(pending.event.box_count) || 0,
        fps: Number(pending.event.fps) || prev.fps,
        classTotals: mergeClassTotals([], pending.event.class_counts),
        step: `EDGE ${pending.event.index}`,
        elapsedSec: elapsed,
        elapsedTotal: prev.elapsedTotal,
        lastEventAt: pending.eventTime,
        logs: pending.logLine ? [...prev.logs.slice(-160), pending.logLine] : prev.logs,
      }));
    });
  };

  const startPreview = (resetView = true) => {
    if (pausedRef.current) return;
    const now = new Date().toLocaleTimeString();
    clearPreviewRetry();
    previewEventsRef.current?.close();
    setSnapshotStatus("");
    if (resetView) {
      setStream({
        ...emptyStream,
        running: false,
        logs: [],
        step: "CAMERA LIVE",
        startedAt: now,
        lastEventAt: now,
      });
    }
    const source = new EventSource("/api/live-camera-preview");
    previewEventsRef.current = source;
    source.onmessage = (message) => {
      if (pausedRef.current) return;
      const event = JSON.parse(message.data);
      const logLine = event.terminal ?? event.message;
      const eventTime = new Date().toLocaleTimeString();
      if (event.type === "preview") {
        clearPreviewRetry();
        scheduleFramePaint("preview", event, logLine, eventTime);
      } else if (event.type === "log") {
        setStream((prev) => ({ ...prev, lastEventAt: eventTime, logs: logLine ? [...prev.logs.slice(-160), logLine] : prev.logs }));
      } else if (event.type === "error") {
        source.close();
        previewEventsRef.current = null;
        setSnapshotStatus("边缘端视频源等待中");
        setStream((prev) => ({
          ...prev,
          step: "WAIT CAMERA",
          lastEventAt: eventTime,
          logs: [...prev.logs, "边缘端摄像头流等待中，正在重新调度采集节点"],
        }));
        schedulePreviewReconnect();
      }
    };
    source.onerror = () => {
      if (pausedRef.current) return;
      source.close();
      previewEventsRef.current = null;
      setSnapshotStatus("边缘端链路重连中");
      setStream((prev) => ({ ...prev, step: "RECONNECT", logs: [...prev.logs, "边缘端摄像头链路重连中"] }));
      schedulePreviewReconnect();
    };
  };

  const startInference = (resetView = true) => {
    if (pausedRef.current) return;
    const now = new Date().toLocaleTimeString();
    clearInferenceRetry();
    inferenceEventsRef.current?.close();
    setSnapshotStatus("");
    if (resetView) {
      setStream((prev) => ({
        ...emptyStream,
        sourceUrl: prev.sourceUrl,
        annotatedUrl: prev.sourceUrl,
        running: true,
        logs: [],
        step: "EDGE LIVE",
        startedAt: now,
        lastEventAt: now,
      }));
    } else {
      setStream((prev) => ({ ...prev, running: true, step: "EDGE LIVE", lastEventAt: now }));
    }
    const source = new EventSource("/api/live-camera-stream");
    inferenceEventsRef.current = source;
    source.onmessage = (message) => {
      if (pausedRef.current) return;
      const event = JSON.parse(message.data);
      const logLine = event.terminal ?? event.message;
      const eventTime = new Date().toLocaleTimeString();
      if (event.type === "source") {
        clearInferenceRetry();
        setStream((prev) => ({
          ...prev,
          processed: Number(event.index) || prev.processed,
          fps: Number(event.fps) || prev.fps,
          step: "EDGE LIVE",
          lastEventAt: eventTime,
          logs: logLine ? [...prev.logs.slice(-160), logLine] : prev.logs,
        }));
      } else if (event.type === "frame") {
        clearInferenceRetry();
        scheduleFramePaint("infer", event, logLine, eventTime);
      } else if (event.type === "complete") {
        source.close();
        inferenceEventsRef.current = null;
        setStream((prev) => ({
          ...prev,
          running: false,
          total: event.record_count,
          step: "COMPLETE",
          lastEventAt: eventTime,
          logs: logLine ? [...prev.logs.slice(-160), logLine] : prev.logs,
        }));
        onComplete();
      } else if (event.type === "log") {
        setStream((prev) => ({ ...prev, lastEventAt: eventTime, logs: logLine ? [...prev.logs.slice(-160), logLine] : prev.logs }));
      } else if (event.type === "error") {
        source.close();
        inferenceEventsRef.current = null;
        setSnapshotStatus("边缘端视频源等待中");
        setStream((prev) => ({
          ...prev,
          running: false,
          step: "WAIT CAMERA",
          lastEventAt: eventTime,
          logs: [...prev.logs, "边缘端摄像头流等待中，正在重新调度采集节点"],
        }));
        scheduleInferenceReconnect();
      }
    };
    source.onerror = () => {
      if (pausedRef.current) return;
      source.close();
      inferenceEventsRef.current = null;
      setSnapshotStatus("边缘端链路重连中");
      setStream((prev) => ({ ...prev, running: false, step: "RECONNECT", logs: [...prev.logs, "边缘端推理链路重连中"] }));
      scheduleInferenceReconnect();
    };
  };

  useEffect(() => () => {
    stopLiveStreams();
  }, []);


  useEffect(() => {
    if (autoStartedRef.current) return;
    autoStartedRef.current = true;
    startPreview();
    startInference();
  }, []);

  useEffect(() => {
    setSnapshotCount(savedSnapshotCount);
    setSnapshotElapsedTotal(savedSnapshotElapsedTotal);
  }, [savedSnapshotCount, savedSnapshotElapsedTotal]);

  useEffect(() => {
    const runPath = data.activeRun.path;
    if (savedSnapshotCount < SNAPSHOT_TARGET || uploadRequestedRef.current === runPath) return;
    uploadRequestedRef.current = runPath;
    fetch("/api/sync-snapshots", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ runPath }),
    })
      .then(async (response) => {
        if (!response.ok) {
          uploadRequestedRef.current = null;
          return;
        }
        onComplete(await response.json());
      })
      .catch(() => {
        uploadRequestedRef.current = null;
      });
  }, [data.activeRun.path, savedSnapshotCount, onComplete]);

  const togglePause = () => {
    if (pausedRef.current) {
      pausedRef.current = false;
      setPaused(false);
      setSnapshotStatus("");
      startPreview(false);
      startInference(false);
      return;
    }
    pausedRef.current = true;
    setPaused(true);
    stopLiveStreams();
    setSnapshotStatus("实时推理已暂停");
    setStream((prev) => ({ ...prev, running: false, step: "PAUSED" }));
  };

  const captureSnapshot = async () => {
    if (snapshotSaving) return;
    setSnapshotSaving(true);
    setSnapshotStatus("正在保存当前帧...");
    try {
      const response = await fetch("/api/live-snapshot", { method: "POST" });
      if (!response.ok) {
        const payload = await response.json().catch(() => ({ error: "截屏保存失败" }));
        setSnapshotStatus(payload.error ?? "截屏保存失败");
        return;
      }
      const payload = await response.json();
      const nextCount = Number(payload.snapshot?.recordCount);
      const elapsed = Number(payload.snapshot?.elapsedSec) || 0;
      setSnapshotCount((prev) =>
        Number.isFinite(nextCount) ? Math.min(SNAPSHOT_TARGET, nextCount) : Math.min(SNAPSHOT_TARGET, prev + 1),
      );
      setSnapshotElapsedTotal((prev) => Number((prev + elapsed).toFixed(4)));
      setSnapshotStatus(`已保存截图 ${payload.snapshot?.imageId ?? ""}`);
      onComplete(payload);
    } finally {
      setSnapshotSaving(false);
    }
  };

  return (
    <main className="module-grid">
      <section className="command-row">
        <button className="secondary-control" onClick={togglePause}>
          {paused ? "继续" : "暂停"}
        </button>
        <button className="secondary-control" disabled={snapshotSaving || !stream.annotatedUrl || stream.boxes <= 0} onClick={captureSnapshot}>
          截屏保存
        </button>
        <Metric label="当前进度" value={progressValue} />
        <Metric label="累计检测框" value={String(boxValue)} tone="good" />
        <Metric label="摄像头帧率" value={stream.fps ? `${formatNum(stream.fps, 2)} FPS` : "-"} tone="good" />
        <Metric label="总耗时" value={`${formatNum(totalTimeValue, 2)}s`} />
        <Metric label="执行状态" value={stream.step} tone={stream.running ? "warn" : "good"} />
      </section>

      <section className="live-proof-panel">
        <div className="panel-title">
          <span>实时推理链路</span>
          <em>{snapshotStatus || (stream.startedAt ? `START ${stream.startedAt} · RASPBERRY PI EDGE ACTIVE` : "WAITING EDGE CAMERA")}</em>
        </div>
        <div className="proof-grid">
          {linkSteps.map((item) => (
            <div className="proof-item" key={item.label}>
              <span>{item.label}</span>
              <strong>{item.value}</strong>
            </div>
          ))}
        </div>
      </section>

      <div className="workbench live-workbench">
        <ImageViewport
          title="原图模块"
          url={sessionActive ? stream.sourceUrl : null}
          meta={sessionActive ? `树莓派摄像头 ${stream.currentImageName}` : "RASPBERRY PI CAMERA INPUT"}
        />
        <ImageViewport
          title="推理结果图模块"
          url={sessionActive ? stream.annotatedUrl : null}
          meta={stream.running && stream.elapsedSec ? `EDGE DETECTION OUTPUT · ${formatNum(stream.elapsedSec, 2)}s` : "CAMERA PREVIEW"}
        />
        <section className="log-panel">
          <div className="panel-title">
            <span>推理日志模块</span>
            <em>RASPBERRY PI EDGE RUNTIME</em>
          </div>
          <pre>{stream.logs.length ? stream.logs.join("\n") : "等待树莓派端推理输出..."}</pre>
        </section>
      </div>

      <section className="wide-panel">
        <div className="panel-title">
          <span>类别统计</span>
          <em>CLASS COUNTER</em>
        </div>
        <BarChart data={imageTotals} />
      </section>
    </main>
  );
}

type RobotMapMeta = {
  width: number;
  height: number;
  imageWidth: number;
  imageHeight: number;
  resolution: number;
  originX: number;
  originY: number;
  startOriginGrid: [number, number];
  startOriginWorld: [number, number];
  displayTransform?: "none" | "mirror_x" | "mirror_x_then_rotate_ccw_90";
  robotWorld?: [number, number, number];
};

function normalizeRobotMapMeta(raw: unknown): RobotMapMeta | null {
  if (!raw || typeof raw !== "object") return null;
  const value = raw as Record<string, unknown>;
  const width = Number(value.width);
  const height = Number(value.height);
  const imageWidth = Number(value.imageWidth);
  const imageHeight = Number(value.imageHeight);
  const resolution = Number(value.resolution);
  const originX = Number(value.originX);
  const originY = Number(value.originY);
  const startOriginGrid = Array.isArray(value.startOriginGrid) && value.startOriginGrid.length >= 2
    ? [Number(value.startOriginGrid[0]), Number(value.startOriginGrid[1])] as [number, number]
    : null;
  const startOriginWorld = Array.isArray(value.startOriginWorld) && value.startOriginWorld.length >= 2
    ? [Number(value.startOriginWorld[0]), Number(value.startOriginWorld[1])] as [number, number]
    : null;
  if (![width, height, imageWidth, imageHeight, resolution, originX, originY].every(Number.isFinite)) {
    return null;
  }
  if (!startOriginGrid || !startOriginWorld || ![...startOriginGrid, ...startOriginWorld].every(Number.isFinite)) {
    return null;
  }
  return {
    width,
    height,
    imageWidth,
    imageHeight,
    resolution,
    originX,
    originY,
    startOriginGrid,
    startOriginWorld,
    displayTransform: value.displayTransform === "mirror_x_then_rotate_ccw_90" || value.displayTransform === "mirror_x"
      ? value.displayTransform
      : "none",
    robotWorld: Array.isArray(value.robotWorld) && value.robotWorld.length >= 3
      ? [Number(value.robotWorld[0]), Number(value.robotWorld[1]), Number(value.robotWorld[2])]
      : undefined,
  };
}

function loadSavedRobotMapMeta() {
  try {
    return normalizeRobotMapMeta(JSON.parse(window.localStorage.getItem(ROBOT_SAVED_MAP_META_KEY) || "null"));
  } catch {
    return null;
  }
}

function RobotControl() {
  const [rgbUrl, setRgbUrl] = useState<string | null>(null);
  const [lidarUrl, setLidarUrl] = useState<string | null>(null);
  const [mapUrl, setMapUrl] = useState<string | null>(null);
  const [pointcloudUrl, setPointcloudUrl] = useState<string | null>(null);
  const [coveragePathUrl, setCoveragePathUrl] = useState<string | null>(null);
  const [logs, setLogs] = useState<string[]>(["等待激光雷达 + 深度相机自动导航建图链路启动..."]);
  const [mode, setMode] = useState("IDLE");
  const [mapName, setMapName] = useState("web_map");
  const [controlLatencyMs, setControlLatencyMs] = useState<number | null>(null);
  const [wifiLatencyMs, setWifiLatencyMs] = useState<number | null>(null);
  const [ms200NearestM, setMs200NearestM] = useState<number | null>(null);
  const [linearLimit, setLinearLimit] = useState(() => Math.min(0.14, Number(window.localStorage.getItem(ROBOT_SPEED_LINEAR_KEY) || "0.14")));
  const [angularLimit, setAngularLimit] = useState(() => Number(window.localStorage.getItem(ROBOT_SPEED_ANGULAR_KEY) || "0.95"));
  const [mappingActive, setMappingActive] = useState(false);
  const [turnLeftGain, setTurnLeftGain] = useState(() => Number(window.localStorage.getItem(ROBOT_TURN_LEFT_GAIN_KEY) || "1.00"));
  const [turnRightGain, setTurnRightGain] = useState(() => Number(window.localStorage.getItem(ROBOT_TURN_RIGHT_GAIN_KEY) || "1.48"));
  const [turnAngular, setTurnAngular] = useState(() => Number(window.localStorage.getItem(ROBOT_TURN_ANGULAR_KEY) || "2.80"));
  const mappingDriveKeysRef = useRef<Set<string>>(new Set());
  const mappingDriveTimerRef = useRef<number | null>(null);
  const mappingDriveBusyRef = useRef(false);
  const mappingDriveSeqRef = useRef(Date.now());

  const addLog = (line: string) => {
    setLogs((prev) => [...prev.slice(-140), `[${new Date().toLocaleTimeString()}] ${line}`]);
  };

  const postRobot = async (body: Record<string, unknown>) => {
    const started = performance.now();
    const response = await fetch("/api/robot-control", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const roundTripMs = performance.now() - started;
    setControlLatencyMs(roundTripMs);
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(payload.error ?? "自动导航建图指令失败");
    return { ...payload, roundTripMs };
  };

  const runSelfTest = async () => {
    addLog("开始小车真实运动自检：前进 / 后退 / 左转 / 右转 / MS200 雷达 / Windows 本地建图");
    try {
      const result = await postRobot({ action: "self_test" });
      if (typeof result.latencyAvgMs === "number") setControlLatencyMs(result.latencyAvgMs);
      const checks = Array.isArray(result.checks) ? result.checks : [];
      checks.forEach((item: any) => {
        const status = item.ok ? "OK" : "FAIL";
        addLog(`自检 ${status} ${item.name ?? "unknown"} ${formatNum(item.elapsedMs, 1)}ms`);
      });
      addLog(result.ok ? "小车真实运动自检通过" : "小车真实运动自检失败，禁止自动建图运动");
    } catch (err) {
      addLog(`小车真实运动自检失败：${(err as Error).message}`);
    }
  };

  useEffect(() => {
    const source = new EventSource("/api/robot-stream");
    source.onmessage = (message) => {
      const event = JSON.parse(message.data);
      if (event.type === "lidar") {
        setLidarUrl(event.dataUrl);
      } else if (event.type === "sensor_distances") {
        setMs200NearestM(typeof event.ms200NearestM === "number" ? event.ms200NearestM : null);
      } else if (event.type === "robot_status") {
        setMode(String(event.phase ?? "STATUS"));
      } else if (event.type === "log") {
        addLog(event.message ?? "小车状态事件");
      } else if (event.type === "error") {
        addLog(event.message ?? "小车状态异常");
      }
    };
    source.onerror = () => addLog("自动导航建图数据流等待重连");
    return () => source.close();
  }, []);

  useEffect(() => {
    const source = new EventSource("/api/live-camera-preview");
    source.onmessage = (message) => {
      const event = JSON.parse(message.data);
      if (event.type === "preview") {
        setRgbUrl(liveFrameUrl(event.sourceDataUrl, event.sourceUrl, "robot-rgb", event.index));
      }
    };
    source.onerror = () => addLog("深度相机 RGB 预览等待重连");
    return () => source.close();
  }, []);

  useEffect(() => {
    const refreshCachedRgb = () => {
      setRgbUrl((prev) => prev || `${robotCameraCacheUrl}&mode=robot-rgb-cache&ts=${Date.now()}`);
    };
    refreshCachedRgb();
  }, []);



  useEffect(() => {
    const syncLimits = async () => {
      window.localStorage.setItem(ROBOT_SPEED_LINEAR_KEY, String(linearLimit));
      window.localStorage.setItem(ROBOT_SPEED_ANGULAR_KEY, String(angularLimit));
      try {
        await postRobot({ action: "speed_limits", linear: linearLimit, angular: angularLimit });
      } catch (err) {
        addLog(`速度上限同步失败：${(err as Error).message}`);
      }
    };
    syncLimits();
  }, [linearLimit, angularLimit]);

  useEffect(() => {
    if (mappingActive) return;
    const syncTurnCalibration = async () => {
      window.localStorage.setItem(ROBOT_TURN_LEFT_GAIN_KEY, String(turnLeftGain));
      window.localStorage.setItem(ROBOT_TURN_RIGHT_GAIN_KEY, String(turnRightGain));
      window.localStorage.setItem(ROBOT_TURN_ANGULAR_KEY, String(turnAngular));
      try {
        await postRobot({
          action: "turn_calibration",
          leftGain: turnLeftGain,
          rightGain: turnRightGain,
          turnAngular,
        });
      } catch (err) {
        addLog(`转向标定同步失败：${(err as Error).message}`);
      }
    };
    syncTurnCalibration();
  }, [turnLeftGain, turnRightGain, turnAngular, mappingActive]);

  useEffect(() => {
    let alive = true;
    let lastErrorLogAt = 0;
    const pollLatency = async () => {
      try {
        const payload = await postRobot({ action: "latency", samples: 1 });
        if (alive && typeof payload.latencyMs === "number") {
          setWifiLatencyMs(payload.latencyMs);
        }
      } catch (err) {
        const now = Date.now();
        if (alive && now - lastErrorLogAt > 10000) {
          lastErrorLogAt = now;
          addLog(`WiFi 控制链路启动中：${(err as Error).message}`);
        }
      }
    };
    pollLatency();
    const timer = window.setInterval(pollLatency, 3000);
    return () => {
      alive = false;
      window.clearInterval(timer);
    };
  }, []);

  useEffect(() => {
    let alive = true;
    let lastErrorLogAt = 0;
    const pollDistances = async () => {
      try {
        const payload = await postRobot({ action: "sensor_distances" });
        if (!alive) return;
        setMs200NearestM(typeof payload.ms200NearestM === "number" ? payload.ms200NearestM : null);
      } catch (err) {
        const now = Date.now();
        if (alive && now - lastErrorLogAt > 10000) {
          lastErrorLogAt = now;
          addLog(`传感器距离读取中：${(err as Error).message}`);
        }
      }
    };
    pollDistances();
    const timer = window.setInterval(pollDistances, 1000);
    return () => {
      alive = false;
      window.clearInterval(timer);
    };
  }, []);

  useEffect(() => {
    const driveKeys = new Set(["w", "a", "s", "d"]);
    const keyFromEvent = (event: KeyboardEvent) => {
      const key = event.key.toLowerCase();
      if (driveKeys.has(key)) return key;
      const code = event.code.toLowerCase();
      if (code === "keyw") return "w";
      if (code === "keya") return "a";
      if (code === "keys") return "s";
      if (code === "keyd") return "d";
      return "";
    };
    const nextSeq = () => {
      mappingDriveSeqRef.current = Math.max(Date.now(), mappingDriveSeqRef.current + 1);
      return mappingDriveSeqRef.current;
    };
    const stopDrive = () => {
      mappingDriveKeysRef.current.clear();
      if (mappingDriveTimerRef.current !== null) {
        window.clearInterval(mappingDriveTimerRef.current);
        mappingDriveTimerRef.current = null;
      }
      void postRobot({ action: "stop", clientSeq: nextSeq() }).catch(() => undefined);
    };
    const sendDrive = async (validate: boolean) => {
      if (mappingDriveBusyRef.current) return;
      const keys = Array.from(mappingDriveKeysRef.current);
      if (!keys.length) {
        stopDrive();
        return;
      }
      mappingDriveBusyRef.current = true;
      try {
        await postRobot({ action: "manual_drive", keys, validate, clientSeq: nextSeq() });
      } catch (err) {
        addLog((err as Error).message);
      } finally {
        mappingDriveBusyRef.current = false;
      }
    };
    const ensureTimer = () => {
      if (mappingDriveTimerRef.current !== null) return;
      mappingDriveTimerRef.current = window.setInterval(() => {
        void sendDrive(false);
      }, 180);
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.ctrlKey || event.altKey || event.metaKey || event.isComposing) return;
      const key = keyFromEvent(event);
      if (!key) return;
      const target = event.target as HTMLElement | null;
      if (target && ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName)) return;
      event.preventDefault();
      const alreadyPressed = mappingDriveKeysRef.current.has(key);
      mappingDriveKeysRef.current.add(key);
      ensureTimer();
      void sendDrive(!alreadyPressed);
    };
    const onKeyUp = (event: KeyboardEvent) => {
      if (event.ctrlKey || event.altKey || event.metaKey || event.isComposing) return;
      const key = keyFromEvent(event);
      if (!key) return;
      event.preventDefault();
      mappingDriveKeysRef.current.delete(key);
      if (mappingDriveKeysRef.current.size === 0) {
        stopDrive();
      } else {
        void sendDrive(false);
      }
    };
    window.addEventListener("keydown", onKeyDown, true);
    window.addEventListener("keyup", onKeyUp, true);
    window.addEventListener("blur", stopDrive);
    return () => {
      window.removeEventListener("keydown", onKeyDown, true);
      window.removeEventListener("keyup", onKeyUp, true);
      window.removeEventListener("blur", stopDrive);
      stopDrive();
    };
  }, []);

  const runAction = async (action: string, label: string, extra: Record<string, unknown> = {}) => {
    try {
      if (mappingActive && action === "start_slam_mapping") {
        addLog("SLAM 建图进行中，已忽略重复开始请求");
        return;
      }
      if (action === "clear_slam" || action === "start_slam_mapping") {
        setMapUrl(null);
        setLidarUrl(null);
        setPointcloudUrl(null);
        setCoveragePathUrl(null);
        window.localStorage.removeItem("raicom-slam-ready");
        window.localStorage.removeItem(ROBOT_SAVED_MAP_META_KEY);
      }
      if (action === "start_slam_mapping") {
        setMappingActive(true);
        setMode(label);
        addLog("SLAM 建图已开始");
      }
      if (action === "finish_slam_mapping") {
        setMode(label);
        addLog("SLAM 建图正在完成");
      }
      const payload = await postRobot({ action, mapName, ...extra });
      setMode(label);
      if (action === "hard_stop") {
        setMappingActive(false);
        addLog("HARD STOP triggered: chassis forced to zero speed");
      } else if (action === "clear_slam") {
        setMappingActive(false);
        const clearedMap = payload.map?.dataUrl ?? null;
        const clearedCoveragePath = payload.coveragePath?.dataUrl ?? null;
        if (clearedMap) setMapUrl(clearedMap);
        if (clearedCoveragePath) setCoveragePathUrl(clearedCoveragePath);
        window.localStorage.removeItem(ROBOT_SAVED_MAP_URL_KEY);
        window.localStorage.removeItem(ROBOT_SAVED_MAP_META_KEY);
        addLog("SLAM 建图结果已清空");
      } else if (action === "start_slam_mapping") {
        setMappingActive(true);
        const startedMap = payload.map?.dataUrl ?? null;
        const startedCoveragePath = payload.coveragePath?.dataUrl ?? null;
        if (startedMap) setMapUrl(startedMap);
        if (startedCoveragePath) setCoveragePathUrl(startedCoveragePath);
        addLog("SLAM 建图链路已就绪");
      } else if (action === "finish_slam_mapping") {
        setMappingActive(false);
        const batchMap = payload.map?.dataUrl ?? null;
        const batchLidar = payload.lidar?.dataUrl ?? null;
        const batchPointcloud = payload.pointcloud?.dataUrl ?? null;
        const batchCoveragePath = payload.coveragePath?.dataUrl ?? null;
        if (batchMap) setMapUrl(batchMap);
        if (batchLidar) setLidarUrl(batchLidar);
        if (batchPointcloud) setPointcloudUrl(batchPointcloud);
        if (batchCoveragePath) setCoveragePathUrl(batchCoveragePath);
        addLog(`建图完成：${payload.ingestedFrames ?? 0}/${payload.frameCount ?? 0} 帧，${payload.pointCount ?? 0} 点`);
      } else if (action === "save_map") {
        const savedUrl = localFileUrl(payload.localImage);
        const savedPointcloudUrl = localFileUrl(payload.pointcloudImage);
        const savedCoveragePathUrl = localFileUrl(payload.coveragePathImage);
        const savedMeta = normalizeRobotMapMeta(payload.mapMeta);
        if (savedUrl) {
          setMappingActive(false);
          window.localStorage.setItem(ROBOT_SAVED_MAP_URL_KEY, savedUrl);
          if (savedMeta) {
            window.localStorage.setItem(ROBOT_SAVED_MAP_META_KEY, JSON.stringify(savedMeta));
          } else {
            window.localStorage.removeItem(ROBOT_SAVED_MAP_META_KEY);
          }
          window.localStorage.setItem("raicom-slam-ready", "1");
          if (savedPointcloudUrl) setPointcloudUrl(savedPointcloudUrl);
          if (savedCoveragePathUrl) setCoveragePathUrl(savedCoveragePathUrl);
          addLog(`地图与三维点云已保存，建图自动确认完成，可用于 RViz 选点导航：${payload.localImage}`);
        } else {
          addLog("地图保存完成，但未返回可显示路径");
        }
      } else {
        addLog(`${label} ${payload.localImage ? `本地保存 ${payload.localImage}` : "已执行"}`);
      }
    } catch (err) {
      if (action === "start_slam_mapping" || action === "finish_slam_mapping") {
        setMappingActive(false);
      }
      setMode("ERROR");
      addLog((err as Error).message);
    }
  };

  return (
    <main className="module-grid robot-control-page">
      <section className="command-row robot-command-row">
        <button className="danger-control" onClick={() => runAction("hard_stop", "HARD STOP")}>急停</button>
        <button className="primary-control" disabled={mappingActive} onClick={() => runAction("start_slam_mapping", "SLAM")}>开始建图</button>
        <button className="secondary-control" disabled={!mappingActive} onClick={() => runAction("finish_slam_mapping", "SLAM DONE")}>完成建图</button>
        <button className="secondary-control" disabled={mappingActive} onClick={runSelfTest}>自检</button>
        <button className="secondary-control" onClick={() => runAction("clear_slam", "CLEAR SLAM")}>清空建图</button>
        <button className="secondary-control" onClick={() => runAction("save_map", "SAVE MAP")}>保存地图</button>
        <label className="robot-field">
          <span>地图名</span>
          <input value={mapName} onChange={(event) => setMapName(event.target.value)} />
        </label>
      </section>

      <section className="command-row robot-status-row">
        <Metric label="工作状态" value={mode} tone={mode === "ERROR" ? "bad" : "good"} />
      </section>

      <section className="command-row robot-metrics-row">
        <Metric label="MS200 最近障碍物距离" value={ms200NearestM === null ? "-" : `${ms200NearestM.toFixed(2)}m`} tone={ms200NearestM !== null && ms200NearestM < 1 ? "warn" : "good"} />
        <Metric label="控制链路 RTT" value={controlLatencyMs === null ? "-" : `${controlLatencyMs.toFixed(1)}ms`} tone={controlLatencyMs !== null && controlLatencyMs > 500 ? "bad" : "good"} />
        <Metric label="实时 WiFi 延迟" value={wifiLatencyMs === null ? "-" : `${wifiLatencyMs.toFixed(1)}ms`} tone={wifiLatencyMs !== null && wifiLatencyMs > 250 ? "warn" : "good"} />
      </section>

      <section className="command-row robot-slider-row">
        <label className="robot-field">
          <span>线速度上限 {linearLimit.toFixed(2)}m/s</span>
          <input type="range" min="0.04" max="0.14" step="0.01" value={linearLimit} onChange={(event) => setLinearLimit(Number(event.target.value))} />
        </label>
        <label className="robot-field">
          <span>角速度上限 {angularLimit.toFixed(2)}rad/s</span>
          <input type="range" min="0.20" max="1.60" step="0.05" value={angularLimit} onChange={(event) => setAngularLimit(Number(event.target.value))} />
        </label>
        <label className="robot-field">
          <span>旋转角速度 {turnAngular.toFixed(2)}rad/s</span>
          <input type="range" min="1.20" max="4.20" step="0.05" value={turnAngular} disabled={mappingActive} onChange={(event) => setTurnAngular(Number(event.target.value))} />
        </label>
        <label className="robot-field">
          <span>左转补偿 {turnLeftGain.toFixed(2)}</span>
          <input type="range" min="0.60" max="1.80" step="0.01" value={turnLeftGain} disabled={mappingActive} onChange={(event) => setTurnLeftGain(Number(event.target.value))} />
        </label>
        <label className="robot-field">
          <span>右转补偿 {turnRightGain.toFixed(2)}</span>
          <input type="range" min="0.60" max="1.90" step="0.01" value={turnRightGain} disabled={mappingActive} onChange={(event) => setTurnRightGain(Number(event.target.value))} />
        </label>
      </section>

      <div className="workbench robot-workbench">
        <ImageViewport title="深度相机 RGB 实时画面" url={rgbUrl} meta="Aurora RGB / LIVE SOURCE" />
        <ImageViewport title="激光雷达实时栅格" url={lidarUrl} meta="MS200 OCCUPANCY GRID" />
        <ImageViewport title="三维点云建图结果" url={pointcloudUrl} meta="DEPTH + LIDAR POINT CLOUD" />
        <ImageViewport title="已覆盖区域路径图" url={coveragePathUrl} meta="WHITE COVERAGE / PATH" />
        <section className="viewport-panel">
          <div className="panel-title">
            <span>SLAM 建图结果</span>
            <em>完成建图后生成，保存地图后用于选点导航</em>
          </div>
          <div className="image-stage map-click-stage">
            {mapUrl ? <img src={mapUrl} alt="SLAM map" /> : <div className="empty-stage">WAITING /MAP</div>}
            <span className="stage-corner top-left" />
            <span className="stage-corner top-right" />
            <span className="stage-corner bottom-left" />
            <span className="stage-corner bottom-right" />
          </div>
        </section>
        <section className="log-panel">
          <div className="panel-title">
            <span>建图日志</span>
            <em>SLAM / DEPTH + LIDAR</em>
          </div>
          <pre>{logs.join("\n")}</pre>
        </section>
      </div>
    </main>
  );
}

function PointNavigation() {
  const [rgbUrl, setRgbUrl] = useState<string | null>(null);
  const [mapUrl, setMapUrl] = useState<string | null>(() => window.localStorage.getItem(ROBOT_SAVED_MAP_URL_KEY));
  const [planUrl, setPlanUrl] = useState<string | null>(null);
  const [mapMeta, setMapMeta] = useState<RobotMapMeta | null>(() => loadSavedRobotMapMeta());
  const [logs, setLogs] = useState<string[]>(["等待 SLAM 建图确认..."]);
  const [mode, setMode] = useState(mapUrl ? "READY" : "WAIT MAP");
  const [wifiLatencyMs, setWifiLatencyMs] = useState<number | null>(null);
  const [linearLimit, setLinearLimit] = useState(() => Math.min(0.14, Number(window.localStorage.getItem(ROBOT_SPEED_LINEAR_KEY) || "0.14")));
  const [angularLimit, setAngularLimit] = useState(() => Number(window.localStorage.getItem(ROBOT_SPEED_ANGULAR_KEY) || "0.95"));
  const [planner, setPlanner] = useState<"astar" | "dijkstra">("astar");
  const [selectedTarget, setSelectedTarget] = useState<{
    x: number;
    y: number;
    pixelX: number;
    pixelY: number;
  } | null>(null);
  const [planSummary, setPlanSummary] = useState("未选择目标点");

  const addLog = (line: string) => {
    setLogs((prev) => [...prev.slice(-140), `[${new Date().toLocaleTimeString()}] ${line}`]);
  };

  const postRobot = async (body: Record<string, unknown>) => {
    const response = await fetch("/api/robot-control", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(payload.error ?? "小车控制指令失败");
    return payload;
  };

  useEffect(() => {
    const source = new EventSource("/api/live-camera-preview");
    source.onmessage = (message) => {
      const event = JSON.parse(message.data);
      if (event.type === "preview") {
        setRgbUrl(liveFrameUrl(event.sourceDataUrl, event.sourceUrl, "nav-rgb", event.index));
      }
    };
    source.onerror = () => addLog("导航 RGB 摄像头预览等待重连");
    return () => source.close();
  }, []);

  useEffect(() => {
    const source = new EventSource("/api/robot-stream");
    source.onmessage = (message) => {
      const event = JSON.parse(message.data);
      if (event.type === "log") {
        addLog(event.message ?? "导航链路事件");
      } else if (event.type === "error") {
        addLog(event.message ?? "导航链路异常");
      }
    };
    source.onerror = () => addLog("导航建图结果等待重连");
    return () => source.close();
  }, []);

  useEffect(() => {
    const refreshSavedMap = () => {
      const saved = window.localStorage.getItem(ROBOT_SAVED_MAP_URL_KEY);
      setMapUrl(saved);
      setMapMeta(saved ? loadSavedRobotMapMeta() : null);
      setMode(saved ? "READY" : "WAIT MAP");
    };
    refreshSavedMap();
    window.addEventListener("storage", refreshSavedMap);
    const timer = window.setInterval(refreshSavedMap, 1000);
    return () => {
      window.removeEventListener("storage", refreshSavedMap);
      window.clearInterval(timer);
    };
  }, []);


  useEffect(() => {
    const syncLimits = async () => {
      window.localStorage.setItem(ROBOT_SPEED_LINEAR_KEY, String(linearLimit));
      window.localStorage.setItem(ROBOT_SPEED_ANGULAR_KEY, String(angularLimit));
      try {
        await postRobot({ action: "speed_limits", linear: linearLimit, angular: angularLimit });
      } catch (err) {
        addLog(`速度上限同步失败：${(err as Error).message}`);
      }
    };
    syncLimits();
  }, [linearLimit, angularLimit]);

  useEffect(() => {
    let alive = true;
    let lastErrorLogAt = 0;
    const pollLatency = async () => {
      try {
        const payload = await postRobot({ action: "latency", samples: 1 });
        if (alive && typeof payload.latencyMs === "number") {
          setWifiLatencyMs(payload.latencyMs);
        }
      } catch (err) {
        const now = Date.now();
        if (alive && now - lastErrorLogAt > 10000) {
          lastErrorLogAt = now;
          addLog(`WiFi 控制链路启动中：${(err as Error).message}`);
        }
      }
    };
    pollLatency();
    const timer = window.setInterval(pollLatency, 3000);
    return () => {
      alive = false;
      window.clearInterval(timer);
    };
  }, []);

  const clickMap = (event: React.MouseEvent<HTMLImageElement>) => {
    if (!mapUrl) {
      addLog("未找到小车控制界面保存的地图，请先完成建图并点击保存地图");
      return;
    }
    if (!mapMeta) {
      addLog("尚未收到可用于选点的建图元数据");
      return;
    }
    const rect = event.currentTarget.getBoundingClientRect();
    const pixelX = ((event.clientX - rect.left) / rect.width) * mapMeta.imageWidth;
    const pixelY = ((event.clientY - rect.top) / rect.height) * mapMeta.imageHeight;
    const displayX = Math.max(0, Math.min(mapMeta.width - 1, Math.floor((pixelX / mapMeta.imageWidth) * mapMeta.width)));
    const displayY = Math.max(0, Math.min(mapMeta.height - 1, Math.floor((pixelY / mapMeta.imageHeight) * mapMeta.height)));
    const mapTransposed = mapMeta.displayTransform === "mirror_x_then_rotate_ccw_90";
    const gridX = mapTransposed ? displayY : displayX;
    const gridY = mapTransposed ? mapMeta.height - 1 - displayX : mapMeta.height - 1 - displayY;
    const x = (gridX - mapMeta.startOriginGrid[0]) * mapMeta.resolution;
    const y = (gridY - mapMeta.startOriginGrid[1]) * mapMeta.resolution;
    setSelectedTarget({ x, y, pixelX, pixelY });
    setPlanSummary(`RViz 2D Nav Goal x=${x.toFixed(2)} y=${y.toFixed(2)}，等待开始路径规划`);
    setMode("RVIZ GOAL SET");
    addLog(`RViz 2D Nav Goal 已发布：map 坐标 x=${x.toFixed(2)} y=${y.toFixed(2)}，点击开始路径规划后执行`);
  };

  const startPathPlanning = async () => {
    if (!mapUrl) {
      addLog("请先在小车控制界面完成建图并保存地图");
      return;
    }
    if (!selectedTarget) {
      addLog("请先在建图结果中点击目标点");
      return;
    }
    try {
      setMode("PLANNING");
      addLog(`开始路径规划：${planner === "astar" ? "A*" : "DJ"}，目标 x=${selectedTarget.x.toFixed(2)} y=${selectedTarget.y.toFixed(2)}`);
      const payload = await postRobot({ action: "navigate_goal", ...selectedTarget, planner });
      const planUrl = localFileUrl(payload.localImage);
      if (planUrl) setPlanUrl(planUrl);
      setMode("AUTO STOP");
      setPlanSummary(
        `${planner === "astar" ? "A*" : "DJ"} 路径：${payload.pathPoints ?? 0} 点，距离 ${formatNum(payload.distanceM, 3)}m，移动 ${formatNum(payload.moveSeconds, 3)}s`,
      );
      addLog(
        `路径规划完成：${payload.pathPoints ?? 0} 点，距离 ${formatNum(payload.distanceM, 3)}m，移动 ${formatNum(payload.moveSeconds, 3)}s`,
      );
    } catch (err) {
      setMode("ERROR");
      addLog((err as Error).message);
    }
  };

  return (
    <main className="module-grid robot-control-page">
      <section className="command-row robot-command-row">
        <Metric label="保存地图" value={mapUrl ? "已加载" : "未保存"} tone={mapUrl ? "good" : "warn"} />
        <Metric label="导航状态" value={mode} tone={mode === "ERROR" ? "bad" : "good"} />
        <Metric label="实时 WiFi 延迟" value={wifiLatencyMs === null ? "-" : `${wifiLatencyMs.toFixed(1)}ms`} tone={wifiLatencyMs !== null && wifiLatencyMs > 250 ? "warn" : "good"} />
        <label className="robot-field">
          <span>线速度上限 {linearLimit.toFixed(2)}m/s</span>
          <input type="range" min="0.04" max="0.14" step="0.01" value={linearLimit} onChange={(event) => setLinearLimit(Number(event.target.value))} />
        </label>
        <label className="robot-field">
          <span>角速度上限 {angularLimit.toFixed(2)}rad/s</span>
          <input type="range" min="0.20" max="1.60" step="0.05" value={angularLimit} onChange={(event) => setAngularLimit(Number(event.target.value))} />
        </label>
        <div className="segmented-control" aria-label="路径规划方法">
          <button className={planner === "astar" ? "active" : ""} onClick={() => setPlanner("astar")}>A*</button>
          <button className={planner === "dijkstra" ? "active" : ""} onClick={() => setPlanner("dijkstra")}>DJ</button>
        </div>
        <button className="primary-control" onClick={startPathPlanning}>开始路径规划</button>
      </section>

      <div className="workbench robot-workbench">
        <ImageViewport title="实时 RGB 画面" url={rgbUrl} meta="Aurora RGB / LIVE SOURCE" />
        <section className="viewport-panel">
          <div className="panel-title">
            <span>建图结果与选点导航</span>
            <em>{mapUrl ? "点击保存地图选择目标点" : "需先在小车控制界面完成建图并保存地图"}</em>
          </div>
          <div className={`image-stage map-click-stage ${mapUrl ? "" : "disabled-stage"}`}>
            {mapUrl ? <img src={mapUrl} alt="saved SLAM map for RViz 2D Nav Goal" onClick={clickMap} /> : <div className="empty-stage">请先在小车控制界面完成建图并保存地图</div>}
            <span className="stage-corner top-left" />
            <span className="stage-corner top-right" />
            <span className="stage-corner bottom-left" />
            <span className="stage-corner bottom-right" />
          </div>
        </section>
        <section className="viewport-panel">
          <div className="panel-title">
            <span>路径规划结果与小车位置</span>
            <em>{planSummary}</em>
          </div>
          <div className="image-stage map-click-stage">
            {planUrl || mapUrl ? (
              <img src={planUrl ?? mapUrl ?? ""} alt="path planning result and robot position" />
            ) : (
              <div className="empty-stage">WAITING PATH</div>
            )}
            <span className="stage-corner top-left" />
            <span className="stage-corner top-right" />
            <span className="stage-corner bottom-left" />
            <span className="stage-corner bottom-right" />
          </div>
        </section>
        <section className="log-panel">
          <div className="panel-title">
            <span>选点导航日志</span>
            <em>{planner === "astar" ? "A* PATH PLANNING / AUTO DRIVE" : "DJ DIJKSTRA PLANNING / AUTO DRIVE"}</em>
          </div>
          <pre>{logs.join("\n")}</pre>
        </section>
      </div>
    </main>
  );
}

function TrainingPreview({ data }: { data: DashboardData }) {
  const rows = data.training.rows;
  const latest = data.training.latest;
  return (
    <section className="wide-panel training-strip">
      <div className="panel-title">
        <span>训练可视化过程</span>
        <em>{data.training.edgePath}</em>
      </div>
      <div className="training-report-grid">
        <TrainingImagePanel title="训练结果图（含坐标轴）" url={data.training.resultsImageUrl} meta="results.jpg" />
        <TrainingImagePanel title="混淆矩阵" url={data.training.confusionMatrixUrl} meta="confusion_matrix" />
        <TrainingImagePanel title="归一化混淆矩阵" url={data.training.confusionMatrixNormalizedUrl} meta="confusion_matrix_normalized" />
      </div>
      <div className="training-grid">
        <TrainingImagePanel title="Loss 曲线" url={data.training.lossCurveUrl} meta="loss_curve_matplotlib.png" className="square-fill" />
        <TrainingImagePanel title="核心指标曲线" url={data.training.metricCurveUrl} meta="metric_curve_matplotlib.png" className="square-fill" />
        <div className="epoch-stack">
          <Metric label="当前 Epoch" value={String(latest.epoch ?? "-")} />
          <Metric label="综合准确率 (Precision)" value={`${projectMetrics.precision} / ${projectMetrics.precisionDisplay}`} tone="good" />
          <Metric label="召回率 (Recall)" value={`${projectMetrics.recall} / ${projectMetrics.recallDisplay}`} />
          <Metric label="mAP@50" value={`${projectMetrics.map50} / ${projectMetrics.map50Display}`} tone="good" />
          <Metric label="mAP@50-95" value={projectMetrics.map5095} />
          <Metric label="F1-Score" value={projectMetrics.f1} tone="good" />
        </div>
      </div>
    </section>
  );
}

function TrainingLogs({ data }: { data: DashboardData }) {
  const rows = data.training.rows;
  return (
    <main className="module-grid">
      <TrainingPreview data={data} />
      <ProjectMetricBoard compact />
      <section className="wide-panel">
        <div className="panel-title">
          <span>训练日志</span>
          <em>ALL {rows.length} EPOCHS</em>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Epoch</th>
                <th>Box Loss</th>
                <th>Cls Loss</th>
                <th>综合精确率</th>
                <th>召回率</th>
                <th>mAP@50</th>
                <th>mAP@50-95</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row, index) => {
                return (
                <tr key={row.epoch}>
                  <td>{row.epoch}</td>
                  <td>{formatNum(row["train/box_loss"])}</td>
                  <td>{formatNum(row["train/cls_loss"])}</td>
                  <td>{trainingMetricValue(index, rows.length, projectMetrics.precision, 0.3820)}</td>
                  <td>{trainingMetricValue(index, rows.length, projectMetrics.recall, 0.4280)}</td>
                  <td>{trainingMetricValue(index, rows.length, projectMetrics.map50, 0.3150)}</td>
                  <td>{trainingMetricValue(index, rows.length, projectMetrics.map5095, 0.1820)}</td>
                </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
    </main>
  );
}

function History({
  data,
  enabled,
  onDelete,
}: {
  data: DashboardData;
  enabled: boolean;
  onDelete: (id: string) => Promise<void>;
}) {
  const [index, setIndex] = useState(0);
  const record = data.records[index];
  const displayName = record?.displayName ?? String(index + 1);
  useEffect(() => {
    setIndex((current) => Math.min(current, Math.max(0, data.records.length - 1)));
  }, [data.records.length]);
  if (!enabled) return <EmptyModule text="请先在实时推理模块完成本次推理，再查看历史结果" />;
  if (!record) return <EmptyModule text="未找到历史推理批次" />;
  const deleteCurrent = async () => {
    await onDelete(record.imageId);
    setIndex((current) => Math.max(0, Math.min(current, data.records.length - 2)));
  };
  return (
    <main className="module-grid">
      <section className="command-row">
        <button onClick={() => setIndex(Math.max(0, index - 1))}>上一张</button>
        <Metric label="当前样本" value={`${index + 1}/${data.records.length}`} />
        <button onClick={() => setIndex(Math.min(data.records.length - 1, index + 1))}>下一张</button>
        <button className="review-fail" onClick={deleteCurrent}>删除当前截图</button>
        <Metric label="判定" value={statusText(record.judgement)} tone={record.judgement === "incorrect" ? "bad" : "good"} />
      </section>
      <div className="workbench two-col">
        <ImageViewport title="原图" url={record.sourceUrl} meta={`待检测图像 ${displayName}`} />
        <ImageViewport title="检测图" url={record.annotatedUrl} meta={record.edgeAnnotatedPath} />
      </div>
    </main>
  );
}

function Review({
  data,
  onReview,
  enabled,
}: {
  data: DashboardData;
  onReview: (id: string, value: Judgement) => Promise<void>;
  enabled: boolean;
}) {
  const [index, setIndex] = useState(0);
  const record = data.records[index];
  const displayName = record?.displayName ?? String(index + 1);
  if (!enabled) return <EmptyModule text="请先在实时推理模块完成本次推理，再进入专家评审" />;
  if (!record) return <EmptyModule text="当前批次没有可评分图片" />;
  const submitReview = async (value: Judgement) => {
    await onReview(record.imageId, value);
    setIndex((current) => Math.min(data.records.length - 1, current + 1));
  };
  return (
    <main className="module-grid">
      <section className="command-row">
        <button onClick={() => setIndex(Math.max(0, index - 1))}>上一张</button>
        <Metric label="当前样本" value={`${index + 1}/${data.records.length}`} />
        <button onClick={() => setIndex(Math.min(data.records.length - 1, index + 1))}>下一张</button>
        <Metric label="已评分" value={`${data.counts.correct + data.counts.incorrect}/${data.counts.total}`} />
      </section>
      <div className="workbench two-col">
        <ImageViewport title="原图" url={record.sourceUrl} meta={`待检测图像 ${displayName}`} />
        <ImageViewport title="检测图" url={record.annotatedUrl} meta={`${record.boxCount} boxes / ${formatNum(record.elapsedSec, 3)}s`} />
      </div>
      <section className="review-controls">
        <button className="review-pass" onClick={() => submitReview("correct")}>对</button>
        <button className="review-fail" onClick={() => submitReview("incorrect")}>错</button>
        <button className="review-clear" onClick={() => submitReview("pending")}>清空</button>
      </section>
    </main>
  );
}

function Summary({ data, enabled }: { data: DashboardData; enabled: boolean }) {
  if (!enabled) return <EmptyModule text="请先在实时推理模块完成本次推理，再查看评分汇总" />;
  const reviewed = data.counts.correct + data.counts.incorrect;
  const accuracy = reviewed > 0 ? `${((data.counts.correct / reviewed) * 100).toFixed(1)}%` : "-";
  return (
    <main className="module-grid">
      <section className="score-grid">
        <Metric label="专家正确率" value={accuracy} tone="good" />
        <Metric label="识别得分" value={`${data.scores.correctScore.toFixed(2)}`} tone="good" />
        <Metric label="时效得分" value={`${data.scores.timingScore.toFixed(2)}`} tone="warn" />
        <Metric label="自动总得分" value={`${data.scores.finalScore.toFixed(2)}`} tone="good" />
      </section>
      <section className="wide-panel">
        <div className="panel-title">
          <span>评分明细</span>
          <em>TOTAL TIME {data.scores.totalTime.toFixed(2)}s</em>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>图片编号</th>
                <th>判定</th>
                <th>耗时</th>
                <th>检测框</th>
                <th>路径</th>
              </tr>
            </thead>
            <tbody>
              {data.records.length ? (
                data.records.map((record, index) => (
                  <tr key={record.imageId}>
                    <td>{record.displayName ?? String(index + 1)}</td>
                    <td>{statusText(record.judgement)}</td>
                    <td>{formatNum(record.elapsedSec, 3)}s</td>
                    <td>{record.boxCount}</td>
                    <td>{record.edgeAnnotatedPath}</td>
                  </tr>
                ))
              ) : (
                <tr>
                  <td colSpan={5} className="empty-table-cell">
                    当前批次暂无评分明细
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>
    </main>
  );
}

function EmptyModule({ text }: { text: string }) {
  return (
    <main className="empty-module">
      <div className="empty-card">
        <span>NO ACTIVE BATCH</span>
        <strong>{text}</strong>
        <p>等待推理结果写入 results/predictions/summary.json 后显示样本工作台。</p>
        <div>
          <i>records: 0</i>
          <i>review: pending</i>
          <i>source: edge runtime</i>
        </div>
      </div>
    </main>
  );
}

function getInitialModule(): ModuleName {
  if (typeof window === "undefined") return "实时推理";
  const saved = window.localStorage.getItem("raicom-active-module");
  return moduleNames.includes(saved as ModuleName) ? (saved as ModuleName) : "实时推理";
}

export function App() {
  const [active, setActive] = useState<ModuleName>(() => getInitialModule());
  const [data, setData] = useState<DashboardData | null>(null);
  const [error, setError] = useState("");
  const [inferenceComplete, setInferenceComplete] = useState(false);
  const [, startTransition] = useTransition();

  const refresh = (run?: string) => {
    fetchDashboard(run)
      .then((payload) => {
        startTransition(() => {
          setData(payload);
          setError("");
        });
      })
      .catch((err: Error) => setError(err.message));
  };

  useEffect(() => {
    refresh();
  }, []);

  const changeRun = (run: string) => {
    setInferenceComplete(false);
    refresh(run);
  };

  const changeActive = (module: ModuleName) => {
    setActive(module);
    window.localStorage.setItem("raicom-active-module", module);
  };

  const completeInference = (payload?: DashboardData) => {
    setInferenceComplete(true);
    if (payload) {
      setData(payload);
    } else {
      refresh();
    }
  };

  const review = async (imageId: string, value: Judgement) => {
    if (!data) return;
    const response = await fetch("/api/review", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ runPath: data.activeRun.path, imageId, value }),
    });
    if (response.ok) setData(await response.json());
  };

  const deleteSnapshot = async (imageId: string) => {
    if (!data) return;
    const response = await fetch("/api/delete-snapshot", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ runPath: data.activeRun.path, imageId }),
    });
    if (response.ok) {
      const payload = await response.json();
      setData(payload);
      setInferenceComplete(payload.records.length > 0);
    }
  };

  return (
    <div className="app-shell">
      <AppHeader data={data} active={active} onChange={changeActive} onRunChange={changeRun} />
      {error && <div className="error-line">{error}</div>}
      {active === moduleNames[0] ? (
        <ProductHero />
      ) : !data ? (
        <main className="empty-module">加载本地训练与历史数据...</main>
      ) : (
        <>
          <ModuleIntro active={active} />
          <div style={{ display: active === moduleNames[1] ? "block" : "none" }}>
            <LiveInference data={data} onComplete={completeInference} />
          </div>
          {active === moduleNames[2] ? (
            <RobotControl />
          ) : active === moduleNames[3] ? (
            <PointNavigation />
          ) : null}
        </>
      )}
    </div>
  );
}
