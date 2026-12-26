import React, { useEffect, useMemo, useRef, useState } from "react";
import ReactDOM from "react-dom/client";
import { Image as KonvaImage, Layer, Rect, Stage, Text, Transformer } from "react-konva";
import type Konva from "konva";
import {
  BoxSelect,
  Check,
  ChevronsUpDown,
  Copy,
  Download,
  GitCompareArrows,
  Hand,
  ImagePlus,
  Layers,
  Maximize,
  MousePointer2,
  ScanLine,
  Scissors,
  Sparkles,
  Trash2,
  X
} from "lucide-react";
import katex from "katex";
import {
  assetUrl,
  clearPageExpressions,
  compareExpression,
  createExpression,
  deleteExpression,
  deletePage,
  ensureProject,
  exportCrohmeM4,
  getDemoSamples,
  getModelHealth,
  getPage,
  loadDemoSample,
  mergeExpressions,
  normalizeExpression,
  patchExpression,
  recognizeAccepted,
  recognizeExpression,
  reorderExpressions,
  scanPage,
  splitExpression,
  updateLatex,
  uploadPages
} from "./api";
import { clampBBox, normalizeBBox } from "./geometry";
import type {
  BBox,
  CompareResultItem,
  DemoSample,
  ExpressionBox,
  ExpressionStatus,
  LayerKey,
  ModelHealth,
  ModelKey,
  PageItem,
  Project,
  Tool
} from "./types";
import "bootstrap/dist/css/bootstrap.min.css";
import "katex/dist/katex.min.css";
import "./styles.css";

const statusLabel: Record<ExpressionStatus, string> = {
  auto_detected: "Tự phát hiện",
  need_review: "Cần xem lại",
  accepted: "Đã duyệt",
  rejected: "Đã loại",
  edited: "Đã sửa",
  exported: "Đã xuất",
  noise: "Nhiễu",
  fragment: "Mảnh nhỏ"
};

const statusClass: Record<ExpressionStatus, string> = {
  auto_detected: "badge-blue",
  need_review: "badge-yellow",
  accepted: "badge-green",
  rejected: "badge-gray",
  edited: "badge-purple",
  exported: "badge-green",
  noise: "badge-red",
  fragment: "badge-gray"
};

const boxColor: Record<ExpressionStatus, string> = {
  auto_detected: "#2563EB",
  need_review: "#F59E0B",
  accepted: "#16A34A",
  rejected: "#94A3B8",
  edited: "#9333EA",
  exported: "#16A34A",
  noise: "#DC2626",
  fragment: "#64748B"
};

const candidateLabel = {
  single_expression: "Biểu thức đơn",
  multiline_block: "Nhiều dòng",
  fragment: "Mảnh nhỏ",
  noise: "Nhiễu",
  uncertain: "Cần xem"
} as const;

const layerLabels: { key: LayerKey; label: string }[] = [
  { key: "original", label: "Ảnh gốc" },
  { key: "cleaned", label: "Khử nền" },
  { key: "binary", label: "Nhị phân" },
  { key: "components", label: "Thành phần" }
];

const MODEL_OPTIONS: { key: ModelKey; label: string }[] = [
  { key: "m4", label: "M4 · GAT 1L-4H (MED 2,06)" },
  { key: "m3", label: "M3 · PE sau GAT (Chính)" },
  { key: "m5", label: "M5 · GAT 2L-8H" }
];

function extractError(error: unknown, fallback: string): string {
  if (typeof error === "object" && error && "response" in error) {
    const detail = (error as { response?: { data?: { detail?: string } } }).response?.data?.detail;
    if (typeof detail === "string" && detail.trim()) return detail;
  }
  if (error instanceof Error && error.message) return error.message;
  return fallback;
}

function useImage(url?: string) {
  const [image, setImage] = useState<HTMLImageElement | null>(null);
  useEffect(() => {
    if (!url) {
      setImage(null);
      return;
    }
    const img = new window.Image();
    img.crossOrigin = "anonymous";
    img.onload = () => setImage(img);
    img.onerror = () => setImage(null);
    img.src = assetUrl(url);
  }, [url]);
  return image;
}

function App() {
  const [project, setProject] = useState<Project | null>(null);
  const [currentPageId, setCurrentPageId] = useState<string>();
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [tool, setTool] = useState<Tool>("select");
  const [layer, setLayer] = useState<LayerKey>("original");
  const [selectedModel, setSelectedModel] = useState<ModelKey>("m4");
  const [modelHealth, setModelHealth] = useState<ModelHealth | null>(null);
  const [demoSamples, setDemoSamples] = useState<DemoSample[]>([]);
  const [compareMap, setCompareMap] = useState<Record<string, CompareResultItem[]>>({});
  const [isBusy, setBusy] = useState(false);
  const [message, setMessage] = useState("Sẵn sàng. Chọn ảnh mẫu DataDemo hoặc upload ảnh mới.");
  const [initError, setInitError] = useState<string>();
  const pendingPatchRef = useRef<Promise<void>>(Promise.resolve());

  const pollHealth = async () => {
    try {
      const h = await getModelHealth();
      setModelHealth(h);
    } catch {
      setModelHealth({
        online: false,
        ok: false,
        default_model: "m4",
        loaded_models: [],
        available_models: [],
        device: "offline"
      });
    }
  };

  useEffect(() => {
    ensureProject()
      .then((p) => {
        setProject(p);
        setCurrentPageId(p.pages[0]?.id);
      })
      .catch((err) => setInitError(extractError(err, "Không kết nối được backend API (cổng 8000).")));
    getDemoSamples().then(setDemoSamples).catch(() => setDemoSamples([]));
    void pollHealth();
    const timer = window.setInterval(() => void pollHealth(), 15000);
    return () => window.clearInterval(timer);
  }, []);

  const currentPage = useMemo(() => project?.pages.find((p) => p.id === currentPageId), [project, currentPageId]);
  const selectedExpressions = useMemo(
    () => currentPage?.expressions.filter((expr) => selectedIds.includes(expr.id)) ?? [],
    [currentPage, selectedIds]
  );
  const selectedExpression = useMemo(() => {
    const activeId = selectedIds[selectedIds.length - 1];
    return currentPage?.expressions.find((expr) => expr.id === activeId);
  }, [currentPage, selectedIds]);

  const refreshPage = async (pageId = currentPageId): Promise<PageItem | undefined> => {
    if (!project || !pageId) return undefined;
    const page = await getPage(pageId);
    setProject((current) => {
      if (!current) return current;
      return { ...current, pages: current.pages.map((item) => (item.id === page.id ? page : item)) };
    });
    return page;
  };

  const runAction = async (busyText: string, fn: () => Promise<string | void>) => {
    setBusy(true);
    setMessage(busyText);
    try {
      const doneMsg = await fn();
      if (doneMsg) setMessage(doneMsg);
    } catch (err) {
      setMessage(`Lỗi: ${extractError(err, "Không thực hiện được thao tác.")}`);
    } finally {
      setBusy(false);
    }
  };

  const handleUpload = (files: FileList | null) => {
    if (!project || !files?.length) return;
    void runAction("Đang tải ảnh lên...", async () => {
      const pages = await uploadPages(project.id, files);
      setProject((current) => (current ? { ...current, pages: [...current.pages, ...pages] } : current));
      setCurrentPageId(pages[0].id);
      setSelectedIds([]);
      setLayer("original");
      return `Đã tải ${pages.length} ảnh. Bấm "Quét vùng" để OpenCV tách công thức.`;
    });
  };

  const handleLoadDemo = (sample: DemoSample) => {
    if (!project) return;
    void runAction(`Đang nạp mẫu ${sample.filename}...`, async () => {
      const page = await loadDemoSample(project.id, sample.filename);
      setProject((current) => (current ? { ...current, pages: [...current.pages, page] } : current));
      setCurrentPageId(page.id);
      setSelectedIds([]);
      setLayer("original");
      // Tự động quét vùng luôn cho demo 1-click cực mượt!
      await scanPage(page.id);
      const updated = await refreshPage(page.id);
      const firstGood =
        updated?.expressions.find((e) => e.candidateType === "single_expression") ?? updated?.expressions[0];
      if (firstGood) setSelectedIds([firstGood.id]);
      return `Đã nạp & quét xong ${sample.filename} (${updated?.expressions.length ?? 0} vùng công thức).`;
    });
  };

  const handleScan = () => {
    if (!currentPage) return;
    void runAction("Đang quét ảnh bằng OpenCV (khử nền & gom vùng công thức)...", async () => {
      await scanPage(currentPage.id);
      const updated = await refreshPage(currentPage.id);
      const firstGood =
        updated?.expressions.find((e) => e.candidateType === "single_expression") ?? updated?.expressions[0];
      setSelectedIds(firstGood ? [firstGood.id] : []);
      return `Đã phát hiện ${updated?.expressions.length ?? 0} vùng. Chọn bbox rồi bấm "Nhận dạng AI".`;
    });
  };

  const handleRecognizePage = () => {
    if (!currentPage) return;
    void runAction(`Đang chạy ${selectedModel.toUpperCase()} cho các vùng công thức trên trang...`, async () => {
      await pendingPatchRef.current;
      const recognized = await recognizeAccepted(currentPage.id, selectedModel);
      const updated = await refreshPage(currentPage.id);
      if (recognized.length && !selectedIds.length) {
        setSelectedIds([recognized[0].id]);
      } else if (updated && recognized.length) {
        setSelectedIds([recognized[0].id]);
      }
      return `Hoàn tất nhận dạng ${recognized.length} công thức bằng ${selectedModel.toUpperCase()}.`;
    });
  };

  const updateExpr = async (id: string, payload: { bbox?: BBox; status?: ExpressionStatus }) => {
    if (payload.bbox) {
      // Optimistic update để khung bbox dính chặt đúng vị trí vừa kéo, đồng thời xóa kết quả so sánh cũ.
      setProject((current) => {
        if (!current) return current;
        return {
          ...current,
          pages: current.pages.map((p) =>
            p.id !== currentPageId
              ? p
              : {
                  ...p,
                  expressions: p.expressions.map((e) =>
                    e.id === id ? { ...e, bbox: payload.bbox!, status: payload.status ?? e.status } : e
                  )
                }
          )
        };
      });
      setCompareMap((prev) => {
        if (!(id in prev)) return prev;
        const next = { ...prev };
        delete next[id];
        return next;
      });
    }
    const task = (async () => {
      try {
        await patchExpression(id, payload);
        await refreshPage();
      } catch (err) {
        setMessage(`Lỗi: ${extractError(err, "Không cập nhật được bbox.")}`);
      }
    })();
    pendingPatchRef.current = pendingPatchRef.current.then(() => task, () => task);
    await task;
  };

  const setStatus = (status: ExpressionStatus) => {
    if (!selectedExpressions.length) return;
    void runAction("Đang cập nhật trạng thái...", async () => {
      for (const expr of selectedExpressions) await patchExpression(expr.id, { status });
      await refreshPage();
      return status === "accepted" ? "Đã duyệt biểu thức." : "Đã cập nhật trạng thái bbox.";
    });
  };

  const hardDelete = () => {
    if (!selectedIds.length) return;
    void runAction("Đang xóa bbox...", async () => {
      for (const id of selectedIds) await deleteExpression(id);
      setSelectedIds([]);
      await refreshPage();
      return "Đã xóa bbox khỏi trang.";
    });
  };

  const handleClearQueue = () => {
    if (!currentPage) return;
    if (!window.confirm(`Xóa toàn bộ bbox của "${currentPage.fileName}"?`)) return;
    void runAction("Đang xóa danh sách vùng...", async () => {
      await clearPageExpressions(currentPage.id);
      await refreshPage(currentPage.id);
      setSelectedIds([]);
      return "Đã xóa toàn bộ vùng công thức của trang.";
    });
  };

  const handleDeletePage = (pageId: string) => {
    if (!project) return;
    const page = project.pages.find((item) => item.id === pageId);
    if (!page) return;
    if (!window.confirm(`Xóa ảnh "${page.fileName}"?`)) return;
    void runAction("Đang xóa ảnh...", async () => {
      await deletePage(pageId);
      const nextPages = project.pages.filter((item) => item.id !== pageId);
      setProject({ ...project, pages: nextPages });
      setCurrentPageId((current) => (current === pageId ? nextPages[0]?.id : current));
      setSelectedIds([]);
      return "Đã xóa ảnh.";
    });
  };

  const handleMerge = () => {
    if (!currentPage || selectedIds.length < 2) return;
    void runAction("Đang gộp bbox...", async () => {
      const result = await mergeExpressions(currentPage.id, selectedIds);
      setSelectedIds([result.mergedExpression.id]);
      await refreshPage();
      return "Đã gộp các bbox thành một biểu thức.";
    });
  };

  const handleSplit = (mode: "horizontal" | "vertical") => {
    if (!selectedExpression) return;
    void runAction("Đang tách bbox...", async () => {
      const result = await splitExpression(selectedExpression.id, mode, 0.5);
      setSelectedIds(result.createdExpressions.map((expr) => expr.id));
      await refreshPage();
      return mode === "horizontal" ? "Đã tách bbox theo chiều ngang." : "Đã tách bbox theo chiều dọc.";
    });
  };

  const handleExportM4 = () => {
    if (!project) return;
    void runAction("Đang xuất bộ dữ liệu CROHME-like...", async () => {
      const url = await exportCrohmeM4(project.id, "all");
      window.open(assetUrl(url), "_blank");
      return "Đã xuất dataset CROHME-like (ảnh crop, ảnh chuẩn hóa, LaTeX).";
    });
  };

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      if (
        target instanceof HTMLInputElement ||
        target instanceof HTMLTextAreaElement ||
        target instanceof HTMLSelectElement ||
        target?.isContentEditable
      ) {
        return;
      }
      if (event.metaKey || event.ctrlKey || event.altKey) return;
      if (event.key === "v" || event.key === "V") setTool("select");
      if (event.key === "b" || event.key === "B") setTool("draw");
      if (event.key === " ") {
        event.preventDefault();
        setTool("pan");
      }
      if (event.key === "a" || event.key === "A") setStatus("accepted");
      if (event.key === "r" || event.key === "R") setStatus("rejected");
      if (event.key === "Delete") hardDelete();
      if (event.key === "m" || event.key === "M") handleMerge();
      if (event.key === "s" || event.key === "S") handleSplit("horizontal");
      if (event.key >= "1" && event.key <= "4") {
        setLayer(layerLabels[Number(event.key) - 1].key);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  if (initError) {
    return (
      <div className="loading error-state">
        <div>
          <h2>Không thể mở Demo</h2>
          <p>{initError}</p>
        </div>
      </div>
    );
  }
  if (!project) return <div className="loading">Đang khởi động CNN–GNN HMER Demo...</div>;

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <h1>CNN–GNN HMER Demo</h1>
          <p>OpenCV tách vùng trang · DenseNet + Coord-Aware GAT + TAMER</p>
        </div>

        <div className="model-bar">
          <span className={`model-dot ${modelHealth?.online ? "online" : "offline"}`}>
            <i />
            {modelHealth?.online
              ? `Model thật: Sẵn sàng (${modelHealth.device.toUpperCase()})`
              : "Model server offline"}
          </span>
          <select
            className="model-select"
            aria-label="Chọn mô hình nhận dạng"
            value={selectedModel}
            onChange={(e) => setSelectedModel(e.target.value as ModelKey)}
          >
            {MODEL_OPTIONS.map((opt) => (
              <option key={opt.key} value={opt.key}>
                {opt.label}
              </option>
            ))}
          </select>
        </div>

        <div className="top-actions">
          <label className="button">
            <ImagePlus size={16} />
            Upload ảnh
            <input
              hidden
              type="file"
              accept="image/*"
              multiple
              onChange={(e) => {
                handleUpload(e.target.files);
                e.currentTarget.value = "";
              }}
            />
          </label>
          <button className="button" onClick={handleScan} disabled={!currentPage || isBusy}>
            <ScanLine size={16} /> Quét vùng
          </button>
          <button className="button primary" onClick={handleRecognizePage} disabled={!currentPage || isBusy}>
            <Sparkles size={16} /> Nhận dạng trang
          </button>
          <button className="button" onClick={handleExportM4} disabled={isBusy || !project.pages.length}>
            <Download size={16} /> Xuất Dataset
          </button>
        </div>
      </header>

      <main className="workspace">
        <aside className="sidebar">
          {demoSamples.length > 0 && (
            <div className="sidebar-section">
              <div className="panel-title">
                <span>Ảnh mẫu DataDemo</span>
                <small>1-click</small>
              </div>
              <div className="sample-list">
                {demoSamples.map((sample) => (
                  <button
                    key={sample.filename}
                    className={`sample-card ${sample.recommended ? "recommended" : ""}`}
                    disabled={isBusy}
                    onClick={() => handleLoadDemo(sample)}
                    title={sample.desc}
                  >
                    <div className="sample-head">
                      <strong>{sample.title}</strong>
                      {sample.badge && (
                        <em className={`sample-badge ${sample.recommended ? "gold" : ""}`}>{sample.badge}</em>
                      )}
                    </div>
                    <small>{sample.filename}</small>
                  </button>
                ))}
              </div>
            </div>
          )}

          <div className="sidebar-section">
            <div className="panel-title">
              <span>Trang đã nạp</span>
              <small>{project.pages.length} trang</small>
            </div>
            {project.pages.length === 0 ? (
              <div className="empty">Chọn 1 ảnh mẫu ở trên hoặc bấm Upload ảnh để bắt đầu.</div>
            ) : (
              project.pages.map((page) => (
                <button
                  key={page.id}
                  className={`page-card ${page.id === currentPageId ? "active" : ""}`}
                  onClick={() => {
                    setCurrentPageId(page.id);
                    const first =
                      page.expressions.find((e) => e.candidateType === "single_expression") ?? page.expressions[0];
                    setSelectedIds(first ? [first.id] : []);
                  }}
                >
                  <div className="page-meta">
                    <strong title={page.fileName}>{page.fileName}</strong>
                    <span>{page.expressions.length} vùng</span>
                  </div>
                  {page.thumbnailUrl && <img src={assetUrl(page.thumbnailUrl)} alt={page.fileName} />}
                  <span
                    className="page-delete"
                    role="button"
                    tabIndex={0}
                    title="Xóa ảnh"
                    onClick={(event) => {
                      event.stopPropagation();
                      handleDeletePage(page.id);
                    }}
                    onKeyDown={(event) => {
                      if (event.key === "Enter" || event.key === " ") {
                        event.stopPropagation();
                        handleDeletePage(page.id);
                      }
                    }}
                  >
                    <Trash2 size={13} />
                  </span>
                </button>
              ))
            )}
          </div>
        </aside>

        <section className="viewer-section">
          <Toolbar
            tool={tool}
            layer={layer}
            selectedCount={selectedIds.length}
            onTool={setTool}
            onLayer={setLayer}
            onClearQueue={handleClearQueue}
            onMerge={handleMerge}
            onSplit={handleSplit}
            onDelete={hardDelete}
          />
          <PageViewer
            page={currentPage}
            selectedIds={selectedIds}
            tool={tool}
            layer={layer}
            onSelect={setSelectedIds}
            onCreate={async (bbox) => {
              if (!currentPage) return;
              try {
                const expr = await createExpression(currentPage.id, bbox);
                setSelectedIds([expr.id]);
                await refreshPage(currentPage.id);
                setMessage(`Đã thêm bbox thủ công ${expr.id}.`);
              } catch (err) {
                setMessage(`Lỗi: ${extractError(err, "Không tạo được bbox.")}`);
              }
            }}
            onPatch={updateExpr}
          />
          <ExpressionQueue
            page={currentPage}
            selectedIds={selectedIds}
            onSelect={(id, multi) => setSelectedIds(multi ? Array.from(new Set([...selectedIds, id])) : [id])}
            onReorder={async (ids) => {
              if (!currentPage) return;
              await reorderExpressions(currentPage.id, ids);
              await refreshPage(currentPage.id);
            }}
          />
        </section>

        <Inspector
          expression={selectedExpression}
          selectedCount={selectedIds.length}
          selectedModel={selectedModel}
          compareResults={selectedExpression ? compareMap[selectedExpression.id] : undefined}
          isBusy={isBusy}
          onAccept={() => setStatus("accepted")}
          onReject={() => setStatus("rejected")}
          onSplit={handleSplit}
          onMerge={handleMerge}
          onNormalize={(id) =>
            void runAction("Đang chuẩn hóa sang ảnh CROHME (nền đen nét trắng)...", async () => {
              await pendingPatchRef.current;
              await normalizeExpression(id);
              await refreshPage();
              return "Đã tạo ảnh chuẩn CROHME (nền đen nét trắng, giữ anti-aliasing).";
            })
          }
          onRecognize={(id) =>
            void runAction(`Đang nhận dạng bằng ${selectedModel.toUpperCase()}...`, async () => {
              await pendingPatchRef.current;
              const updated = await recognizeExpression(id, selectedModel);
              await refreshPage();
              const ms = updated.latexElapsedMs ? ` · ${updated.latexElapsedMs}ms` : "";
              const conf =
                updated.latexConfidence != null ? ` · độ tin cậy ${(updated.latexConfidence * 100).toFixed(1)}%` : "";
              return `Hoàn tất ${selectedModel.toUpperCase()}${ms}${conf}.`;
            })
          }
          onCompare={(id) =>
            void runAction("Đang so sánh song song M4 (GAT 1L-4H) và M3 (PE sau GAT)...", async () => {
              await pendingPatchRef.current;
              const data = await compareExpression(id);
              setCompareMap((prev) => ({ ...prev, [id]: data.results }));
              await refreshPage();
              return "Đã xong so sánh M4 vs M3 trên cùng một ảnh chuẩn CROHME.";
            })
          }
          onSaveLatex={(id, latex) =>
            void runAction("Đang lưu LaTeX đã hậu kiểm...", async () => {
              await updateLatex(id, latex);
              await refreshPage();
              return "Đã lưu LaTeX hậu kiểm thủ công.";
            })
          }
          onNotify={setMessage}
        />
      </main>
      <footer className="statusbar">
        <span className={isBusy ? "busy-dot" : ""}>{isBusy ? "Đang xử lý... " : ""}{message}</span>
        <small>Phím tắt: V chọn · B vẽ box · 1–4 đổi layer (khi không gõ trong ô LaTeX)</small>
      </footer>
    </div>
  );
}

function Toolbar(props: {
  tool: Tool;
  layer: LayerKey;
  selectedCount: number;
  onTool: (tool: Tool) => void;
  onLayer: (layer: LayerKey) => void;
  onClearQueue: () => void;
  onMerge: () => void;
  onSplit: (mode: "horizontal" | "vertical") => void;
  onDelete: () => void;
}) {
  return (
    <div className="toolbar">
      <button className={props.tool === "select" ? "active" : ""} onClick={() => props.onTool("select")}>
        <MousePointer2 size={15} /> Chọn
      </button>
      <button className={props.tool === "pan" ? "active" : ""} onClick={() => props.onTool("pan")}>
        <Hand size={15} /> Kéo
      </button>
      <button className={props.tool === "draw" ? "active" : ""} onClick={() => props.onTool("draw")}>
        <BoxSelect size={15} /> Vẽ box
      </button>
      <button onClick={() => props.onSplit("horizontal")} disabled={props.selectedCount !== 1} title="Tách ngang">
        <Scissors size={15} /> Tách ngang
      </button>
      <button onClick={props.onMerge} disabled={props.selectedCount < 2} title="Gộp các bbox đang chọn">
        <ChevronsUpDown size={15} /> Gộp
      </button>
      <button onClick={props.onDelete} disabled={!props.selectedCount} title="Xóa bbox đang chọn">
        <Trash2 size={15} /> Xóa
      </button>
      <span className="toolbar-divider" />
      {layerLabels.map((item) => (
        <button key={item.key} className={props.layer === item.key ? "active" : ""} onClick={() => props.onLayer(item.key)}>
          <Layers size={15} /> {item.label}
        </button>
      ))}
      <button className="ghost-tool" onClick={props.onClearQueue} title="Xóa toàn bộ bbox của trang">
        Xóa tất cả
      </button>
    </div>
  );
}

function PageViewer(props: {
  page?: PageItem;
  selectedIds: string[];
  tool: Tool;
  layer: LayerKey;
  onSelect: (ids: string[]) => void;
  onCreate: (bbox: BBox) => Promise<void>;
  onPatch: (id: string, payload: { bbox?: BBox; status?: ExpressionStatus }) => Promise<void>;
}) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const stageRef = useRef<Konva.Stage>(null);
  const transformerRef = useRef<Konva.Transformer>(null);
  const rectRefs = useRef<Record<string, Konva.Rect | null>>({});
  const [size, setSize] = useState({ width: 800, height: 540 });
  const [scale, setScale] = useState(1);
  const [pos, setPos] = useState({ x: 20, y: 20 });
  const [draft, setDraft] = useState<BBox | null>(null);
  const imageUrl = props.page?.layers?.[props.layer] ?? props.page?.imageUrl;
  const image = useImage(imageUrl);

  useEffect(() => {
    const resize = () => {
      const rect = wrapRef.current?.getBoundingClientRect();
      if (rect) setSize({ width: rect.width, height: rect.height });
    };
    resize();
    window.addEventListener("resize", resize);
    return () => window.removeEventListener("resize", resize);
  }, []);

  useEffect(() => {
    if (!props.page || !size.width) return;
    const nextScale = Math.min((size.width - 40) / props.page.width, (size.height - 40) / props.page.height, 1.2);
    setScale(nextScale);
    setPos({
      x: Math.max(20, (size.width - props.page.width * nextScale) / 2),
      y: Math.max(20, (size.height - props.page.height * nextScale) / 2)
    });
  }, [props.page?.id, size.width, size.height]);

  useEffect(() => {
    const nodes = props.selectedIds.map((id) => rectRefs.current[id]).filter(Boolean) as Konva.Rect[];
    transformerRef.current?.nodes(nodes);
    transformerRef.current?.getLayer()?.batchDraw();
  }, [props.selectedIds, props.page?.expressions]);

  const stageToImage = () => {
    const pointer = stageRef.current?.getPointerPosition();
    if (!pointer) return null;
    return { x: (pointer.x - pos.x) / scale, y: (pointer.y - pos.y) / scale };
  };

  const onWheel = (event: Konva.KonvaEventObject<WheelEvent>) => {
    event.evt.preventDefault();
    const factor = event.evt.deltaY > 0 ? 0.92 : 1.08;
    setScale((value) => Math.max(0.1, Math.min(5, value * factor)));
  };

  if (!props.page) {
    return (
      <div className="viewer empty-viewer">
        <div className="empty-card">
          <h3>Chưa chọn trang ảnh</h3>
          <p>Nhấp vào 1 ảnh mẫu trong cột trái (ví dụ <strong>Tích phân + phân số</strong>) để tự động tách vùng và chạy AI thật.</p>
        </div>
      </div>
    );
  }
  const page = props.page;

  return (
    <div className="viewer" ref={wrapRef}>
      <Stage
        ref={stageRef}
        width={size.width}
        height={size.height}
        x={props.tool === "pan" ? pos.x : 0}
        y={props.tool === "pan" ? pos.y : 0}
        draggable={props.tool === "pan"}
        onDragEnd={(event) => props.tool === "pan" && setPos({ x: event.target.x(), y: event.target.y() })}
        onWheel={onWheel}
        onMouseDown={(event) => {
          if (props.tool !== "draw") {
            if (event.target === event.target.getStage()) props.onSelect([]);
            return;
          }
          const point = stageToImage();
          if (point) setDraft({ x: point.x, y: point.y, width: 0, height: 0 });
        }}
        onMouseMove={() => {
          if (!draft || props.tool !== "draw") return;
          const point = stageToImage();
          if (point) setDraft({ ...draft, width: point.x - draft.x, height: point.y - draft.y });
        }}
        onMouseUp={() => {
          if (!draft || props.tool !== "draw") return;
          const bbox = clampBBox(draft, page.width, page.height);
          setDraft(null);
          if (bbox.width > 8 && bbox.height > 8) void props.onCreate(bbox);
        }}
      >
        <Layer x={props.tool === "pan" ? 0 : pos.x} y={props.tool === "pan" ? 0 : pos.y} scaleX={scale} scaleY={scale}>
          {image && <KonvaImage image={image} width={page.width} height={page.height} />}
          {page.expressions.map((expr) => (
            <React.Fragment key={expr.id}>
              <Rect
                ref={(node) => {
                  rectRefs.current[expr.id] = node;
                }}
                x={expr.bbox.x}
                y={expr.bbox.y}
                width={expr.bbox.width}
                height={expr.bbox.height}
                stroke={props.selectedIds.includes(expr.id) ? "#0284C7" : boxColor[expr.status]}
                strokeWidth={props.selectedIds.includes(expr.id) ? 4 / scale : 2.5 / scale}
                dash={expr.status === "rejected" ? [8 / scale, 6 / scale] : undefined}
                fill={props.selectedIds.includes(expr.id) ? "rgba(2,132,199,0.09)" : "rgba(37,99,235,0.03)"}
                draggable={props.tool === "select"}
                onClick={(event) => {
                  event.cancelBubble = true;
                  props.onSelect(event.evt.shiftKey ? Array.from(new Set([...props.selectedIds, expr.id])) : [expr.id]);
                }}
                onDragEnd={(event) => {
                  const bbox = clampBBox({ ...expr.bbox, x: event.target.x(), y: event.target.y() }, page.width, page.height);
                  void props.onPatch(expr.id, { bbox, status: "edited" });
                }}
                onTransformEnd={(event) => {
                  const node = event.target;
                  const bbox = clampBBox(
                    normalizeBBox({
                      x: node.x(),
                      y: node.y(),
                      width: Math.max(4, node.width() * node.scaleX()),
                      height: Math.max(4, node.height() * node.scaleY())
                    }),
                    page.width,
                    page.height
                  );
                  node.x(bbox.x);
                  node.y(bbox.y);
                  node.width(bbox.width);
                  node.height(bbox.height);
                  node.scaleX(1);
                  node.scaleY(1);
                  void props.onPatch(expr.id, { bbox, status: "edited" });
                }}
              />
              <Text
                x={expr.bbox.x}
                y={Math.max(0, expr.bbox.y - 22 / scale)}
                text={`#${expr.order} · ${statusLabel[expr.status]}`}
                fontSize={13 / scale}
                fontStyle="bold"
                fill={props.selectedIds.includes(expr.id) ? "#0369A1" : boxColor[expr.status]}
                listening={false}
              />
            </React.Fragment>
          ))}
          {draft && (
            <Rect
              {...normalizeBBox(draft)}
              stroke="#0284C7"
              strokeWidth={2 / scale}
              dash={[6 / scale, 5 / scale]}
              fill="rgba(2,132,199,0.08)"
            />
          )}
          <Transformer
            ref={transformerRef}
            rotateEnabled={false}
            keepRatio={false}
            boundBoxFunc={(_, next) => (next.width < 8 || next.height < 8 ? _ : next)}
          />
        </Layer>
      </Stage>
      <button
        className="fit-button"
        onClick={() => {
          const nextScale = Math.min((size.width - 40) / page.width, (size.height - 40) / page.height, 1.2);
          setScale(nextScale);
          setPos({
            x: Math.max(20, (size.width - page.width * nextScale) / 2),
            y: Math.max(20, (size.height - page.height * nextScale) / 2)
          });
        }}
      >
        <Maximize size={15} /> Vừa khung
      </button>
      <div className="zoom-indicator">{Math.round(scale * 100)}%</div>
    </div>
  );
}

function renderKatexSafe(tex: string): string {
  if (!tex.trim()) return "";
  try {
    return katex.renderToString(tex, { throwOnError: false, displayMode: true });
  } catch {
    return "";
  }
}

function Inspector(props: {
  expression?: ExpressionBox;
  selectedCount: number;
  selectedModel: ModelKey;
  compareResults?: CompareResultItem[];
  isBusy: boolean;
  onAccept: () => void;
  onReject: () => void;
  onSplit: (mode: "horizontal" | "vertical") => void;
  onMerge: () => void;
  onNormalize: (id: string) => void;
  onRecognize: (id: string) => void;
  onCompare: (id: string) => void;
  onSaveLatex: (id: string, latex: string) => void;
  onNotify: (msg: string) => void;
}) {
  const expr = props.expression;
  const [latexDraft, setLatexDraft] = useState("");
  useEffect(() => {
    setLatexDraft(expr?.latexClean ?? expr?.latexRaw ?? "");
  }, [expr?.id, expr?.latexClean, expr?.latexRaw]);

  const renderedLatex = useMemo(() => renderKatexSafe(latexDraft), [latexDraft]);
  const latestError = useMemo(() => {
    const history = expr?.recognitionHistory ?? [];
    const last = history[history.length - 1];
    return typeof last?.error === "string" ? last.error : "";
  }, [expr?.recognitionHistory]);

  return (
    <aside className="inspector">
      <div className="panel-title">
        <span>Kiểm tra & Nhận dạng</span>
        <small>{props.selectedCount ? `${props.selectedCount} vùng đang chọn` : "Chưa chọn"}</small>
      </div>

      {!expr ? (
        <div className="empty">Chọn một vùng công thức trên ảnh để xem tiền xử lý CROHME và chạy mô hình.</div>
      ) : (
        <>
          <section className="insp-header">
            <div className="insp-title-row">
              <h2>Vùng #{expr.order}</h2>
              <span className={`badge ${statusClass[expr.status]}`}>{statusLabel[expr.status]}</span>
              <span className={`badge candidate-${expr.candidateType}`}>{candidateLabel[expr.candidateType]}</span>
            </div>
            <div className="primary-actions">
              <button className="button primary" disabled={props.isBusy} onClick={() => props.onRecognize(expr.id)}>
                <Sparkles size={16} /> Nhận dạng AI ({props.selectedModel.toUpperCase()})
              </button>
              <button className="button compare-btn" disabled={props.isBusy} onClick={() => props.onCompare(expr.id)}>
                <GitCompareArrows size={16} /> So sánh M4 vs M3
              </button>
            </div>
          </section>

          <section className="recognition-panel">
            <div className="rec-head">
              <h3>Kết quả công thức (KaTeX)</h3>
              <div className="rec-meta">
                {expr.latexModel && <span className="pill-model">{expr.latexModel.toUpperCase()}</span>}
                {expr.latexElapsedMs != null && <span className="pill-meta">{expr.latexElapsedMs} ms</span>}
                {expr.latexConfidence != null && (
                  <span className="pill-meta pill-conf">{(expr.latexConfidence * 100).toFixed(1)}%</span>
                )}
              </div>
            </div>

            {expr.latexStatus === "model_error" && latestError && (
              <div className="warning-callout">Lỗi nhận dạng: {latestError}</div>
            )}

            <div
              className="latex-render"
              dangerouslySetInnerHTML={{
                __html: renderedLatex || '<span class="render-empty">Bấm "Nhận dạng AI" để chạy model thật</span>'
              }}
            />

            <label className="latex-label">Sửa nhanh LaTeX (cập nhật KaTeX tức thì)</label>
            <textarea
              className="latex-editor"
              value={latexDraft}
              onChange={(event) => setLatexDraft(event.target.value)}
              placeholder="Sửa nhanh ký tự nếu model lệch 1–2 token..."
            />
            <div className="latex-actions">
              <button className="button" onClick={() => props.onSaveLatex(expr.id, latexDraft)} disabled={!latexDraft.trim() || props.isBusy}>
                <Check size={14} /> Lưu hậu kiểm
              </button>
              <button
                className="button"
                onClick={() => {
                  void navigator.clipboard.writeText(latexDraft);
                  props.onNotify("Đã copy chuỗi LaTeX.");
                }}
                disabled={!latexDraft.trim()}
              >
                <Copy size={14} /> Copy LaTeX
              </button>
            </div>
          </section>

          {props.compareResults && props.compareResults.length > 0 && (
            <section className="compare-panel">
              <h3>So sánh trực tiếp M4 vs M3 (cùng ảnh CROHME)</h3>
              <div className="compare-grid">
                {props.compareResults.map((item) => (
                  <div key={item.model_key} className="compare-card">
                    <div className="compare-card-head">
                      <strong>{item.model_key.toUpperCase()}</strong>
                      <span>
                        {item.elapsed_ms} ms
                        {item.confidence != null ? ` · ${(item.confidence * 100).toFixed(1)}%` : ""}
                      </span>
                    </div>
                    <div
                      className="compare-katex"
                      dangerouslySetInnerHTML={{
                        __html: renderKatexSafe(item.latex_clean) || `<em>${item.error || "Không có output"}</em>`
                      }}
                    />
                    <code className="compare-raw">{item.latex_clean || item.error}</code>
                  </div>
                ))}
              </div>
            </section>
          )}

          <section>
            <div className="rec-head">
              <h3>Pipeline tiền xử lý ảnh</h3>
              <button className="mini-link" disabled={props.isBusy} onClick={() => props.onNormalize(expr.id)}>
                Chuẩn hóa lại
              </button>
            </div>
            <div className="preview-grid">
              <PreviewImage label="1. Ảnh cắt gốc" url={expr.cropPreviewUrl} version={`${expr.id}-${expr.updatedAt}-o`} />
              <PreviewImage label="2. Khử bóng nền" url={expr.cleanedPreviewUrl} version={`${expr.id}-${expr.updatedAt}-c`} />
              <PreviewImage label="3. Nhị phân" url={expr.binaryPreviewUrl} version={`${expr.id}-${expr.updatedAt}-b`} />
              <PreviewImage label="4. Chuẩn CROHME" url={expr.normalizedPreviewUrl ?? expr.normalizedUrl} version={`${expr.id}-${expr.updatedAt}-m4`} m4 />
            </div>
          </section>

          <section className="bbox-tools">
            <button className="button" onClick={props.onAccept} disabled={props.isBusy}>
              <Check size={14} /> Duyệt
            </button>
            <button className="button" onClick={props.onReject} disabled={props.isBusy}>
              <X size={14} /> Loại
            </button>
            <button className="button" onClick={() => props.onSplit("horizontal")} disabled={props.isBusy}>
              <Scissors size={14} /> Tách ngang
            </button>
            <button className="button" onClick={props.onMerge} disabled={props.selectedCount < 2 || props.isBusy}>
              <ChevronsUpDown size={14} /> Gộp
            </button>
          </section>

          {expr.warnings.length > 0 && (
            <section>
              <h3>Cảnh báo kỹ thuật</h3>
              <div className="warning-list">
                {Array.from(new Set(expr.warnings)).map((w) => (
                  <span key={w}>{w}</span>
                ))}
              </div>
            </section>
          )}
        </>
      )}
    </aside>
  );
}

function cacheBustedUrl(url?: string, version?: string) {
  if (!url) return "";
  const separator = url.includes("?") ? "&" : "?";
  return `${assetUrl(url)}${separator}v=${encodeURIComponent(version ?? "")}`;
}

function PreviewImage(props: { label: string; url?: string; version?: string; m4?: boolean }) {
  const src = cacheBustedUrl(props.url, props.version);
  return (
    <div className={props.m4 ? "preview-card preview-card-m4" : "preview-card"}>
      <span>{props.label}</span>
      {props.url ? <img key={src} src={src} alt={props.label} /> : <em>Chưa tạo</em>}
    </div>
  );
}

function ExpressionQueue(props: {
  page?: PageItem;
  selectedIds: string[];
  onSelect: (id: string, multi: boolean) => void;
  onReorder: (ids: string[]) => Promise<void>;
}) {
  const [dragId, setDragId] = useState<string>();
  const expressions = props.page?.expressions.slice().sort((a, b) => a.order - b.order) ?? [];
  return (
    <div className="queue">
      <div className="queue-title">
        <strong>Danh sách vùng công thức ({expressions.length})</strong>
        <span>Kéo thả để đổi thứ tự đọc</span>
      </div>
      <div className="queue-list">
        {expressions.length === 0 ? (
          <div className="empty queue-empty">Chưa có vùng nào. Bấm "Quét vùng" hoặc dùng "Vẽ box".</div>
        ) : (
          expressions.map((expr) => (
            <button
              key={expr.id}
              draggable
              className={`queue-card ${props.selectedIds.includes(expr.id) ? "active" : ""}`}
              onClick={(event) => props.onSelect(expr.id, event.shiftKey)}
              onDragStart={() => setDragId(expr.id)}
              onDragOver={(event) => event.preventDefault()}
              onDrop={() => {
                if (!dragId || dragId === expr.id) return;
                const ids = expressions.map((item) => item.id);
                const from = ids.indexOf(dragId);
                const to = ids.indexOf(expr.id);
                ids.splice(to, 0, ids.splice(from, 1)[0]);
                void props.onReorder(ids);
                setDragId(undefined);
              }}
            >
              <div className="queue-card-top">
                <span>#{expr.order}</span>
                {expr.latexModel && <em>{expr.latexModel.toUpperCase()}</em>}
              </div>
              {expr.cropPreviewUrl && (
                <img src={cacheBustedUrl(expr.cropPreviewUrl, `${expr.id}-${expr.updatedAt}`)} alt={expr.id} />
              )}
              <small className={`badge ${statusClass[expr.status]}`}>{candidateLabel[expr.candidateType]}</small>
            </button>
          ))
        )}
      </div>
    </div>
  );
}

ReactDOM.createRoot(document.getElementById("root")!).render(<App />);
