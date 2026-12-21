export type PageStatus = "unscanned" | "scanning" | "scanned" | "need_review" | "completed" | "error";
export type ExpressionStatus = "auto_detected" | "need_review" | "accepted" | "rejected" | "edited" | "exported" | "noise" | "fragment";
export type Tool = "select" | "pan" | "draw" | "split" | "merge";
export type LayerKey = "original" | "cleaned" | "binary" | "components";
export type CandidateType = "single_expression" | "multiline_block" | "fragment" | "noise" | "uncertain";
export type LatexStatus = "not_run" | "running" | "ok" | "syntax_error" | "model_error" | "manual";
export type ModelKey = "m4" | "m3" | "m5";

export type BBox = {
  x: number;
  y: number;
  width: number;
  height: number;
};

export type ExpressionQuality = {
  foregroundRatio?: number;
  aspectRatio?: number;
  touchBorder?: boolean;
  maybeMultipleExpressions?: boolean;
  maybeNoise?: boolean;
  tooSmall?: boolean;
  tooLarge?: boolean;
  componentCount?: number;
  isMultiline?: boolean;
  isFragment?: boolean;
  emptyAfterNormalize?: boolean;
  warnings: string[];
};

export type ExpressionBox = {
  id: string;
  pageId: string;
  bbox: BBox;
  order: number;
  status: ExpressionStatus;
  quality: ExpressionQuality;
  cropPreviewUrl?: string;
  cleanedPreviewUrl?: string;
  binaryPreviewUrl?: string;
  normalizedPreviewUrl?: string;
  normalizedUrl?: string;
  componentsPreviewUrl?: string;
  candidateType: CandidateType;
  warnings: string[];
  latexRaw?: string;
  latexClean?: string;
  latexStatus: LatexStatus;
  latexConfidence?: number;
  latexModel?: string;
  latexElapsedMs?: number;
  latexRenderSvgUrl?: string;
  latexRenderPngUrl?: string;
  recognitionHistory: { [key: string]: unknown }[];
  createdBy: "auto" | "manual";
  history: { at: string; action: string; by: "auto" | "user"; payload?: Record<string, unknown> }[];
  createdAt: string;
  updatedAt: string;
};

export type PageItem = {
  id: string;
  fileName: string;
  imageUrl: string;
  thumbnailUrl?: string;
  width: number;
  height: number;
  status: PageStatus;
  expressions: ExpressionBox[];
  layers: Record<string, string>;
  createdAt: string;
  updatedAt: string;
};

export type Project = {
  id: string;
  name: string;
  pages: PageItem[];
  createdAt: string;
  updatedAt: string;
};

export type AvailableModel = {
  key: ModelKey;
  label: string;
  short: string;
  desc: string;
  exists: boolean;
  loaded: boolean;
};

export type ModelHealth = {
  online: boolean;
  ok: boolean;
  default_model: ModelKey;
  loaded_models: string[];
  available_models: AvailableModel[];
  device: string;
  error?: string;
};

export type DemoSample = {
  filename: string;
  title: string;
  desc: string;
  recommended: boolean;
  badge: string;
  sizeKb: number;
};

export type CompareResultItem = {
  model_key: ModelKey;
  model_label: string;
  latex_raw: string;
  latex_clean: string;
  confidence: number | null;
  score: number | null;
  elapsed_ms: number;
  status: LatexStatus;
  error?: string | null;
};

export type CompareResponse = {
  expressionId: string;
  normalizedUrl: string;
  results: CompareResultItem[];
};
