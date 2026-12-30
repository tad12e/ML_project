export interface TitanicRow {
  PassengerId: number;
  Survived: number;
  Pclass: number;
  Name: string;
  Sex: string | null;
  Age: number | null;
  SibSp: number;
  Parch: number;
  Fare: number | null;
  Embarked: string | null;
}

export interface DatasetPayload {
  rows: TitanicRow[];
  splits: {
    train_ids: number[];
    val_raw_ids: number[];
    test_raw_ids: number[];
    val_complete_ids: number[];
    test_complete_ids: number[];
    train_complete_ids: number[];
  };
  meta: {
    counts: Record<string, number>;
    survival_rates: Record<string, number>;
    random_state: number;
  };
}

export type MissingMethod = 'M1' | 'M2' | 'M3';
export type EncodingMethod = 'E1' | 'E2' | 'E3';
export type ScalingMethod = 'S1' | 'S2' | 'S3' | 'S4';

export interface PreprocConfig {
  missing: MissingMethod;
  encoding: EncodingMethod;
  scaling: ScalingMethod;
}

export type KnnMetric = 'euclidean' | 'manhattan';
export type KSelectionMethod = 'manual' | 'val' | 'cv5';

export interface KnnConfig {
  k: number;
  metric: KnnMetric;
  kMethod?: KSelectionMethod;
  preproc: PreprocConfig;
}

export type SingleUnitActivation =
  | 'Step'
  | 'Sigmoid'
  | 'Tanh'
  | 'Linear'
  | 'ReLU'
  | 'Leaky ReLU'
  | 'Softsign';

export type MlpActivation = 'tanh' | 'sigmoid' | 'relu' | 'leaky_relu';

export type NeuralVariant = 'mlp3' | 'single';

export interface NeuralConfig {
  variant: NeuralVariant;
  hiddenNeurons: number;
  mlpActivation: MlpActivation;
  singleActivation: SingleUnitActivation;
  lr: number;
  epochs: number;
  threshold: number;
  seed: number;
  preproc: PreprocConfig;
}

export interface ModelSlotState {
  family: 'knn' | 'neural';
  savedPreset: string | null;
  knn: KnnConfig;
  neural: NeuralConfig;
}

export interface Metrics {
  accuracy: number;
  precision_c1: number;
  recall_c1: number;
  f1_c1: number;
  precision_c0: number;
  recall_c0: number;
  f1_c0: number;
  macro_precision: number;
  macro_recall: number;
  macro_f1: number;
  roc_auc: number | null;
  tp: number;
  tn: number;
  fp: number;
  fn: number;
  n_samples: number;
  confusion_matrix: [[number, number], [number, number]];
}

export interface PreprocParams {
  missing_value: {
    method: MissingMethod;
    num_fill?: Record<string, number>;
    cat_fill?: Record<string, string>;
  };
  encoding: {
    method: EncodingMethod;
    categories?: Record<string, (string | number)[]>;
    label_mappings?: Record<string, Record<string, number>>;
    feature_names: string[];
  };
  scaling: {
    method: ScalingMethod;
    min?: number[];
    max?: number[];
    mean?: number[];
    std?: number[];
    median?: number[];
    q25?: number[];
    q75?: number[];
    iqr?: number[];
    scale?: number[];
    norm?: string;
  };
  feature_names: string[];
}

export interface SavedModelEntry {
  key: string;
  config: Record<string, any>;
  preprocessing: PreprocParams;
  weights: Record<string, any>;
}

export interface RunResult {
  id: string;
  label: string;
  subtitle: string;
  family: 'knn' | 'neural';
  mode: 'live' | 'saved' | 'imported';
  preprocId: string;
  featureNames: string[];
  paramCount: number;
  complexityLabel: string;
  nTrainUsed: number;
  nValUsed: number;
  nTestUsed: number;
  trainTimeMs: number;
  valMetrics: Metrics;
  testMetrics: Metrics;
  valPreds: number[];
  valScores: (number | null)[];
  testPreds: number[];
  testScores: (number | null)[];
  valY: number[];
  testY: number[];
  lossHistory?: number[];
  lossLabel?: string;
  diverged?: boolean;
  divergeReason?: string | null;
  supportsScore: boolean;
  kCurve?: Array<{ k: number; valF1: number; valAcc: number; valAuc: number | null; cvF1?: number; cvAcc?: number }>;
  selectedK?: number;
  kMethodUsed?: KSelectionMethod;
  exportPayload: SavedModelEntry;
  predictOne: (passenger: PassengerInput) => { pred: number; score: number | null; isProb: boolean };
}

export interface PassengerInput {
  Pclass: number;
  Sex: 'female' | 'male';
  Age: number | null;
  SibSp: number;
  Parch: number;
  Fare: number | null;
  Embarked: 'C' | 'Q' | 'S' | null;
}

export interface SavedModelsPayload {
  models: Record<string, SavedModelEntry>;
  extended_evaluation: Record<string, any>;
  mlp_comparison: Record<string, any>;
  error_analysis: Record<string, any>;
}

export interface ExperimentsPayload {
  baselines_36: Record<string, any>[];
  baselines_72: Record<string, any>[];
  knn_val_20: Record<string, any>[];
  knn_cv_20: Record<string, any>[];
  ff_84: Record<string, any>[];
  mlp3_64: Record<string, any>[];
  final_test_table: Record<string, any>[];
  comparison_mlp3_vs_knn: Record<string, any>[];
}

export interface FullGridPreproc {
  id: string;
  m: MissingMethod;
  e: EncodingMethod;
  s: ScalingMethod;
  n_features: number;
  n_train: number;
}

export interface FullGridPayload {
  meta: {
    generated_with: string;
    n_preprocs: number;
    n_knn: number;
    n_ff: number;
    n_mlp: number;
    total_combinations: number;
    val_n: number;
    test_n: number;
    metrics_order: string[];
  };
  preprocs: FullGridPreproc[];
  knn_metrics: KnnMetric[];
  ff_activations: SingleUnitActivation[];
  mlp_activations: MlpActivation[];
  ff_lrs: number[];
  ff_epochs: number[];
  mlp_lrs: number[];
  mlp_epochs: number[];
  knn_ks: number[];
  knn: (number | null)[][];
  ff: (number | null)[][];
  mlp: (number | null)[][];
}
