// Generated from the current FastAPI OpenAPI schemas. Do not add fictional API fields.
export type EvidenceType =
  "commit_model" | "function_model" | "static_analysis" | "manual";
export interface HTTPValidationError {
  detail?: Array<ValidationError>;
}
export interface MembershipCreate {
  user_id: string;
  role: "admin" | "analyst" | "developer" | "viewer";
}
export interface MembershipOut {
  id: string;
  created_at: string;
  organization_id: string;
  user_id: string;
  role: "owner" | "admin" | "analyst" | "developer" | "viewer";
}
export interface OrganizationCreate {
  name: string;
  slug: string;
}
export interface OrganizationOut {
  id: string;
  created_at: string;
  name: string;
  slug: string;
  status: string;
  updated_at: string;
}
export type PredictionTarget =
  | "historically_inferred_vulnerability_contributing_commit"
  | "function_vulnerability_label"
  | "static_analysis_observation"
  | "manual_review_observation";
export interface PublicModel {
  binding_candidate: string | null;
  binding_version: string | null;
  model_id: string;
  model_version: string;
  architecture: string | null;
  training_dataset: string;
  prediction_target: PredictionTarget;
  evidence_type: EvidenceType;
  training_languages: Array<string>;
  compatible_languages: Array<string>;
  validated_languages: Array<string>;
  language_evidence: string;
  input_mode: string;
  preprocessing_version: string | null;
  tokenizer_class: string | null;
  tokenizer_advertised_max_length: number | null;
  max_token_length: number | null;
  raw_patch_byte_limit: number | null;
  message_token_budget: number | null;
  decision_threshold: number | null;
  threshold_origin: "recorded_research_selection" | "unknown";
  availability: string;
  artifact_integrity: string;
  configuration_compatibility: string;
  inference_readiness: string;
  calibration_status: string;
  known_limitations: Array<string>;
}
export interface PublicRegistry {
  schema_version: string;
  registry_version: string;
  total: number;
  models: Array<PublicModel>;
}
export interface RepositoryCreate {
  name: string;
  provider: "github" | "gitlab" | "bitbucket" | "other";
  external_id: string;
  url: string;
  default_branch?: string;
  preferred_language?: string | null;
}
export interface RepositoryOut {
  id: string;
  created_at: string;
  organization_id: string;
  name: string;
  provider: string;
  external_id: string;
  url: string;
  default_branch: string;
  preferred_language: string | null;
  status: string;
  updated_at: string;
}
export interface ScanCreate {
  execution?: { kind: "fixture_simulation"; idempotency_key: string } | null;
  model?: ModelSelection | null;
  repository_id: string;
  commit_sha: string;
  trigger_type?: "manual" | "ci" | "webhook";
}
export interface ModelSelection {
  candidate: string;
  version: string;
  mode: "code" | "message" | "combined";
}
export interface ScanBindingOut extends ModelSelection {
  input_sha256: string;
  parent_sha: string;
  detected_languages: string[];
  compatibility: "compatible" | "insufficient_evidence";
  reason: string;
  development_profile: string;
  development_compatibility: "verified";
  deployment: "unavailable";
  inference_readiness: "disabled";
  state: "awaiting_eligible_executor" | "cancelled";
}
export interface ScanOut {
  execution: {
    kind: "fixture_simulation";
    attempt: number;
    max_attempts: number;
    available_at: string;
    failure_reason: string | null;
  } | null;
  binding: ScanBindingOut | null;
  id: string;
  created_at: string;
  organization_id: string;
  repository_id: string;
  commit_sha: string;
  trigger_type: string;
  status: string;
  started_at: string | null;
  completed_at: string | null;
}
export interface UserOut {
  id: string;
  created_at: string;
  email: string;
  display_name: string;
  active: boolean;
}
export interface ValidationError {
  loc: Array<string | number>;
  msg: string;
  type: string;
  input?: Record<string, unknown>;
  ctx?: Record<string, unknown>;
}
